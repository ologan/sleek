#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Showcase 1: Your kernel, verified — running from an installed Sleek wheel.

Demonstrates Sleek's unified ``sleek.kernel(external=...)`` verification pipeline
(compile -> PTX fingerprint -> fence_lint -> Sleek-owned reference oracle -> Schema-3 record
-> guarded launch) on two hand-written CuTe DSL kernels:

  Part A (Unmodified Upstream Audit — zero copied code in Sleek):
    Loads NVIDIA CUTLASS's unmodified SM120 block-scaled persistent ping-pong example from
    ``CUTEDSL_EXAMPLES`` (when set to a local CUTLASS CuTe DSL checkout), compiles it
    torch-free through ``sleek.kernel(external=...)``, fingerprints its PTX, and runs
    ``fence_lint``. Sleek catches the real missing ``fence.proxy.async`` before ``consumer_release``
    statically (refusing verification until fenced). Skips cleanly if ``CUTEDSL_EXAMPLES`` is absent.

  Part B (Verified External Kernel + Deterministic Digest):
    Registers a clean hand-written CuTe DSL kernel with a declared ``Contract``, a pure-NumPy
    ``reference``, and a seeded ``probe`` through ``sleek.kernel(external=..., reference=..., probe=...)``.
    Sleek itself runs the probe and reference comparison, assigns ``class == "exact"`` in a
    content-keyed Schema-3 verification record, executes it through the guarded handle on Sleek
    CUDA tensors, and prints its deterministic SHA-256 output digest.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import cutlass
import cutlass.cute as cute
import cutlass.utils.blockscaled_layout as bs_layout
import numpy as np
from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream

import sleek
import sleek.hosted
from sleek.dsl import external as E
from sleek.dsl._verify import records as R


# --------------------------------------------------------------------------- Part A: Unmodified NVIDIA SM120 example
def _make_sm120_pingpong_wrapper(gemm_obj):
    @cute.jit
    def _wrap_nv_sm120_pingpong(
        a: cute.Tensor,
        b: cute.Tensor,
        sfa_flat: cute.Tensor,
        sfb_flat: cute.Tensor,
        c: cute.Tensor,
        stream: cutlass.cuda.cuda.CUstream,
    ):
        sfa_l = bs_layout.tile_atom_to_shape_SF(a.shape, 32)
        sfb_l = bs_layout.tile_atom_to_shape_SF(b.shape, 32)
        sfa = cute.make_tensor(sfa_flat.iterator, sfa_l)
        sfb = cute.make_tensor(sfb_flat.iterator, sfb_l)
        gemm_obj(a, b, sfa, sfb, c, 70, stream)

    return _wrap_nv_sm120_pingpong


def audit_upstream_sm120_pingpong(examples_root: Path, work_dir: Path) -> dict:
    cute_dir = examples_root / "CuTeDSL" / "cute"
    rel = cute_dir / "blackwell_geforce" / "kernel" / "blockscaled_gemm" / "dense_blockscaled_gemm_persistent_pingpong.py"
    if not rel.is_file():
        return {"status": "skipped", "reason": f"examples not found at {rel}"}
    if str(cute_dir) not in sys.path:
        sys.path.insert(0, str(cute_dir))

    spec = importlib.util.spec_from_file_location("nv_sm120_pingpong_ext", str(rel))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["nv_sm120_pingpong_ext"] = mod
    spec.loader.exec_module(mod)

    gemm = mod.Sm120BlockScaledGemmKernel(cutlass.Float32, 32, (128, 128, 128), (64, 64))
    wrapper = _make_sm120_pingpong_wrapper(gemm)

    def _compile(out_dir: Path, target: str) -> dict:
        a_f = make_fake_compact_tensor(cutlass.Float8E4M3FN, (512, 512, 1), stride_order=(1, 0, 2), assumed_align=16)
        b_f = make_fake_compact_tensor(cutlass.Float8E4M3FN, (512, 512, 1), stride_order=(1, 0, 2), assumed_align=16)
        c_f = make_fake_compact_tensor(cutlass.BFloat16, (512, 512, 1), stride_order=(1, 0, 2), assumed_align=16)
        sf_f = make_fake_compact_tensor(cutlass.Float8E8M0FNU, (512 * 16,), stride_order=(0,), assumed_align=16)
        cute.compile(
            wrapper, a_f, b_f, sf_f, sf_f, c_f, make_fake_stream(),
            options=f"--keep-ptx --dump-dir {out_dir}",
        )
        ptxs = sorted(out_dir.glob("*.ptx"))
        assert ptxs, f"no PTX emitted in {out_dir}"
        return {"ptx": ptxs[0]}

    ext = sleek.kernel(name="nv_sm120_pingpong_unmodified", external=_compile, target="sm_120a", family="gemm")
    b = ext.build(work_dir / "nv_sm120_pingpong")
    # Expected: fence_lint catches the real missing fence.proxy.async before consumer_release!
    caught_race = (b.lint == "fail") and (b.releases > 0) and (b.fenced < b.releases)
    return {
        "status": "caught_race" if caught_race else f"unexpected_{b.lint}",
        "source": str(rel),
        "target": b.target,
        "norm": b.norm,
        "bag": b.bag,
        "lint": b.lint,
        "fenced": b.fenced,
        "releases": b.releases,
        "caught_race": caught_race,
    }


# --------------------------------------------------------------------------- Part B: Verified external CuTe DSL kernel
@cute.kernel
def _k_ext_axpby_f32(x: cute.Tensor, y: cute.Tensor, out: cute.Tensor, alpha: cutlass.Float32, n: cutlass.Int32):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    bdim, _, _ = cute.arch.block_dim()
    i = bidx * bdim + tidx
    if i < n:
        out[i] = alpha * x[i] + y[i]


@cute.jit
def _launch_ext_axpby_f32(x: cute.Tensor, y: cute.Tensor, out: cute.Tensor, alpha: cutlass.Float32, n: cutlass.Int32, stream: cutlass.cuda.cuda.CUstream):
    grid_x = (n + 255) // 256
    _k_ext_axpby_f32(x, y, out, alpha, n).launch(grid=[grid_x, 1, 1], block=[256, 1, 1], stream=stream)


def verify_external_axpby(work_dir: Path) -> dict:
    dev_arch = R.active_device_arch() or "sm_120a"
    decl = E.contract(
        "showcase01:ext_axpby_f32",
        arguments=[
            E.arg("x", "float32", ("N",), "input"),
            E.arg("y", "float32", ("N",), "input"),
            E.arg("out", "float32", ("N",), "output"),
            E.arg("alpha", "float32", role="scalar"),
            E.arg("n", "int32", role="scalar"),
        ],
        extents=[E.extent("N", ("min", 1), "non-empty 1-D vector")],
    )

    def _compile(out_dir: Path, target: str) -> dict:
        N_sym = cute.sym_int()
        fx = make_fake_compact_tensor(cutlass.Float32, (N_sym,), stride_order=(0,), assumed_align=16)
        fy = make_fake_compact_tensor(cutlass.Float32, (N_sym,), stride_order=(0,), assumed_align=16)
        fo = make_fake_compact_tensor(cutlass.Float32, (N_sym,), stride_order=(0,), assumed_align=16)
        comp = cute.compile(
            _launch_ext_axpby_f32, fx, fy, fo, cutlass.Float32(1.0), cutlass.Int32(1), make_fake_stream(),
            options=f"--keep-ptx --dump-dir {out_dir}",
        )
        ptxs = sorted(out_dir.glob("*.ptx"))
        assert ptxs, f"no PTX emitted in {out_dir}"

        def _run_sleek(*, x, y, out, alpha, n):
            import cuda.bindings.driver as cuda_drv
            from cutlass.cute.runtime import from_dlpack
            cx = from_dlpack(x, assumed_align=16)
            cy = from_dlpack(y, assumed_align=16)
            co = from_dlpack(out, assumed_align=16)
            st = cuda_drv.CUstream(sleek.cuda.current_stream_handle())
            comp(cx, cy, co, cutlass.Float32(float(alpha)), cutlass.Int32(int(n)), st)

        return {"ptx": ptxs[0], "compiled": _run_sleek}

    def _probe():
        rng = np.random.default_rng(23001)
        n = 4096
        x_np = rng.integers(-16, 16, size=(n,)).astype(np.float32) / 4.0
        y_np = rng.integers(-16, 16, size=(n,)).astype(np.float32) / 4.0
        return (
            {"x": x_np, "y": y_np, "alpha": 1.5, "n": n},
            {"out": ((n,), "float32")},
        )

    def _reference(*, x, y, alpha, n):
        return (float(alpha) * x + y).astype(np.float32)

    rec_dir = work_dir / "records"
    sleek.hosted.reset_launch_stats()
    k = sleek.kernel(
        name="ext_axpby_f32",
        external=_compile,
        reference=_reference,
        probe=_probe,
        contract=decl,
        target=dev_arch,
        family="map",
    )
    b, rpath = k.verify(work_dir / "ext_axpby", record_dir=rec_dir, why="Showcase 1 external kernel verification")
    rec = json.loads(Path(rpath).read_text(encoding="utf-8"))
    assert rec["schema"] == 3 and rec["class"] == "exact", f"Expected Schema-3 exact record, got {rec}"

    # Guarded launch using content-keyed Schema-3 record
    rng = np.random.default_rng(23002)
    n = 8192
    x_np = rng.integers(-32, 32, size=(n,)).astype(np.float32) / 8.0
    y_np = rng.integers(-32, 32, size=(n,)).astype(np.float32) / 8.0
    x_d = sleek.from_numpy(x_np).to("cuda")
    y_d = sleek.from_numpy(y_np).to("cuda")
    o_d = sleek.zeros((n,), dtype=sleek.float32, device="cuda")
    k(x=x_d, y=y_d, out=o_d, alpha=2.25, n=n)
    sleek.cuda.synchronize()
    stats = sleek.hosted.launch_stats()
    assert stats["by_class"]["exact"] >= 1 and stats["by_class"]["attested"] == 0, stats
    got = o_d.to("cpu").numpy()
    digest = hashlib.sha256(got.tobytes()).hexdigest()
    return {
        "status": "ok",
        "target": b.target,
        "record_schema": rec["schema"],
        "record_class": rec["class"],
        "norm": b.norm,
        "bag": b.bag,
        "lint": b.lint,
        "record_path": str(rpath),
        "output_sha256": digest,
        "launch_stats_by_class": stats["by_class"],
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Showcase 1: Your kernel, verified (zero-PyTorch)")
    ap.add_argument("--show-stats", action="store_true", help="Print wall-time and phase breakdown stats")
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    examples_env = os.environ.get("CUTEDSL_EXAMPLES", "")
    examples_root = Path(examples_env) if examples_env else Path("__cutedsl_examples_unset__")
    with tempfile.TemporaryDirectory(prefix="sleek_showcase01_") as td:
        wdir = Path(td)
        ta0 = time.perf_counter()
        part_a = audit_upstream_sm120_pingpong(examples_root, wdir)
        ta = time.perf_counter() - ta0
        tb0 = time.perf_counter()
        part_b = verify_external_axpby(wdir)
        tb = time.perf_counter() - tb0
        summary = {
            "sleek_file": os.path.realpath(sleek.__file__),
            "part_a_upstream_sm120_pingpong": part_a,
            "part_b_verified_external_kernel": part_b,
        }
        print(json.dumps(summary, indent=2))
        if part_a.get("status") != "skipped":
            assert part_a.get("caught_race") is True, f"Expected fence_lint to catch race in unmodified upstream example: {part_a}"
        assert part_b["status"] == "ok" and len(part_b["output_sha256"]) == 64
        print(f"SHOWCASE_01_DIGEST={part_b['output_sha256']}")
    if args.show_stats:
        wall = time.perf_counter() - t0
        print(f"[stats] showcase=01 wall={wall:.2f}s (part_a={ta:.2f}s, part_b={tb:.2f}s) | target={part_b['target']} class={part_b['record_class']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
