# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Torch-free Sleek CUDA execution runner for ``sleek.dsl._verify.probes.ProbeSpec``.

Lives at the ``sleek`` package level (above ``sleek.dsl``) so ``sleek.dsl._verify``
keeps strictly one-way downward imports.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from ..dsl._verify.probes import ProbeSpec, compute_output_digest


def _sleek_dtype(name: str):
    import sleek
    m = {
        "float32": sleek.float32, "f32": sleek.float32,
        "float16": sleek.float16, "f16": sleek.float16,
        "bfloat16": sleek.bfloat16, "bf16": sleek.bfloat16,
        "int64": sleek.int64, "i64": sleek.int64,
        "int32": sleek.int32, "i32": sleek.int32,
        "uint32": sleek.uint32, "u32": sleek.uint32,
        "uint16": sleek.uint16, "u16": sleek.uint16,
        "uint8": sleek.uint8, "u8": sleek.uint8,
        "float8_e4m3fn": sleek.float8_e4m3fn, "e4m3": sleek.float8_e4m3fn,
        "float8_e5m2": sleek.float8_e5m2, "e5m2": sleek.float8_e5m2,
        "float8_e8m0fnu": sleek.uint8, "e8m0": sleek.uint8,
        "float4_e2m1fn_x2": sleek.float4_e2m1fn_x2, "e2m1": sleek.float4_e2m1fn_x2,
    }
    return m[str(name)]


def _upload_array(arr: np.ndarray, dt_name: str, *, transposed: bool = False):
    import sleek
    sdt = _sleek_dtype(dt_name)
    if transposed and arr.ndim == 2:
        t_t = _upload_array(np.ascontiguousarray(arr.T), dt_name, transposed=False)
        return t_t.transpose(0, 1)
    if transposed and arr.ndim == 3:
        t_t = _upload_array(np.ascontiguousarray(np.swapaxes(arr, 1, 2)), dt_name, transposed=False)
        return t_t.transpose(1, 2)
    if sdt is sleek.bfloat16:
        u16 = np.ascontiguousarray(arr, dtype=np.uint16)
        return sleek.from_numpy(u16).view(sleek.bfloat16).to("cuda")
    if sdt in (sleek.float8_e4m3fn, sleek.float8_e5m2, sleek.float4_e2m1fn_x2):
        u8 = np.ascontiguousarray(arr, dtype=np.uint8)
        return sleek.from_numpy(u8).view(sdt).to("cuda")
    return sleek.from_numpy(np.ascontiguousarray(arr)).to("cuda")


def _alloc_output(shape: tuple[int, ...], dt_name: str, *, zero: bool = True, transposed: bool = False):
    import sleek
    sdt = _sleek_dtype(dt_name)
    if transposed and len(shape) == 2:
        t = _alloc_output((shape[1], shape[0]), dt_name, zero=zero, transposed=False)
        return t.transpose(0, 1)
    if transposed and len(shape) == 3:
        t = _alloc_output((shape[0], shape[2], shape[1]), dt_name, zero=zero, transposed=False)
        return t.transpose(1, 2)
    return sleek.zeros(shape, dtype=sdt, device="cuda")


def _download_raw(t, dt_name: str) -> np.ndarray:
    import sleek
    if not t.is_contiguous():
        if t.ndim == 2 and t.transpose(0, 1).is_contiguous():
            return np.ascontiguousarray(_download_raw(t.transpose(0, 1), dt_name).T)
        if t.ndim == 3 and t.transpose(1, 2).is_contiguous():
            return np.ascontiguousarray(np.swapaxes(_download_raw(t.transpose(1, 2), dt_name), 1, 2))
    h = t.to("cpu")
    if dt_name in ("bfloat16", "bf16"):
        return h.view(sleek.uint16).numpy()
    if dt_name in ("float8_e4m3fn", "float8_e5m2", "float8_e8m0fnu", "e4m3", "e5m2", "e8m0", "float4_e2m1fn_x2", "e2m1"):
        return h.view(sleek.uint8).numpy()
    return h.numpy()


def run_probe_on_sleek(probe: ProbeSpec, prog, kernel_callable) -> tuple[str, dict[str, str], dict[str, np.ndarray]]:
    """Upload ``probe`` to Sleek CUDA tensors, launch ``kernel_callable(**kwargs)``, and return
    ``(output_digest, per_output_digests, raw_outputs_np)`` (100% torch-free)."""
    import sleek

    kwargs: dict[str, Any] = {}
    pinned_dev_bufs: list[Any] = []
    inplace_map = {o.name: i.name for o, i, _ in getattr(prog, "inplace_pairs", ())}
    for nm, arr in probe.inputs.items():
        dtn = probe.input_dtypes[nm]
        if nm in probe.device_ptr_bufs:
            ptrs_arr = np.array(arr, dtype=np.int64, copy=True)
            for idx, buf_np in enumerate(probe.device_ptr_bufs[nm]):
                dt_b = "bfloat16" if buf_np.dtype == np.uint16 else "float32"
                db = _upload_array(buf_np, dt_b)
                pinned_dev_bufs.append(db)
                ptrs_arr[idx] = int(db.data_ptr())
            arr = ptrs_arr
        t = _upload_array(arr, dtn, transposed=(nm in probe.transposed_inputs))
        if nm in probe.slice_inputs:
            t = t[probe.slice_inputs[nm]]
        kwargs[nm] = t
    for nm, sh in probe.output_shapes.items():
        dtn = probe.output_dtypes[nm]
        if nm in probe.output_init:
            kwargs[nm] = _upload_array(probe.output_init[nm], dtn, transposed=(nm in probe.transposed_outputs))
        else:
            kwargs[nm] = _alloc_output(sh, dtn, zero=(nm in probe.output_zero_init),
                                       transposed=(nm in probe.transposed_outputs))
    for o_nm, i_nm in inplace_map.items():
        kwargs[o_nm] = kwargs[i_nm]
    for nm, val in probe.scalars.items():
        kwargs[nm] = val

    kernel_callable(**kwargs)
    sleek.cuda.synchronize()

    raw_outs: dict[str, np.ndarray] = {}
    for nm in probe.compare_outputs:
        dtn = probe.output_dtypes.get(nm) or probe.input_dtypes.get(nm, "float32")
        raw_outs[nm] = _download_raw(kwargs[nm], dtn)

    out_dig, per = compute_output_digest(raw_outs)
    return out_dig, per, raw_outs


class _CandidateBuildKernel:
    """Audit-only wrapper for executing a freshly compiled ``build/<name>.o`` before baselines are updated.
    Never bypasses ``sleek.hosted.kernel()``; used solely by ``scripts/digest_ledger.py --from-build``."""

    def __init__(self, name: str, build_dir):
        import json
        from pathlib import Path

        from .. import hosted
        from .._kernel_store import _link

        bdir = Path(build_dir)
        obj_p = bdir / f"{name}.o"
        hdr_p = bdir / f"{name}.h"
        man_p = bdir / f"{name}.manifest.json"
        if not (obj_p.exists() and hdr_p.exists() and man_p.exists()):
            raise FileNotFoundError(f"candidate build artefacts missing for {name!r} under {bdir}")
        so_p = bdir / f"{name}.candidate.so"
        if not so_p.exists() or so_p.stat().st_mtime < obj_p.stat().st_mtime:
            if not _link(obj_p, so_p):
                raise RuntimeError(f"failed to link {obj_p} -> {so_p}")
        self.name = name
        self.manifest = hosted.known_manifest(json.loads(man_p.read_text(encoding="utf-8")))
        self._obj = hosted._CObject(so_p, hdr_p.read_text(encoding="utf-8"))
        self._raster = any(a["name"] == "raster_m" for a in self.manifest["launch_arguments"])
        self._mac = any(a["name"] == "max_active_clusters" for a in self.manifest["launch_arguments"])

    def prepare(self, raster="N", **tensors):
        from .. import hosted
        _, plan = hosted.check_arguments(self.manifest, tensors)
        extra = ([hosted._launch_mac(self.manifest)] if self._mac else []) + ([1 if raster == "M" else 0] if self._raster else [])
        return hosted.Launch(self, plan, extra)

    def __call__(self, raster="N", **tensors):
        self.prepare(raster, **tensors)()


def load_candidate_build_kernel(name: str, build_dir=None) -> _CandidateBuildKernel:
    from ..dsl._core import paths
    return _CandidateBuildKernel(name, build_dir or paths.BUILD)


def _cli_main(argv: list[str] | None = None) -> int:
    import argparse
    import json

    from sleek.dsl._core.catalog import load_catalog
    from sleek.dsl._core.plan.core import make_plan

    from ..dsl._verify.probes import make_probe

    ap = argparse.ArgumentParser(description="Compute canonical seeded probe digests for freshly built local kernels")
    ap.add_argument("--catalog", default=None)
    ap.add_argument("--build-dir", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("names", nargs="+")
    args = ap.parse_args(argv)

    cat = load_catalog(args.catalog)
    out = {}
    for n in args.names:
        prog = cat.program(n)
        plan = make_plan(prog)
        probe = make_probe(prog, plan)
        k = load_candidate_build_kernel(n, args.build_dir)
        out_dig, _per, _ = run_probe_on_sleek(probe, prog, k)
        out[n] = [{
            "seed": probe.seed,
            "shapes": probe.dims,
            "input_digest": probe.input_digest,
            "output_digest": out_dig,
        }]
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(out, f)
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli_main())

