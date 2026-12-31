# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Zero-PyTorch Blackwell Hardware TMA Reduce-Store (``cp.reduce.async.bulk.*.add``) & Scatter/dBias Reducers.

Implements reusable Unified CuTe DSL Layer-2 AOT hardware TMA bulk-atomic reduction primitives
verified with ``0 B`` local-memory stack spills and ``sleek_ptx.fence_lint == "pass"`` across
``sm_120a``, ``sm_100a``, ``sm_100f``, ``sm_103f``, and ``sm_107f``:

  - ``encode_tma_2d_f32(...)`` / ``encode_tma_2d_u8(...)`` / ``encode_tma_3d_u8(...)``:
    thread-safe cached 128-byte ``CUtensorMap`` descriptor builders via ``libcuda.so.1::cuTensorMapEncodeTiled``
    (zero ``cuda-python`` or PyTorch dependencies; safe for ``CUDAGraph`` capture).
  - ``tma_reduce_add_rows(src_tiles, dst, *, tile_indices=None, use_2d_tmap=False, ...)``:
    4 KiB-burst hardware TMA bulk-atomic reduction over ``[G, M, N]`` (or ``[G, N]``) into ``[M, N]`` (or ``[N]``)
    FP32, supporting split-K GEMM partial reductions, ``dBias`` reductions, and indexed scatter-add.
  - ``atomic_reduce_add_rows_baseline(...)``:
    apples-to-apples CuTe DSL scalar ``red.global.add.f32`` baseline with ``0 B`` spills.
  - ``precompile_tma_reduce_kernels(...)`` / ``list_tma_reduce_aot_specs(...)``:
    parallel CPU precompilation and static spill/fence-lint audit helpers.
"""
from __future__ import annotations

import ctypes
import glob
import shutil
import tempfile
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .. import _capture, _native
from .._aot import (
    _AOT_WORKER_POOL,
    AotArtifact,
    compile_cute_factory_aot,
    load_aot_cobject,
    precompile_cute_factories,
)
from .._errors import CaptureError
from .._hosted_launch import _stream_handle_or_none, _struct_type
from ..ptx import (
    _TMAP_CACHE as _TMAP_CACHE,
    dtype_name,
    encode_tma_2d_f32,
    encode_tma_2d_u8,
    encode_tma_3d_u8,
    resolve_stream,
    resolve_target,
)

__all__ = [
    "TMA_REDUCE_AOT_TARGETS",
    "atomic_reduce_add_rows_baseline",
    "encode_tma_2d_f32",
    "encode_tma_2d_u8",
    "encode_tma_3d_u8",
    "list_tma_reduce_aot_specs",
    "precompile_tma_reduce_kernels",
    "tma_reduce_add_rows",
]

TMA_REDUCE_AOT_TARGETS: tuple[str, ...] = ("sm_120a", "sm_100a", "sm_100f", "sm_103a", "sm_103f", "sm_107f")
_CUTE_MOD = "sleek.tma_reduce._cute"
_CUTE_FILE = Path(__file__).resolve().with_name("_cute.py")

_MAX_GRID_X = 2_147_483_647
_MAX_GRID_YZ = 65535

_C_SCALAR_MAP: dict[str, type] = {
    "uint64_t": ctypes.c_uint64,
    "int64_t": ctypes.c_int64,
    "uint32_t": ctypes.c_uint32,
    "int32_t": ctypes.c_int32,
    "float": ctypes.c_float,
    "double": ctypes.c_double,
    "cudaStream_t": ctypes.c_void_p,
}


def _validate_grid(grid_x: int, grid_y: int, grid_z: int, fn_name: str) -> None:
    if grid_x > _MAX_GRID_X or grid_y > _MAX_GRID_YZ or grid_z > _MAX_GRID_YZ:
        raise ValueError(
            f"{fn_name}: launch grid ({grid_x}, {grid_y}, {grid_z}) exceeds CUDA limits "
            f"({_MAX_GRID_X}, {_MAX_GRID_YZ}, {_MAX_GRID_YZ})"
        )


# ---------------------------------------------------------------------------
# 1. Zero-Allocation Layer-2 CuTe AOT Launcher & Cache (Scalars + 2D Tensor)
# ---------------------------------------------------------------------------


class _AotRunner:
    """Zero-allocation thread-local C-ABI launcher supporting scalar & CuTe Tensor struct params."""

    __slots__ = ("_cobj", "_entry", "_kinds", "_n_user", "_n_total", "_name", "_tls", "_pdl_safe", "_pdl_reason")

    def __init__(self, cobj: Any, name: str) -> None:
        self._cobj = cobj
        self._entry = cobj.entry
        self._name = name
        self._pdl_safe, self._pdl_reason = _capture.pdl_verdict_for_cobject(cobj)
        kinds: list[tuple[str, Any]] = []
        raw_params = list(cobj.params)
        if not raw_params or raw_params[-1].strip().split()[0] != "cudaStream_t":
            raise RuntimeError(f"{name}: expected trailing cudaStream_t in {cobj.params!r}")
        for raw in raw_params[:-1]:
            s = raw.strip()
            matched_struct = None
            for tname, fields in cobj.structs.items():
                if s.startswith(tname):
                    matched_struct = _struct_type(fields)
                    break
            if matched_struct is not None:
                kinds.append(("tensor", matched_struct))
                continue
            toks = s.split()
            cty = " ".join(toks[:-1]) if len(toks) > 1 else toks[0]
            ct = _C_SCALAR_MAP.get(cty)
            if ct is None:
                raise RuntimeError(f"{name}: unsupported AOT param {raw!r}")
            kinds.append(("scalar", ct))
        self._kinds = tuple(kinds)
        self._n_user = len(self._kinds)
        self._n_total = self._n_user + 2
        self._tls = threading.local()

    def _get_tls(self):
        st = getattr(self._tls, "state", None)
        if st is not None:
            return st
        slots = [cls() if kind == "tensor" else cls(0) for kind, cls in self._kinds]
        c_stream = ctypes.c_void_p(0)
        c_ret = ctypes.c_int32(0)
        ptrs = [ctypes.addressof(s) for s in slots]
        ptrs.append(ctypes.addressof(c_stream))
        ptrs.append(ctypes.addressof(c_ret))
        arr = (ctypes.c_void_p * len(ptrs))(*ptrs)
        st = (slots, c_stream, c_ret, arr, ctypes.addressof(arr))
        self._tls.state = st
        return st

    def launch(self, stream: Any, keep_tensors: tuple[Any, ...], *values: Any) -> None:
        if len(values) != self._n_user:
            raise RuntimeError(f"{self._name}: expected {self._n_user} args, got {len(values)}")
        if _capture.depth > 0:
            _capture.keep(self._cobj, *(t for t in keep_tensors if t is not None))
        slots, c_stream, c_ret, _arr, arr_addr = self._get_tls()
        for (kind, _cls), slot, val in zip(self._kinds, slots, values, strict=True):
            if kind == "scalar":
                slot.value = val
            else:
                ptr, rows, cols = val
                slot.data = int(ptr)
                slot.dynamic_shapes[0] = int(rows)
                slot.dynamic_shapes[1] = int(cols)
                slot.dynamic_strides[0] = int(cols)
        if stream is None:
            st_h = int(_native.current_stream_handle())
        else:
            h = _stream_handle_or_none(stream)
            st_h = int(_native.current_stream_handle()) if h is None else int(h)
        c_stream.value = st_h
        c_ret.value = 0
        self._entry(arr_addr, self._n_total)
        if c_ret.value:
            raise RuntimeError(f"{self._name}: CuTe AOT launch failed with cudaError {c_ret.value}")
        if _capture.depth > 0:
            _capture.record_kernel_launch(
                self._name,
                pdl_safe=getattr(self, "_pdl_safe", False),
                reason=getattr(self, "_pdl_reason", "no pdl_lint metadata"),
                stream_handle=st_h,
            )


_RUNNER_LOCK = threading.Lock()
_RUNNER_CACHE: dict[tuple[Any, ...], _AotRunner] = {}


def _get_runner(
    key: tuple[Any, ...],
    qualname: str,
    factory_kwargs: dict[str, Any],
    export_name: str,
    target: str,
) -> _AotRunner:
    r = _RUNNER_CACHE.get(key)
    if r is not None:
        return r
    if _capture.depth > 0:
        raise CaptureError(
            f"sleek.tma_reduce: cannot compile/load kernel {export_name!r} during CUDA Graph capture; "
            "warm up eagerly before capture"
        )
    with _RUNNER_LOCK:
        r = _RUNNER_CACHE.get(key)
        if r is not None:
            return r
        if _capture.depth > 0:
            raise CaptureError(
                f"sleek.tma_reduce: cannot compile/load kernel {export_name!r} during CUDA Graph capture; "
                "warm up eagerly before capture"
            )
        art = compile_cute_factory_aot(
            _CUTE_MOD,
            qualname,
            factory_kwargs=factory_kwargs,
            target=target,
            name=export_name,
            allow_spill=False,
            mod_file=_CUTE_FILE,
        )
        obj = load_aot_cobject(art)
        r = _AotRunner(obj, export_name)
        _RUNNER_CACHE[key] = r
        return r


def _get_tma_1d_runner(target: str, *, tile_n: int, indexed: bool, noftz: bool) -> _AotRunner:
    mode = "idx" if indexed else "dense"
    ftz_tag = "noftz" if noftz else "ftz"
    name = f"sleek_tma_reduce_1d_{mode}_{ftz_tag}_tn{int(tile_n)}"
    return _get_runner(
        ("1d", target, int(tile_n), bool(indexed), bool(noftz)),
        "make_tma_reduce_1d_kernel",
        {"tile_n": int(tile_n), "indexed": bool(indexed), "noftz": bool(noftz), "include_fence": True},
        name,
        target,
    )


def _get_tma_2d_runner(target: str, *, box_m: int, box_n: int) -> _AotRunner:
    name = f"sleek_tma_reduce_2d_f32_bm{int(box_m)}_bn{int(box_n)}"
    return _get_runner(
        ("2d", target, int(box_m), int(box_n)),
        "make_tma_reduce_2d_kernel",
        {"box_m": int(box_m), "box_n": int(box_n), "include_fence": True},
        name,
        target,
    )


def _get_baseline_runner(target: str, *, indexed: bool) -> _AotRunner:
    mode = "idx" if indexed else "dense"
    name = f"sleek_atomic_reduce_baseline_{mode}_f32"
    return _get_runner(
        ("baseline", target, bool(indexed)),
        "make_atomic_reduce_baseline_kernel",
        {"indexed": bool(indexed)},
        name,
        target,
    )


# ---------------------------------------------------------------------------
# 2. CPU Precompilation & Negative Fence-Lint Audit Helpers
# ---------------------------------------------------------------------------


def list_tma_reduce_aot_specs(
    target: str,
    *,
    tile_ns: Sequence[int] = (256, 1024),
    noftz_modes: Sequence[bool] = (True, False),
    include_bf16_probe: bool = True,
    cache_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Return Layer-2 CuTe AOT factory specs for all ``sleek.tma_reduce`` kernels on ``target``."""
    tgt = str(target)
    specs: list[dict[str, Any]] = []

    def _add(qualname: str, fk: dict[str, Any], name: str) -> None:
        sp: dict[str, Any] = {
            "mod_name": _CUTE_MOD,
            "qualname": qualname,
            "factory_kwargs": fk,
            "target": tgt,
            "name": name,
            "allow_spill": False,
            "mod_file": _CUTE_FILE,
        }
        if cache_dir is not None:
            sp["cache_dir"] = cache_dir
        specs.append(sp)

    for tn in tile_ns:
        for idx in (False, True):
            for nf in noftz_modes:
                mode = "idx" if idx else "dense"
                ftz_tag = "noftz" if nf else "ftz"
                _add(
                    "make_tma_reduce_1d_kernel",
                    {"tile_n": int(tn), "indexed": bool(idx), "noftz": bool(nf), "include_fence": True},
                    f"sleek_tma_reduce_1d_{mode}_{ftz_tag}_tn{int(tn)}",
                )
    _add(
        "make_tma_reduce_2d_kernel",
        {"box_m": 8, "box_n": 128, "include_fence": True},
        "sleek_tma_reduce_2d_f32_bm8_bn128",
    )
    for idx in (False, True):
        mode = "idx" if idx else "dense"
        _add(
            "make_atomic_reduce_baseline_kernel",
            {"indexed": bool(idx)},
            f"sleek_atomic_reduce_baseline_{mode}_f32",
        )
    if include_bf16_probe:
        _add(
            "make_tma_reduce_1d_bf16_probe_kernel",
            {"include_fence": True},
            "sleek_tma_reduce_1d_bf16_probe",
        )
    return specs


def precompile_tma_reduce_kernels(
    target: str | None = None,
    *,
    tile_ns: Sequence[int] = (256, 1024),
    noftz_modes: Sequence[bool] = (True, False),
    include_bf16_probe: bool = True,
    cache_dir: str | Path | None = None,
    max_workers: int | None = None,
) -> list[AotArtifact]:
    """Compile (or warm from disk cache) all CuTe DSL TMA reduce & baseline kernels on CPU in parallel."""
    eff_target = str(resolve_target(target, fallback="sm_120a") or "sm_120a")
    specs = list_tma_reduce_aot_specs(
        eff_target,
        tile_ns=tile_ns,
        noftz_modes=noftz_modes,
        include_bf16_probe=include_bf16_probe,
        cache_dir=cache_dir,
    )
    return precompile_cute_factories(specs, max_workers=max_workers)


def _compile_unfenced_control_ptx(
    target: str,
    *,
    kind: str = "1d",
    tile_n: int = 1024,
    indexed: bool = False,
    noftz: bool = True,
    box_m: int = 8,
    box_n: int = 128,
) -> str:
    """Compile the real CuTe DSL kernel with ``include_fence=False`` (PTX-only control) for fence-lint verification."""
    if kind == "1d":
        qualname = "make_tma_reduce_1d_kernel"
        fk: dict[str, Any] = {"tile_n": int(tile_n), "indexed": bool(indexed), "noftz": bool(noftz), "include_fence": False}
        ename = f"sleek_tma_reduce_1d_ctl_{'idx' if indexed else 'dense'}_{'noftz' if noftz else 'ftz'}_tn{int(tile_n)}"
    elif kind == "2d":
        qualname = "make_tma_reduce_2d_kernel"
        fk = {"box_m": int(box_m), "box_n": int(box_n), "include_fence": False}
        ename = f"sleek_tma_reduce_2d_ctl_bm{int(box_m)}_bn{int(box_n)}"
    elif kind == "1d_bf16":
        qualname = "make_tma_reduce_1d_bf16_probe_kernel"
        fk = {"include_fence": False}
        ename = "sleek_tma_reduce_1d_bf16_probe_ctl"
    else:
        raise ValueError(f"_compile_unfenced_control_ptx: unknown kind {kind!r}")

    stage = Path(tempfile.mkdtemp(prefix=f"sleek_tma_ctl_{ename}_"))
    try:
        _AOT_WORKER_POOL.submit(
            str(target),
            {
                "kind": "cute_factory",
                "tag": ename,
                "mod_name": _CUTE_MOD,
                "qualname": qualname,
                "mod_file": str(_CUTE_FILE),
                "factory_kwargs": fk,
                "target": str(target),
                "out_dir": str(stage),
                "export_name": ename,
                "control": True,
                "frontend_next": True,
            },
        )
        ptxs = sorted(glob.glob(str(stage / f"{ename}.ctl.ptx" / "*.ptx")))
        if not ptxs:
            raise RuntimeError(f"No control PTX emitted for {ename} ({target})")
        return "\n".join(Path(p).read_text(encoding="utf-8", errors="replace") for p in ptxs)
    finally:
        shutil.rmtree(stage, ignore_errors=True)


# ---------------------------------------------------------------------------
# 3. Validation & Public Runtime Entry Points
# ---------------------------------------------------------------------------


def _check_cuda_f32_or_i32(name: str, t: Any, want_dt: str, fn_name: str) -> None:
    if not getattr(t, "is_cuda", False):
        raise TypeError(f"{fn_name}: {name} must live on CUDA")
    if dtype_name(t) != want_dt:
        raise TypeError(f"{fn_name}: {name} must be {want_dt}, got {dtype_name(t)}")
    if hasattr(t, "is_contiguous") and not t.is_contiguous():
        raise ValueError(f"{fn_name}: {name} must be contiguous")


def _parse_reduce_shapes(
    src_tiles: Any,
    dst: Any,
    tile_indices: Any,
    fn_name: str,
) -> tuple[str, int, int, int, int]:
    """Normalize ``src_tiles``/``dst``/``tile_indices`` into ``(mode, G_or_R, M, N, M_dst)``."""
    _check_cuda_f32_or_i32("src_tiles", src_tiles, "float32", fn_name)
    _check_cuda_f32_or_i32("dst", dst, "float32", fn_name)

    s_ndim = len(src_tiles.shape)
    d_ndim = len(dst.shape)
    if s_ndim == 3:
        G, M, N = (int(v) for v in src_tiles.shape)
    elif s_ndim == 2:
        G, N = (int(v) for v in src_tiles.shape)
        M = 1
    else:
        raise ValueError(f"{fn_name}: src_tiles must be 2-D [G, N] or 3-D [G, M, N], got {tuple(src_tiles.shape)}")

    if d_ndim == 2:
        M_dst, N_dst = (int(v) for v in dst.shape)
    elif d_ndim == 1:
        M_dst, N_dst = 1, int(dst.shape[0])
    else:
        raise ValueError(f"{fn_name}: dst must be 1-D [N] or 2-D [M_dst, N], got {tuple(dst.shape)}")

    if N != N_dst or N <= 0:
        raise ValueError(f"{fn_name}: feature dim mismatch src N={N} vs dst N={N_dst}")

    if tile_indices is None:
        if M != M_dst:
            raise ValueError(f"{fn_name}: dst rows M_dst={M_dst} != src rows M={M} when tile_indices is None")
        return ("dense", G, M, N, M_dst)

    _check_cuda_f32_or_i32("tile_indices", tile_indices, "int32", fn_name)
    idx_shape = tuple(int(v) for v in tile_indices.shape)
    if s_ndim == 2 and idx_shape == (G,):
        return ("indexed", G, 1, N, M_dst)
    if s_ndim == 3 and idx_shape == (G, M):
        return ("indexed", G * M, 1, N, M_dst)
    if s_ndim == 3 and idx_shape == (M,):
        return ("dense_rowmap", G, M, N, M_dst)
    raise ValueError(
        f"{fn_name}: incompatible tile_indices shape {idx_shape} for src_tiles={tuple(src_tiles.shape)}"
    )


def tma_reduce_add_rows(
    src_tiles: Any,
    dst: Any,
    *,
    tile_indices: Any = None,
    use_2d_tmap: bool = False,
    g_chunk: int | None = None,
    noftz: bool = True,
    target: str | None = None,
    stream: Any = None,
):
    """Hardware TMA bulk-atomic FP32 reduce-add from ``src_tiles`` into ``dst`` (accumulates in-place).

    Supports:
      - Dense reduction ``[G, M, N] -> [M, N]`` (split-K GEMM partials) or ``[G, N] -> [N]`` (``dBias``).
      - Indexed scatter-add with ``tile_indices`` shaped ``[G]`` (for ``[G, N]``), ``[G, M]`` (for ``[G, M, N]``),
        or ``[M]`` (for ``[G, M, N]``), skipping negative indices cleanly.
      - ``use_2d_tmap=True`` uses native CuTe 2-D tiled ``CopyReduceBulkTensorTileS2GOp(ReductionKind.ADD)``
        (valid when ``tile_indices is None``).
      - Hardware 16-byte TMA alignment requires ``N % 4 == 0`` (and 16B-aligned device pointers).
      - Zero GPU allocations -> 100% ``CUDAGraph``-capturable.
    """
    mode, G_or_R, M, N, M_dst = _parse_reduce_shapes(src_tiles, dst, tile_indices, "tma_reduce_add_rows")
    if (N % 4) != 0:
        raise ValueError(
            f"tma_reduce_add_rows: hardware FP32 TMA reduce-store requires N divisible by 4 (16-byte alignment), got N={N}"
        )
    if (int(src_tiles.data_ptr()) % 16) != 0 or (int(dst.data_ptr()) % 16) != 0:
        raise ValueError("tma_reduce_add_rows: src_tiles and dst pointers must be 16-byte aligned")
    if use_2d_tmap and tile_indices is not None:
        raise ValueError("tma_reduce_add_rows: use_2d_tmap=True does not support per-row tile_indices")
    if G_or_R == 0 or M == 0 or M_dst == 0:
        return dst

    eff_target = str(resolve_target(target))
    eff_stream = resolve_stream(ref=dst, stream=stream)
    eff_chunk = max(1, int(g_chunk)) if g_chunk is not None else (4 if G_or_R >= 8 else 1)

    if use_2d_tmap:
        box_m, box_n = 8, 128
        if (G_or_R + eff_chunk - 1) // eff_chunk > _MAX_GRID_YZ:
            eff_chunk = (G_or_R + _MAX_GRID_YZ - 1) // _MAX_GRID_YZ
        grid_x = (M + box_m - 1) // box_m
        grid_y = (N + box_n - 1) // box_n
        grid_z = (G_or_R + eff_chunk - 1) // eff_chunk
        _validate_grid(grid_x, grid_y, grid_z, "tma_reduce_add_rows")
        runner = _get_tma_2d_runner(eff_target, box_m=box_m, box_n=box_n)
        runner.launch(
            eff_stream,
            (src_tiles, dst),
            int(src_tiles.data_ptr()),
            (int(dst.data_ptr()), M_dst, N),
            int(G_or_R),
            int(M),
            int(N),
            int(eff_chunk),
            int(grid_x),
            int(grid_y),
            int(grid_z),
        )
        return dst

    tile_n = 1024
    if mode in ("dense", "dense_rowmap"):
        if (G_or_R + eff_chunk - 1) // eff_chunk > _MAX_GRID_YZ:
            eff_chunk = (G_or_R + _MAX_GRID_YZ - 1) // _MAX_GRID_YZ
        grid_x = M
        grid_y = (N + tile_n - 1) // tile_n
        grid_z = (G_or_R + eff_chunk - 1) // eff_chunk
        _validate_grid(grid_x, grid_y, grid_z, "tma_reduce_add_rows")
        runner = _get_tma_1d_runner(eff_target, tile_n=tile_n, indexed=False, noftz=noftz)
        map_ptr = int(tile_indices.data_ptr()) if mode == "dense_rowmap" else 0
        runner.launch(
            eff_stream,
            (src_tiles, dst, tile_indices),
            int(src_tiles.data_ptr()),
            int(dst.data_ptr()),
            map_ptr,
            int(G_or_R),
            int(M),
            int(N),
            int(eff_chunk),
            int(M_dst),
            int(grid_x),
            int(grid_y),
            int(grid_z),
        )
        return dst

    if (G_or_R + eff_chunk - 1) // eff_chunk > _MAX_GRID_X:
        eff_chunk = (G_or_R + _MAX_GRID_X - 1) // _MAX_GRID_X
    grid_x = (G_or_R + eff_chunk - 1) // eff_chunk
    grid_y = (N + tile_n - 1) // tile_n
    _validate_grid(grid_x, grid_y, 1, "tma_reduce_add_rows")
    runner = _get_tma_1d_runner(eff_target, tile_n=tile_n, indexed=True, noftz=noftz)
    runner.launch(
        eff_stream,
        (src_tiles, dst, tile_indices),
        int(src_tiles.data_ptr()),
        int(dst.data_ptr()),
        int(tile_indices.data_ptr()),
        int(G_or_R),
        int(N),
        int(eff_chunk),
        int(M_dst),
        int(grid_x),
        int(grid_y),
    )
    return dst


def atomic_reduce_add_rows_baseline(
    src_tiles: Any,
    dst: Any,
    *,
    tile_indices: Any = None,
    g_chunk: int | None = None,
    target: str | None = None,
    stream: Any = None,
):
    """Scalar ``red.global.add.f32`` baseline with identical API/chunking to ``tma_reduce_add_rows``."""
    mode, G_or_R, M, N, M_dst = _parse_reduce_shapes(
        src_tiles, dst, tile_indices, "atomic_reduce_add_rows_baseline"
    )
    if G_or_R == 0 or M == 0 or M_dst == 0:
        return dst

    eff_target = str(resolve_target(target))
    eff_stream = resolve_stream(ref=dst, stream=stream)
    eff_chunk = max(1, int(g_chunk)) if g_chunk is not None else (4 if G_or_R >= 8 else 1)
    grid_n = (N + 255) // 256

    if mode in ("dense", "dense_rowmap"):
        if (G_or_R + eff_chunk - 1) // eff_chunk > _MAX_GRID_YZ:
            eff_chunk = (G_or_R + _MAX_GRID_YZ - 1) // _MAX_GRID_YZ
        grid_x = M
        grid_y = grid_n
        grid_z = (G_or_R + eff_chunk - 1) // eff_chunk
        _validate_grid(grid_x, grid_y, grid_z, "atomic_reduce_add_rows_baseline")
        runner = _get_baseline_runner(eff_target, indexed=False)
        map_ptr = int(tile_indices.data_ptr()) if mode == "dense_rowmap" else 0
        runner.launch(
            eff_stream,
            (src_tiles, dst, tile_indices),
            int(src_tiles.data_ptr()),
            int(dst.data_ptr()),
            map_ptr,
            int(G_or_R),
            int(M),
            int(N),
            int(eff_chunk),
            int(M_dst),
            int(grid_x),
            int(grid_y),
            int(grid_z),
        )
        return dst

    if (G_or_R + eff_chunk - 1) // eff_chunk > _MAX_GRID_X:
        eff_chunk = (G_or_R + _MAX_GRID_X - 1) // _MAX_GRID_X
    grid_x = (G_or_R + eff_chunk - 1) // eff_chunk
    grid_y = grid_n
    _validate_grid(grid_x, grid_y, 1, "atomic_reduce_add_rows_baseline")
    runner = _get_baseline_runner(eff_target, indexed=True)
    runner.launch(
        eff_stream,
        (src_tiles, dst, tile_indices),
        int(src_tiles.data_ptr()),
        int(dst.data_ptr()),
        int(tile_indices.data_ptr()),
        int(G_or_R),
        int(N),
        int(eff_chunk),
        int(M_dst),
        int(grid_x),
        int(grid_y),
    )
    return dst
