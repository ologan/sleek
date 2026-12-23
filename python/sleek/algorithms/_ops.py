# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Low-level execution primitives for ``sleek.algorithms``.

Design invariants:
  - ZERO module-level mutable tensor caches (enforced by AST lint in ``tests/test_algorithms.py``).
  - ZERO hidden ``current_stream().synchronize()`` calls on workspace growth (relies on stream-ordered
    ``cuMemAllocAsync`` / ``cuMemFreeAsync`` in ``sleek-native``).
  - Launch-time SM count for histogram global workspace sizing (Proposal 4.4) with kernel-side cap.
"""
from __future__ import annotations

import struct
from types import MappingProxyType

from ._core import Workspace, _align_up, _check_not_capturing

TILE = 8192
THREADS = 512
SUBSCRIPTION = 5

_POLICY = MappingProxyType({
    ("float32", "add"): ("reduce_f32_cub", "reduce_f32_cub_blocks", 512, 8192),
    ("float32", "min"): ("reduce_f32_min_cub", "reduce_f32_min_cub_blocks", 256, 4096),
    ("float32", "max"): ("reduce_f32_max_cub", "reduce_f32_max_cub_blocks", 256, 4096),
    ("int32", "add"): ("reduce_i32_add_cub", "reduce_i32_add_cub_blocks", 256, 4096),
    ("int32", "min"): ("reduce_i32_min_cub", "reduce_i32_min_cub_blocks", 256, 4096),
    ("int32", "max"): ("reduce_i32_max_cub", "reduce_i32_max_cub_blocks", 256, 4096),
    ("uint32", "add"): ("reduce_u32_add_cub", "reduce_u32_add_cub_blocks", 256, 4096),
    ("uint32", "min"): ("reduce_u32_min_cub", "reduce_u32_min_cub_blocks", 256, 4096),
    ("uint32", "max"): ("reduce_u32_max_cub", "reduce_u32_max_cub_blocks", 256, 4096),
})

_DEFAULT_INIT = MappingProxyType({
    ("float32", "add"): 0.0,
    ("float32", "min"): 3.4028234663852886e38,
    ("float32", "max"): -3.4028234663852886e38,
    ("int32", "add"): 0,
    ("int32", "min"): 2147483647,
    ("int32", "max"): -2147483648,
    ("uint32", "add"): 0,
    ("uint32", "min"): 4294967295,
    ("uint32", "max"): 0,
})

SCAN_TILE = 4096
_SCAN_TILE_OP = MappingProxyType({"add": 4096, "min": 2048, "max": 2048})
_SCAN_POLICY = MappingProxyType({
    (dt_name, op_name, inc): f"scan_{dt_tag}_{op_name}_{'inc' if inc else 'exc'}_cub"
    for dt_name, dt_tag in (("float32", "f32"), ("int32", "i32"), ("uint32", "u32"))
    for op_name in ("add", "min", "max")
    for inc in (True, False)
})
_SCAN_DEFAULT_INIT = MappingProxyType({
    ("float32", "add", True): -0.0, ("float32", "add", False): 0.0,
    ("float32", "min", True): float("nan"), ("float32", "min", False): float("inf"),
    ("float32", "max", True): float("nan"), ("float32", "max", False): float("-inf"),
    ("int32", "add", True): 0, ("int32", "add", False): 0,
    ("int32", "min", True): 2147483647, ("int32", "min", False): 2147483647,
    ("int32", "max", True): -2147483648, ("int32", "max", False): -2147483648,
    ("uint32", "add", True): 0, ("uint32", "add", False): 0,
    ("uint32", "min", True): 4294967295, ("uint32", "min", False): 4294967295,
    ("uint32", "max", True): 0, ("uint32", "max", False): 0,
})

SELECT_TILE = 4096
_SELECT_DT = MappingProxyType({"float32": "f32", "int32": "i32", "uint32": "u32"})
_SELECT_PREDS = ("gt", "ge", "lt", "le", "ne")

STEP5_TILE = 4096
_STEP5_TILES = MappingProxyType({"rle": 2048, "ntr": 2048, "rbk": 4096, "sbk": 4096, "ubk": 4096, "three_way": 4096})
_STEP5_OPS = ("add", "min", "max")

_HIST_DT = MappingProxyType({"uint8": "u8", "uint16": "u16", "int32": "i32", "float32": "f32"})
_HIST_SMEM_MAX = 4096
_HIST_CTAS_PER_SM = 3

_RS_KEY_DT = MappingProxyType({"uint32": "u32", "int32": "i32", "float32": "f32"})
_RS_VAL_BYTES = MappingProxyType({"uint32": 4, "int32": 4, "float32": 4, "int64": 8, "uint64": 8, "float64": 8})
_RS_SM_HI = MappingProxyType({0: 1 << 18, 4: 1 << 18, 8: 1 << 17})
_RS_MD_HI = MappingProxyType({0: 1 << 22, 4: 1 << 21, 8: 1 << 20})
_RS_MD_TILE = MappingProxyType({0: 256 * 20, 4: 384 * 12, 8: 256 * 16})
_RS_PORTION_ITEMS = 1 << 28
_RS_WS_WORDS = 1664
_RS_LARGE_TILE = MappingProxyType({0: 384 * 20, 4: 384 * 17, 8: 384 * 14})

_launches = None


def _key_item(v):
    if isinstance(v, float):
        return ("f", struct.pack("<d", v))
    if isinstance(v, int):
        return ("i", int(v))
    return (int(v.data_ptr()), tuple(v.shape), tuple(v.stride()), v.dtype.name)


def _launch(prog, kwargs, *, hosted_kernel=None):
    global _launches
    import sleek.hosted
    if _launches is None:
        _launches = sleek.hosted.LaunchCache(256)
    k_obj = hosted_kernel if hosted_kernel is not None else sleek.hosted.kernel(prog)
    key = (prog, id(k_obj), tuple((k, _key_item(v)) for k, v in kwargs.items()))
    _launches.run(key, lambda: k_obj.prepare(**kwargs))


def _overlaps(a, b):
    a0 = int(a.data_ptr())
    b0 = int(b.data_ptr())
    a1 = a0 + int(a.numel()) * a.dtype.itemsize
    b1 = b0 + int(b.numel()) * b.dtype.itemsize
    return a0 < b1 and b0 < a1


def max_blocks(device=None, *, threads=THREADS):
    """CUB's grid limit: occupancy x SMs x 5."""
    import sleek
    props = sleek.cuda.get_device_properties(device)
    return (props.max_threads_per_multi_processor // threads) * props.multi_processor_count * SUBSCRIPTION


def grid_for(n, max_blocks_, *, tile=TILE):
    """The first kernel's CTAs for ``n`` elements: min(ceil(n / tile), max_blocks)."""
    return min(-(-n // tile), max_blocks_)


class WatchdogError(RuntimeError):
    """Raised when a look-back watchdog build aborts a spin loop (e.g. a withheld predecessor tile)."""

    def __init__(self, tile, kind, detail):
        self.tile, self.kind, self.detail = int(tile), int(kind), int(detail)
        super().__init__(f"scan watchdog expired: tile={self.tile}, kind={self.kind}, detail={self.detail}")


class ScanWorkspace:
    """Caller-owned, single-stream epoch tile-state workspace for look-back ops.

    Grows via ``ensure(nt)`` with ZERO host synchronization (relying on stream-ordered
    ``cuMemAllocAsync`` / ``cuMemFreeAsync`` on the owning stream).
    """

    __slots__ = ("device", "stream_handle", "hdr", "tiles", "err")

    def __init__(self, device="cuda", cap_tiles=1024, *, stream=None):
        import sleek
        self.device = device
        self.stream_handle = int(sleek.cuda.current_stream_handle() if stream is None else getattr(stream, "cuda_stream", stream))
        self.hdr = None
        self.tiles = None
        self.err = None
        self._alloc(cap_tiles)

    def _alloc(self, cap_tiles):
        import sleek
        cap = max(1, int(cap_tiles))
        self.hdr = sleek.zeros((4,), dtype=sleek.int32, device=self.device)
        self.tiles = sleek.zeros((cap,), dtype=sleek.int64, device=self.device)
        self.err = sleek.zeros((8,), dtype=sleek.int32, device=self.device)

    def ensure(self, nt):
        import sleek
        cur = int(sleek.cuda.current_stream_handle())
        if cur != self.stream_handle:
            raise RuntimeError(
                f"ScanWorkspace is owned by CUDA stream {self.stream_handle}, but called on stream {cur}"
            )
        if self.tiles is None or int(self.tiles.numel()) < nt:
            _check_not_capturing("ScanWorkspace.ensure", f"{nt}-tile lookback workspace")
            cap = max(int(nt), 1024 if self.tiles is None else int(self.tiles.numel()) * 2)
            # No host sync: sleek-native frees old storage via stream-ordered cuMemFreeAsync on current stream.
            self._alloc(cap)

    def reset(self):
        self._alloc(int(self.tiles.numel()) if self.tiles is not None else 1024)


def _scan_ws_bytes(n: int, tile: int, words_per_tile: int = 1) -> int:
    nt = max(1, -(-int(n) // tile))
    return _align_up(512 + nt * words_per_tile * 8, 256)


class _ScanWsAdapter:
    """Zero-allocation view over a caller-owned ``Workspace`` matching ``ScanWorkspace``'s interface."""
    __slots__ = ("hdr", "err", "tiles", "_cap")

    def __init__(self, ws: Workspace, need_tiles: int):
        import sleek
        ws.check_stream()
        need_bytes = _align_up(512 + max(need_tiles, 1) * 8, 256)
        ws.check_bytes(need_bytes)
        self.hdr = ws.slice_view(0, (4,), sleek.int32)
        self.err = ws.slice_view(256, (8,), sleek.int32)
        self.tiles = ws.slice_view(512, (max(need_tiles, 1),), sleek.int64)
        self._cap = max(need_tiles, 1)

    def ensure(self, nt: int) -> None:
        if int(nt) > self._cap:
            raise ValueError(f"Workspace too small for look-back tiles: needs {nt}, has {self._cap}")

    def reset(self) -> None:
        self.hdr.zero_()
        self.err.zero_()
        self.tiles.zero_()


def _resolve_lb_ws(op_name: str, device, need_tiles: int, workspace):
    """Resolve an explicit ``Workspace`` / ``ScanWorkspace`` or allocate a stream-ordered temporary outside capture."""
    if workspace is None:
        _check_not_capturing(op_name, f"{_align_up(512 + max(need_tiles, 1) * 8, 256)}-byte lookback workspace")
        ws = Workspace(_align_up(512 + max(need_tiles, 1) * 8, 256), device=device)
        return _ScanWsAdapter(ws, need_tiles)
    if isinstance(workspace, Workspace):
        return _ScanWsAdapter(workspace, need_tiles)
    # ScanWorkspace or adapter
    workspace.ensure(need_tiles)
    return workspace


def _run_lookback(prog, n, kwargs, *, device, tile, words_per_tile=1, watchdog=False, workspace=None, hosted_kernel=None):
    import sleek
    nt = max(1, -(-int(n) // tile))
    need = nt * words_per_tile
    ws = _resolve_lb_ws(prog, device, need, workspace)
    call_kw = {**kwargs, "state_hdr": ws.hdr, "state_tiles": ws.tiles}
    if watchdog:
        ws.err.zero_()
        call_kw["state_err"] = ws.err
    _launch(prog, call_kw, hosted_kernel=hosted_kernel)
    if watchdog:
        sleek.cuda.synchronize()
        ev = ws.err.cpu().numpy()
        if int(ev[0]) != 0:
            ws.reset()
            raise WatchdogError(ev[1], ev[2], ev[3])


def _rs_tile_for(n: int, v_bytes: int) -> int:
    if n <= _RS_SM_HI[v_bytes]:
        return 2048
    if n <= _RS_MD_HI[v_bytes]:
        return _RS_MD_TILE[v_bytes]
    return _RS_LARGE_TILE[v_bytes]


def _rs_ws_layout(n: int, v_bytes: int) -> tuple[int, dict[str, tuple[int, int]]]:
    tile = _rs_tile_for(n, v_bytes)
    n_tiles = max(1, -(-min(n, _RS_PORTION_ITEMS) // tile))
    lb_words = n_tiles * 256
    off = 0
    lay: dict[str, tuple[int, int]] = {}
    lay["ws"] = (off, _RS_WS_WORDS)
    off = _align_up(off + _RS_WS_WORDS * 4, 256)
    lay["tk"] = (off, max(n, 1))
    off = _align_up(off + max(n, 1) * 4, 256)
    if v_bytes:
        lay["tv"] = (off, max(n, 1))
        off = _align_up(off + max(n, 1) * v_bytes, 256)
    lay["lb0"] = (off, max(lb_words, 256))
    off = _align_up(off + max(lb_words, 256) * 4, 256)
    lay["lb1"] = (off, max(lb_words, 256))
    off = _align_up(off + max(lb_words, 256) * 4, 256)
    return off, lay


# ---------------------------------------------------------------------------------------------------- Ops implementations
def reduce_impl(x, out=None, op="add", init=None, *, max_blocks_=None, partials=None, workspace=None):
    import sleek
    dt_name = x.dtype.name
    key = (dt_name, op)
    if key not in _POLICY:
        raise ValueError(f"sleek.algorithms.reduce: unsupported (dtype={dt_name!r}, op={op!r}); built: {sorted(_POLICY)}")
    single_name, blocks_name, threads, tile = _POLICY[key]
    if init is None:
        init = _DEFAULT_INIT[key]
    init_val = float(init) if dt_name == "float32" else int(init)
    if out is None:
        _check_not_capturing("reduce", "output tensor")
        out = sleek.empty((1,), dtype=x.dtype, device=x.device)
    n = int(x.numel())
    if n == 0:
        raise ValueError("an empty vector: the reduction is init (write it yourself)")
    single_lim = tile if (dt_name == "float32" and op == "add") else 2 * tile
    if n <= single_lim:
        _launch(single_name, {"x": x.view(1, n), "out": out, "init": init_val})
        return out
    mb = max_blocks_ if max_blocks_ is not None else max_blocks(x.device, threads=threads)
    g = grid_for(n, mb, tile=tile)
    if partials is None:
        need_b = _align_up(mb * x.dtype.itemsize, 256)
        if isinstance(workspace, Workspace):
            workspace.check_stream()
            workspace.check_bytes(need_b)
            partials = workspace.slice_view(0, (mb,), x.dtype)
        else:
            _check_not_capturing("reduce", f"{need_b}-byte partials workspace")
            partials = sleek.empty((mb,), dtype=x.dtype, device=x.device)
    part = partials[:g]
    _launch(blocks_name, {"x": x.view(1, n), "part": part})
    _launch(single_name, {"x": part.view(1, g), "out": out, "init": init_val})
    return out


def scan_impl(x, y=None, op="add", init=None, *, inclusive=True, watchdog=False, workspace=None):
    import sleek
    dt_name = x.dtype.name
    key = (dt_name, op, bool(inclusive))
    if key not in _SCAN_POLICY:
        raise ValueError(f"sleek.algorithms.scan: unsupported (dtype={dt_name!r}, op={op!r}, inclusive={inclusive!r})")
    if y is None:
        _check_not_capturing("scan", "output tensor")
        y = sleek.empty_like(x)
    else:
        if y.dtype != x.dtype or int(y.numel()) != int(x.numel()):
            raise ValueError("sleek.algorithms.scan: y must match x in dtype and length")
        if int(y.data_ptr()) != int(x.data_ptr()) and _overlaps(x, y):
            raise ValueError("sleek.algorithms.scan: y must be x (in place) or not overlap x")
    n = int(x.numel())
    if n == 0:
        return y
    prog = _SCAN_POLICY[key]
    if watchdog:
        if prog != "scan_i32_add_inc_cub":
            raise ValueError(f"sleek.algorithms.scan: watchdog build currently shipped for (int32, add, inclusive=True); got {key}")
        prog = "scan_i32_add_inc_cub_wd"
    if init is None:
        init = _SCAN_DEFAULT_INIT[key]
    init_val = float(init) if dt_name == "float32" else int(init)
    _run_lookback(prog, n, {"x": x.view(1, n), "y": y.view(1, n), "init": init_val},
                  device=x.device, tile=_SCAN_TILE_OP[op], words_per_tile=1,
                  watchdog=watchdog, workspace=workspace)
    return y


def _select_check_out(x, out, num, flags=None):
    import sleek
    n = int(x.numel())
    if out is None:
        _check_not_capturing("select", "output tensor")
        out = sleek.empty_like(x)
    else:
        if out.dtype != x.dtype or int(out.numel()) < n:
            raise ValueError("sleek.algorithms.select: out must match x dtype and have at least x.numel() elements")
        if _overlaps(x, out):
            raise ValueError("sleek.algorithms.select: out must not overlap x")
    if flags is not None:
        if flags.dtype.name not in ("uint8", "bool") or int(flags.numel()) != n:
            raise ValueError("sleek.algorithms.select: flags must be uint8 or bool matching x length")
        if _overlaps(flags, out):
            raise ValueError("sleek.algorithms.select: out must not overlap flags")
    if num is None:
        _check_not_capturing("select", "count tensor")
        num = sleek.empty((1,), dtype=sleek.int32, device=x.device)
    else:
        if num.dtype.name != "int32" or int(num.numel()) != 1:
            raise ValueError("sleek.algorithms.select: num must be an int32 tensor of 1 element")
    return out, num


def _run_select(prog, x, out, num, extra_kwargs, *, watchdog=False, workspace=None, hosted_kernel=None):
    n = int(x.numel())
    if n == 0:
        num.zero_()
        return out, num
    _run_lookback(prog, n, {"x": x.view(1, n), "out": out[:n].view(1, n), "num": num.view(1), **extra_kwargs},
                  device=x.device, tile=SELECT_TILE, words_per_tile=1, watchdog=watchdog,
                  workspace=workspace, hosted_kernel=hosted_kernel)
    return out, num


def select_if_impl(x, pred="gt", arg=0, out=None, num=None, *, watchdog=False, workspace=None,
                   prog_override=None, hosted_kernel=None):
    dt_tag = _SELECT_DT.get(x.dtype.name)
    if dt_tag is None:
        raise ValueError(f"sleek.algorithms.select: unsupported dtype={x.dtype.name!r}")
    out, num = _select_check_out(x, out, num)
    if hosted_kernel is not None:
        return _run_select(prog_override, x, out, num, {}, watchdog=False, workspace=workspace, hosted_kernel=hosted_kernel)
    if pred not in _SELECT_PREDS:
        raise ValueError(f"sleek.algorithms.select: unsupported (dtype={x.dtype.name!r}, pred={pred!r})")
    prog = f"select_{dt_tag}_{pred}_cub"
    if watchdog:
        if prog != "select_i32_gt_cub":
            raise ValueError(f"sleek.algorithms.select: watchdog build currently shipped for (int32, gt); got {(x.dtype.name, pred)}")
        prog = "select_i32_gt_cub_wd"
    arg_val = float(arg) if x.dtype.name == "float32" else int(arg)
    return _run_select(prog, x, out, num, {"arg": arg_val}, watchdog=watchdog, workspace=workspace)


def select_flagged_impl(x, flags, out=None, num=None, *, workspace=None):
    dt_tag = _SELECT_DT.get(x.dtype.name)
    if dt_tag is None:
        raise ValueError(f"sleek.algorithms.select_flagged: unsupported dtype={x.dtype.name!r}")
    out, num = _select_check_out(x, out, num, flags=flags)
    n = int(x.numel())
    return _run_select(f"select_{dt_tag}_flagged_cub", x, out, num, {"flags": flags.view(1, n)}, workspace=workspace)


def unique_impl(x, out=None, num=None, *, workspace=None):
    dt_tag = _SELECT_DT.get(x.dtype.name)
    if dt_tag is None:
        raise ValueError(f"sleek.algorithms.unique: unsupported dtype={x.dtype.name!r}")
    out, num = _select_check_out(x, out, num)
    return _run_select(f"select_{dt_tag}_unique_cub", x, out, num, {}, workspace=workspace)


def partition_if_impl(x, pred="gt", arg=0, out=None, num=None, *, workspace=None,
                      prog_override=None, hosted_kernel=None):
    dt_tag = _SELECT_DT.get(x.dtype.name)
    if dt_tag is None:
        raise ValueError(f"sleek.algorithms.partition: unsupported dtype={x.dtype.name!r}")
    out, num = _select_check_out(x, out, num)
    if hosted_kernel is not None:
        return _run_select(prog_override, x, out, num, {}, workspace=workspace, hosted_kernel=hosted_kernel)
    if pred not in _SELECT_PREDS:
        raise ValueError(f"sleek.algorithms.partition: unsupported (dtype={x.dtype.name!r}, pred={pred!r})")
    arg_val = float(arg) if x.dtype.name == "float32" else int(arg)
    return _run_select(f"partition_{dt_tag}_{pred}_cub", x, out, num, {"arg": arg_val}, workspace=workspace)


def partition_flagged_impl(x, flags, out=None, num=None, *, workspace=None):
    dt_tag = _SELECT_DT.get(x.dtype.name)
    if dt_tag is None:
        raise ValueError(f"sleek.algorithms.partition_flagged: unsupported dtype={x.dtype.name!r}")
    out, num = _select_check_out(x, out, num, flags=flags)
    n = int(x.numel())
    return _run_select(f"partition_{dt_tag}_flagged_cub", x, out, num, {"flags": flags.view(1, n)}, workspace=workspace)


def _check_num(op_name, num, device, count=1, dtype=None):
    import sleek
    dt = sleek.int32 if dtype is None else dtype
    if num is None:
        _check_not_capturing(op_name, "count tensor")
        return sleek.empty((count,), dtype=dt, device=device)
    if num.dtype != dt or int(num.numel()) != count:
        raise ValueError(f"sleek.algorithms.{op_name}: num must be {dt.name} of {count} element(s)")
    return num


def rle_impl(keys, unique=None, lengths=None, num=None, *, watchdog=False, workspace=None):
    import sleek
    dt_tag = _SELECT_DT.get(keys.dtype.name)
    if dt_tag is None:
        raise ValueError(f"sleek.algorithms.run_length_encode: unsupported dtype={keys.dtype.name!r}")
    n = int(keys.numel())
    if unique is None:
        _check_not_capturing("run_length_encode", "unique tensor")
        unique = sleek.empty_like(keys)
    if lengths is None:
        _check_not_capturing("run_length_encode", "lengths tensor")
        lengths = sleek.empty((n,), dtype=sleek.int32, device=keys.device)
    num = _check_num("run_length_encode", num, keys.device)
    if unique.dtype != keys.dtype or int(unique.numel()) < n or _overlaps(keys, unique):
        raise ValueError("sleek.algorithms.run_length_encode: unique must match keys dtype, have >= n elements, and not overlap keys")
    if lengths.dtype != sleek.int32 or int(lengths.numel()) < n or _overlaps(keys, lengths) or _overlaps(unique, lengths):
        raise ValueError("sleek.algorithms.run_length_encode: lengths must be int32, have >= n elements, and not overlap keys/unique")
    if n == 0:
        num.zero_()
        return unique, lengths, num
    prog = f"rle_{dt_tag}_cub"
    if watchdog:
        if prog != "rle_i32_cub":
            raise ValueError(f"sleek.algorithms.run_length_encode: watchdog build shipped for int32; got {keys.dtype.name!r}")
        prog = "rle_i32_cub_wd"
    _run_lookback(prog, n, {"keys": keys.view(1, n), "unique": unique[:n].view(1, n),
                            "lengths": lengths[:n].view(1, n), "num": num.view(1)},
                  device=keys.device, tile=_STEP5_TILES["rle"], words_per_tile=2, watchdog=watchdog, workspace=workspace)
    return unique, lengths, num


def non_trivial_runs_impl(keys, offsets=None, lengths=None, num=None, *, workspace=None):
    import sleek
    dt_tag = _SELECT_DT.get(keys.dtype.name)
    if dt_tag is None:
        raise ValueError(f"sleek.algorithms.non_trivial_runs: unsupported dtype={keys.dtype.name!r}")
    n = int(keys.numel())
    if offsets is None:
        _check_not_capturing("non_trivial_runs", "offsets tensor")
        offsets = sleek.empty((n,), dtype=sleek.int32, device=keys.device)
    if lengths is None:
        _check_not_capturing("non_trivial_runs", "lengths tensor")
        lengths = sleek.empty((n,), dtype=sleek.int32, device=keys.device)
    num = _check_num("non_trivial_runs", num, keys.device)
    if offsets.dtype != sleek.int32 or int(offsets.numel()) < n or _overlaps(keys, offsets):
        raise ValueError("sleek.algorithms.non_trivial_runs: offsets must be int32, have >= n elements, and not overlap keys")
    if lengths.dtype != sleek.int32 or int(lengths.numel()) < n or _overlaps(keys, lengths) or _overlaps(offsets, lengths):
        raise ValueError("sleek.algorithms.non_trivial_runs: lengths must be int32, have >= n elements, and not overlap keys/offsets")
    if n == 0:
        num.zero_()
        return offsets, lengths, num
    _run_lookback(f"ntr_{dt_tag}_cub", n, {"keys": keys.view(1, n), "offsets": offsets[:n].view(1, n),
                                           "lengths": lengths[:n].view(1, n), "num": num.view(1)},
                  device=keys.device, tile=_STEP5_TILES["ntr"], words_per_tile=2, workspace=workspace)
    return offsets, lengths, num


def reduce_by_key_impl(keys, vals, op="add", unique=None, aggs=None, num=None, *, workspace=None):
    import sleek
    kd = _SELECT_DT.get(keys.dtype.name)
    vd = _SELECT_DT.get(vals.dtype.name)
    if kd is None or vd is None or op not in _STEP5_OPS:
        raise ValueError(f"sleek.algorithms.reduce_by_key: unsupported (keys={keys.dtype.name!r}, vals={vals.dtype.name!r}, op={op!r})")
    n = int(keys.numel())
    if int(vals.numel()) != n:
        raise ValueError("sleek.algorithms.reduce_by_key: keys and vals must have the same length")
    if unique is None:
        _check_not_capturing("reduce_by_key", "unique tensor")
        unique = sleek.empty_like(keys)
    if aggs is None:
        _check_not_capturing("reduce_by_key", "aggs tensor")
        aggs = sleek.empty_like(vals)
    num = _check_num("reduce_by_key", num, keys.device)
    if unique.dtype != keys.dtype or int(unique.numel()) < n or _overlaps(keys, unique):
        raise ValueError("sleek.algorithms.reduce_by_key: unique must match keys dtype, have >= n elements, and not overlap keys")
    if aggs.dtype != vals.dtype or int(aggs.numel()) < n or _overlaps(vals, aggs) or _overlaps(unique, aggs):
        raise ValueError("sleek.algorithms.reduce_by_key: aggs must match vals dtype, have >= n elements, and not overlap vals/unique")
    if n == 0:
        num.zero_()
        return unique, aggs, num
    k_prog = "i32" if kd == "u32" else kd
    k_in = keys.view(sleek.int32) if kd == "u32" else keys
    u_out = unique[:n].view(sleek.int32) if kd == "u32" else unique[:n]
    _run_lookback(f"rbk_{k_prog}_{vd}_{op}_cub", n,
                  {"keys": k_in.view(1, n), "vals": vals.view(1, n), "unique": u_out.view(1, n),
                   "aggs": aggs[:n].view(1, n), "num": num.view(1)},
                  device=keys.device, tile=_STEP5_TILES["rbk"], words_per_tile=2, workspace=workspace)
    return unique, aggs, num


def scan_by_key_impl(keys, vals, y=None, op="add", init=None, *, inclusive=True, workspace=None):
    import sleek
    kd = _SELECT_DT.get(keys.dtype.name)
    vd = _SELECT_DT.get(vals.dtype.name)
    if kd is None or vd is None or op not in _STEP5_OPS:
        raise ValueError(f"sleek.algorithms.scan_by_key: unsupported (keys={keys.dtype.name!r}, vals={vals.dtype.name!r}, op={op!r})")
    n = int(keys.numel())
    if int(vals.numel()) != n:
        raise ValueError("sleek.algorithms.scan_by_key: keys and vals must have the same length")
    if y is None:
        _check_not_capturing("scan_by_key", "output tensor")
        y = sleek.empty_like(vals)
    else:
        if y.dtype != vals.dtype or int(y.numel()) != n:
            raise ValueError("sleek.algorithms.scan_by_key: y must match vals in dtype and length")
        if int(y.data_ptr()) != int(vals.data_ptr()) and _overlaps(vals, y):
            raise ValueError("sleek.algorithms.scan_by_key: y must be vals (in place) or not overlap vals")
        if _overlaps(keys, y):
            raise ValueError("sleek.algorithms.scan_by_key: y must not overlap keys")
    if n == 0:
        return y
    k_prog = "i32" if kd == "u32" else kd
    k_in = keys.view(sleek.int32) if kd == "u32" else keys
    tag = "inc" if inclusive else "exc"
    kw = {"keys": k_in.view(1, n), "vals": vals.view(1, n), "y": y.view(1, n)}
    if not inclusive:
        if init is None:
            init = _SCAN_DEFAULT_INIT[(vals.dtype.name, op, False)]
        kw["init"] = float(init) if vals.dtype.name == "float32" else int(init)
    _run_lookback(f"sbk_{k_prog}_{vd}_{op}_{tag}_cub", n, kw, device=keys.device, tile=STEP5_TILE, words_per_tile=2, workspace=workspace)
    return y


def unique_by_key_impl(keys, vals, keys_out=None, vals_out=None, num=None, *, workspace=None):
    import sleek
    kd = _SELECT_DT.get(keys.dtype.name)
    vd = _SELECT_DT.get(vals.dtype.name)
    if kd is None or vd is None:
        raise ValueError(f"sleek.algorithms.unique_by_key: unsupported (keys={keys.dtype.name!r}, vals={vals.dtype.name!r})")
    n = int(keys.numel())
    if int(vals.numel()) != n:
        raise ValueError("sleek.algorithms.unique_by_key: keys and vals must have the same length")
    if keys_out is None:
        _check_not_capturing("unique_by_key", "keys_out tensor")
        keys_out = sleek.empty_like(keys)
    if vals_out is None:
        _check_not_capturing("unique_by_key", "vals_out tensor")
        vals_out = sleek.empty_like(vals)
    num = _check_num("unique_by_key", num, keys.device)
    if keys_out.dtype != keys.dtype or int(keys_out.numel()) < n or _overlaps(keys, keys_out):
        raise ValueError("sleek.algorithms.unique_by_key: keys_out must match keys dtype, have >= n elements, and not overlap keys")
    if vals_out.dtype != vals.dtype or int(vals_out.numel()) < n or _overlaps(vals, vals_out) or _overlaps(keys_out, vals_out):
        raise ValueError("sleek.algorithms.unique_by_key: vals_out must match vals dtype, have >= n elements, and not overlap vals/keys_out")
    if n == 0:
        num.zero_()
        return keys_out, vals_out, num
    k_prog = "i32" if kd == "u32" else kd
    k_in = keys.view(sleek.int32) if kd == "u32" else keys
    ko_out = keys_out[:n].view(sleek.int32) if kd == "u32" else keys_out[:n]
    v_in = vals.view(sleek.int32) if vd != "i32" else vals
    vo_out = vals_out[:n].view(sleek.int32) if vd != "i32" else vals_out[:n]
    _run_lookback(f"ubk_{k_prog}_i32_cub", n,
                  {"keys": k_in.view(1, n), "vals": v_in.view(1, n),
                   "keys_out": ko_out.view(1, n), "vals_out": vo_out.view(1, n), "num": num.view(1)},
                  device=keys.device, tile=STEP5_TILE, words_per_tile=1, workspace=workspace)
    return keys_out, vals_out, num


def partition_three_way_impl(x, arg1=0, arg2=0, *, pred1="lt", pred2="gt", first=None, second=None, unselected=None, num=None, workspace=None):
    import sleek
    dt_tag = _SELECT_DT.get(x.dtype.name)
    if dt_tag is None or (pred1, pred2) != ("lt", "gt"):
        raise ValueError(f"sleek.algorithms.partition3: unsupported (dtype={x.dtype.name!r}, pred1={pred1!r}, pred2={pred2!r})")
    n = int(x.numel())
    if first is None:
        _check_not_capturing("partition3", "first tensor")
        first = sleek.empty_like(x)
    if second is None:
        _check_not_capturing("partition3", "second tensor")
        second = sleek.empty_like(x)
    if unselected is None:
        _check_not_capturing("partition3", "unselected tensor")
        unselected = sleek.empty_like(x)
    num = _check_num("partition3", num, x.device, count=2, dtype=sleek.int32)
    for nm, buf in (("first", first), ("second", second), ("unselected", unselected)):
        if buf.dtype != x.dtype or int(buf.numel()) < n or _overlaps(x, buf):
            raise ValueError(f"sleek.algorithms.partition3: {nm} must match x dtype, have >= n elements, and not overlap x")
    if n == 0:
        num.zero_()
        return first, second, unselected, num
    a1 = float(arg1) if x.dtype.name == "float32" else int(arg1)
    a2 = float(arg2) if x.dtype.name == "float32" else int(arg2)
    _run_lookback(f"three_way_{dt_tag}_lt_gt_cub", n,
                  {"x": x.view(1, n), "first": first[:n].view(1, n), "second": second[:n].view(1, n),
                   "unselected": unselected[:n].view(1, n), "counts": num.view(sleek.int64).view(1),
                   "arg1": a1, "arg2": a2},
                  device=x.device, tile=STEP5_TILE, words_per_tile=2, workspace=workspace)
    return first, second, unselected, num


def histogram_even_impl(samples, bins, lower, upper, *, out=None, workspace=None):
    import sleek
    dt_tag = _HIST_DT.get(samples.dtype.name)
    if dt_tag is None:
        raise ValueError(f"sleek.algorithms.histogram: unsupported dtype={samples.dtype.name!r} (expected uint8/uint16/int32/float32)")
    if not samples.is_contiguous():
        raise ValueError("sleek.algorithms.histogram: samples must be contiguous")
    n = int(samples.numel())
    if bins is None:
        if out is None:
            raise ValueError("sleek.algorithms.histogram: pass bins or out")
        bins = int(out.numel())
    bins = int(bins)
    if bins < 0:
        raise ValueError(f"sleek.algorithms.histogram: bins must be >= 0; got {bins}")
    if out is None:
        _check_not_capturing("histogram", "output tensor")
        out = sleek.empty((bins,), dtype=sleek.int32, device=samples.device)
    else:
        if out.dtype != sleek.int32 or int(out.numel()) < bins or not out.is_contiguous():
            raise ValueError("sleek.algorithms.histogram: out must be contiguous int32 with >= bins elements")
        if n > 0 and bins > 0 and _overlaps(samples, out):
            raise ValueError("sleek.algorithms.histogram: out must not overlap samples")
    if bins == 0:
        return out
    if n == 0:
        out[:bins].zero_()
        return out
    if dt_tag == "u8":
        mode = "raw"
    elif bins <= 256:
        mode = "priv"
    elif bins <= _HIST_SMEM_MAX:
        mode = "smem"
    else:
        mode = "global"
    prog = f"hist_{dt_tag}_{mode}_cub"
    lv_lo = float(lower) if dt_tag == "f32" else int(lower)
    lv_hi = float(upper) if dt_tag == "f32" else int(upper)
    kw = {"x": samples.view(1, n), "lower": lv_lo, "upper": lv_hi, "counts": out[:bins]}
    if mode == "global":
        elem_b = 2 if dt_tag == "u16" else 4
        vn = 16 // elem_b
        nvec = max(1, n // vn)
        rounds = 4 if nvec >= 65536 else 1
        # Proposal 4.4: size global histogram workspace from runtime SM count (and kernel caps nctas to priv // bins)
        sms = int(sleek.cuda.get_device_properties(samples.device).multi_processor_count)
        max_ctas = max(1, sms * _HIST_CTAS_PER_SM)
        nctas = max(1, min(max_ctas, -(-nvec // (512 * rounds))))
        need = nctas * bins
        if isinstance(workspace, Workspace):
            workspace.check_stream()
            # Use full workspace capacity up to need (kernel caps nctas <= priv.shape[0] // bins)
            cap_elems = workspace.nbytes // 4
            if cap_elems < bins:
                raise ValueError(f"sleek.algorithms.histogram: workspace needs >= {bins * 4} bytes (got {workspace.nbytes})")
            priv = workspace.slice_view(0, (min(need, cap_elems),), sleek.int32)
        elif workspace is not None:
            if workspace.dtype != sleek.int32 or int(workspace.numel()) < need:
                raise ValueError(f"sleek.algorithms.histogram: workspace needs >= {need} int32 elements")
            priv = workspace[:need]
        else:
            _check_not_capturing("histogram", f"{need * 4}-byte global histogram workspace")
            priv = sleek.empty((need,), dtype=sleek.int32, device=samples.device)
        kw["priv"] = priv
    _launch(prog, kw)
    return out


def radix_sort_impl(keys, out=None, *, values=None, values_out=None, descending=False, begin_bit=0, end_bit=None, workspace=None):
    import sleek
    k_tag = _RS_KEY_DT.get(keys.dtype.name)
    if k_tag is None:
        raise ValueError(f"sleek.algorithms.radix_sort: unsupported keys dtype={keys.dtype.name!r} (expected uint32/int32/float32)")
    if not keys.is_contiguous():
        raise ValueError("sleek.algorithms.radix_sort: keys must be contiguous")
    n = int(keys.numel())
    b0 = int(begin_bit)
    b1 = 32 if end_bit is None else int(end_bit)
    if not (0 <= b0 <= b1 <= 32):
        raise ValueError(f"sleek.algorithms.radix_sort: invalid bit range [{b0}, {b1}) for 32-bit keys")
    if out is None:
        _check_not_capturing("radix_sort", "keys_out tensor")
        out = sleek.empty_like(keys)
    if out.dtype != keys.dtype or int(out.numel()) < n or not out.is_contiguous():
        raise ValueError("sleek.algorithms.radix_sort: out must be contiguous, match keys dtype, and have >= n elements")
    if n > 0 and _overlaps(keys, out):
        raise ValueError("sleek.algorithms.radix_sort: out must not overlap keys")

    v_bytes = 0
    if values is not None:
        v_bytes = _RS_VAL_BYTES.get(values.dtype.name, 0)
        if not v_bytes:
            raise ValueError(f"sleek.algorithms.radix_sort: unsupported values dtype={values.dtype.name!r}")
        if not values.is_contiguous() or int(values.numel()) != n:
            raise ValueError("sleek.algorithms.radix_sort: values must be contiguous with the same length as keys")
        if values_out is None:
            _check_not_capturing("radix_sort", "values_out tensor")
            values_out = sleek.empty_like(values)
        if values_out.dtype != values.dtype or int(values_out.numel()) < n or not values_out.is_contiguous():
            raise ValueError("sleek.algorithms.radix_sort: values_out must be contiguous, match values dtype, and have >= n elements")
        if n > 0 and (_overlaps(values, values_out) or _overlaps(out, values_out)):
            raise ValueError("sleek.algorithms.radix_sort: values_out must not overlap values or out")

    if n == 0:
        return (out, values_out) if values is not None else out
    if b0 == b1:
        out[:n].copy_(keys.reshape(n))
        if values is not None:
            values_out[:n].copy_(values.reshape(n))
            return out, values_out
        return out

    tile_eff = _rs_tile_for(n, v_bytes)
    lb_words = max(1, -(-min(n, _RS_PORTION_ITEMS) // tile_eff)) * 256
    if isinstance(workspace, Workspace):
        ws_b, lay = _rs_ws_layout(n, v_bytes)
        workspace.check_stream()
        workspace.check_bytes(ws_b)
        ws = workspace.slice_view(lay["ws"][0], (lay["ws"][1],), sleek.int32)
        tk = workspace.slice_view(lay["tk"][0], (lay["tk"][1],), sleek.int32)
        tv = workspace.slice_view(lay["tv"][0], (lay["tv"][1],), sleek.int64 if v_bytes == 8 else sleek.uint32) if v_bytes else None
        lb0 = workspace.slice_view(lay["lb0"][0], (lay["lb0"][1],), sleek.int32)
        lb1 = workspace.slice_view(lay["lb1"][0], (lay["lb1"][1],), sleek.int32)
    elif workspace is not None:
        ws, tk, tv, lb0, lb1 = workspace
    else:
        ws_b, lay = _rs_ws_layout(n, v_bytes)
        _check_not_capturing("radix_sort", f"{ws_b}-byte workspace")
        tmp_ws = Workspace(ws_b, device=keys.device)
        ws = tmp_ws.slice_view(lay["ws"][0], (lay["ws"][1],), sleek.int32)
        tk = tmp_ws.slice_view(lay["tk"][0], (lay["tk"][1],), sleek.int32)
        tv = tmp_ws.slice_view(lay["tv"][0], (lay["tv"][1],), sleek.int64 if v_bytes == 8 else sleek.uint32) if v_bytes else None
        lb0 = tmp_ws.slice_view(lay["lb0"][0], (lay["lb0"][1],), sleek.int32)
        lb1 = tmp_ws.slice_view(lay["lb1"][0], (lay["lb1"][1],), sleek.int32)

    dir_tag = "desc" if descending else "asc"
    tk_view = tk[:n].view(keys.dtype).view(1, n)
    kw = {
        "x": keys.view(1, n),
        "y": out[:n].view(1, n),
        "tmp_k": tk_view,
        "rs_ws": ws[:_RS_WS_WORDS],
        "rs_lb0": lb0[:lb_words],
        "rs_lb1": lb1[:lb_words],
        "begin_bit": b0,
        "end_bit": b1,
    }
    if values is not None:
        v_tag = "i64" if v_bytes == 8 else "u32"
        v_dt = sleek.int64 if v_bytes == 8 else sleek.uint32
        kw["v"] = values.view(v_dt).view(1, n)
        kw["vy"] = values_out[:n].view(v_dt).view(1, n)
        kw["tmp_v"] = tv[:n].view(v_dt).view(1, n)
        prog = f"radix_sort_{k_tag}_{dir_tag}_pairs_{v_tag}_cub"
    else:
        prog = f"radix_sort_{k_tag}_{dir_tag}_cub"
    _launch(prog, kw)
    return (out, values_out) if values is not None else out


def batched_topk_impl(keys, k, *, segment_size=None, largest=True, values=None, indices=False, index_dtype=None, out=None, values_out=None):
    import sleek
    k_tag = _RS_KEY_DT.get(keys.dtype.name)
    if k_tag is None:
        raise ValueError(f"sleek.algorithms.batched_topk: unsupported keys dtype={keys.dtype.name!r} (expected uint32/int32/float32)")
    if not keys.is_contiguous():
        raise ValueError("sleek.algorithms.batched_topk: keys must be contiguous")
    if values is not None and indices:
        raise ValueError("sleek.algorithms.batched_topk: cannot pass both values and indices=True")
    if segment_size is not None:
        L = int(segment_size)
        n = int(keys.numel())
        if L <= 0 or n % L != 0:
            raise ValueError(f"sleek.algorithms.batched_topk: numel={n} is not a positive multiple of segment_size={L}")
        nseg = n // L
        flat_1d = keys.dim() == 1
    else:
        if keys.dim() != 2:
            raise ValueError(f"sleek.algorithms.batched_topk: expected 2-D keys (nseg, L) or pass segment_size=; got shape {tuple(keys.shape)}")
        nseg, L = int(keys.shape[0]), int(keys.shape[1])
        flat_1d = False
    kk = int(k)
    if kk < 0:
        raise ValueError(f"sleek.algorithms.batched_topk: k must be >= 0; got {kk}")
    kout = min(kk, L)
    out_shape = (nseg * kout,) if flat_1d else (nseg, kout)
    if out is None:
        _check_not_capturing("batched_topk", "out tensor")
        out = sleek.empty(out_shape, dtype=keys.dtype, device=keys.device)
    else:
        if out.dtype != keys.dtype or int(out.numel()) < nseg * kout or not out.is_contiguous():
            raise ValueError("sleek.algorithms.batched_topk: out must be contiguous, match keys dtype, and have >= nseg*kout elements")
        if nseg * kout > 0 and _overlaps(keys, out):
            raise ValueError("sleek.algorithms.batched_topk: out must not overlap keys")

    v_bytes = 0
    if values is not None:
        v_bytes = _RS_VAL_BYTES.get(values.dtype.name, 0)
        if not v_bytes:
            raise ValueError(f"sleek.algorithms.batched_topk: unsupported values dtype={values.dtype.name!r}")
        if not values.is_contiguous() or int(values.numel()) != nseg * L:
            raise ValueError("sleek.algorithms.batched_topk: values must be contiguous with the same numel as keys")
        if values_out is None:
            _check_not_capturing("batched_topk", "values_out tensor")
            values_out = sleek.empty(out_shape, dtype=values.dtype, device=keys.device)
        else:
            if values_out.dtype != values.dtype or int(values_out.numel()) < nseg * kout or not values_out.is_contiguous():
                raise ValueError("sleek.algorithms.batched_topk: values_out must match values dtype and have >= nseg*kout elements")
            if nseg * kout > 0 and (_overlaps(values, values_out) or _overlaps(out, values_out)):
                raise ValueError("sleek.algorithms.batched_topk: values_out must not overlap values or out")
    elif indices:
        idx_dt = sleek.int64 if index_dtype is None else index_dtype
        if idx_dt not in (sleek.int64, sleek.int32):
            raise ValueError(f"sleek.algorithms.batched_topk: index_dtype must be sleek.int64 or sleek.int32; got {idx_dt!r}")
        if values_out is None:
            _check_not_capturing("batched_topk", "indices_out tensor")
            values_out = sleek.empty(out_shape, dtype=idx_dt, device=keys.device)
        else:
            if values_out.dtype != idx_dt or int(values_out.numel()) < nseg * kout or not values_out.is_contiguous():
                raise ValueError(f"sleek.algorithms.batched_topk: indices out must be contiguous {idx_dt} with >= nseg*kout elements")
            if nseg * kout > 0 and _overlaps(out, values_out):
                raise ValueError("sleek.algorithms.batched_topk: indices out must not overlap out")

    if nseg == 0 or kout == 0:
        return (out, values_out) if (values is not None or indices) else out

    dir_tag = "max" if largest else "min"
    kw = {"x": keys.view(nseg, L), "y": out[:nseg * kout].view(nseg, kout), "k": kout}
    if indices:
        kw["vi"] = values_out[:nseg * kout].view(nseg, kout)
        prog = f"batched_topk_{k_tag}_{dir_tag}_index{'32' if idx_dt == sleek.int32 else ''}_cub"
    elif values is not None:
        v_tag = "i64" if v_bytes == 8 else "u32"
        v_dt = sleek.int64 if v_bytes == 8 else sleek.uint32
        kw["v"] = values.view(v_dt).view(nseg, L)
        kw["vy"] = values_out[:nseg * kout].view(v_dt).view(nseg, kout)
        prog = f"batched_topk_{k_tag}_{dir_tag}_pairs_{v_tag}_cub"
    else:
        prog = f"batched_topk_{k_tag}_{dir_tag}_cub"
    _launch(prog, kw)
    return (out, values_out) if (values is not None or indices) else out


def segmented_radix_sort_ws_bytes(n: int, nseg: int, v_bytes: int) -> tuple[int, dict[str, tuple[int, int]]]:
    from sleek.dsl._core.emit.families.segmented_radix_sort import srs_ws_words
    ws_words = max(srs_ws_words(n, nseg, v_bytes), 4096)
    off = 0
    lay: dict[str, tuple[int, int]] = {}
    lay["tk"] = (off, max(n, 1))
    off = _align_up(off + max(n, 1) * 4, 256)
    if v_bytes:
        lay["tv"] = (off, max(n, 1))
        off = _align_up(off + max(n, 1) * v_bytes, 256)
    lay["ws"] = (off, ws_words)
    off = _align_up(off + ws_words * 4, 256)
    return off, lay


def segmented_radix_sort_impl(keys, offsets, end_offsets=None, *, values=None, out=None, values_out=None, descending=False, workspace=None):
    import sleek
    k_tag = _RS_KEY_DT.get(keys.dtype.name)
    if k_tag is None:
        raise ValueError(f"sleek.algorithms.segmented_radix_sort: unsupported keys dtype={keys.dtype.name!r}")
    if not keys.is_contiguous():
        raise ValueError("sleek.algorithms.segmented_radix_sort: keys must be contiguous")
    n = int(keys.numel())
    if end_offsets is None:
        if offsets.dtype != sleek.int32 or offsets.dim() != 1 or int(offsets.numel()) < 1:
            raise ValueError("sleek.algorithms.segmented_radix_sort: offsets must be 1-D int32 of length >= 1")
        sb = offsets[:-1].contiguous()
        se = offsets[1:].contiguous()
    else:
        if offsets.dtype != sleek.int32 or end_offsets.dtype != sleek.int32 or int(offsets.numel()) != int(end_offsets.numel()):
            raise ValueError("sleek.algorithms.segmented_radix_sort: begin/end offsets must be matching int32 tensors")
        sb = offsets.contiguous()
        se = end_offsets.contiguous()
    nseg = int(sb.numel())

    if out is None:
        _check_not_capturing("segmented_radix_sort", "out tensor")
        out = sleek.empty_like(keys)
    if out.dtype != keys.dtype or int(out.numel()) < n or not out.is_contiguous():
        raise ValueError("sleek.algorithms.segmented_radix_sort: out must be contiguous, match keys dtype, and have >= n elements")
    if n > 0 and _overlaps(keys, out):
        raise ValueError("sleek.algorithms.segmented_radix_sort: out must not overlap keys")

    v_bytes = 0
    if values is not None:
        v_bytes = _RS_VAL_BYTES.get(values.dtype.name, 0)
        if not v_bytes:
            raise ValueError(f"sleek.algorithms.segmented_radix_sort: unsupported values dtype={values.dtype.name!r}")
        if not values.is_contiguous() or int(values.numel()) != n:
            raise ValueError("sleek.algorithms.segmented_radix_sort: values must be contiguous with the same length as keys")
        if values_out is None:
            _check_not_capturing("segmented_radix_sort", "values_out tensor")
            values_out = sleek.empty_like(values)
        if values_out.dtype != values.dtype or int(values_out.numel()) < n or not values_out.is_contiguous():
            raise ValueError("sleek.algorithms.segmented_radix_sort: values_out must be contiguous, match values dtype, and have >= n elements")
        if n > 0 and (_overlaps(values, values_out) or _overlaps(out, values_out)):
            raise ValueError("sleek.algorithms.segmented_radix_sort: values_out must not overlap values or out")

    if n == 0 or nseg == 0:
        return (out, values_out) if values is not None else out

    from sleek.dsl._core.emit.families.segmented_radix_sort import srs_ws_words
    ws_words = srs_ws_words(n, nseg, v_bytes)
    if isinstance(workspace, Workspace):
        ws_b, lay = segmented_radix_sort_ws_bytes(n, nseg, v_bytes)
        workspace.check_stream()
        workspace.check_bytes(ws_b)
        tk = workspace.slice_view(lay["tk"][0], (lay["tk"][1],), sleek.int32)
        tv = workspace.slice_view(lay["tv"][0], (lay["tv"][1],), sleek.int64 if v_bytes == 8 else sleek.uint32) if v_bytes else None
        ws = workspace.slice_view(lay["ws"][0], (lay["ws"][1],), sleek.int32)
    elif workspace is not None:
        tk, tv, ws = workspace
    else:
        ws_b, lay = segmented_radix_sort_ws_bytes(n, nseg, v_bytes)
        _check_not_capturing("segmented_radix_sort", f"{ws_b}-byte workspace")
        tmp_ws = Workspace(ws_b, device=keys.device)
        tk = tmp_ws.slice_view(lay["tk"][0], (lay["tk"][1],), sleek.int32)
        tv = tmp_ws.slice_view(lay["tv"][0], (lay["tv"][1],), sleek.int64 if v_bytes == 8 else sleek.uint32) if v_bytes else None
        ws = tmp_ws.slice_view(lay["ws"][0], (lay["ws"][1],), sleek.int32)

    dir_tag = "desc" if descending else "asc"
    kw = {
        "x": keys.view(1, n),
        "y": out[:n].view(1, n),
        "seg_beg": sb,
        "seg_end": se,
        "tmp_k": tk[:n].view(keys.dtype).view(1, n),
        "seg_ws": ws[:ws_words],
    }
    if values is not None:
        v_tag = "i64" if v_bytes == 8 else "u32"
        v_dt = sleek.int64 if v_bytes == 8 else sleek.uint32
        kw["v"] = values.view(v_dt).view(1, n)
        kw["vy"] = values_out[:n].view(v_dt).view(1, n)
        kw["tmp_v"] = tv[:n].view(v_dt).view(1, n)
        prog = f"segmented_radix_sort_{k_tag}_{dir_tag}_pairs_{v_tag}_cub"
    else:
        prog = f"segmented_radix_sort_{k_tag}_{dir_tag}_cub"
    _launch(prog, kw)
    return (out, values_out) if values is not None else out


# ---------------------------------------------------------------------------------------------------- CUDAGraph-Safe Ragged Row Compaction (Pure-PTX 8.8, 0 B spills)

_ROW_COPY_VEC_BYTES = MappingProxyType({"v4": 16, "b32": 4, "u16": 2, "u8": 1})
_ROW_IDX_DTYPES = ("int32", "int64")
_ROW_ACC_DTYPES = ("bfloat16", "float32")


def _row_ptx_version(target: str) -> str:
    tgt = str(target).strip()
    if not tgt:
        raise ValueError("target must be a non-empty SM architecture string")
    return "9.5" if tgt.startswith(("sm_107", "sm_110")) else "8.8"


def _emit_load_row_index_ptx(dt_idx: str, n_bound_reg: str) -> tuple[str, list[str]]:
    """Emit bounds-checked index load into ``%rd_srow`` (exiting via ``bra DONE`` on negative or OOB index)."""
    if dt_idx == "int32":
        return (
            "    .reg .s32 %r_idx_s;\n    .reg .u32 %r_idx_u;",
            [
                "    mul.wide.u32 %rd_off, %r_row, 4;",
                "    ld.param.u64 %rd_ptr, [p_indices];",
                "    add.u64 %rd_ptr, %rd_ptr, %rd_off;",
                "    ld.global.s32 %r_idx_s, [%rd_ptr];",
                "    setp.lt.s32 %p_oob, %r_idx_s, 0;",
                "    @%p_oob bra DONE;",
                "    cvt.u32.s32 %r_idx_u, %r_idx_s;",
                f"    setp.ge.u32 %p_oob, %r_idx_u, {n_bound_reg};",
                "    @%p_oob bra DONE;",
                "    cvt.u64.u32 %rd_srow, %r_idx_u;",
            ],
        )
    if dt_idx == "int64":
        return (
            "    .reg .s64 %rd_idx_s;\n    .reg .u64 %rd_nbnd;",
            [
                "    mul.wide.u32 %rd_off, %r_row, 8;",
                "    ld.param.u64 %rd_ptr, [p_indices];",
                "    add.u64 %rd_ptr, %rd_ptr, %rd_off;",
                "    ld.global.s64 %rd_idx_s, [%rd_ptr];",
                "    setp.lt.s64 %p_oob, %rd_idx_s, 0;",
                "    @%p_oob bra DONE;",
                "    cvt.u64.s64 %rd_srow, %rd_idx_s;",
                f"    cvt.u64.u32 %rd_nbnd, {n_bound_reg};",
                "    setp.ge.u64 %p_oob, %rd_srow, %rd_nbnd;",
                "    @%p_oob bra DONE;",
            ],
        )
    raise ValueError(f"unsupported index dtype {dt_idx!r}; expected one of {_ROW_IDX_DTYPES}")


def _emit_row_copy_loop(vec_mode: str, src_base: str, dst_base: str) -> tuple[str, list[str]]:
    if vec_mode not in _ROW_COPY_VEC_BYTES:
        raise ValueError(f"unsupported vec_mode {vec_mode!r}; expected one of {tuple(_ROW_COPY_VEC_BYTES)}")
    elem_b = _ROW_COPY_VEC_BYTES[vec_mode]
    stride_b = 256 * elem_b
    if vec_mode == "v4":
        reg_decl = "    .reg .b32 %v0, %v1, %v2, %v3;"
        body = [
            "    ld.global.v4.b32 {%v0, %v1, %v2, %v3}, [%rd_s];",
            "    st.global.v4.b32 [%rd_d], {%v0, %v1, %v2, %v3};",
        ]
    elif vec_mode == "b32":
        reg_decl = "    .reg .b32 %v0;"
        body = [
            "    ld.global.b32 %v0, [%rd_s];",
            "    st.global.b32 [%rd_d], %v0;",
        ]
    elif vec_mode == "u16":
        reg_decl = "    .reg .u16 %h0;"
        body = [
            "    ld.global.u16 %h0, [%rd_s];",
            "    st.global.u16 [%rd_d], %h0;",
        ]
    else:
        reg_decl = "    .reg .u16 %h0;"
        body = [
            "    ld.global.u8 %h0, [%rd_s];",
            "    st.global.u8 [%rd_d], %h0;",
        ]
    lines = [
        f"    mul.wide.u32 %rd_col, %r_tid, {elem_b};",
        "LOOP_COPY:",
        "    setp.ge.u64 %p_done, %rd_col, %rd_rbytes;",
        "    @%p_done bra DONE;",
        f"    add.u64 %rd_s, {src_base}, %rd_col;",
        f"    add.u64 %rd_d, {dst_base}, %rd_col;",
        *body,
        f"    add.u64 %rd_col, %rd_col, {stride_b};",
        "    bra LOOP_COPY;",
    ]
    return reg_decl, lines


def _emit_row_accum_loop(vec_mode: str, dtype: str, src_base: str, dst_base: str) -> tuple[str, list[str]]:
    if dtype not in _ROW_ACC_DTYPES:
        raise ValueError(f"scatter_rows_bounded(accumulate=True) supports dtype in {_ROW_ACC_DTYPES}, got {dtype!r}")
    if vec_mode not in ("v4", "scalar"):
        raise ValueError(f"scatter_rows_bounded(accumulate=True) vec_mode must be 'v4' or 'scalar', got {vec_mode!r}")

    if dtype == "float32" and vec_mode == "v4":
        reg_decl = "    .reg .f32 %fs0, %fs1, %fs2, %fs3, %fd0, %fd1, %fd2, %fd3;"
        elem_b = 16
        body = [
            "    ld.global.v4.f32 {%fs0, %fs1, %fs2, %fs3}, [%rd_s];",
            "    ld.global.v4.f32 {%fd0, %fd1, %fd2, %fd3}, [%rd_d];",
            "    add.f32 %fd0, %fd0, %fs0;",
            "    add.f32 %fd1, %fd1, %fs1;",
            "    add.f32 %fd2, %fd2, %fs2;",
            "    add.f32 %fd3, %fd3, %fs3;",
            "    st.global.v4.f32 [%rd_d], {%fd0, %fd1, %fd2, %fd3};",
        ]
    elif dtype == "float32":
        reg_decl = "    .reg .f32 %fs0, %fd0;"
        elem_b = 4
        body = [
            "    ld.global.f32 %fs0, [%rd_s];",
            "    ld.global.f32 %fd0, [%rd_d];",
            "    add.f32 %fd0, %fd0, %fs0;",
            "    st.global.f32 [%rd_d], %fd0;",
        ]
    elif dtype == "bfloat16" and vec_mode == "v4":
        reg_decl = (
            "    .reg .b32 %s0, %s1, %s2, %s3, %d0, %d1, %d2, %d3, %r_lo, %r_hi;\n"
            "    .reg .f32 %fs0, %fs1, %fd0, %fd1;"
        )
        elem_b = 16
        body = [
            "    ld.global.v4.b32 {%s0, %s1, %s2, %s3}, [%rd_s];",
            "    ld.global.v4.b32 {%d0, %d1, %d2, %d3}, [%rd_d];",
        ]
        for k in range(4):
            body.extend(
                [
                    f"    shl.b32 %r_lo, %s{k}, 16;",
                    f"    and.b32 %r_hi, %s{k}, 0xFFFF0000;",
                    "    mov.b32 %fs0, %r_lo;",
                    "    mov.b32 %fs1, %r_hi;",
                    f"    shl.b32 %r_lo, %d{k}, 16;",
                    f"    and.b32 %r_hi, %d{k}, 0xFFFF0000;",
                    "    mov.b32 %fd0, %r_lo;",
                    "    mov.b32 %fd1, %r_hi;",
                    "    add.f32 %fd0, %fd0, %fs0;",
                    "    add.f32 %fd1, %fd1, %fs1;",
                    f"    cvt.rn.bf16x2.f32 %d{k}, %fd1, %fd0;",
                ]
            )
        body.append("    st.global.v4.b32 [%rd_d], {%d0, %d1, %d2, %d3};")
    else:
        reg_decl = "    .reg .b16 %hs0, %hd0;\n    .reg .f32 %fs0, %fd0;"
        elem_b = 2
        body = [
            "    ld.global.u16 %hs0, [%rd_s];",
            "    ld.global.u16 %hd0, [%rd_d];",
            "    cvt.f32.bf16 %fs0, %hs0;",
            "    cvt.f32.bf16 %fd0, %hd0;",
            "    add.f32 %fd0, %fd0, %fs0;",
            "    cvt.rn.bf16.f32 %hd0, %fd0;",
            "    st.global.u16 [%rd_d], %hd0;",
        ]
    stride_b = 256 * elem_b
    lines = [
        f"    mul.wide.u32 %rd_col, %r_tid, {elem_b};",
        "LOOP_ACC:",
        "    setp.ge.u64 %p_done, %rd_col, %rd_rbytes;",
        "    @%p_done bra DONE;",
        f"    add.u64 %rd_s, {src_base}, %rd_col;",
        f"    add.u64 %rd_d, {dst_base}, %rd_col;",
        *body,
        f"    add.u64 %rd_col, %rd_col, {stride_b};",
        "    bra LOOP_ACC;",
    ]
    return reg_decl, lines


def gather_rows_bounded_ptx(target: str, *, vec_mode: str = "v4", dt_idx: str = "int32") -> str:
    """Emit pure-PTX 8.8+ zero-spill CUDAGraph-safe bounded row gather kernel.

    Grid launches ``(max_rows, 1, 1)`` CTAs (256 threads each); any CTA with ``ctaid.x >= count[0]``
    exits in 2 instructions without host synchronization.
    """
    ptx_ver = _row_ptx_version(target)
    tgt = str(target).strip()
    kname = f"sleek_gather_rows_bounded_{vec_mode}_{dt_idx}"
    idx_regs, idx_lines = _emit_load_row_index_ptx(dt_idx, "%r_nsrc")
    copy_regs, copy_lines = _emit_row_copy_loop(vec_mode, "%rd_src", "%rd_out")
    lines = [
        f".version {ptx_ver}",
        f".target {tgt}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_src,",
        "    .param .u64 p_indices,",
        "    .param .u64 p_count,",
        "    .param .u64 p_out,",
        "    .param .u64 p_row_bytes,",
        "    .param .u32 p_n_src",
        ")",
        ".maxntid 256, 1, 1",
        "{",
        "    .reg .pred %p_done, %p_oob;",
        "    .reg .s32 %r_cnt;",
        "    .reg .u32 %r_row, %r_tid, %r_nsrc;",
        "    .reg .u64 %rd_cnt, %rd_ptr, %rd_off, %rd_srow, %rd_drow, %rd_rbytes;",
        "    .reg .u64 %rd_src, %rd_out, %rd_col, %rd_s, %rd_d;",
        idx_regs,
        copy_regs,
        "",
        "    mov.u32 %r_row, %ctaid.x;",
        "    ld.param.u64 %rd_cnt, [p_count];",
        "    ld.global.s32 %r_cnt, [%rd_cnt];",
        "    setp.ge.s32 %p_done, %r_row, %r_cnt;",
        "    @%p_done bra DONE;",
        "",
        "    mov.u32 %r_tid, %tid.x;",
        "    ld.param.u32 %r_nsrc, [p_n_src];",
        *idx_lines,
        "    ld.param.u64 %rd_rbytes, [p_row_bytes];",
        "    ld.param.u64 %rd_src, [p_src];",
        "    ld.param.u64 %rd_out, [p_out];",
        "    mul.lo.u64 %rd_off, %rd_srow, %rd_rbytes;",
        "    add.u64 %rd_src, %rd_src, %rd_off;",
        "    cvt.u64.u32 %rd_drow, %r_row;",
        "    mul.lo.u64 %rd_off, %rd_drow, %rd_rbytes;",
        "    add.u64 %rd_out, %rd_out, %rd_off;",
        *copy_lines,
        "DONE:",
        "    ret;",
        "}",
        "",
    ]
    return "\n".join(lines)


def scatter_rows_bounded_ptx(
    target: str,
    *,
    vec_mode: str = "v4",
    dt_idx: str = "int32",
    accumulate: bool = False,
    dtype: str = "bfloat16",
) -> str:
    """Emit pure-PTX 8.8+ zero-spill CUDAGraph-safe deterministic bounded row scatter kernel.

    Grid launches ``(max_rows, 1, 1)`` CTAs (256 threads each); any CTA with ``ctaid.x >= count[0]``
    exits in 2 instructions. Zero float atomics (assumes unique active row indices per token).
    """
    ptx_ver = _row_ptx_version(target)
    tgt = str(target).strip()
    if accumulate:
        kname = f"sleek_scatter_rows_bounded_acc_{dtype}_{vec_mode}_{dt_idx}"
        loop_regs, loop_lines = _emit_row_accum_loop(vec_mode, dtype, "%rd_src", "%rd_dst")
    else:
        kname = f"sleek_scatter_rows_bounded_{vec_mode}_{dt_idx}"
        loop_regs, loop_lines = _emit_row_copy_loop(vec_mode, "%rd_src", "%rd_dst")
    idx_regs, idx_lines = _emit_load_row_index_ptx(dt_idx, "%r_ndst")
    lines = [
        f".version {ptx_ver}",
        f".target {tgt}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_dst,",
        "    .param .u64 p_src,",
        "    .param .u64 p_indices,",
        "    .param .u64 p_count,",
        "    .param .u64 p_row_bytes,",
        "    .param .u32 p_n_dst",
        ")",
        ".maxntid 256, 1, 1",
        "{",
        "    .reg .pred %p_done, %p_oob;",
        "    .reg .s32 %r_cnt;",
        "    .reg .u32 %r_row, %r_tid, %r_ndst;",
        "    .reg .u64 %rd_cnt, %rd_ptr, %rd_off, %rd_srow, %rd_drow, %rd_rbytes;",
        "    .reg .u64 %rd_dst, %rd_src, %rd_col, %rd_s, %rd_d;",
        idx_regs,
        loop_regs,
        "",
        "    mov.u32 %r_row, %ctaid.x;",
        "    ld.param.u64 %rd_cnt, [p_count];",
        "    ld.global.s32 %r_cnt, [%rd_cnt];",
        "    setp.ge.s32 %p_done, %r_row, %r_cnt;",
        "    @%p_done bra DONE;",
        "",
        "    mov.u32 %r_tid, %tid.x;",
        "    ld.param.u32 %r_ndst, [p_n_dst];",
        *idx_lines,
        "    ld.param.u64 %rd_rbytes, [p_row_bytes];",
        "    ld.param.u64 %rd_dst, [p_dst];",
        "    ld.param.u64 %rd_src, [p_src];",
        "    mul.lo.u64 %rd_off, %rd_srow, %rd_rbytes;",
        "    add.u64 %rd_dst, %rd_dst, %rd_off;",
        "    cvt.u64.u32 %rd_drow, %r_row;",
        "    mul.lo.u64 %rd_off, %rd_drow, %rd_rbytes;",
        "    add.u64 %rd_src, %rd_src, %rd_off;",
        *loop_lines,
        "DONE:",
        "    ret;",
        "}",
        "",
    ]
    return "\n".join(lines)


def _select_copy_vec_mode(row_bytes: int, ptr_a: int, ptr_b: int) -> str:
    if (row_bytes % 16) == 0 and (ptr_a % 16) == 0 and (ptr_b % 16) == 0:
        return "v4"
    if (row_bytes % 4) == 0 and (ptr_a % 4) == 0 and (ptr_b % 4) == 0:
        return "b32"
    if (row_bytes % 2) == 0 and (ptr_a % 2) == 0 and (ptr_b % 2) == 0:
        return "u16"
    return "u8"


def _get_gather_rows_kernel(target: str, vec_mode: str, dt_idx: str):
    from ..ptx import compile_ptx_to_cubin, get_native_kernel

    kname = f"sleek_gather_rows_bounded_{vec_mode}_{dt_idx}"

    def _compile() -> bytes:
        ptx = gather_rows_bounded_ptx(target, vec_mode=vec_mode, dt_idx=dt_idx)
        cubin, _ = compile_ptx_to_cubin(ptx, target=target, allow_spill=False, lint=True)
        return cubin

    return get_native_kernel("algorithms", ("gather_rows_bounded", target, vec_mode, dt_idx), kname, _compile)


def _get_scatter_rows_kernel(target: str, vec_mode: str, dt_idx: str, accumulate: bool, dtype: str):
    from ..ptx import compile_ptx_to_cubin, get_native_kernel

    kname = (
        f"sleek_scatter_rows_bounded_acc_{dtype}_{vec_mode}_{dt_idx}"
        if accumulate
        else f"sleek_scatter_rows_bounded_{vec_mode}_{dt_idx}"
    )

    def _compile() -> bytes:
        ptx = scatter_rows_bounded_ptx(
            target, vec_mode=vec_mode, dt_idx=dt_idx, accumulate=accumulate, dtype=dtype
        )
        cubin, _ = compile_ptx_to_cubin(ptx, target=target, allow_spill=False, lint=True)
        return cubin

    return get_native_kernel(
        "algorithms",
        ("scatter_rows_bounded", target, vec_mode, dt_idx, bool(accumulate), dtype if accumulate else ""),
        kname,
        _compile,
    )


def gather_rows_bounded_numpy(x, indices, count, *, out=None):
    """Exact pure-NumPy CPU oracle for ``gather_rows_bounded(x, indices, count, out=out)``."""
    import numpy as np

    x_arr = np.asarray(x)
    idx_arr = np.asarray(indices, dtype=np.int64).reshape(-1)
    cnt = int(np.asarray(count).reshape(-1)[0])
    if x_arr.ndim < 2:
        raise ValueError(f"gather_rows_bounded_numpy expects x.ndim >= 2, got shape {x_arr.shape}")
    max_rows = int(idx_arr.shape[0])
    out_shape = (max_rows, *x_arr.shape[1:])
    res = np.zeros(out_shape, dtype=x_arr.dtype) if out is None else out
    if tuple(res.shape) != out_shape:
        raise ValueError(f"gather_rows_bounded_numpy: out shape {res.shape} != expected {out_shape}")
    n_src = int(x_arr.shape[0])
    eff = max(0, min(cnt, max_rows))
    for r in range(eff):
        si = int(idx_arr[r])
        if 0 <= si < n_src:
            res[r] = x_arr[si]
    return res


def scatter_rows_bounded_numpy(dst, src, indices, count, *, accumulate: bool = False):
    """Exact pure-NumPy CPU oracle for ``scatter_rows_bounded(dst, src, indices, count, accumulate=...)``."""
    import numpy as np

    idx_arr = np.asarray(indices, dtype=np.int64).reshape(-1)
    cnt = int(np.asarray(count).reshape(-1)[0])
    if dst.ndim < 2 or src.ndim != dst.ndim or dst.shape[1:] != src.shape[1:]:
        raise ValueError(f"scatter_rows_bounded_numpy: incompatible shapes dst={dst.shape}, src={src.shape}")
    max_rows = int(idx_arr.shape[0])
    if int(src.shape[0]) < max_rows:
        raise ValueError(f"scatter_rows_bounded_numpy: src rows {src.shape[0]} < len(indices) {max_rows}")
    n_dst = int(dst.shape[0])
    eff = max(0, min(cnt, max_rows))
    for r in range(eff):
        di = int(idx_arr[r])
        if 0 <= di < n_dst:
            if accumulate:
                dst[di] = (dst[di].astype(np.float64) + src[r].astype(np.float64)).astype(dst.dtype)
            else:
                dst[di] = src[r]
    return dst


def gather_rows_bounded_impl(x, indices, count=None, *, out=None, stream=None, target=None):
    """Gather rows ``out[0..count[0]) = x[indices[0..count[0])]`` with zero host sync (CUDAGraph-safe)."""
    import math as _math
    import sleek
    from ..ptx import alloc_like, dtype_name, resolve_stream, resolve_target
    from ._core import Bounded

    if isinstance(indices, Bounded):
        if count is None:
            count = indices.count
        indices = indices.data
    if count is None:
        raise ValueError("sleek.algorithms.gather_rows_bounded: pass count tensor or Bounded(indices, count)")
    if not getattr(x, "is_cuda", False) or not getattr(indices, "is_cuda", False) or not getattr(count, "is_cuda", False):
        raise TypeError("sleek.algorithms.gather_rows_bounded: x, indices, and count must live on CUDA")
    if len(x.shape) < 2 or not x.is_contiguous():
        raise ValueError(f"sleek.algorithms.gather_rows_bounded: x must be contiguous with ndim >= 2, got {tuple(x.shape)}")
    if len(indices.shape) != 1 or not indices.is_contiguous():
        raise ValueError(f"sleek.algorithms.gather_rows_bounded: indices must be 1-D contiguous, got {tuple(indices.shape)}")
    dt_idx = dtype_name(indices)
    if dt_idx not in _ROW_IDX_DTYPES:
        raise TypeError(f"sleek.algorithms.gather_rows_bounded: indices must be int32 or int64, got {dt_idx!r}")
    if dtype_name(count) != "int32" or int(count.numel()) != 1:
        raise ValueError("sleek.algorithms.gather_rows_bounded: count must be a 1-element int32 CUDA tensor")

    max_rows = int(indices.shape[0])
    n_src = int(x.shape[0])
    trail = tuple(int(d) for d in x.shape[1:])
    out_shape = (max_rows, *trail)
    dt_x = dtype_name(x)
    if out is None:
        _check_not_capturing("gather_rows_bounded", "output tensor")
        out = alloc_like(x, out_shape, dtype=dt_x)
    else:
        if not getattr(out, "is_cuda", False) or not out.is_contiguous():
            raise ValueError("sleek.algorithms.gather_rows_bounded: out must be contiguous on CUDA")
        if dtype_name(out) != dt_x or tuple(int(d) for d in out.shape) != out_shape:
            raise ValueError(
                f"sleek.algorithms.gather_rows_bounded: out shape/dtype {(tuple(out.shape), dtype_name(out))} "
                f"!= expected {(out_shape, dt_x)}"
            )
        if _overlaps(x, out) or _overlaps(indices, out) or _overlaps(count, out):
            raise ValueError("sleek.algorithms.gather_rows_bounded: out must not overlap x, indices, or count")

    if max_rows == 0:
        return out
    row_bytes = int(_math.prod(trail)) * int(x.element_size())
    if row_bytes == 0:
        return out

    vec_mode = _select_copy_vec_mode(row_bytes, int(x.data_ptr()), int(out.data_ptr()))
    eff_target = str(resolve_target(target))
    eff_stream = resolve_stream(ref=x, stream=stream)
    nk = _get_gather_rows_kernel(eff_target, vec_mode, dt_idx)
    nk.launch(
        grid=(max_rows, 1, 1),
        block=(256, 1, 1),
        args=[x, indices, count, out, ("u64", row_bytes), ("u32", n_src)],
        stream=eff_stream,
    )
    _ = sleek  # keep import symmetry
    return out


def scatter_rows_bounded_impl(dst, src, indices, count=None, *, accumulate: bool = False, stream=None, target=None):
    """Scatter rows ``dst[indices[i]] = src[i]`` (or ``+=`` when ``accumulate=True``) for ``i < count[0]``."""
    import math as _math
    from ..ptx import dtype_name, resolve_stream, resolve_target
    from ._core import Bounded

    if isinstance(indices, Bounded):
        if count is None:
            count = indices.count
        indices = indices.data
    if count is None:
        raise ValueError("sleek.algorithms.scatter_rows_bounded: pass count tensor or Bounded(indices, count)")
    for nm, t in (("dst", dst), ("src", src), ("indices", indices), ("count", count)):
        if not getattr(t, "is_cuda", False):
            raise TypeError(f"sleek.algorithms.scatter_rows_bounded: {nm} must live on CUDA")
    if len(dst.shape) < 2 or not dst.is_contiguous() or not src.is_contiguous():
        raise ValueError("sleek.algorithms.scatter_rows_bounded: dst and src must be contiguous with ndim >= 2")
    dt_dst, dt_src = dtype_name(dst), dtype_name(src)
    if dt_dst != dt_src or tuple(int(d) for d in dst.shape[1:]) != tuple(int(d) for d in src.shape[1:]):
        raise ValueError(
            f"sleek.algorithms.scatter_rows_bounded: dst/src trailing shape or dtype mismatch: "
            f"dst={(tuple(dst.shape), dt_dst)}, src={(tuple(src.shape), dt_src)}"
        )
    if len(indices.shape) != 1 or not indices.is_contiguous():
        raise ValueError(f"sleek.algorithms.scatter_rows_bounded: indices must be 1-D contiguous, got {tuple(indices.shape)}")
    dt_idx = dtype_name(indices)
    if dt_idx not in _ROW_IDX_DTYPES:
        raise TypeError(f"sleek.algorithms.scatter_rows_bounded: indices must be int32 or int64, got {dt_idx!r}")
    if dtype_name(count) != "int32" or int(count.numel()) != 1:
        raise ValueError("sleek.algorithms.scatter_rows_bounded: count must be a 1-element int32 CUDA tensor")
    max_rows = int(indices.shape[0])
    if int(src.shape[0]) < max_rows:
        raise ValueError(
            f"sleek.algorithms.scatter_rows_bounded: src rows ({src.shape[0]}) < len(indices) ({max_rows})"
        )
    if _overlaps(dst, src) or _overlaps(dst, indices) or _overlaps(dst, count):
        raise ValueError("sleek.algorithms.scatter_rows_bounded: dst must not overlap src, indices, or count")

    if max_rows == 0:
        return dst
    trail = tuple(int(d) for d in dst.shape[1:])
    row_bytes = int(_math.prod(trail)) * int(dst.element_size())
    if row_bytes == 0:
        return dst

    acc_flag = bool(accumulate)
    if acc_flag:
        if dt_dst not in _ROW_ACC_DTYPES:
            raise TypeError(
                f"sleek.algorithms.scatter_rows_bounded(accumulate=True) supports {_ROW_ACC_DTYPES}, got {dt_dst!r}"
            )
        can_v4 = (row_bytes % 16) == 0 and (int(dst.data_ptr()) % 16) == 0 and (int(src.data_ptr()) % 16) == 0
        vec_mode = "v4" if can_v4 else "scalar"
    else:
        vec_mode = _select_copy_vec_mode(row_bytes, int(dst.data_ptr()), int(src.data_ptr()))

    eff_target = str(resolve_target(target))
    eff_stream = resolve_stream(ref=dst, stream=stream)
    nk = _get_scatter_rows_kernel(eff_target, vec_mode, dt_idx, acc_flag, dt_dst)
    nk.launch(
        grid=(max_rows, 1, 1),
        block=(256, 1, 1),
        args=[dst, src, indices, count, ("u64", row_bytes), ("u32", int(dst.shape[0]))],
        stream=eff_stream,
    )
    return dst
