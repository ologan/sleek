# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""`sleek.io`: flat tensor files (the safetensors layout), read on the host or loaded into device memory.

`save(path, tensors, metadata)` writes the tensors in the order given (put them in arena order and a load is one
sequential read), offsets contiguous, the header padded with spaces (as safetensors allows) so the data section
starts at a multiple of 4096 bytes. Writes go through a temporary file and `os.replace`. The file is a valid
safetensors file; `metadata` values are strings.

Every reader validates the file's own header first and raises `FlatFileError` naming the bad field: the header length
(8 bytes, little-endian, at least 2, at most 100 MiB and within the file), the header (UTF-8 JSON, an object, no
duplicate keys), `__metadata__` (strings to strings), each tensor (exactly `dtype`, `shape`, `data_offsets`; a known
dtype; non-negative integer dimensions; `end - begin` = its bytes), the data section (tensors contiguous from 0, no
gap and no overlap, starting at a multiple of 4096) and the file size (the last tensor ends exactly at the end of the
file: a truncated file and trailing bytes both raise). Only JSON and raw bytes are parsed: nothing is unpickled.

Two readers, for two jobs:

- `read(path, expect=None, *, threads=8)` is the checkpoint path, validate-then-install. With `expect`
  (`{name: (dtype, shape)}`) the file must hold exactly those names with those dtypes and shapes (in any order: arrays
  are matched by name; writers fix the order). Header and expectation are checked before a byte of data is read; then
  the whole data section is read once (parallel `pread`s, GIL released) into one pageable **host** buffer that is made
  read-only, and `Flat.array(name)` returns read-only host tensors over it (BF16 as its raw bits, nothing converted).
  The caller checks the values on the host and installs them with `copy_`. No device is touched.
- `load(path, into=None, *, method="direct", ...)` is the device loader: it copies each tensor's bytes straight into **device** memory (`into[name]`, an existing
  contiguous CUDA tensor of the file's dtype and shape, or a new one), by O_DIRECT readers through page-locked
  staging ("direct"), one reader ("pinned"), a pageable read ("read") or a mapping ("mmap"), and returns the device
  tensors and its timings. It checks the header like every reader but takes no expectation, and nothing can be
  inspected on the host before the bytes land.

`read_header(path)` returns the validated header alone; `evict` and `residency` are page-cache tools for
measuring a load cold or warm.
"""
import fnmatch
import json
import os
import struct
import sys
import tempfile
from collections.abc import Callable, Collection
from pathlib import Path

import numpy as np

from . import _native
from ._dtype import ALL_DTYPES, CUDA
from ._tensor import Tensor, _Base, empty

__all__ = ["save", "read", "Flat", "FlatFileError", "load", "read_header", "load_safetensors_dir", "evict", "residency"]

ALIGN = 4096
MAX_HEADER = 100 << 20  # bytes of JSON header (safetensors' own limit)
_CHUNK = 64 << 20        # bytes per pread of `read`
_ST = {"float32": "F32", "bfloat16": "BF16", "float16": "F16", "float64": "F64", "int64": "I64", "int32": "I32",
       "int16": "I16", "int8": "I8", "uint8": "U8", "uint16": "U16", "uint32": "U32", "uint64": "U64",
       "bool": "BOOL", "float8_e4m3fn": "F8_E4M3", "float8_e5m2": "F8_E5M2", "float8_e8m0fnu": "F8_E8M0"}
_FROM_ST = {v: k for k, v in _ST.items()}
_BY_NAME = {d.name: d for d in ALL_DTYPES}
_ENTRY_KEYS = {"dtype", "shape", "data_offsets"}


class FlatFileError(ValueError):
    """A flat file is malformed, truncated, or not what the caller expected. `path` is the file, `field` the header
    field at fault (`"header length"`, `"<name>.data_offsets"`, `"file size"`, ...); the message names both."""

    def __init__(self, path, field, message):
        self.path, self.field = os.fspath(path), field
        super().__init__(f"{self.path}: {field}: {message}")


def save(path, tensors, metadata=None):
    """Write `tensors` (name -> Tensor, device or host, contiguous) to `path`; returns the bytes written."""
    entries, off = {}, 0
    for name, t in tensors.items():
        if not t.is_contiguous():
            raise ValueError(f"{name}: save needs contiguous tensors")
        n = t.numel() * t.dtype.itemsize
        entries[name] = {"dtype": _ST[t.dtype.name], "shape": list(t.shape), "data_offsets": [off, off + n]}
        off += n
    if metadata:
        entries["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
    hdr = json.dumps(entries, separators=(",", ":")).encode()
    hdr += b" " * ((-(8 + len(hdr))) % ALIGN)
    dst = os.fspath(path)
    parent = os.path.dirname(os.path.abspath(dst)) or "."
    base = os.path.basename(dst)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=parent, prefix=f".{base}.", suffix=".tmp", delete=False
        ) as f:
            tmp = f.name
            f.write(struct.pack("<Q", len(hdr)))
            f.write(hdr)
            for t in tensors.values():
                if t.numel() == 0:
                    continue
                h = t.cpu() if t.is_cuda else t
                f.write(memoryview(np.ascontiguousarray(h.numpy())).cast("B"))
        os.replace(tmp, dst)
        tmp = None
    finally:
        if tmp is not None:
            try:
                os.unlink(tmp)
            except OSError:
                pass
    return 8 + len(hdr) + off


def _no_duplicates(path):
    def hook(pairs):
        out = {}
        for k, v in pairs:
            if k in out:
                raise FlatFileError(path, "header", f"the key {k!r} appears twice")
            out[k] = v
        return out
    return hook


def _int(v):
    return type(v) is int


def _header(path, *, strict_align=True):
    """(entries in file order, metadata, data start, data length) of a validated header."""
    if sys.byteorder != "little":
        raise FlatFileError(path, "byte order", "flat files are little-endian; this host is big-endian")
    with open(path, "rb") as f:
        size = os.fstat(f.fileno()).st_size
        if size < 8:
            raise FlatFileError(path, "header length", f"the file has {size} bytes, fewer than the header length's 8")
        (n,) = struct.unpack("<Q", f.read(8))
        if n < 2 or n > MAX_HEADER or 8 + n > size:
            raise FlatFileError(path, "header length",
                                f"{n} bytes: must be 2 to {MAX_HEADER} and within the file's {size} bytes")
        raw = f.read(n)
    if len(raw) != n:
        raise FlatFileError(path, "header length", f"{n} bytes, but only {len(raw)} could be read")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as e:
        raise FlatFileError(path, "header", f"not UTF-8 ({e})") from None
    try:
        d = json.loads(text, object_pairs_hook=_no_duplicates(path))
    except FlatFileError:
        raise
    except ValueError as e:
        raise FlatFileError(path, "header", f"not JSON ({e})") from None
    if not isinstance(d, dict):
        raise FlatFileError(path, "header", f"a JSON object is required, got {type(d).__name__}")
    meta = d.pop("__metadata__", {})
    if not isinstance(meta, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in meta.items()):
        raise FlatFileError(path, "__metadata__", "must map strings to strings")
    for name, e in d.items():
        if not name:
            raise FlatFileError(path, "header", "a tensor name is empty")
        if not isinstance(e, dict) or set(e) != _ENTRY_KEYS:
            got = sorted(e) if isinstance(e, dict) else type(e).__name__
            raise FlatFileError(path, name, f"must hold exactly {sorted(_ENTRY_KEYS)}, got {got}")
        if e["dtype"] not in _FROM_ST:
            raise FlatFileError(path, f"{name}.dtype", f"{e['dtype']!r} is not one of {sorted(_FROM_ST)}")
        shape = e["shape"]
        if not isinstance(shape, list) or not all(_int(s) and s >= 0 for s in shape):
            raise FlatFileError(path, f"{name}.shape", f"{shape!r} is not a list of non-negative integers")
        offs = e["data_offsets"]
        if (not isinstance(offs, list) or len(offs) != 2 or not all(_int(o) for o in offs)
                or not 0 <= offs[0] <= offs[1]):
            raise FlatFileError(path, f"{name}.data_offsets", f"{offs!r} is not [begin, end] with 0 <= begin <= end")
        numel = 1
        for s in shape:
            numel *= s
        nbytes = numel * _BY_NAME[_FROM_ST[e["dtype"]]].itemsize
        if offs[1] - offs[0] != nbytes:
            raise FlatFileError(path, f"{name}.data_offsets",
                                f"{offs} spans {offs[1] - offs[0]} bytes; {e['dtype']}{shape} has {nbytes}")
    entries = dict(sorted(d.items(), key=lambda kv: tuple(kv[1]["data_offsets"])))
    end, last = 0, None
    for name, e in entries.items():
        b, x = e["data_offsets"]
        if b != end:
            what = (f"overlaps {last!r}, which ends at {end}" if b < end else
                    f"leaves a gap after {repr(last) if last else 'the data start'} (which ends at {end})")
            raise FlatFileError(path, f"{name}.data_offsets", f"begins at {b}: {what}")
        end, last = x, name
    start = 8 + n
    if strict_align and start % ALIGN:
        raise FlatFileError(path, "data start", f"the data begins at byte {start}, not at a multiple of {ALIGN}")
    if start + end != size:
        if start + end > size:
            raise FlatFileError(path, "file size", f"truncated: {size} bytes, but the data of {last!r} ends at byte "
                                f"{start + end} ({start + end - size} bytes missing)")
        raise FlatFileError(path, "file size", f"{size - start - end} bytes after the end of "
                            f"{repr(last) if last else 'the header'} (byte {start + end})")
    return entries, meta, start, end


def read_header(path, *, strict_align=True):
    """(entries name -> {dtype, shape, data_offsets} in file order, metadata dict, data start offset), validated as
    described above (`FlatFileError`). Set ``strict_align=False`` for standard Hugging Face safetensors files."""
    entries, meta, start, _ = _header(path, strict_align=strict_align)
    return entries, meta, start


class Flat:
    """A flat file read by `read`: `metadata` (strings), `names` (file order), `array(name)` (a read-only host tensor of
    the file's dtype and shape over the one buffer that holds the whole data section; `KeyError` for another name)."""

    def __init__(self, path, entries, metadata, buffer):
        self.path = os.fspath(path)
        self.metadata = metadata
        self.names = tuple(entries)
        self._entries = entries
        self._buffer = buffer

    def array(self, name) -> Tensor:
        e = self._entries.get(name)
        if e is None:
            raise KeyError(f"{name!r} is not in {self.path}")
        dt = _BY_NAME[_FROM_ST[e["dtype"]]]
        b, x = e["data_offsets"]
        arr = self._buffer[b:x].view(dt.np).reshape(e["shape"])
        return Tensor._host(_Base(None, arr), arr, dt)

    def __repr__(self):
        return f"Flat({self.path!r}, {len(self.names)} tensors, {self._buffer.nbytes} bytes)"


def _expected(path, entries, expect):
    if not hasattr(expect, "items"):
        raise TypeError("expect must map name -> (dtype, shape)")
    missing, extra = sorted(set(expect) - set(entries)), sorted(set(entries) - set(expect))
    if missing or extra:
        raise FlatFileError(path, "names", "; ".join(
            ([f"missing {missing}"] if missing else []) + ([f"unexpected {extra}"] if extra else [])))
    for name, (dt, shape) in expect.items():
        e = entries[name]
        if e["dtype"] != _ST.get(getattr(dt, "name", None)):
            raise FlatFileError(path, f"{name}.dtype", f"{e['dtype']}, expected {getattr(dt, 'name', dt)}")
        if tuple(e["shape"]) != tuple(shape):
            raise FlatFileError(path, f"{name}.shape", f"{e['shape']}, expected {list(shape)}")


def _pread(path, offset, nbytes, out, threads):
    """`nbytes` at `offset` into the contiguous host array `out`, in `_CHUNK` pieces on up to `threads` threads (the
    native reader releases the GIL)."""
    base = out.__array_interface__["data"][0]
    pieces = [(o, min(_CHUNK, nbytes - o)) for o in range(0, nbytes, _CHUNK)]

    def one(p):
        o, n = p
        got = _native.file_read_into(os.fspath(path), offset + o, n, base + o)
        if got != n:
            raise FlatFileError(path, "file size", f"short read: {got} of {n} bytes at byte {offset + o} (the file "
                                "changed after its header was checked?)")
    if len(pieces) <= 1 or threads == 1:
        for p in pieces:
            one(p)
        return
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(threads) as pool:
        list(pool.map(one, pieces))


def read(path, expect=None, *, threads=8, strict_align=True) -> Flat:
    """Validate `path`'s header (and, with `expect`, its names, dtypes and shapes), then read its whole data section
    once into one read-only pageable host buffer; returns a `Flat`. Raises `FlatFileError` naming the field. See the
    module docstring for how this differs from `load`."""
    if not _int(threads) or threads < 1:
        raise ValueError(f"threads must be a positive int, got {threads!r}")
    entries, meta, start, nbytes = _header(path, strict_align=strict_align)
    if expect is not None:
        _expected(path, entries, expect)
    # pageable on purpose: page-locking a 2.2 GB checkpoint costs ~1.9 s; copies to the device go through
    # Sleek's reused staging pool
    buf = np.empty(nbytes, dtype=np.uint8)
    _pread(path, start, nbytes, buf, threads)
    buf.flags.writeable = False  # what was read (and checked by the caller) cannot change before it is installed
    return Flat(path, entries, meta, buf)


def load(path, into=None, *, method="direct", chunk=64 << 20, nbuf=8, threads=4, device=CUDA, names=None,
         strict_align=True):
    """Load tensors of `path` to the device: {name: Tensor}, plus `stats` (timings) under key None.
    `into[name]` (when given) must be a contiguous device tensor of the file's dtype and shape: it is filled
    in place. `names` limits the load to some tensors. See the module docstring for how this differs from `read`."""
    entries, _, start = read_header(path, strict_align=strict_align)
    if not strict_align and method == "direct" and start % ALIGN:
        method = "pinned"
    out, segs = {}, []
    for name, e in entries.items():
        if names is not None and name not in names:
            continue
        dt = _BY_NAME[_FROM_ST[e["dtype"]]]
        shape = tuple(e["shape"])
        b, end = e["data_offsets"]
        t = None if into is None else into.get(name)
        if t is None:
            t = empty(shape, dtype=dt, device=device)
        elif not (isinstance(t, Tensor) and t.is_cuda and t.is_contiguous() and t.dtype is dt and t.shape == shape):
            raise ValueError(f"{name}: destination must be a contiguous CUDA {dt.name}{list(shape)}")
        if end > b:
            segs.append((start + b, end - b, t.data_ptr()))
        out[name] = t
    stats = _native.file_load(os.fspath(path), segs, method, chunk, nbuf, threads, None)
    out[None] = stats
    return out


def evict(path):
    """Drop the file's clean pages from the OS page cache (posix_fadvise); see `residency`."""
    _native.file_evict(os.fspath(path))


def residency(path):
    """Fraction of the file's pages in the OS page cache (0 to 1)."""
    return _native.file_residency(os.fspath(path))


def _cast_host_for_copy(src: Tensor, dst_dt) -> Tensor | None:
    """Convert a host float tensor (F32/F16/BF16) to ``dst_dt`` on host (exact RNE for BF16)."""
    sname, dname = src.dtype.name, dst_dt.name
    if sname == dname:
        return src
    if sname not in ("float32", "float16", "bfloat16") or dname not in ("float32", "float16", "bfloat16"):
        return None
    if sname == "bfloat16":
        f32 = (src.numpy().view(np.uint16).astype(np.uint32) << np.uint32(16)).view(np.float32)
    else:
        f32 = np.ascontiguousarray(src.numpy(), dtype=np.float32)
    if dname == "float32":
        arr = np.ascontiguousarray(f32, dtype=np.float32)
        return Tensor._host(_Base(None, arr), arr, dst_dt)
    if dname == "float16":
        arr = np.ascontiguousarray(f32, dtype=np.float16)
        return Tensor._host(_Base(None, arr), arr, dst_dt)
    # Round-to-nearest-even FP32 -> BF16 (preserving NaN payloads)
    u = np.ascontiguousarray(f32, dtype=np.float32).view(np.uint32)
    is_nan = (u & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    rb = np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))
    u16 = np.where(is_nan, ((u >> np.uint32(16)) | np.uint32(0x0040)), (u + rb) >> np.uint32(16)).astype(np.uint16)
    arr = np.ascontiguousarray(u16)
    return Tensor._host(_Base(None, arr), arr, dst_dt)


def _make_key_matcher(ignore_keys: Collection[str] | Callable[[str], bool] | None) -> Callable[[str], bool] | None:
    """Compile an optional ``ignore_keys`` collection (exact names or glob patterns) or predicate into a callable."""
    if ignore_keys is None:
        return None
    if callable(ignore_keys):
        return lambda name: bool(ignore_keys(name))
    if isinstance(ignore_keys, (str, bytes)) or not isinstance(ignore_keys, Collection):
        raise TypeError(
            "ignore_keys must be a collection of tensor names/patterns, a callable predicate, or None"
        )
    exact: set[str] = set()
    patterns: list[str] = []
    for item in ignore_keys:
        if not isinstance(item, str):
            raise TypeError(f"ignore_keys entries must be str, got {type(item).__name__}")
        if any(ch in item for ch in ("*", "?", "[")):
            patterns.append(item)
        else:
            exact.add(item)
    if not exact and not patterns:
        return None
    if not patterns:
        return lambda name: name in exact
    if not exact:
        return lambda name: any(fnmatch.fnmatchcase(name, pat) for pat in patterns)
    return lambda name: name in exact or any(fnmatch.fnmatchcase(name, pat) for pat in patterns)


def _validate_relative_shard_path(rel, idx_path: str, field: str) -> str:
    """Validate a relative shard path from ``model.safetensors.index.json`` without resolving symlinks."""
    if not isinstance(rel, str) or not rel or "\x00" in rel:
        raise FlatFileError(idx_path, field, f"invalid relative shard path {rel!r}")
    if os.path.isabs(rel) or rel.startswith(("/", "\\")) or Path(rel).is_absolute():
        raise FlatFileError(idx_path, field, f"absolute shard path is forbidden: {rel!r}")
    parts = Path(rel.replace("\\", "/")).parts
    if not parts or ".." in parts:
        raise FlatFileError(idx_path, field, f"path traversal in shard path is forbidden: {rel!r}")
    return rel


def _safetensors_shard_files(path) -> list[str]:
    """Resolve a safetensors file or Hugging Face checkpoint directory to its ordered list of shard file paths."""
    root = os.fspath(path)
    idx_path = os.path.join(root, "model.safetensors.index.json")
    single_path = os.path.join(root, "model.safetensors")
    if os.path.isfile(root):
        return [root]
    if os.path.isfile(idx_path):
        try:
            with open(idx_path, encoding="utf-8") as fh:
                idx = json.loads(fh.read())
        except (UnicodeDecodeError, ValueError) as exc:
            raise FlatFileError(idx_path, "index", f"not valid JSON ({exc})") from None
        if not isinstance(idx, dict):
            raise FlatFileError(idx_path, "index", f"a JSON object is required, got {type(idx).__name__}")
        wmap = idx.get("weight_map")
        if not isinstance(wmap, dict) or not wmap:
            raise FlatFileError(idx_path, "weight_map", "missing or empty weight_map")
        shards: list[str] = []
        seen: set[str] = set()
        for key, shard in wmap.items():
            if not isinstance(key, str) or not key:
                raise FlatFileError(idx_path, "weight_map", f"invalid tensor key {key!r}")
            rel = _validate_relative_shard_path(shard, idx_path, f"weight_map[{key!r}]")
            if rel not in seen:
                seen.add(rel)
                shards.append(os.path.join(root, rel))
        return shards
    if os.path.isfile(single_path):
        return [single_path]
    raise FileNotFoundError(f"no model.safetensors or model.safetensors.index.json in {root}")


def load_safetensors_dir(
    path,
    *,
    into=None,
    threads=8,
    strict_align=False,
    strict=True,
    allow_tied_aliases=None,
    cast_dtypes=False,
    ignore_keys: Collection[str] | Callable[[str], bool] | None = None,
):
    """Load a Hugging Face safetensors checkpoint directory (single ``model.safetensors`` or sharded
    ``model.safetensors.index.json``) with zero PyTorch / zero pickle.

    Returns ``{name: Tensor}`` (host read-only tensors when ``into is None``; otherwise copies into
    ``into[name]`` on device/host and returns ``into``). Raises ``FlatFileError`` on malformed files,
    missing keys, or (when ``strict=True``) unexpected keys.

    ``allow_tied_aliases`` maps ``{alias_name: canonical_name}`` (e.g. ``{"lm_head.weight":
    "model.embed_tokens.weight"}``): if an alias key is present in the checkpoint alongside its
    canonical weight, it is accepted if and only if its dtype, shape, and raw bytes are bit-equal to
    the canonical tensor; otherwise ``FlatFileError`` is raised.
    ``ignore_keys`` accepts an optional collection of tensor names / glob patterns (e.g.
    ``("lm_head.weight", "pooler.*")``) or a predicate ``Callable[[str], bool]``: matching keys are
    explicitly excluded (ignored under ``strict=True`` without triggering dtype or unexpected-key
    errors when ``into`` is provided, and omitted from the returned dict when ``into is None``).
    When ``cast_dtypes=True``, floating-point checkpoint tensors (e.g. ``F32``/``F16``) are rounded
    on host to match ``dst.dtype`` (e.g. ``BF16``) instead of raising a dtype mismatch error.
    """
    should_ignore = _make_key_matcher(ignore_keys)
    root = os.fspath(path)
    shard_files = _safetensors_shard_files(root)

    flats = [read(sf, threads=threads, strict_align=strict_align) for sf in shard_files]
    tensors = {}
    raw_views = {}
    for fl in flats:
        for name in fl.names:
            if name in tensors:
                raise FlatFileError(fl.path, name, "duplicate tensor across shards")
            tensors[name] = fl.array(name)
            b, end = fl._entries[name]["data_offsets"]
            raw_views[name] = fl._buffer[b:end]
    if into is None:
        if should_ignore is None:
            return tensors
        return {name: t for name, t in tensors.items() if not should_ignore(name)}
    missing = sorted(set(into) - set(tensors))
    if missing:
        raise FlatFileError(root, "names", f"missing expected tensor(s): {missing}")
    if strict:
        aliases = dict(allow_tied_aliases or ())
        unexpected = []
        for extra in sorted(set(tensors) - set(into)):
            if should_ignore is not None and should_ignore(extra):
                continue
            canon = aliases.get(extra)
            if canon is not None and canon in tensors:
                t_ext, t_can = tensors[extra], tensors[canon]
                if (t_ext.dtype is not t_can.dtype or t_ext.shape != t_can.shape
                        or not np.array_equal(raw_views[extra], raw_views[canon])):
                    raise FlatFileError(
                        root, extra,
                        f"tied alias {extra!r} is present in checkpoint but not bit-equal to {canon!r}",
                    )
                continue
            unexpected.append(extra)
        if unexpected:
            raise FlatFileError(root, "names", f"unexpected tensor(s) in checkpoint: {unexpected}")
    for name, dst in into.items():
        src = tensors[name]
        if src.shape != dst.shape:
            raise FlatFileError(root, name, f"got {src.dtype.name}{list(src.shape)}, expected {dst.dtype.name}{list(dst.shape)}")
        if src.dtype is not dst.dtype:
            if not cast_dtypes:
                raise FlatFileError(root, name, f"got {src.dtype.name}{list(src.shape)}, expected {dst.dtype.name}{list(dst.shape)}")
            converted = _cast_host_for_copy(src, dst.dtype)
            if converted is None:
                raise FlatFileError(root, name, f"cannot cast {src.dtype.name} to {dst.dtype.name}")
            src = converted
        dst.copy_(src)
    return into
