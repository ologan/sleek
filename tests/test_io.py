# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""`sleek.io` on the host: `save`'s bytes, `read` / `Flat` / `FlatFileError`, and the validated header every reader
shares (`read_header`). CPU only: `load`, the device loader, is tested in test_io_load.py."""
import json
import os
import struct
from pathlib import Path

import numpy as np
import pytest

import sleek
from sleek import io as sio


def tensors():
    """FP32, BF16 (raw bits: a quiet NaN with a payload, -0, a subnormal, ones), an empty INT32, FP16 2-D."""
    bf = np.array([0x7FC1, 0x8000, 0x0001, 0x3F80, 0xFF80], dtype=np.uint16)
    return {"a": sleek.from_numpy(np.arange(10, dtype=np.float32)),
            "b": sleek.from_numpy(bf).view(sleek.bfloat16),
            "e": sleek.from_numpy(np.zeros(0, dtype=np.int32)),
            "c": sleek.from_numpy(np.arange(6, dtype=np.float16).reshape(2, 3))}


def write(tmp_path, name="f.safetensors", metadata=None):
    p = tmp_path / name
    sio.save(p, tensors(), metadata)
    return p


def raw_file(path, header, data=b"", pad=True):
    """A flat file with exactly this header (an object, or bytes) and data."""
    hdr = header if isinstance(header, bytes) else json.dumps(header, separators=(",", ":")).encode()
    if pad:
        hdr += b" " * ((-(8 + len(hdr))) % 4096)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr)) + hdr + data)
    return path


def header_of(path):
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        hdr = json.loads(f.read(n))
        return hdr, f.read()


@pytest.mark.gpu
def test_save_writes_the_flat_layout_byte_for_byte(tmp_path):
    p = write(tmp_path, metadata={"format": "x-v1"})
    data = Path(p).read_bytes()
    (n,) = struct.unpack("<Q", data[:8])
    assert (8 + n) % 4096 == 0 and len(data) == 8 + n + 40 + 10 + 0 + 12
    want = (b'{"a":{"dtype":"F32","shape":[10],"data_offsets":[0,40]},'
            b'"b":{"dtype":"BF16","shape":[5],"data_offsets":[40,50]},'
            b'"e":{"dtype":"I32","shape":[0],"data_offsets":[50,50]},'
            b'"c":{"dtype":"F16","shape":[2,3],"data_offsets":[50,62]},'
            b'"__metadata__":{"format":"x-v1"}}')
    assert data[8:8 + n] == want + b" " * (n - len(want))
    t = tensors()
    assert data[8 + n:] == b"".join(t[k].numpy().tobytes() for k in "abec")


def test_read_returns_read_only_host_arrays_matched_by_name(tmp_path):
    p = write(tmp_path, metadata={"k": "v"})
    expect = {"c": (sleek.float16, (2, 3)), "a": (sleek.float32, (10,)), "e": (sleek.int32, (0,)),
              "b": (sleek.bfloat16, (5,))}  # any order: matched by name
    f = sio.read(p, expect)
    assert isinstance(f, sio.Flat) and f.names == ("a", "b", "e", "c") and f.metadata == {"k": "v"}
    t = tensors()
    for name in f.names:
        x = f.array(name)
        assert x.device == "cpu" and x.dtype == t[name].dtype and x.shape == t[name].shape
        assert x.numpy().tobytes() == t[name].numpy().tobytes()  # BF16 NaN payload, -0, subnormal: the raw bits
        assert not x.numpy().flags.writeable
    with pytest.raises(ValueError, match="read-only"):
        f.array("a").numpy()[0] = 1
    with pytest.raises(ValueError, match="read-only"):
        f.array("a").copy_(sleek.from_numpy(np.ones(10, dtype=np.float32)))
    with pytest.raises(KeyError, match="'z' is not in"):
        f.array("z")


def test_read_without_expect_still_validates_the_header(tmp_path):
    p = write(tmp_path)
    assert sio.read(p).names == ("a", "b", "e", "c")
    with open(p, "r+b") as f:
        f.truncate(os.path.getsize(p) - 1)
    with pytest.raises(sio.FlatFileError, match="file size: truncated") as e:
        sio.read(p)
    assert e.value.field == "file size" and e.value.path == str(p)


def test_read_in_many_pieces_on_several_threads(tmp_path, monkeypatch):
    p = tmp_path / "big.safetensors"
    big = np.random.default_rng(0).integers(0, 2**31, 25_000, dtype=np.int64).astype(np.float32)
    sio.save(p, {"x": sleek.from_numpy(big), "y": sleek.from_numpy(big[::-1].copy())})
    monkeypatch.setattr(sio, "_CHUNK", 4096 + 17)  # 25 pieces
    for threads in (1, 3, 8):
        f = sio.read(p, threads=threads)
        assert f.array("x").numpy().tobytes() == big.tobytes()
        assert f.array("y").numpy().tobytes() == big[::-1].tobytes()


@pytest.mark.parametrize("threads", [0, -1, 2.0, True])
def test_threads_must_be_a_positive_int(tmp_path, threads):
    with pytest.raises(ValueError, match="threads"):
        sio.read(write(tmp_path), threads=threads)


def _entry(dtype="F32", shape=(2,), offs=(0, 8)):
    return {"dtype": dtype, "shape": list(shape), "data_offsets": list(offs)}


@pytest.mark.parametrize("header, data, field, match", [
    ({"x": _entry()}, b"\0" * 9, "file size", "1 bytes after the end of 'x'"),
    ({"x": _entry(), "y": _entry(offs=(8, 16))}, b"\0" * 12, "file size", "truncated.*'y'.*4 bytes missing"),
    ({}, b"\0", "file size", "after the end of the header"),
    ({"x": _entry(dtype="F17")}, b"\0" * 8, "x.dtype", "not one of"),
    ({"x": _entry(shape=(-2,))}, b"\0" * 8, "x.shape", "non-negative"),
    ({"x": {"dtype": "F32", "shape": [True], "data_offsets": [0, 4]}}, b"\0" * 4, "x.shape", "non-negative"),
    ({"x": {"dtype": "F32", "shape": "2", "data_offsets": [0, 8]}}, b"\0" * 8, "x.shape", "non-negative"),
    ({"x": _entry(offs=(0, 4))}, b"\0" * 4, "x.data_offsets", "spans 4 bytes; F32\\[2\\] has 8"),
    ({"x": _entry(offs=(8, 0))}, b"", "x.data_offsets", "0 <= begin <= end"),
    ({"x": _entry(offs=(0, 8.0))}, b"\0" * 8, "x.data_offsets", "0 <= begin <= end"),
    ({"x": _entry(offs=(0, 8, 9))}, b"\0" * 8, "x.data_offsets", "0 <= begin <= end"),
    ({"x": _entry(offs=(4, 12))}, b"\0" * 12, "x.data_offsets", "gap after the data start"),
    ({"x": _entry(), "y": _entry(offs=(12, 20))}, b"\0" * 20, "y.data_offsets", "gap after 'x'"),
    ({"x": _entry(), "y": _entry(offs=(4, 12))}, b"\0" * 12, "y.data_offsets", "overlaps 'x'"),
    ({"x": {"dtype": "F32", "shape": [2]}}, b"", "x", "must hold exactly"),
    ({"x": dict(_entry(), crc=1)}, b"\0" * 8, "x", "must hold exactly"),
    ({"x": [1]}, b"", "x", "must hold exactly"),
    ({"": _entry()}, b"\0" * 8, "header", "name is empty"),
    ({"x": _entry(), "__metadata__": {"a": 1}}, b"\0" * 8, "__metadata__", "strings"),
    ({"x": _entry(), "__metadata__": ["a"]}, b"\0" * 8, "__metadata__", "strings"),
    ([1, 2], b"", "header", "JSON object"),
    (b'{"x": ', b"", "header", "not JSON"),
    (b'{"x": {}, "x": {}}', b"", "header", "'x' appears twice"),
    (b'{"x": {"dtype": "F32", "dtype": "F32", "shape": [0], "data_offsets": [0, 0]}}', b"", "header", "'dtype' appears twice"),
    (b'{"\xff": 1}', b"", "header", "not UTF-8"),
])
def test_a_malformed_header_raises_naming_the_field(tmp_path, header, data, field, match):
    p = raw_file(tmp_path / "bad.safetensors", header, data)
    for reader in (sio.read, sio.read_header):
        with pytest.raises(sio.FlatFileError, match=match) as e:
            reader(p)
        assert e.value.field == field and f"{p}: {field}: " in str(e.value)


@pytest.mark.parametrize("content, match", [
    (b"", "0 bytes"),
    (b"\1\0\0", "3 bytes"),
    (struct.pack("<Q", 1) + b"{", "1 bytes: must be 2"),
    (struct.pack("<Q", 5000) + b"{}", "5000 bytes: must be 2 to .* within the file's 10 bytes"),
    (struct.pack("<Q", (100 << 20) + 1) + b"{}", "must be 2 to 104857600"),
])
def test_the_header_length_is_checked_before_anything_is_read(tmp_path, content, match):
    p = tmp_path / "short.safetensors"
    p.write_bytes(content)
    with pytest.raises(sio.FlatFileError, match=match) as e:
        sio.read(p)
    assert e.value.field == "header length"


def test_the_data_must_start_at_a_multiple_of_4096(tmp_path):
    p = raw_file(tmp_path / "unpadded.safetensors", {"x": _entry()}, b"\0" * 8, pad=False)
    with pytest.raises(sio.FlatFileError, match="data start: the data begins at byte") as e:
        sio.read(p)
    assert e.value.field == "data start"


def test_every_truncation_of_a_saved_file_raises_naming_a_field(tmp_path):
    p = write(tmp_path)
    good = p.read_bytes()
    q = tmp_path / "cut.safetensors"
    for size in list(range(0, 64)) + list(range(4090, len(good))):
        q.write_bytes(good[:size])
        with pytest.raises(sio.FlatFileError) as e:
            sio.read(q)
        assert e.value.field in ("header length", "header", "file size"), (size, e.value)


@pytest.mark.parametrize("expect, field, match", [
    ({"a": (sleek.float32, (10,))}, "names", "unexpected \\['b', 'c', 'e'\\]"),
    ({"a": (sleek.float32, (10,)), "b": (sleek.bfloat16, (5,)), "e": (sleek.int32, (0,)),
      "c": (sleek.float16, (2, 3)), "z": (sleek.float32, (1,))}, "names", "missing \\['z'\\]"),
    ({"a": (sleek.float32, (10,)), "b": (sleek.uint16, (5,)), "e": (sleek.int32, (0,)),
      "c": (sleek.float16, (2, 3))}, "b.dtype", "BF16, expected uint16"),
    ({"a": (sleek.float32, (10,)), "b": (sleek.bfloat16, (5,)), "e": (sleek.int32, (0,)),
      "c": (sleek.float16, (3, 2))}, "c.shape", "\\[2, 3\\], expected \\[3, 2\\]"),
])
def test_expect_must_match_exactly(tmp_path, expect, field, match):
    with pytest.raises(sio.FlatFileError, match=match) as e:
        sio.read(write(tmp_path), expect)
    assert e.value.field == field


def test_read_header_returns_the_validated_header(tmp_path):
    p = write(tmp_path, metadata={"k": "v"})
    entries, meta, start = sio.read_header(p)
    assert list(entries) == ["a", "b", "e", "c"] and meta == {"k": "v"} and start == 4096
    assert entries["c"] == {"dtype": "F16", "shape": [2, 3], "data_offsets": [50, 62]}


def test_a_file_written_by_another_tool_reads_by_name(tmp_path):
    """Arrays in another order, a larger header and other metadata (as a converter from another format writes them) read the same."""
    t = tensors()
    order, off, hdr, data = ["c", "e", "a", "b"], 0, {}, b""
    for k in order:
        raw = t[k].numpy().tobytes()
        hdr[k] = {"dtype": {"a": "F32", "b": "BF16", "e": "I32", "c": "F16"}[k], "shape": list(t[k].shape),
                  "data_offsets": [off, off + len(raw)]}
        off, data = off + len(raw), data + raw
    hdr["__metadata__"] = {"format": "other-v1", "note": "x" * 5000}
    p = raw_file(tmp_path / "other.safetensors", hdr, data)
    f = sio.read(p, {k: (t[k].dtype, t[k].shape) for k in "abec"})
    assert f.names == tuple(order) and sio.read_header(p)[2] == 8192
    assert all(f.array(k).numpy().tobytes() == t[k].numpy().tobytes() for k in "abec")
