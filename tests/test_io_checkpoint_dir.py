# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""`sleek.io.load_safetensors_dir`: a checkpoint directory as other tools write it (one `model.safetensors`, or shards
named by `model.safetensors.index.json`), headers not padded. Values arrive by name, bit for bit; missing, unexpected and
duplicate tensors raise `FlatFileError`; a tied alias is accepted only when it equals its weight bit for bit. Host only."""
import json
import struct

import numpy as np
import pytest

import sleek
from sleek import io

DT = {np.dtype(np.float32): "F32", np.dtype(np.uint16): "BF16", np.dtype(np.int32): "I32"}


def write_st(path, arrays):
    """A safetensors file with an unpadded header (as most writers produce): name -> NumPy array (uint16 = BF16)."""
    hdr, off, data = {}, 0, b""
    for name, a in arrays.items():
        b = np.ascontiguousarray(a).tobytes()
        hdr[name] = {"dtype": DT[a.dtype], "shape": list(a.shape), "data_offsets": [off, off + len(b)]}
        off += len(b)
        data += b
    h = json.dumps(hdr).encode()
    path.write_bytes(struct.pack("<Q", len(h)) + h + data)


def weights():
    rng = np.random.default_rng(3)
    return {
        "embed.weight": rng.integers(0, 1 << 16, size=(16, 8), dtype=np.uint16),
        "layer.0.w": rng.standard_normal((8, 8)).astype(np.float32),
        "layer.0.b": rng.standard_normal(8).astype(np.float32),
        "layer.1.w": rng.standard_normal((8, 8)).astype(np.float32),
        "steps": np.arange(5, dtype=np.int32),
    }


def raw(t):
    return t.numpy().view(np.uint8).tobytes()


def same_bits(got, want):
    assert set(got) == set(want)
    for name, a in want.items():
        assert raw(got[name]) == a.view(np.uint8).tobytes(), name


def test_one_file_reads_by_name(tmp_path):
    w = weights()
    write_st(tmp_path / "model.safetensors", w)
    got = io.load_safetensors_dir(tmp_path)
    same_bits(got, w)
    assert got["embed.weight"].dtype is sleek.bfloat16 and got["steps"].dtype is sleek.int32
    same_bits(io.load_safetensors_dir(tmp_path / "model.safetensors"), w)     # the file itself


def test_shards_named_by_the_index(tmp_path):
    w = weights()
    names = list(w)
    shards = {"model-00001-of-00002.safetensors": names[:2], "model-00002-of-00002.safetensors": names[2:]}
    for f, ns in shards.items():
        write_st(tmp_path / f, {n: w[n] for n in ns})
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(
        {"metadata": {}, "weight_map": {n: f for f, ns in shards.items() for n in ns}}))
    same_bits(io.load_safetensors_dir(tmp_path), w)


def test_into_installs_and_checks_names(tmp_path):
    w = weights()
    write_st(tmp_path / "model.safetensors", w)
    into = {n: sleek.zeros(a.shape, dtype={"F32": sleek.float32, "BF16": sleek.bfloat16, "I32": sleek.int32}[DT[a.dtype]])
            for n, a in w.items()}
    assert io.load_safetensors_dir(tmp_path, into=into) is into
    same_bits(into, w)
    with pytest.raises(io.FlatFileError, match=r"missing expected tensor\(s\): \['extra'\]"):
        io.load_safetensors_dir(tmp_path, into={**into, "extra": sleek.zeros(1)})
    fewer = {n: t for n, t in into.items() if n != "steps"}
    with pytest.raises(io.FlatFileError, match=r"unexpected tensor\(s\) in checkpoint: \['steps'\]"):
        io.load_safetensors_dir(tmp_path, into=fewer)
    assert io.load_safetensors_dir(tmp_path, into=fewer, strict=False) is fewer
    wrong = dict(into, steps=sleek.zeros(5, dtype=sleek.int64))
    with pytest.raises(io.FlatFileError, match="got int32\\[5\\], expected int64\\[5\\]"):
        io.load_safetensors_dir(tmp_path, into=wrong)


def test_a_tied_alias_must_equal_its_weight(tmp_path):
    w = weights()
    into = {n: sleek.zeros(a.shape, dtype=sleek.float32 if a.dtype == np.float32 else
                           (sleek.bfloat16 if a.dtype == np.uint16 else sleek.int32)) for n, a in w.items()}
    tie = {"head.weight": "embed.weight"}
    write_st(tmp_path / "model.safetensors", dict(w, **{"head.weight": w["embed.weight"].copy()}))
    io.load_safetensors_dir(tmp_path, into=into, allow_tied_aliases=tie)
    same_bits(into, w)
    other = w["embed.weight"].copy()
    other[3, 5] ^= 1                                       # one bit apart
    write_st(tmp_path / "model.safetensors", dict(w, **{"head.weight": other}))
    with pytest.raises(io.FlatFileError, match="tied alias 'head.weight' .* not bit-equal to 'embed.weight'"):
        io.load_safetensors_dir(tmp_path, into=into, allow_tied_aliases=tie)
    with pytest.raises(io.FlatFileError, match=r"unexpected tensor\(s\) in checkpoint: \['head.weight'\]"):
        io.load_safetensors_dir(tmp_path, into=into)


def test_a_name_in_two_shards_and_a_missing_directory(tmp_path):
    w = weights()
    write_st(tmp_path / "a.safetensors", {"layer.0.w": w["layer.0.w"]})
    write_st(tmp_path / "b.safetensors", {"layer.0.w": w["layer.0.w"]})
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(
        {"weight_map": {"layer.0.w": "a.safetensors", "x": "b.safetensors"}}))
    with pytest.raises(io.FlatFileError, match="duplicate tensor across shards"):
        io.load_safetensors_dir(tmp_path)
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {}}))
    with pytest.raises(io.FlatFileError, match="missing or empty weight_map"):
        io.load_safetensors_dir(tmp_path)
    with pytest.raises(FileNotFoundError, match="no model.safetensors"):
        io.load_safetensors_dir(tmp_path / "nothing")
