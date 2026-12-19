# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""`sleek.arena`: layouts, arenas built on `meta` then on a device, and a toy model: two layers, FP16 values and FP64
accumulators, a 3-D weight and a 2-D bias, saved and loaded through `sleek.io`.

CPU only, except `test_toy_model_on_the_device` (skipped without a visible CUDA device)."""
import hashlib
import os
from pathlib import Path

import numpy as np
import pytest

import sleek
from sleek import io as sio
from sleek.arena import Arena, Layout, Region

# ---------------------------------------------------------------------------------------------------------- the toy model
TOY_GROUPS = [("weights", [("layer0.w", (24, 40)), ("layer1.w", (40, 3, 8))]),
              ("biases", [("layer0.b", (40,)), ("layer1.b", (3, 8))])]
TOY_ROLES = {"value": sleek.float16, "accum": sleek.float64}
TOY_ALIGN = 16


def toy_layout():
    return Layout(TOY_GROUPS, align=TOY_ALIGN)


def toy_fill(arena, seed):
    """Deterministic values in every region of every role (host arenas); padding is left as it is (zero)."""
    rng = np.random.default_rng(seed)
    for role, dt in arena.roles.items():
        for r in arena.layout.regions:
            v = rng.standard_normal(r.shape)
            arena.view(role, r.name).numpy()[...] = v.astype(np.float16 if dt == sleek.float16 else np.float64)


def toy_forward(arena, x):
    """The toy model: relu(x @ W0 + b0) @ W1 + b1, from the FP16 values (FP32 maths on the host)."""
    v = {r.name: arena.view("value", r.name).numpy().astype(np.float32) for r in arena.layout.regions}
    h = np.maximum(x @ v["layer0.w"] + v["layer0.b"], 0)
    return h @ v["layer1.w"].reshape(40, 24) + v["layer1.b"].reshape(24)


def toy_save(arena, path):
    """Arena order: the roles in their allocation order, each role's whole storage."""
    return sio.save(path, {role: arena.storage(role) for role in arena.roles}, {"model": "toy-2-layer"})


def toy_expect(layout):
    return {role: (dt, (layout.total,)) for role, dt in TOY_ROLES.items()}


def toy_load(layout, path, device="cpu"):
    flat = sio.read(path, toy_expect(layout))
    arena = Arena(layout, TOY_ROLES, device)
    for role in TOY_ROLES:
        arena.storage(role).copy_(flat.array(role))
    return arena, flat


def raw(t):
    return (t.cpu() if t.is_cuda else t).numpy().tobytes()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def test_toy_layout_and_meta_arena_have_no_memory():
    lay = toy_layout()
    assert [(r.name, r.offset, r.extent, r.group) for r in lay.regions] == [
        ("layer0.w", 0, 960, "weights"), ("layer1.w", 960, 960, "weights"),
        ("layer0.b", 1920, 48, "biases"), ("layer1.b", 1968, 32, "biases")]
    assert lay.total == 2000 and lay.span("weights") == (0, 1920) and lay.span("biases") == (1920, 2000)
    meta = Arena(lay, TOY_ROLES)  # phase 1: shapes, dtypes and offsets only
    meta.validate()
    assert meta.device == "meta" and meta.storage("value").data_ptr() == 0
    assert meta.view("accum", "layer1.b").data_ptr() == 1968 * 8  # an offset from 0, no memory
    assert meta.view("value", "layer1.w").shape == (40, 3, 8)


def test_toy_model_roundtrips_bitwise(tmp_path):
    lay = toy_layout()
    meta = Arena(lay, TOY_ROLES)
    meta.validate()
    src = Arena(meta.layout, meta.roles, "cpu")  # phase 2: the same constructor, the same offsets
    src.validate()
    toy_fill(src, seed=3)
    x = np.random.default_rng(4).standard_normal((5, 24)).astype(np.float32)
    path = tmp_path / "toy.safetensors"
    nbytes = toy_save(src, path)
    assert nbytes == os.path.getsize(path)
    dst, flat = toy_load(lay, path)
    dst.validate()
    assert flat.names == ("value", "accum") and flat.metadata == {"model": "toy-2-layer"}
    for role in TOY_ROLES:
        assert raw(dst.storage(role)) == raw(src.storage(role))  # every byte, padding included
        for r in lay.regions:
            assert raw(dst.view(role, r.name)) == raw(src.view(role, r.name))
    assert toy_forward(dst, x).tobytes() == toy_forward(src, x).tobytes()
    again = tmp_path / "again.safetensors"
    toy_save(dst, again)
    assert sha(again) == sha(path)  # the whole file, header included


def test_toy_padding_stays_zero_through_the_round_trip(tmp_path):
    lay = toy_layout()
    src = Arena(lay, TOY_ROLES, "cpu")
    toy_fill(src, seed=5)
    toy_save(src, tmp_path / "toy.safetensors")
    dst, _ = toy_load(lay, tmp_path / "toy.safetensors")
    for role in TOY_ROLES:
        a = dst.storage(role).numpy()
        for r in lay.regions:
            assert not a[r.offset + r.numel:r.offset + r.extent].any(), (role, r.name)


@pytest.mark.parametrize("damage, field", [
    ("truncate", "file size"),
    ("dtype", "value.dtype"),
    ("shape", "accum.shape"),
])
def test_toy_checkpoint_damage_raises_naming_the_field(tmp_path, damage, field):
    lay = toy_layout()
    src = Arena(lay, TOY_ROLES, "cpu")
    toy_fill(src, seed=6)
    path = tmp_path / "toy.safetensors"
    if damage == "truncate":
        toy_save(src, path)
        with open(path, "r+b") as f:
            f.truncate(os.path.getsize(path) - 3)
    elif damage == "dtype":  # a file whose `value` is FP32: the toy expects FP16
        sio.save(path, {"value": sleek.zeros(lay.total, dtype=sleek.float32), "accum": src.storage("accum")})
    else:  # a file from another layout
        sio.save(path, {"value": src.storage("value"), "accum": sleek.zeros(lay.total + 16, dtype=sleek.float64)})
    with pytest.raises(sio.FlatFileError, match=field) as e:
        toy_load(lay, path)
    assert e.value.field == field


def _cuda():
    return os.environ.get("CUDA_VISIBLE_DEVICES") != "" and sleek.cuda.is_available()


@pytest.mark.gpu
@pytest.mark.skipif(not _cuda(), reason="needs a CUDA device")
def test_toy_model_on_the_device(tmp_path):
    lay = toy_layout()
    src = Arena(lay, TOY_ROLES, "cpu")
    toy_fill(src, seed=7)
    path = tmp_path / "toy.safetensors"
    toy_save(src, path)
    dev, _ = toy_load(lay, path, device="cuda")
    dev.validate()
    assert dev.storage("value").is_cuda and dev.view("accum", "layer1.w").is_cuda
    for role in TOY_ROLES:
        assert raw(dev.storage(role)) == raw(src.storage(role))
    toy_save(dev, tmp_path / "from-device.safetensors")  # the device arena saved again: the same file
    assert sha(tmp_path / "from-device.safetensors") == sha(path)


# ---------------------------------------------------------------------------------------------------------------- Layout
def test_layout_pads_each_region_and_keeps_groups_contiguous():
    lay = Layout([("a", [("x", (3, 5)), ("y", (8,))]), ("b", [("z", (1,))]), ("empty", [])], align=8)
    assert [(r.offset, r.extent) for r in lay.regions] == [(0, 16), (16, 8), (24, 8)]
    assert lay.total == 32 and lay.align == 8
    assert lay.span("a") == (0, 24) and lay.span("b") == (24, 32) and lay.span("empty") == (32, 32)
    assert [r.name for r in lay.groups["a"]] == ["x", "y"] and lay.groups["empty"] == ()
    assert list(lay.groups) == ["a", "b", "empty"]
    x = lay.region("x")
    assert x == Region("x", (3, 5), 0, 16, "a") and x.numel == 15 and x.padding == 1
    assert lay.region("y").padding == 0


def test_aliases_resolve_to_the_very_region():
    lay = Layout([("g", [("e", (4, 8)), ("n", (8,))])], aliases={"head": "e"})
    assert dict(lay.aliases) == {"head": "e"} and lay.aliases == {"head": "e"}
    assert lay.region("head") is lay.region("e")
    assert [r.name for r in lay.regions] == ["e", "n"]  # an alias is not a region


def test_unknown_region_and_group_raise_key_error():
    lay = Layout([("g", [("e", (4,))])])
    with pytest.raises(KeyError, match="unknown region 'nope'"):
        lay.region("nope")
    with pytest.raises(KeyError, match="unknown group 'h'"):
        lay.span("h")


def test_a_layout_is_immutable():
    lay = Layout([("g", [("e", (4,))])])
    with pytest.raises(AttributeError):
        lay.total = 3
    with pytest.raises(TypeError):
        lay.aliases["x"] = "e"
    with pytest.raises(TypeError):
        lay.groups["h"] = ()


@pytest.mark.parametrize("align", [0, 4, 12, -8, True, 64.0, "64"])
def test_align_must_be_a_positive_multiple_of_8(align):
    with pytest.raises(ValueError, match="multiple of 8"):
        Layout([("g", [("e", (4,))])], align=align)


@pytest.mark.parametrize("groups, match", [
    ("g", "sequence"),
    ([("g",)], "a group must be"),
    ([("", [("e", (4,))])], "group name"),
    ([("g", [("e", (4,))]), ("g", [("f", (4,))])], "twice"),
    ([("g", "e")], "regions must be"),
    ([("g", [("e",)])], "a region must be"),
    ([("g", [("", (4,))])], "region name"),
    ([("g", [("e", (4,)), ("e", (4,))])], "twice"),
    ([("g", [("e", (4,))]), ("h", [("e", (4,))])], "twice"),
    ([("g", [("e", (0,))])], "positive ints"),
    ([("g", [("e", (-1, 2))])], "positive ints"),
    ([("g", [("e", (True,))])], "positive ints"),
    ([("g", [("e", (2.0,))])], "positive ints"),
    ([("g", [("e", 4)])], "positive ints"),
])
def test_malformed_groups_are_refused(groups, match):
    with pytest.raises(ValueError, match=match):
        Layout(groups)


@pytest.mark.parametrize("aliases, match", [
    ({"e": "e"}, "new non-empty name"),
    ({"": "e"}, "new non-empty name"),
    ({"head": "nope"}, "not a region"),
    ({"head": "tail", "tail": "e"}, "not a region"),
])
def test_malformed_aliases_are_refused(aliases, match):
    with pytest.raises(ValueError, match=match):
        Layout([("g", [("e", (4,))])], aliases=aliases)


# ----------------------------------------------------------------------------------------------------------------- Arena
LAY = Layout([("m", [("w", (5, 16)), ("u", (16, 3))]), ("n", [("g", (5,))])], align=64, aliases={"t": "w"})
ROLES = {"hi": sleek.float32, "lo": sleek.bfloat16}


def test_cpu_arena_views_are_slices_of_one_zeroed_storage_per_role():
    a = Arena(LAY, ROLES, "cpu")
    a.validate()
    assert list(a.roles) == ["hi", "lo"] and a.device == "cpu"
    for role, dt in ROLES.items():
        s = a.storage(role)
        assert s.dtype == dt and s.shape == (LAY.total,) and not s.numpy().any()
        for r in LAY.regions:
            v = a.view(role, r.name)
            assert v.shape == r.shape and v.data_ptr() == s.data_ptr() + r.offset * dt.itemsize
        assert a.view(role, "t") is a.view(role, "w") and a.views(role)["t"] is a.views(role)["w"]
        assert set(a.views(role)) == {"w", "u", "g", "t"}
    a.view("hi", "u").numpy()[...] = 1.0
    hi = a.storage("hi").numpy()
    u = LAY.region("u")
    assert hi[u.offset:u.offset + u.numel].all() and hi.sum() == u.numel  # nothing outside its region
    a.view("hi", "t").numpy()[0, 0] = 7.0  # through the alias, seen by the region
    assert a.view("hi", "w").numpy()[0, 0] == 7.0


def test_the_meta_and_device_arenas_share_the_layout_offsets():
    meta, cpu = Arena(LAY, ROLES), Arena(LAY, ROLES, "cpu")
    for role in ROLES:
        for name in ("w", "u", "g", "t"):
            m, c = meta.view(role, name), cpu.view(role, name)
            assert (m.shape, m.dtype) == (c.shape, c.dtype)
            assert m.data_ptr() - meta.storage(role).data_ptr() == c.data_ptr() - cpu.storage(role).data_ptr()


def test_unknown_role_or_region_raise_key_error():
    a = Arena(LAY, ROLES)
    with pytest.raises(KeyError, match="unknown role 'x'"):
        a.storage("x")
    with pytest.raises(KeyError, match="unknown role 'x'"):
        a.views("x")
    with pytest.raises(KeyError, match="unknown region 'q'"):
        a.view("hi", "q")


@pytest.mark.parametrize("roles, match", [
    ({}, "non-empty mapping"),
    ([("hi", sleek.float32)], "non-empty mapping"),
    ({"": sleek.float32}, "role name"),
    ({"hi": "float32"}, "sleek dtype"),
    ({"b": sleek.uint8}, "role 'b'.*multiple of 16"),
])
def test_roles_are_checked(roles, match):
    lay = Layout([("g", [("e", (4,))])], align=8)
    with pytest.raises(ValueError, match=match):
        Arena(lay, roles)


def test_a_role_is_refused_when_its_regions_could_not_start_16_byte_aligned():
    Arena(Layout([("g", [("e", (4,))])], align=8), {"h": sleek.float16})  # 16 bytes: fine
    with pytest.raises(ValueError, match="role 'q'"):
        Arena(Layout([("g", [("e", (4,))])], align=8), {"h": sleek.float16, "q": sleek.float8_e4m3fn})
    Arena(Layout([("g", [("e", (4,))])], align=16), {"q": sleek.float8_e4m3fn})


def test_the_arena_needs_a_layout_and_a_known_device():
    with pytest.raises(TypeError, match="Layout"):
        Arena([("g", [("e", (4,))])], ROLES)
    with pytest.raises(ValueError, match="unknown device"):
        Arena(LAY, ROLES, "tpu")


@pytest.mark.parametrize("device", ["meta", "cpu"])
@pytest.mark.parametrize("mutation, match", [
    ("clone", "hi:w view is not the intended arena region"),
    ("dtype", "lo:u view is not the intended arena region"),
    ("stride", "hi:g view is not the intended arena region"),
    ("alias", "lo:t must alias w"),
    ("extra", "hi: views do not match"),
    ("missing", "lo:g view is not the intended arena region"),
    ("storage", "hi: expected contiguous 1-D float32"),
])
def test_validate_catches_every_broken_view_and_storage(device, mutation, match):
    a = Arena(LAY, ROLES, device)
    a.validate()
    if mutation == "clone":
        if device == "meta":
            a.views("hi")["w"] = a.storage("hi")[64:144].view(5, 16)  # another place
        else:
            a.views("hi")["w"] = a.view("hi", "w").clone()
    elif mutation == "dtype":
        a.views("lo")["u"] = a.view("lo", "u").view(sleek.int16)
    elif mutation == "stride":
        v = a.view("hi", "g")
        a.views("hi")["g"] = v.as_strided(v.shape, (2,))  # the padded extent holds it with stride two
    elif mutation == "alias":
        a.views("lo")["t"] = a.storage("lo")[0:80].view(5, 16)  # the same place, but not the same object
    elif mutation == "extra":
        a.views("hi")["z"] = a.view("hi", "g")
    elif mutation == "missing":
        del a.views("lo")["g"]
    else:
        a._storage["hi"] = a.storage("hi")[:-8]
    with pytest.raises(ValueError, match=match):
        a.validate()
