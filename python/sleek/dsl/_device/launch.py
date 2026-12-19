# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Launch-time arguments of exported emitted kernels, and the extent check before a launch.

The SM count is not compiled in: an emitted host takes ``max_active_clusters`` as a ``cutlass.Int32``
read when the kernel is launched ([ev:launch-sm-count]).  The compile records ``"mac": "launch"`` in its
metadata (``mac_entry``); callers append ``launch_args(entry)`` -- the device's SM count -- after the
tensor arguments.  ``check_extents`` refuses, before any launch, extents the plan's ``extents`` field
does not allow ([ev:extents]); a host that is not Python enforces the same rule from the manifest.
"""


def mac_entry(mod):
    """Manifest fields for an exported emitted module."""
    import cutlass
    out = {"mac": "launch"} if isinstance(getattr(mod, "MAX_ACTIVE_CLUSTERS", None), cutlass.Int32) else {}
    if hasattr(mod, "EXTENTS"):                          # check_extents reads them before launch
        out["extents"] = {d: list(v) for d, v in mod.EXTENTS.items()}
    if hasattr(mod, "FAMILY"):                           # map, row, reduction: how check_extents names a dim
        out["family"] = mod.FAMILY
    if getattr(mod, "RASTER", None) == "launch":         # the tile order is a launch argument
        out["raster"] = "launch"
    return out


class ExtentError(ValueError):
    """An extent the exported kernel does not support; raised before any launch."""


def extents_of(prog, given):
    """The program's dims (name -> extent) from the host shapes of the given tensors (cute or DLPack device tensors;
    shape order = the declared dims).  No device read."""
    dims = {}
    for t in getattr(prog, "tensors", ()):
        if t.role != "input" or t.name not in given or not getattr(t.spec, "dims", None):
            continue
        shape = tuple(int(x) for x in given[t.name].shape)
        if getattr(t.spec, "batch", None) is not None:       # batched rows: the host tensor is (L, rows[, cols])
            if dims.setdefault(t.spec.batch.name, shape[0]) != shape[0]:
                raise ExtentError(f"{t.spec.batch.name}: {t.name} has {shape[0]}, another input {dims[t.spec.batch.name]}")
            shape = shape[1:]
        pm = getattr(t.spec, "pair_mode", "")
        if pm == "expand" and len(shape) >= 2:
            if shape[1] % 2:
                raise ExtentError(f"{t.spec.dims[1].name}: paired input {t.name} has odd width {shape[1]}")
            shape = (shape[0], shape[1] // 2, *shape[2:])
        elif pm == "compact" and len(shape) >= 2:
            shape = (shape[0], shape[1] * 2, *shape[2:])
        for d, x in zip(t.spec.dims, shape):
            if dims.setdefault(d.name, x) != x:
                raise ExtentError(f"{d.name}: {t.name} has {x}, another input {dims[d.name]}")
        if getattr(t.spec, "seg", None) is not None and t.spec.seg[0] in given:      # W2: its segments are the rows
            rows = int(given[t.spec.seg[0]].shape[0]) - 1
            if dims.setdefault(t.spec.seg[2].name, rows) != rows:
                raise ExtentError(f"{t.spec.seg[2].name}: {t.spec.seg[0]} holds {rows + 1} offsets, another input has {dims[t.spec.seg[2].name]}")
    return dims


def check_extents(entry, dims):
    """Refuse extents the kernel was not built for, naming the dim and the constraint.
    ``entry``: the manifest entry beside the exported object (its "extents", from the module's
    EXTENTS); ``dims``: program dim name -> extent."""
    if "extents" not in entry:
        raise ExtentError("the entry has no extents: rebuild the object")
    gemm = entry.get("family", "gemm") == "gemm"
    for d, (g, mult, why, *equal) in entry["extents"].items():
        name = f"{d} (the GEMM's {g})" if gemm else d
        if d in dims and equal and dims[d] != equal[0]:      # a length compiled in; first: the stronger rule
            raise ExtentError(f"{name} = {dims[d]}, the object takes exactly {equal[0]}: {why}")
        if d in dims and dims[d] % mult:
            raise ExtentError(f"{name} = {dims[d]} is not a multiple of {mult}: {why}")


def _span(t):
    """The byte range [lo, hi) a tensor's elements lie in (the least range holding every element; empty when it has none)."""
    lo = int(t.data_ptr())
    shape, stride = tuple(int(x) for x in t.shape), tuple(int(x) for x in t.stride())
    if 0 in shape:
        return lo, lo
    itemsize = getattr(t.dtype, "itemsize", None)
    if itemsize is None:
        itemsize = t.element_size()
    return lo, lo + (sum((n - 1) * s for n, s in zip(shape, stride)) + 1) * int(itemsize)


def alias_refusal(manifest, tensors):
    """The manifest's `in_place` rule, as the AliasError's text; None when `tensors` obey it. For each declared
    pair (an output stored over an input) the two arguments must be one tensor -- the same address, shape, strides and dtype
    -- and the pair overlaps no other argument. Without a declared pair, nothing is checked here (outputs of an ordinary
    program are the caller's to keep apart: the manifest states no rule). Overlap is by byte ranges, so interleaved views
    that never touch each other are refused too."""
    pairs = manifest.get("in_place") or []
    if not pairs:
        return None
    kinds = {a["name"]: a["kind"] for a in manifest["arguments"]}
    data = {n: t for n, t in tensors.items() if kinds.get(n) in ("data", "scales", "scalar", "device_scalar")}
    for pr in pairs:
        o, i = pr["output"], pr["input"]
        to, ti = data[o], data[i]
        same = (int(to.data_ptr()), tuple(to.shape), tuple(to.stride()), to.dtype) == \
               (int(ti.data_ptr()), tuple(ti.shape), tuple(ti.stride()), ti.dtype)
        if not same:
            return (f"{o} is stored over {i} (in place: C = A . B + C), so they must be one tensor: the same address, shape, "
                    f"strides and dtype; got {o} at {int(to.data_ptr()):#x} {tuple(to.shape)} strides {tuple(to.stride())} and "
                    f"{i} at {int(ti.data_ptr()):#x} {tuple(ti.shape)} strides {tuple(ti.stride())}"
                    + (" (overlapping, but not the same tensor)" if _overlap(_span(to), _span(ti)) else ""))
        for n, t in data.items():
            if n in (o, i):
                continue
            if _overlap(_span(to), _span(t)):
                return (f"{o} (in place over {i}) overlaps argument {n}: an in-place output may share memory with its own "
                        f"input and with nothing else")
    return None


def _overlap(a, b):
    return a[0] < b[1] and b[0] < a[1]


def sm_count():
    """The SM count of the current context's device, from the driver (device 0 when no context is current)."""
    import cuda.bindings.driver as cu
    ok = cu.CUresult.CUDA_SUCCESS
    err, dev = cu.cuCtxGetDevice()
    if err != ok:
        (err,) = cu.cuInit(0)
        if err == ok:
            err, dev = cu.cuDeviceGet(0)
    if err == ok:
        err, n = cu.cuDeviceGetAttribute(cu.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev)
    if err != ok:
        raise RuntimeError(f"the SM count: {err}")
    return int(n)


def launch_args(entry, raster="N"):
    """The launch arguments after the tensors: the SM count, and for a raster chosen at launch the
    direction (``raster`` = "M" or "N" fastest)."""
    import cutlass
    out = []
    if entry.get("mac") == "launch":
        out.append(cutlass.Int32(sm_count()))
    if entry.get("raster") == "launch":
        out.append(cutlass.Int32(1 if raster == "M" else 0))
    return out
