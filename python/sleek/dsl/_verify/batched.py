# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""The check of a batched program, image by image.

The interpreter is 2-D: a batched program is checked against its one-image twin (the catalog's ``twin(name)``: the same
program without the batch dim and without the symmetric schedule) on every image of a small batch.  The kernel and its
sibling run once, batched, on the stacked operands; image ``i`` of the output is compared with the interpreter's result on
image ``i``.  With the symmetric schedule the interpreter's lower triangle of tiles (the diagonal included) is mirrored
across the diagonal, tile by tile, as the kernel stores it: exact mode (when it applies) compares every output byte of the
mirrored result; bound mode compares the computed triangle with the float64 bound; and the stored matrix must equal
its own transpose tile by tile (the mirror is written, not computed again).  Run-time scalars take values at each shape
(the batch shares them).
"""
import json
import os

import numpy as np

# (L, m, n, k): n = m for the symmetric schedule; tails (200 is not a tile multiple) for a program whose extents allow them,
# L = 1, odd batches
SHAPES = [(3, 256, 256, 256), (2, 200, 200, 96), (5, 384, 384, 160), (1, 128, 128, 128), (4, 640, 640, 224)]
WHOLE_TILES = [(3, 256, 256, 256), (2, 256, 256, 96), (5, 384, 384, 160), (1, 128, 128, 128), (4, 640, 640, 224)]


def shapes_of(entry_extents):
    """The shapes a program is checked at: with partial tiles unless its extents ask for whole tiles in M."""
    return SHAPES if entry_extents["M"][1] == 1 else WHOLE_TILES
SCALARS = [(2.0, -4.7), (0.5, 1.0), (1.0, 0.0), (-3.25, 0.125), (1.5, 2.0)]


def twin_of(cat, name):
    f = getattr(cat, "twin", None)
    if f is None:
        raise RuntimeError(f"the catalog has no twin(name): a batched program is checked on its one-image twin")
    return f(name)


def describe(prog, name, cat, shapes=None):
    """``shapes``: [(L, m, n, k), ...] in place of SHAPES."""
    from .._core.plan.core import make_plan
    from .._oracle.interp import exact_reproducible, plan_order
    ok, why = exact_reproducible(prog, plan_order(make_plan(prog)))         # the epilogue's contraction
    sym = bool(prog.graph.symmetric) or ("tile_domain" in prog.graph.pins)
    sh = (", ".join(f"L{L} {m}x{n}x{k}" for L, m, n, k in shapes) if shapes is not None else
          ", ".join(f"L{L} {m}x{n}x{k}" for L, m, n, k in SHAPES) + " (whole tiles where the extents ask: M = 256 for 200)")
    parts = ["interpreter on the one-image twin, every image: exact mode on the sibling's accumulator, every output "
             "byte" + (" (at the shapes the sibling's own rule admits)" if shapes is not None else "") if ok else
             f"interpreter, exact mode not applicable ({why})",
             "bound mode: every output within the float64 bound"]
    if sym:
        parts.append("symmetric schedule: the lower triangle of tiles computed and mirrored, the stored matrix equal "
                     "to its own transpose tile by tile")
    return "; ".join(parts) + f" (at {sh})"


def _mirror(x, t):
    """The matrix whose lower triangle of t x t tiles (diagonal included) is ``x``'s and whose upper tiles are the
    transposes of the lower ones."""
    y = x.copy()
    m, n = x.shape
    for r in range(0, m, t):
        for c in range(r + t, n, t):
            blk = x[c:c + t, r:r + t]
            y[r:r + t, c:c + t] = blk.T[:min(t, m - r), :min(t, n - c)]
    return y


def _stack(prog, per_image, L):
    """Device Sleek CUDA tensors of a batched program's inputs from per-image (rows, cols, 1) tensors and flat scales."""
    from .._device.manifest import program_abi
    from . import _cuda as C
    out = {}
    for g in program_abi(prog).args:
        if g.role != "input" or g.kind == "scalar":
            continue
        xs = [d[g.name] for d in per_image]
        if g.kind == "scale":
            arrs = [C.to_np(x) for x in xs]
            out[g.name] = C.from_np(np.concatenate(arrs, axis=0), "uint8")
            continue
        dtn = g.dtype.name
        raw_bf = dtn in ("bfloat16", "bf16")
        ims_np = [C.to_np(x, raw_bf16_u16=raw_bf)[..., 0] for x in xs]
        if xs[0].shape[1] > 1 and xs[0].stride(1) != 1:     # contiguous along rows (M- or N-major): keep it so
            stacked_t = np.stack([np.ascontiguousarray(a.T) for a in ims_np], axis=0)
            out[g.name] = C.from_np(stacked_t, dtn, raw_bf16_u16=raw_bf).transpose(1, 2)
        else:
            stacked = np.stack([np.ascontiguousarray(a) for a in ims_np], axis=0)
            out[g.name] = C.from_np(stacked, dtn, raw_bf16_u16=raw_bf)
    return out


def eval_batched_shape_cpu(name, prog, twin, shape, shape_idx, outs_np, accs, exact_na=None, *, hosts=None):
    """Pure-CPU oracle comparison for one shape of a batched GEMM (zero CUDA; safe in spawned workers).

    Returns ``(row_rec, log_line)``.
    """
    from .._core.plan.core import make_plan
    from .._device.manifest import program_abi
    from .._oracle import interp
    from .harness import _bound, _gemm_extents, _make_gemm_host_inputs

    L, m, n, k = int(shape[0]), int(shape[1]), int(shape[2]), int(shape[3])
    abi = program_abi(prog)
    plan = make_plan(prog)
    model = interp.plan_order(plan)
    sym = bool(getattr(prog, "symmetric", False)) or ("tile_domain" in dict(plan.fields))
    tile = plan["tile_mnk"][0]
    scal_names = [g.name for g in abi.args if g.role == "scalar_in"]
    scalars = dict(zip(scal_names, SCALARS[shape_idx % len(SCALARS)]))
    if hosts is None:
        ext2 = _gemm_extents(twin, m, n, k)
        hosts = [_make_gemm_host_inputs(twin, ext2, seed=701 + 31 * shape_idx + i) for i in range(L)]

    d = {"exact: differ": {}, "bound: over": {}, "mirror: differ": {}}
    for i, host in enumerate(hosts):
        got = {o: outs_np[o][i] for o in outs_np}
        given = {**host, **scalars}
        if accs is not None:
            ref = interp.run_chunked(twin, given, "exact", acc=accs[i], model=model)
            for o, r in ref.items():
                rr = _mirror(r, tile) if sym else r
                d["exact: differ"][o] = d["exact: differ"].get(o, 0) + int((got[o] != rr).sum())
        keep = None
        if sym:
            for o, gx in got.items():
                d["mirror: differ"][o] = d["mirror: differ"].get(o, 0) + int((gx != _mirror(gx, tile)).sum())

            def keep(r0, r1, sh_, tile=tile):         # the computed tiles: tile row >= tile column
                return (np.arange(r0, r1)[:, None] // tile) >= (np.arange(sh_[1])[None, :] // tile)
        for o, v in _bound(twin, got, given, None, keep).items():
            d["bound: over"][o] = d["bound: over"].get(o, 0) + v
    d = {k_: v for k_, v in d.items() if v}
    ok = not any(v for part in d.values() for v in part.values())
    row_rec = {"mnk": [m, n, k], "L": L, "diff": d, "pass": ok,
               **({"exact: not applicable": exact_na} if exact_na else {})}
    log_line = (f"[verify] {name} L{L} {m}x{n}x{k}: {'PASS' if ok else 'FAIL'} {d}"
                + (f" (exact mode not applicable: {exact_na})" if exact_na else ""))
    return row_rec, log_line


def _run_batched_shape_gpu(name, prog, twin, abi, entry, f, sib, sentry, fs, exact_ok, sym, scal_names, stream, shapes, si, L, m, n, k):
    """Execute one batched GEMM shape (and sibling if exact-reproducible) on GPU; returns ``(outs_np, accs, exact_na, hosts)``."""
    import cutlass
    from .._device.launch import ExtentError, check_extents, launch_args
    from .._device.manifest import program_abi
    from .._device.tensors import view
    from .._oracle import interp
    from . import _cuda as C
    from .operands import make_inputs

    if sym and m != n:
        raise ValueError(f"{name}: the symmetric schedule takes n = m, not {m}x{n}")
    ext2 = {abi.dim_names[g]: x for g, x in zip("MNK", (m, n, k))}
    imgs = [make_inputs(twin, ext2, seed=701 + 31 * si + i) for i in range(L)]
    scalars = dict(zip(scal_names, SCALARS[si % len(SCALARS)]))
    check_extents(entry, {**ext2, abi.dim_names["L"]: L})
    dev = _stack(prog, [d for _, d in imgs], L)

    def alloc(g):
        if g.kind == "scale":
            raise RuntimeError("a batched block-scaled output is not built")
        return C.full_bytes((L, m, n), 0xA5, "bfloat16")

    outs = {g.name: alloc(g) for g in abi.args if g.role == "output"}
    args = [view(g, {**dev, **outs}[g.name]) for g in abi.args if g.role != "scalar_in"]
    args += [cutlass.Float32(scalars[nm]) for nm in scal_names]
    f(*args, *launch_args(entry), stream=stream)
    C.synchronize()
    accs = None
    exact_na = None
    if exact_ok:
        try:          # the sibling's own rule
            check_extents(sentry, {**ext2, abi.dim_names["L"]: L})
        except ExtentError as e:
            if shapes is None:
                raise
            exact_na = f"the sibling {sib.name} refuses the shape: {str(e)[:200]}"
    if exact_ok and exact_na is None:
        sib_abi = program_abi(sib)
        souts = {g.name: alloc(g) for g in sib_abi.args if g.role == "output"}
        sargs = [view(g, {**dev, **souts}[g.name]) for g in sib_abi.args]
        fs(*sargs, *launch_args(sentry), stream=stream)
        C.synchronize()
        souts_np = {p_: C.to_np(souts[p_], raw_bf16_u16=True) for p_ in ("acc_hi", "acc_mid", "acc_lo")}
        accs = [interp.reconstruct(*[souts_np[p_][i] for p_ in ("acc_hi", "acc_mid", "acc_lo")]) for i in range(L)]
        del souts
    outs_np = {o: C.to_np(outs[o], raw_bf16_u16=True) for o in outs}
    hosts = [h for h, _ in imgs]
    del dev, outs, imgs
    return outs_np, accs, exact_na, hosts


def run_batched_gpu_shapes(name, prog, out, stream, cat, load, shapes, submit_fn):
    """Run all shapes of a batched GEMM on GPU in order and submit compact outputs to ``submit_fn``."""
    from .._core.plan.core import make_plan
    from .._device.manifest import program_abi
    from .._oracle import interp

    twin = twin_of(cat, name)
    abi = program_abi(prog)
    entry = json.load(open(os.path.join(out, name + ".meta.json")))
    f = load(entry, out)
    plan = make_plan(prog)
    model = interp.plan_order(plan)
    exact_ok, _ = interp.exact_reproducible(prog, model)
    sib = sentry = fs = None
    if exact_ok:
        sib = interp.sibling(prog)
        sentry = json.load(open(os.path.join(out, sib.name + ".meta.json")))
        fs = load(sentry, out)
    sym = bool(getattr(prog, "symmetric", False)) or ("tile_domain" in dict(plan.fields))
    scal_names = [g.name for g in abi.args if g.role == "scalar_in"]
    for si, (L, m, n, k) in enumerate(shapes if shapes is not None else shapes_of(entry["extents"])):
        outs_np, accs, exact_na, hosts = _run_batched_shape_gpu(
            name, prog, twin, abi, entry, f, sib, sentry, fs, exact_ok, sym, scal_names, stream, shapes, si, L, m, n, k,
        )
        del hosts
        submit_fn((L, m, n, k), si, 701 + 31 * si, outs_np, accs, {"exact_na": exact_na})


def check(name, prog, out, stream, cat, load, shapes=None):
    """``shapes``: [(L, m, n, k), ...] in place of shapes_of's; there a shape the exact-mode
    sibling's own rule refuses is recorded ("exact: not applicable") and bound mode alone compares it."""
    from .._core.plan.core import make_plan
    from .._device.manifest import program_abi
    from .._oracle import interp

    twin = twin_of(cat, name)
    abi = program_abi(prog)
    entry = json.load(open(os.path.join(out, name + ".meta.json")))
    f = load(entry, out)
    plan = make_plan(prog)
    model = interp.plan_order(plan)                         # the epilogue's contraction
    exact_ok, _ = interp.exact_reproducible(prog, model)
    sib = sentry = fs = None
    if exact_ok:
        sib = interp.sibling(prog)
        sentry = json.load(open(os.path.join(out, sib.name + ".meta.json")))
        fs = load(sentry, out)
    sym = bool(getattr(prog, "symmetric", False)) or ("tile_domain" in dict(plan.fields))
    scal_names = [g.name for g in abi.args if g.role == "scalar_in"]
    res = []
    for si, (L, m, n, k) in enumerate(shapes if shapes is not None else shapes_of(entry["extents"])):
        outs_np, accs, exact_na, hosts = _run_batched_shape_gpu(
            name, prog, twin, abi, entry, f, sib, sentry, fs, exact_ok, sym, scal_names, stream, shapes, si, L, m, n, k,
        )
        row_rec, log_line = eval_batched_shape_cpu(
            name, prog, twin, (L, m, n, k), si, outs_np, accs, exact_na=exact_na, hosts=hosts,
        )
        res.append(row_rec)
        print(log_line, flush=True)
    return res
