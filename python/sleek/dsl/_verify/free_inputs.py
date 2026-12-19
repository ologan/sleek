# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Input synthesis, shape selection, and contract domain/bound models for non-GEMM verification."""
from __future__ import annotations

ROWS = (1001, 4096)                 # rows: a partial CTA, a partial 128-row scale tile, and a round count
COLS = (768, 3072)                  # columns: user-catalog width and the MLP's
RUNTIME_SCALARS = {"eps": 1e-6}     # a scalar named eps (RMSNorm's) at user-catalog value


def _has_lse_coeff_input(gr):
    """Structurally detect a program with ``exp2((z - at(coeff, 0)) * ...)`` where ``coeff`` is a small
    fixed-column side-table and ``z`` is a wide 2-D float input (e.g. head_dual_grad*).
    Returns ``(coeff_name, z_name)`` or ``None``."""
    from .._core import expr as _expr
    from .._core.graph.nodes import MapOp
    rdim, cdim = gr.shape_dims
    dim_typ = gr.dim_typ_map()
    small_names = {
        td.name for td in gr.decls
        if td.role == "input" and len(td.dims) == 2 and td.dims[1] != cdim
        and dim_typ.get(td.dims[1]) is not None and not td.gather and not td.seg
    }
    wide_names = {
        td.name for td in gr.decls
        if td.role == "input" and len(td.dims) == 2 and td.dims[1] == cdim and td.dtype.is_float
    }
    if not small_names or not wide_names:
        return None
    for op in gr.ops:
        if not isinstance(op, MapOp):
            continue
        for body in op.bodies.values():
            for nd in _expr.nodes_of(body):
                if nd.op not in ("exp2", "exp"):
                    continue
                for sub in _expr.nodes_of(nd.args[0]):
                    if sub.op == "sub" and len(sub.args) == 2:
                        lhs, rhs = sub.args
                        if lhs.op == "cast":
                            lhs = lhs.args[0]
                        if (
                            lhs.op == "in" and lhs.attr[1] in wide_names
                            and rhs.op == "rat" and rhs.attr == 0 and len(rhs.args) == 1
                            and rhs.args[0].op == "in" and rhs.args[0].attr[1] in small_names
                        ):
                            return (rhs.args[0].attr[1], lhs.attr[1])
    return None


def shapes(prog, plan, site=None):
    """(rows, columns) pairs: the two shapes, the site's; a pinned row length (an ``equal`` extent rule) fixes the
    columns."""
    equal = next((r[4] for r in plan["extents"] if r[0] == "C" and len(r) > 4), None)
    rm = next((int(r[2]) for r in plan["extents"] if r[0] == "R"), 1)       # a column image takes whole 32-row blocks
    out = [(r - r % rm, equal or c) for r, c in zip(ROWS, COLS)]
    one = next((r[4] for r in plan["extents"] if r[0] == "R" and len(r) > 4), None)
    from .._core.emit import families as _families
    spec = _families.registry.get(plan["family"])
    if spec is not None:
        out = list(spec.verify_shapes_fn(prog, plan))
    elif one is not None:                            # an ``equal`` rule on the rows (CUB pilot: one vector): that row count; and a vector of several tiles
        out = [(one, c) for c in (*COLS, 30001)]
    if site is not None and tuple(site) not in out:
        out.append(tuple(site))
    return out


def contract_domain_spec(contracts):
    """Read declared domain metadata directly from ``rewrite.BUILTIN_RULES`` (zero hardcoded duplicates)."""
    from .._core.rewrite import BUILTIN_RULES, CONTRACT_TO_RULES
    merged = {}
    for c in contracts:
        for rname in CONTRACT_TO_RULES.get(c, ()):
            rule = BUILTIN_RULES.get(rname)
            if rule is not None and rule.domain:
                merged.update(rule.domain)
    return merged


def contract_bound_model(prog, plan):
    """Build the bound-mode Model for Statement 2 by plugging contract rule errors into the plan's Model."""
    from .._oracle.interp import Model, plan_order
    base = plan_order(plan)
    contracts = tuple(prog.graph.contracts or ())
    if not contracts:
        return base
    dom = contract_domain_spec(contracts)
    rel = dict(base.rel)
    tags = []
    if "fast_exp" in contracts and "max_rel_err" in dom:
        err = float(dom["max_rel_err"])
        rel["exp"] = max(float(rel.get("exp", 0.0)), err)
        rel["exp2"] = max(float(rel.get("exp2", 0.0)), err)
        tags.append("fast_exp")
    if "fast_rcp" in contracts:
        err_rcp = float(dom.get("max_rel_err", 2.0 ** -22))
        rel["div"] = max(float(rel.get("div", 0.0)), err_rcp)
        rel["rcp_approx"] = max(float(rel.get("rcp_approx", 0.0)), err_rcp)
        tags.append("fast_rcp")
    if tags:
        return Model(
            f"{base.name}+{'+'.join(tags)}", rel, base.ulps, base.abs_, base.lanes, base.split,
            base.butterfly, base.vec, base.contract, base.epi, base.flush,
        )
    return base


def describe(prog, plan, site=None):
    from .._core.emit import families as _families
    spec = _families.registry.get(plan["family"])
    if spec is not None and spec.describe_fn is not None:
        return spec.describe_fn(prog, plan, site)
    from .._oracle.interp import apply_rewrites, exact_reproducible, plan_order
    contracts = tuple(prog.graph.contracts or ())
    sh = ", ".join(f"{r}x{c}" for r, c in shapes(prog, plan, site))
    if contracts:
        return (
            f"contract ({', '.join(contracts)}): statement 1 exact vs rewritten program; "
            f"statement 2 bound mode with rule-declared error vs original program; "
            f"device OOD witness (rows x columns at {sh})"
        )
    ok, why = exact_reproducible(apply_rewrites(prog, plan), plan_order(plan))
    lse_pair = _has_lse_coeff_input(prog.graph)
    lse_note = f"; {lse_pair[0]}[:,0] >= max({lse_pair[1]}) (lse precondition)" if lse_pair else ""
    return ("; ".join([
        "interpreter, exact mode in the plan's reduction order: every output bit for bit" if ok else
        f"interpreter, exact mode not applicable ({why})",
        "interpreter, bound mode: every output within the float64 bound"]) + lse_note + f" (rows x columns at {sh})")


def _fast_exp_domain_inputs(rows, cols, seed, lo=-80.0, hi=80.0):
    """In-domain probes for OPT_CONTRACT('fast_exp'): [lo, hi] randoms + ends, integers & neighbours, +/-0, tiny."""
    import numpy as np
    rng = np.random.default_rng(seed)
    lo_f, hi_f = float(lo), float(hi)
    x = rng.uniform(lo_f, hi_f, size=(rows, cols)).astype(np.float32)
    specials = [
        lo_f, hi_f, 0.0, -0.0,
        float(np.float32(1e-30)), float(np.float32(-1e-30)),
        float(np.float32(2.0 ** -126)), float(np.float32(-(2.0 ** -126))),
    ]
    for k in (int(lo_f), -40, -10, -1, 0, 1, 10, 40, int(hi_f)):
        if k < lo_f or k > hi_f:
            continue
        kf = np.float32(k)
        specials.append(float(kf))
        if k > lo_f:
            specials.append(float(np.nextafter(kf, np.float32(-np.inf))))
        if k < hi_f:
            specials.append(float(np.nextafter(kf, np.float32(np.inf))))
    flat = x.reshape(-1)
    for i, v in enumerate(specials[: flat.size]):
        flat[i] = np.float32(v)
    return x


def _build_host_inputs(prog, rows, cols, seed):
    """Build CPU host arrays and device-upload specs (pure NumPy, zero CUDA imports)."""
    import numpy as np
    from .._core.graph.nodes import MapOp
    from .._oracle.formats import round_bf16
    rng = np.random.default_rng(seed)
    host = {}
    dev_specs = {}   # name -> ("tensor", arr, dtype_name) | ("scalar", val, dtype_name, is_device)
    gr = prog.graph
    rdim, cdim = gr.shape_dims
    dim_typ = gr.dim_typ_map()
    doms = dict(prog.graph.domains)
    fam = gr.family
    contracts_in = tuple(gr.contracts or ())
    bodies = [b for op in gr.ops if isinstance(op, MapOp) for b in op.bodies.values()]
    rows0 = rows
    batch = batch_extent(prog)
    if batch:                                        # batched rows: the oracle sees the entries' rows one after the other
        rows = rows * batch
    tables = {td.gather: td for td in gr.decls if td.role == "input" and td.kind == "data" and td.gather}
    nv = max(rows // 3 + 7, 5)                       # W2: a gathered table's rows (fewer than the program's: ids repeat)
    ids = {}
    segs = {td.name: td for td in gr.decls if td.role == "input" and td.kind == "data" and td.seg}
    segidx = {nm: s for s in segs.values() for nm in s.seg[:2]}
    ns = 2 * rows + 5                                # W2: a segmented source's rows: segments of every length, some empty
    if segs:
        if rows > 1:
            # Mix uniform (exercises ~63% non-empty + ~37% empty segments at any row count)
            # with geometric (exercises heavy-tailed multi-item segments) so verify never
            # collapses to >98% empty segments at rows=1001/4096.
            half = ns // 2
            u_part = rng.integers(0, rows, size=half, dtype=np.int64)
            g_part = np.minimum(rng.geometric(0.35, size=ns - half) - 1, rows - 1)
            owner = rng.permutation(rows)[np.concatenate([u_part, g_part]) % rows]
        else:
            owner = np.zeros(ns, np.int64)
        pos = np.argsort(owner, kind="stable").astype(np.int32)                    # each segment's rows in ascending order
        off = np.concatenate([[0], np.cumsum(np.bincount(owner, minlength=rows))]).astype(np.int32)
    for td in gr.decls:
        if td.role != "input":
            continue
        if td.name in segidx:                         # W2: the offsets and positions
            arr = off if td.name == segidx[td.name].seg[0] else pos
            host[td.name] = arr
            dev_specs[td.name] = ("tensor", arr, None)
            continue
        if td.name in tables:                         # W2: an index vector: every table row is named at least once when it can be
            ix = rng.integers(0, nv, size=rows)
            ix[: min(nv, rows)] = rng.permutation(nv)[: min(nv, rows)]
            ids[td.name] = ix
            host[td.name] = ix
            dev_specs[td.name] = ("tensor", ix.astype(np.int32 if td.dtype.name == "int32" else np.int64), None)
            continue
        if td.kind == "data" and td.dtype.name in ("int32", "int64") and len(td.dims) == 1:   # W2: a row's column index (a target)
            ix = rng.integers(0, cols, size=rows)
            host[td.name] = ix
            dev_specs[td.name] = ("tensor", ix.astype(np.int32 if td.dtype.name == "int32" else np.int64), None)
            continue
        if td.kind == "scalar":
            if td.dtype.is_int:
                if td.name == "k" and fam == "batched_topk":
                    default_i = min(cols, 50 if cols >= 500 else 8)
                elif td.name == "arg" and fam == "select" and td.dtype.name == "uint32":
                    default_i = 2 ** 31
                else:
                    default_i = 0 if td.name == "begin_bit" else (32 if td.name == "end_bit" else 7)
                val_s = int(doms.get(td.name, default_i))
                host[td.name] = val_s
                dev_specs[td.name] = ("scalar", val_s, "int32", bool(td.device))
                continue
            val_f = float(doms.get(td.name, RUNTIME_SCALARS.get(td.name, 1e-6)))
            host[td.name] = val_f
            dev_specs[td.name] = ("scalar", val_f, "float32", bool(td.device))
            continue
        if len(td.dims) == 2 and td.dtype.name == "int64":               # W2: doc_bounds token IDs
            eos_val = int(doms.get("eos", 7))
            x = rng.integers(0, 64, size=(rows, cols), dtype=np.int64)
            x[rng.random((rows, cols)) < 0.08] = eos_val
            if rows > 1:
                x[0, 0] = eos_val
                x[1, :] = eos_val + 1  # sequence with zero EOS
            dev_specs[td.name] = ("tensor", x, "int64")
            host[td.name] = x
            continue
        if len(td.dims) == 2 and td.dtype.name == "uint8":               # CUB 4/6a: uint8 flag or histogram sample inputs
            if fam == "histogram":
                x = rng.integers(0, 256, size=(rows, cols), dtype=np.uint8)
                for k, v in enumerate((0, 1, 127, 128, 254, 255)[:cols]):
                    x[:, k] = np.uint8(v)
            else:
                x = rng.choice(np.array([0, 0, 1, 255], dtype=np.uint8), size=(rows, cols))
            dev_specs[td.name] = ("tensor", x, "uint8")
            host[td.name] = x
            continue
        if len(td.dims) == 2 and td.dtype.name == "uint16":              # CUB 6a: uint16 histogram sample inputs
            x = rng.integers(0, 65536, size=(rows, cols), dtype=np.uint16)
            for k, v in enumerate((0, 1, 100, 32767, 65534, 65535)[:cols]):
                x[:, k] = np.uint16(v)
            dev_specs[td.name] = ("tensor", x, "uint16")
            host[td.name] = x
            continue
        if len(td.dims) == 2 and fam == "histogram" and td.dtype.name in ("int32", "float32"):
            if td.dtype.name == "int32":
                lo_h = int(doms.get("lower", -500))
                hi_h = int(doms.get("upper", 500))
                x = rng.integers(lo_h - 50, hi_h + 50, size=(rows, cols), dtype=np.int64).astype(np.int32)
                for k, v in enumerate((lo_h - 1, lo_h, hi_h - 1, hi_h, 0)[:cols]):
                    x[:, k] = np.int32(v)
                dev_specs[td.name] = ("tensor", x, "int32")
            else:
                lo_h = np.float32(doms.get("lower", -1.0))
                hi_h = np.float32(doms.get("upper", 1.0))
                x = rng.uniform(float(lo_h) - 0.25, float(hi_h) + 0.25, size=(rows, cols)).astype(np.float32)
                for k, v in enumerate((lo_h, hi_h, np.nextafter(hi_h, lo_h), np.float32("nan"), np.float32("inf"), np.float32("-inf"))[:cols]):
                    x[:, k] = v
                dev_specs[td.name] = ("tensor", x, "float32")
            host[td.name] = x
            continue
        is_run_keys = fam in ("rle", "ntr", "rbk", "sbk", "ubk") and td.name == "keys"
        if len(td.dims) == 2 and td.dtype.name in ("int32", "uint32"):   # CUB 2c/4/5: 32-bit integer data inputs
            if is_run_keys:
                x = np.empty((rows, cols), dtype=np.int32 if td.dtype.name == "int32" else np.uint32)
                for r in range(rows):
                    pos_c, k_cur = 0, int(rng.integers(-50, 50)) if td.dtype.name == "int32" else int(rng.integers(0, 100))
                    while pos_c < cols:
                        rlen = int(rng.choice([1, 1, 2, 3, 5, 11, 29, 73]))
                        end_c = min(cols, pos_c + rlen)
                        x[r, pos_c:end_c] = k_cur
                        pos_c = end_c
                        k_cur = int(rng.integers(-1000, 1000)) if td.dtype.name == "int32" else int(rng.integers(0, 2000))
                dev_specs[td.name] = ("tensor", x, td.dtype.name)
            elif td.dtype.name == "int32":
                d1_typ = dim_typ.get(td.dims[1])
                small_i = td.dims[1] != cdim and d1_typ is not None and not td.gather and not td.seg
                is_uniq = fam == "select" and any(b.op == "select" and b.attr[0] == "unique" for b in bodies)
                if small_i:
                    x = rng.integers(0, max(1, cols), size=(rows, d1_typ), dtype=np.int64).astype(np.int32)
                elif is_uniq:
                    x = rng.integers(-4, 5, size=(nv if td.gather else rows, cols), dtype=np.int64).astype(np.int32)
                else:
                    nr = nv if td.gather else rows
                    x = rng.integers(-2 ** 31, 2 ** 31, size=(nr, cols), dtype=np.int64).astype(np.int32)
                    if fam == "three_way" and "arg1" in doms and "arg2" in doms:
                        lo_t, hi_t = int(doms["arg1"]), int(doms["arg2"])
                        span = max(10, hi_t - lo_t)
                        mid_vals = rng.integers(lo_t - span, hi_t + span + 1, size=(nr, cols), dtype=np.int64).astype(np.int32)
                        x[:, 0::2] = mid_vals[:, 0::2]
                    for k, v in enumerate((0, 1, -1, 2 ** 31 - 1, -2 ** 31)[:cols]):
                        x[:, k] = np.int32(v)
                dev_specs[td.name] = ("tensor", x, "int32")
            else:
                is_uniq = fam == "select" and any(b.op == "select" and b.attr[0] == "unique" for b in bodies)
                if is_uniq:
                    x = rng.integers(0, 8, size=(nv if td.gather else rows, cols), dtype=np.uint64).astype(np.uint32)
                else:
                    nr = nv if td.gather else rows
                    x = rng.integers(1, 2 ** 32, size=(nr, cols), dtype=np.uint64).astype(np.uint32)
                    # Plant boundary values without putting 0 at col 0 (which would collapse uint32 min-scans to all-zero)
                    for k, v in enumerate((2 ** 32 - 1, 2 ** 31, 2 ** 31 - 1, 1)[:cols]):
                        x[:, k] = np.uint32(v)
                    if cols >= 8:
                        if fam == "reduction":
                            # §6.3.1: plant 0 in every second row when nr >= 2 so reduction uint32 inputs still test 0
                            if nr >= 2:
                                x[0::2, cols // 2] = np.uint32(0)
                        else:
                            x[:, cols // 2] = np.uint32(0)
                dev_specs[td.name] = ("tensor", x, "uint32")
            host[td.name] = x[ids[td.gather]] if td.gather else x
            continue
        if len(td.dims) == 2 and is_run_keys:
            x = np.empty((rows, cols), dtype=np.float32)
            for r in range(rows):
                pos_c = 0
                while pos_c < cols:
                    rlen = int(rng.choice([1, 1, 2, 3, 5, 11, 29, 73]))
                    end_c = min(cols, pos_c + rlen)
                    x[r, pos_c:end_c] = np.float32(rng.integers(-64, 64)) * np.float32(0.25)
                    pos_c = end_c
            if cols >= 4:
                x[:, 0] = np.float32(0.0)
                x[:, 1] = np.float32(-0.0)
                x[:, 2] = np.float32(0.0)
            dev_specs[td.name] = ("tensor", x, "float32")
            host[td.name] = x
            continue
        if td.dtype.name in ("float8_e4m3fn", "float8_e5m2"):
            x = rng.standard_normal((rows, cols)).astype(np.float32) * np.float32(0.5)
            from .._oracle.formats import FORMATS
            fmt_k = "mxfp8_e5m2" if td.dtype.name == "float8_e5m2" else "mxfp8"
            codes, _ = FORMATS[fmt_k].quantise(x, axis=1)
            dev_specs[td.name] = ("tensor", codes, td.dtype.name)
            host[td.name] = codes
            continue
        if len(td.dims) == 2:
            d1_typ = dim_typ.get(td.dims[1])
            small = td.dims[1] != cdim and d1_typ is not None and not td.gather and not td.seg
            if "fast_exp" in contracts_in and not (small or td.gather or td.seg):
                dom_in = contract_domain_spec(contracts_in)
                x = _fast_exp_domain_inputs(rows, cols, seed + 1009, lo=dom_in["lo"], hi=dom_in["hi"])
            else:
                x = rng.standard_normal((nv if td.gather else ns if td.seg else rows,
                                         d1_typ if small else cols)).astype(np.float32)
                if fam == "grouped_gemm":
                    x *= np.float32(0.25)
                elif small or x.shape[1] <= 4:
                    # Small fixed-column side-tables (e.g. coeff[M,3], stats[M,4], dtopk[M,2]):
                    # keep unit-scale normal values without overwriting columns with 0/-0/subnormal.
                    pass
                elif x.shape[0] == 1:
                    # 1-row tensors (e.g. CUB select/partition/three_way) keep unit scale (2^0) instead of 2^-24.
                    pass
                elif any(q.dtype.name == "float16" for q in gr.decls if q.kind != "scalar"):
                    x *= np.ldexp(1.0, (np.arange(x.shape[0]) % 17) - 8)[:, None].astype(np.float32)
                else:
                    x *= np.ldexp(1.0, (np.arange(x.shape[0]) % 49) - 24)[:, None].astype(np.float32)
                if fam != "grouped_gemm" and not small and x.shape[1] >= 8:
                    z_neg = 0.0 if "finite_algebra" in contracts_in else -0.0
                    for k, v in enumerate((0.0, z_neg, np.float32(2.0 ** (-100 if td.dtype.name == "float32" else -130)))[:x.shape[1]]):
                        x[:, k] = v
        else:
            x = rng.standard_normal(rows if td.dims[0] == rdim else cols).astype(np.float32)
        if doms.get(td.name) == "nonneg":
            x = np.abs(x)
        elif doms.get(td.name) == "pos":
            x = np.abs(x) + np.float32(0.5)
        dname = td.dtype.name
        if dname == "bfloat16":
            x = _round_bf16_fast(x)
        elif dname == "float16":
            x = x.astype(np.float16).astype(np.float32)
        dev_specs[td.name] = ("tensor", x, dname)
        host[td.name] = x[ids[td.gather]] if td.gather else x
    # Structural lse-precondition (e.g. head_dual_grad*): coeff[:, 0] is a row log-sum-exp >= max(z)
    # so exp2((z - lse) * LOG2E) stays in (0, 1] across the full 2^[-24..24] sweep on z without overflowing MX8.
    lse_pair = _has_lse_coeff_input(gr)
    if lse_pair is not None:
        coeff_nm, z_nm = lse_pair
        if coeff_nm in host and z_nm in host:
            c_arr = np.array(host[coeff_nm], dtype=np.float32, copy=True)
            z_arr = np.asarray(host[z_nm], dtype=np.float32)
            c_arr[:, 0] = z_arr.max(axis=1) + rng.uniform(0.1, 1.5, size=c_arr.shape[0]).astype(np.float32)
            host[coeff_nm] = c_arr
            dev_specs[coeff_nm] = ("tensor", c_arr, "float32")
    return host, dev_specs, batch, rows0


def _round_bf16_fast(x):
    """Bit-exact float32 -> BF16 round-to-nearest-even without uint64 temporaries (matches ``formats.round_bf16``)."""
    import numpy as np
    a = np.ascontiguousarray(x, dtype=np.float32)
    u = a.view(np.uint32)
    if ((u & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)).any():
        from .._oracle.formats import round_bf16
        return round_bf16(a)
    r = (u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))) & np.uint32(0xFFFF0000)
    return r.view(np.float32)


def make_host_inputs(prog, shape, seed=101):
    """Pure-CPU host input dict matching ``make_inputs`` (for CPU tests and reference audits)."""
    rows, cols = int(shape[0]), int(shape[1])
    host, _, _, _ = _build_host_inputs(prog, rows, cols, seed)
    return host


def _upload_free_inputs(prog, dev_specs, batch, rows0):
    """Upload pure-CPU ``dev_specs`` from ``_build_host_inputs`` to Sleek CUDA tensors."""
    from . import _cuda
    dev = {}
    for nm, spec in dev_specs.items():
        if spec[0] == "scalar":
            _, val, dtn, is_dev = spec
            dev[nm] = _cuda.full_scalar(val, dtn, (1,)) if is_dev else val
        else:
            _, arr, dtn = spec
            dev[nm] = _cuda.from_np(arr, dtn) if dtn is not None else _cuda.from_np(arr)
    if batch:
        for td in prog.graph.decls:
            if td.role == "input" and td.kind == "data" and td.batch:
                dev[td.name] = dev[td.name].view(batch, rows0, -1) if dev[td.name].ndim == 2 else dev[td.name].view(batch, rows0)
    return dev


def make_inputs(prog, rows, cols, seed):
    """(host arrays by name, device tensors by name): float32 host values of what the device holds."""
    host, dev_specs, batch, rows0 = _build_host_inputs(prog, rows, cols, seed)
    dev = _upload_free_inputs(prog, dev_specs, batch, rows0)
    return host, dev


def batch_extent(prog):
    """The batch of a batched-rows program: its dim's typical extent (3 when unknown), else 0."""
    gr = prog.graph
    if not gr.batch_dim_name:
        return 0
    for dn, typ in gr.dim_decls:
        if dn == gr.batch_dim_name:
            return typ or 3
    return 3


def _build_family_cpu_inputs(prog, plan, abi, rows, cols, shape_idx, host):
    """Build deterministic family-specific CPU inputs/metadata (pure NumPy, zero CUDA).

    Mutates ``host`` in-place where required (``batched_dual_quantize``, ``grouped_gemm``,
    ``batched_transpose``, ``health_scan``, ``health_merge``) so both GPU upload and
    spawned CPU oracle workers see bit-identical inputs.
    """
    fam = plan["family"]
    ctas = None
    if plan.get("reduce.ctas"):                                      # CUB pilot: the CTAs' count, so that the strip-mining runs (several rounds when the vector holds tiles)
        tile = plan["row.threads"] * plan["reduce.tile"]
        ctas = (max(1, min(-(-cols // tile), 3)), tile)
    hist_bins = 0
    if fam == "histogram":
        hmode = plan["hist.mode"]
        hist_bins = 100 if hmode in ("raw", "priv") else (1024 if hmode == "smem" else 8192)
    dual_meta = None
    dual_tmap = None
    dual_sf_len = 0
    if fam == "batched_dual_quantize":
        import numpy as np
        def _blocked_bytes(rr_: int, gg_: int) -> int:
            return -(-rr_ // 128) * -(-gg_ // 4) * 512
        # Partition cols into multi-region arenas exercising non-128 widths and mixed col_kmajor=0/1
        if cols == 32 * 96 + 64 * 128 + 32 * 160:
            reg_specs = [(32, 96, 0), (64, 128, 1), (32, 160, 1)]
        elif cols == 128 * 256 + 64 * 384:
            reg_specs = [(128, 256, 1), (64, 384, 0)]
        else:
            r0 = 32
            c0 = cols // 32
            reg_specs = [(r0, c0, 0)]
        meta_list, tmap_list = [], []
        off, sf_off, t_start = 0, 0, 0
        for ri, (rr, cc, ck) in enumerate(reg_specs):
            sr0 = sf_off
            sf_off += _blocked_bytes(rr, cc // 32)
            sc0 = sf_off
            sf_off += _blocked_bytes(cc, rr // 32)
            ct = (cc + 127) // 128
            nt = (rr // 32) * ct
            meta_list.extend([off, rr, cc, sr0, sc0, ck, t_start, ct])
            tmap_list.extend([ri] * nt)
            off += rr * cc
            t_start += nt
        dual_meta = np.array(meta_list, dtype=np.int32)
        dual_tmap = np.array(tmap_list, dtype=np.int32)
        dual_sf_len = sf_off
        # Inject an Inf and a NaN into the last region to verify rceil_cvt_nan propagation
        x_np = host["x"]
        x_np[0, cols - 1] = np.float32("inf")
        x_np[0, cols - 33] = np.float32("nan")
    seg_beg_np = seg_end_np = None
    seg_ws_len = 0
    if fam == "segmented_radix_sort":
        import numpy as np
        # Build deterministic multi-regime segment partitions covering empty, size=1, <=32, <=256, <=2048, and >2048
        if cols <= 512:
            lens = [0, 1, 2, 7, 16, 32, 0, 13, 29, 31, 1]
        elif cols <= 8192:
            lens = [0, 1, 5, 19, 32, 64, 128, 255, 256, 513, 1024, 2048, 0, 17]
        elif cols <= 40000:
            # Exercise small-segment warp-per-segment tier (mean <= 32) plus an overflow >32 segment!
            rng_s = np.random.default_rng(777 + shape_idx)
            lens = list(rng_s.integers(0, 33, size=max(1, cols // 18)))
            if len(lens) >= 3:
                lens[2] = 77
        else:
            # Exercise large multi-CTA and CTA-per-segment paths (segments > 2048)
            lens = [cols // 4, 0, 1, 19, 128, 1024, 4097, cols // 2]
        b_list, e_list = [], []
        pos = 0
        for ln in lens:
            if pos >= cols:
                break
            ln = min(int(ln), cols - pos)
            b_list.append(pos)
            e_list.append(pos + ln)
            pos += ln
        if pos < cols:
            b_list.append(pos)
            e_list.append(cols)
        seg_beg_np = np.array(b_list, dtype=np.int32)
        seg_end_np = np.array(e_list, dtype=np.int32)
        nseg = len(b_list)
        from .._core.emit.families.segmented_radix_sort import srs_ws_words
        has_v = any(g.role == "input" and g.dims == ("R", "C") and g.name != "x" for g in abi.args)
        vb = next((g.dtype.width // 8 for g in abi.args if g.role == "input" and g.dims == ("R", "C") and g.name != "x"), 0) if has_v else 0
        seg_ws_len = srs_ws_words(cols, nseg, vb)
    topk_k = int(host["k"]) if fam == "batched_topk" else 0
    gg_data = None
    gg_n = gg_em = 0
    gg_mode = None
    gg_mx8 = False
    if fam == "grouped_gemm":
        import numpy as np
        from .._oracle.formats import mx_quantise, round_bf16
        rng_g = np.random.default_rng(501 + shape_idx)
        gg_mode = plan["grouped_gemm.mode"]
        gg_mx8 = plan["grouped_gemm.precision"] == "mxfp8"
        gg_n = 192 if gg_mx8 else 160
        # Include an empty expert (0 tokens) and imbalanced partial-tile experts!
        if gg_mx8 and gg_mode == "var_k":
            # 32-aligned expert token counts for MXFP8 var_k column blocks
            c0 = max(32, (rows // 4) // 32 * 32)
            c1 = max(32, (rows // 3) // 32 * 32)
            counts = [c0, 0, c1, rows - c0 - c1]
        else:
            c0 = max(1, rows // 5 + 3)
            c1 = max(1, rows // 3 - 5)
            c2 = max(1, rows // 4 + 1)
            counts = [c0, 0, c1, c2, max(0, rows - c0 - c1 - c2)]
        off_np = np.concatenate([[0], np.cumsum(counts)]).astype(np.int32)
        E = len(counts)
        if gg_mode == "var_m_nn":
            b_np = round_bf16(rng_g.standard_normal((E * cols, gg_n)).astype(np.float32) * np.float32(0.25))
            gg_data = {"b": b_np, "offsets": off_np}
        elif gg_mode == "var_m":
            if gg_mx8:
                a_f = rng_g.standard_normal((rows, cols)).astype(np.float32) * np.float32(0.5)
                b_f = rng_g.standard_normal((E * gg_n, cols)).astype(np.float32) * np.float32(0.5)
                ac, asf = mx_quantise(a_f, axis=1)
                bc, bsf = mx_quantise(b_f, axis=1)
                host["a"] = ac
                gg_data = {"a": ac, "a_sf": asf, "b": bc, "b_sf": bsf, "offsets": off_np}
            else:
                b_np = round_bf16(rng_g.standard_normal((E * gg_n, cols)).astype(np.float32) * np.float32(0.25))
                gg_data = {"b": b_np, "offsets": off_np}
        else:
            gg_em = E * cols
            if gg_mx8:
                a_f = rng_g.standard_normal((rows, cols)).astype(np.float32) * np.float32(0.5)
                b_f = rng_g.standard_normal((rows, gg_n)).astype(np.float32) * np.float32(0.5)
                ac, asf = mx_quantise(a_f, axis=0)
                bc, bsf = mx_quantise(b_f, axis=0)
                host["a"] = ac
                gg_data = {"a": ac, "a_sf": asf, "b": bc, "b_sf": bsf, "offsets": off_np}
            else:
                b_np = round_bf16(rng_g.standard_normal((rows, gg_n)).astype(np.float32) * np.float32(0.25))
                gg_data = {"b": b_np, "offsets": off_np}
    rope_data = None
    if fam == "rope":
        import numpy as np
        rng_r = np.random.default_rng(601 + shape_idx)
        T_r = min(rows, 8) if rows % 8 == 0 else rows
        H_r = min(cols // 2, 32) if (cols // 2) % 32 == 0 else (cols // 2)
        ang = rng_r.uniform(-3.14, 3.14, size=(T_r, H_r)).astype(np.float32)
        cos_np = np.cos(ang).astype(np.float32)
        sin_np = np.sin(ang).astype(np.float32)
        rope_data = {"cos": cos_np, "sin": sin_np}
    tr_dims = None
    if fam == "batched_transpose":
        tr_r = 64 if cols == 64 * 32 else 128
        tr_c = cols // tr_r
        host["rows"] = tr_r
        host["cols"] = tr_c
        tr_dims = (tr_r, tr_c)
    health_data = None
    if fam == "health_scan":
        import numpy as np
        from .._oracle.formats import round_bf16
        rng_h = np.random.default_rng(711 + shape_idx)
        n_elems = 10000
        b0 = rng_h.standard_normal(n_elems).astype(np.float32)
        b0[17] = np.float32("nan")
        b0[9000] = np.float32("-0.5")
        b1 = round_bf16(rng_h.standard_normal(n_elems).astype(np.float32))
        b1[42] = np.float32("inf")
        b1[8500] = np.float32("-1.0")
        rm_np = np.array([0, 2, 0, 1, 2, 3, 1, 1], dtype=np.int32)
        st_np = np.array([0, 4000, 0, 4500, 9500, 4000, 10, 9600, 0], dtype=np.int32)
        bm_np = np.zeros((rows, 2), dtype=np.int32)
        for bx in range(rows):
            bm_np[bx, 0] = 0 if bx < rows // 2 else 1
            bm_np[bx, 1] = (bx if bx < rows // 2 else bx - rows // 2) % 2
        host["block_meta"] = bm_np
        health_data = {"region_meta": rm_np, "span_table": st_np, "bufs": [b0, b1]}
    if fam == "health_merge":
        import numpy as np
        rng_m = np.random.default_rng(721 + shape_idx)
        n_parts = rows * 3
        parts_np = np.zeros((n_parts, 4), dtype=np.int32)
        parts_np[:, 0] = rng_m.integers(0, 5, size=n_parts, dtype=np.int32)
        parts_np[:, 1] = rng_m.integers(0, 5, size=n_parts, dtype=np.int32)
        parts_np[:, 2] = rng_m.integers(0, 100000, size=n_parts, dtype=np.int32)
        parts_np[:, 3] = rng_m.integers(0, 100000, size=n_parts, dtype=np.int32)
        br_np = np.zeros((rows, 2), dtype=np.int32)
        for r in range(rows):
            br_np[r, 0] = r * 3
            br_np[r, 1] = (r + 1) * 3 if r != 1 else r * 3  # test empty region too!
        host["block_ranges"] = br_np
        health_data = {"partials": parts_np}
    return {
        "ctas": ctas,
        "hist_bins": hist_bins,
        "dual_meta": dual_meta,
        "dual_tmap": dual_tmap,
        "dual_sf_len": dual_sf_len,
        "seg_beg_np": seg_beg_np,
        "seg_end_np": seg_end_np,
        "seg_ws_len": seg_ws_len,
        "topk_k": topk_k,
        "gg_data": gg_data,
        "gg_n": gg_n,
        "gg_em": gg_em,
        "gg_mode": gg_mode,
        "gg_mx8": gg_mx8,
        "rope_data": rope_data,
        "tr_dims": tr_dims,
        "health_data": health_data,
    }


def _prep_free_shape_cpu(prog, plan, abi, rows, cols, shape_idx, seed):
    """Pure-CPU input + family metadata generation for one non-GEMM shape (zero CUDA; GIL-releasing NumPy)."""
    host, dev_specs, batch, rows0 = _build_host_inputs(prog, rows, cols, seed)
    fam_info = _build_family_cpu_inputs(prog, plan, abi, rows, cols, shape_idx, host)
    return host, dev_specs, batch, rows0, fam_info
