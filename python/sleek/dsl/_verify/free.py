# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""The GPU check of a program without a product: the built
object on random inputs at two shapes (and a site's), every output against the interpreter -- exact mode where the
tree is IEEE and the plan fixes the reduction order (interp.exact_reproducible), the float64 bound always.

Inputs: each row of a full input is a standard normal sample scaled by 2^k, k spread over [-24, 24] from row to
row (the MX8 scale bytes then cover 49 values), with a zero, a negative zero and a BF16 subnormal planted in every
row; a column vector and a row operand are standard normal; a run-time scalar takes its catalog value
(``RUNTIME_SCALARS``) or 1e-6.
"""
import json
import os

from .free_inputs import (
    COLS,
    ROWS,
    RUNTIME_SCALARS,
    _build_family_cpu_inputs,
    _build_host_inputs,
    _fast_exp_domain_inputs,
    _has_lse_coeff_input,
    _prep_free_shape_cpu,
    _round_bf16_fast,
    _upload_free_inputs,
    batch_extent,
    contract_bound_model,
    contract_domain_spec,
    describe,
    make_host_inputs,
    make_inputs,
    shapes,
)

# Per-output allowlist of outputs whose bound-mode reference is legitimately >= 90% zero or NaN
# due to their algorithm's output buffer layout. Keyed strictly by "prog.out".
# Enforced BOTH ways by check_sparse_reference_shares: unlisted >=90% fails; listed <90% at every shape fails.
SPARSE_REFERENCE_ALLOWLIST = {
    "moe_dlogits_k2.dlogits": "top-2 expert gate derivative scatters into 2 of C columns per row ((C-2)/C = 99.9% zero)",
    "rle_f32_cub.lengths": "run-length output buffer of length N is zero-padded past num_runs",
    "rle_f32_cub.unique": "run-length output buffer of length N is zero-padded past num_runs",
    "rle_i32_cub.lengths": "run-length output buffer of length N is zero-padded past num_runs",
    "rle_i32_cub.unique": "run-length output buffer of length N is zero-padded past num_runs",
    "rle_u32_cub.lengths": "run-length output buffer of length N is zero-padded past num_runs",
    "rle_u32_cub.unique": "run-length output buffer of length N is zero-padded past num_runs",
    "rle_i32_cub_wd.lengths": "run-length output buffer of length N is zero-padded past num_runs",
    "rle_i32_cub_wd.unique": "run-length output buffer of length N is zero-padded past num_runs",
    "ntr_f32_cub.lengths": "non-trivial-run output buffer of length N is zero-padded past num_runs",
    "ntr_f32_cub.offsets": "non-trivial-run output buffer of length N is zero-padded past num_runs",
    "ntr_i32_cub.lengths": "non-trivial-run output buffer of length N is zero-padded past num_runs",
    "ntr_i32_cub.offsets": "non-trivial-run output buffer of length N is zero-padded past num_runs",
    "ntr_u32_cub.lengths": "non-trivial-run output buffer of length N is zero-padded past num_runs",
    "ntr_u32_cub.offsets": "non-trivial-run output buffer of length N is zero-padded past num_runs",
    "rbk_i32_f32_add_cub.aggs": "reduce-by-key output buffer of length N is zero-padded past num_runs",
    "rbk_i32_f32_add_cub.unique": "reduce-by-key output buffer of length N is zero-padded past num_runs",
    "rbk_i32_f32_min_cub.aggs": "reduce-by-key output buffer of length N is zero-padded past num_runs",
    "rbk_i32_f32_min_cub.unique": "reduce-by-key output buffer of length N is zero-padded past num_runs",
    "rbk_i32_f32_max_cub.aggs": "reduce-by-key output buffer of length N is zero-padded past num_runs",
    "rbk_i32_f32_max_cub.unique": "reduce-by-key output buffer of length N is zero-padded past num_runs",
    "rbk_i32_i32_add_cub.aggs": "reduce-by-key output buffer of length N is zero-padded past num_runs",
    "rbk_i32_i32_add_cub.unique": "reduce-by-key output buffer of length N is zero-padded past num_runs",
    "rbk_i32_i32_min_cub.aggs": "reduce-by-key output buffer of length N is zero-padded past num_runs",
    "rbk_i32_i32_min_cub.unique": "reduce-by-key output buffer of length N is zero-padded past num_runs",
    "rbk_i32_i32_max_cub.aggs": "reduce-by-key output buffer of length N is zero-padded past num_runs",
    "rbk_i32_i32_max_cub.unique": "reduce-by-key output buffer of length N is zero-padded past num_runs",
    "rbk_i32_u32_add_cub.aggs": "reduce-by-key output buffer of length N is zero-padded past num_runs",
    "rbk_i32_u32_add_cub.unique": "reduce-by-key output buffer of length N is zero-padded past num_runs",
    "rbk_i32_u32_min_cub.aggs": "reduce-by-key output buffer of length N is zero-padded past num_runs",
    "rbk_i32_u32_min_cub.unique": "reduce-by-key output buffer of length N is zero-padded past num_runs",
    "rbk_i32_u32_max_cub.aggs": "reduce-by-key output buffer of length N is zero-padded past num_runs",
    "rbk_i32_u32_max_cub.unique": "reduce-by-key output buffer of length N is zero-padded past num_runs",
    "rbk_f32_f32_add_cub.aggs": "reduce-by-key output buffer of length N is zero-padded past num_runs",
    "rbk_f32_f32_add_cub.unique": "reduce-by-key output buffer of length N is zero-padded past num_runs",
    "rbk_f32_f32_min_cub.aggs": "reduce-by-key output buffer of length N is zero-padded past num_runs",
    "rbk_f32_f32_min_cub.unique": "reduce-by-key output buffer of length N is zero-padded past num_runs",
    "rbk_f32_f32_max_cub.aggs": "reduce-by-key output buffer of length N is zero-padded past num_runs",
    "rbk_f32_f32_max_cub.unique": "reduce-by-key output buffer of length N is zero-padded past num_runs",
    "rbk_f32_i32_add_cub.aggs": "reduce-by-key output buffer of length N is zero-padded past num_runs",
    "rbk_f32_i32_add_cub.unique": "reduce-by-key output buffer of length N is zero-padded past num_runs",
    "rbk_f32_i32_min_cub.aggs": "reduce-by-key output buffer of length N is zero-padded past num_runs",
    "rbk_f32_i32_min_cub.unique": "reduce-by-key output buffer of length N is zero-padded past num_runs",
    "rbk_f32_i32_max_cub.aggs": "reduce-by-key output buffer of length N is zero-padded past num_runs",
    "rbk_f32_i32_max_cub.unique": "reduce-by-key output buffer of length N is zero-padded past num_runs",
    "rbk_f32_u32_add_cub.aggs": "reduce-by-key output buffer of length N is zero-padded past num_runs",
    "rbk_f32_u32_add_cub.unique": "reduce-by-key output buffer of length N is zero-padded past num_runs",
    "rbk_f32_u32_min_cub.aggs": "reduce-by-key output buffer of length N is zero-padded past num_runs",
    "rbk_f32_u32_min_cub.unique": "reduce-by-key output buffer of length N is zero-padded past num_runs",
    "rbk_f32_u32_max_cub.aggs": "reduce-by-key output buffer of length N is zero-padded past num_runs",
    "rbk_f32_u32_max_cub.unique": "reduce-by-key output buffer of length N is zero-padded past num_runs",
    "ubk_i32_i32_cub.keys_out": "unique-by-key output buffer of length N is zero-padded past num_runs",
    "ubk_i32_i32_cub.vals_out": "unique-by-key output buffer of length N is zero-padded past num_runs",
    "ubk_f32_i32_cub.keys_out": "unique-by-key output buffer of length N is zero-padded past num_runs",
    "ubk_f32_i32_cub.vals_out": "unique-by-key output buffer of length N is zero-padded past num_runs",
    "hist_u16_smem_cub.counts": "small-N shape 1x17 places 17 samples across 1024 histogram bins (>=98% empty)",
    "hist_u16_global_cub.counts": "small-N shape 1x17 places 17 samples across 8192 histogram bins (>=99% empty)",
    "hist_i32_smem_cub.counts": "small-N shape 1x17 places 17 samples across 1024 histogram bins (>=98% empty)",
    "hist_i32_global_cub.counts": "small-N shapes 1x17/1x1029 place <=1029 samples across 8192 bins (>=92% empty)",
    "hist_f32_priv_cub.counts": "small-N shape 1x17 places 17 samples (3 non-finite) across 100 bins (90% empty)",
    "hist_f32_smem_cub.counts": "small-N shape 1x17 places 17 samples across 1024 histogram bins (>=98% empty)",
    "hist_f32_global_cub.counts": "small-N shapes 1x17/1x1029 place <=1029 samples across 8192 bins (>=90% empty)",
}

# Per-output allowlist for outputs permitted to exceed 1% unbounded/vacuous elements.
# an element whose allowance is >= the reference output's range (or non-finite) counts
# as unbounded. Every entry below is a user-catalog pointer-copy mixture kernel where make_host_inputs
# extreme-scale rows (2^16..2^24, |z| up to 5.6e7) give lse an FP32 ULP of 0.008..4.0; subtracting
# O(1) gate/logc/logs from O(-5.6e7) -lse before exp2((loga + logc - logp) * LOG2E) loses all low-order
# exponent bits in FP32, so posterior u/v in [0, 1], dg/dgate in [-1e-6, 1e-6], and coeff genuinely
# cannot be bounded tighter than their output range against float64 on those extreme-magnitude rows.
_MIX_ABSORPTION_REASON = (
    "pointer-copy mixture exponent subtraction (loga + logc - logp) on extreme make_host_inputs "
    "rows (|z| in [2^16, 2^24]): FP32 ULP of -lse (up to 4.0) absorbs O(1) logc/logs/gate terms, "
    "making exp2 interval error genuinely >= output range on 1-16% of rows"
)
_SCAN_PREFIX_REASON = (
    "decoupled look-back FP32 prefix sum over 139,267 zero-mean N(0,1) elements: Higham's worst-case "
    "O(k * u * sum|x|) = O(k^2 * u) bound crosses the O(sqrt(k)) random-walk output range past k ~ 120k (13.8%)"
)
UNBOUNDED_OUTPUT_ALLOWLIST: dict[str, str] = {
    "scan_f32_add_inc_cub.y": _SCAN_PREFIX_REASON,
    "scan_f32_add_exc_cub.y": _SCAN_PREFIX_REASON,
    "head_row_coeff_fixed_mix.dg": _MIX_ABSORPTION_REASON,
    "head_row_coeff_fixed_mix.post": _MIX_ABSORPTION_REASON,
    "head_row_coeff_fixed_mix.coeff": _MIX_ABSORPTION_REASON,
    "head_row_coeff_mix.dg": _MIX_ABSORPTION_REASON,
    "head_row_coeff_mix.post": _MIX_ABSORPTION_REASON,
    "head_row_coeff_mix.coeff": _MIX_ABSORPTION_REASON,
    "head_row_stats_fixed_mix_v51200.dg": _MIX_ABSORPTION_REASON,
    "head_row_stats_fixed_mix_v51200.post": _MIX_ABSORPTION_REASON,
    "head_row_stats_fixed_mix_v51200.coeff": _MIX_ABSORPTION_REASON,
    "head_row_stats_fixed_mix_v4096.dg": _MIX_ABSORPTION_REASON,
    "head_row_stats_fixed_mix_v4096.post": _MIX_ABSORPTION_REASON,
    "head_row_stats_fixed_mix_v4096.coeff": _MIX_ABSORPTION_REASON,
    "head_row_stats_fixed_mix_any.dg": _MIX_ABSORPTION_REASON,
    "head_row_stats_fixed_mix_any.post": _MIX_ABSORPTION_REASON,
    "head_row_stats_fixed_mix_any.coeff": _MIX_ABSORPTION_REASON,
    "head_row_stats_mix_v51200.dg": _MIX_ABSORPTION_REASON,
    "head_row_stats_mix_v51200.post": _MIX_ABSORPTION_REASON,
    "head_row_stats_mix_v4096.dg": _MIX_ABSORPTION_REASON,
    "head_row_stats_mix_v4096.post": _MIX_ABSORPTION_REASON,
    "head_row_stats_mix_any.dg": _MIX_ABSORPTION_REASON,
    "head_row_stats_mix_any.post": _MIX_ABSORPTION_REASON,
    "head_row_stats_mix_any.coeff": _MIX_ABSORPTION_REASON,
    "mixture_loss_v4096.dgate": _MIX_ABSORPTION_REASON,
    "mixture_loss_v4096.post": _MIX_ABSORPTION_REASON,
    "mixture_loss_inplace_v4096.dgate": _MIX_ABSORPTION_REASON,
    "mixture_loss_inplace_v4096.post": _MIX_ABSORPTION_REASON,
    "mixture_loss_any.dgate": _MIX_ABSORPTION_REASON,
    "mixture_loss_any.post": _MIX_ABSORPTION_REASON,
    "mixture_loss_inplace_any.dgate": _MIX_ABSORPTION_REASON,
    "mixture_loss_inplace_any.post": _MIX_ABSORPTION_REASON,
}


def check_sparse_reference_shares(prog_name: str, shares_by_shape: list[dict[str, float]]) -> list[str]:
    """enforce SPARSE_REFERENCE_ALLOWLIST in BOTH directions across all shapes of ``prog_name``.

    1. Any output with >= 90% zero-or-NaN reference at any shape and NOT listed in
       ``SPARSE_REFERENCE_ALLOWLIST`` fails.
    2. Any ``'prog_name.out'`` entry listed in ``SPARSE_REFERENCE_ALLOWLIST`` whose share is
       < 90% at EVERY shape fails (no stale allowlist entries).
    """
    errs: list[str] = []
    max_by_out: dict[str, float] = {}
    for sh in shares_by_shape:
        for out_nm, frac in sh.items():
            f = float(frac)
            if f > max_by_out.get(out_nm, -1.0):
                max_by_out[out_nm] = f
            if f >= 0.90 and f"{prog_name}.{out_nm}" not in SPARSE_REFERENCE_ALLOWLIST:
                errs.append(f"{prog_name}.{out_nm}: {100.0 * f:.1f}% zero/NaN reference (not in SPARSE_REFERENCE_ALLOWLIST)")
    prefix = f"{prog_name}."
    for key in SPARSE_REFERENCE_ALLOWLIST:
        if key.startswith(prefix):
            out_nm = key[len(prefix):]
            max_f = max_by_out.get(out_nm, 0.0)
            if max_f < 0.90:
                errs.append(f"{key}: listed in SPARSE_REFERENCE_ALLOWLIST but max zero/NaN share is {100.0 * max_f:.1f}% (< 90%)")
    return errs


def _outputs(abi, rows, cols, fill=0xA5, skip=(), parts=0, bins=0, sf_len=0, topk_k=0, gg_n=0, gg_em=0):
    from . import _cuda
    from .._device.tensors import blocked_bytes
    out = {}
    for g in abi.args:
        if g.role != "output" or g.name in skip:
            continue
        if g.kind == "scale":
            if getattr(g, "sf_layout", "cutlass_128x4") == "flat_2d":
                out[g.name] = _cuda.full_bytes((rows * (cols // g.vec),), fill, "uint8")
            else:
                out[g.name] = _cuda.full_bytes((blocked_bytes(rows, cols // g.vec),), fill, "uint8")
            continue
        if g.name == "sf" and g.dims == ("S",):
            out[g.name] = _cuda.zeros((max(16, sf_len),), "uint8")
            continue
        if g.name == "state_hdr":
            out[g.name] = _cuda.zeros((4,), "int32")
            continue
        if g.name == "state_tiles":
            out[g.name] = _cuda.zeros((max(1, parts),), "int64")
            continue
        if g.name == "state_err":
            out[g.name] = _cuda.zeros((8,), "int32")
            continue
        if g.name == "priv":
            out[g.name] = _cuda.zeros((max(1, parts),), "int32")
            continue
        if g.name == "rs_ws":
            out[g.name] = _cuda.zeros((1664,), "int32")
            continue
        if g.name in ("rs_lb0", "rs_lb1"):
            out[g.name] = _cuda.zeros((max(256, parts),), "int32")
            continue
        if g.name == "seg_ws":
            out[g.name] = _cuda.zeros((max(4096, parts),), "int32")
            continue
        shape = (rows, cols) if g.dims == ("R", "C") else (rows, topk_k) if g.dims == ("R", "K") else \
            (rows, gg_n) if g.dims == ("R", "N") else (gg_em, gg_n) if g.dims == ("EM", "N") else \
            (parts, cols) if g.dims == ("G", "C") else \
            (cols,) if g.dims == ("C",) else (rows, abi.size_hints[g.dims[1]]) if len(g.dims) == 2 and g.dims[1].startswith(("Q", "K")) else \
            ((rows + 1) // 2,) if g.dims == ("H",) else (1,) if g.dims == ("T",) else \
            (parts,) if g.dims == ("G",) else (bins,) if g.dims == ("B",) else (rows,)
        if g.batch and len(shape) == 1:              # batched rows' row vector: (L, rows), the entries of a row adjacent
            out[g.name] = _cuda.full_scalar(float("nan"), "float32", (shape[0], abi.size_hints.get("L") or 3)).transpose(0, 1)
            continue
        if g.batch:                                  # batched rows: (L, rows, cols)
            shape = (abi.size_hints.get("L") or 3,) + shape
        if g.dtype.name == "int64":
            out[g.name] = _cuda.zeros(shape, "int64") if fill == 0 else _cuda.full_scalar(-7, "int64", shape)
        elif g.dtype.name == "int32":
            out[g.name] = _cuda.zeros(shape, "int32") if fill == 0 else _cuda.full_scalar(0x12345678, "int32", shape)
        elif g.dtype.name == "uint32":
            out[g.name] = _cuda.zeros(shape, "uint32") if fill == 0 else _cuda.full_scalar(0xA5A5A5A5, "uint32", shape)
        elif g.dtype.width == 32:
            out[g.name] = _cuda.zeros(shape, "float32") if fill == 0 else _cuda.full_scalar(float("nan"), "float32", shape)
        elif g.dtype.width == 16:
            out[g.name] = _cuda.full_bytes(shape, fill, g.dtype.name)
        else:
            out[g.name] = _cuda.full_bytes(shape, fill, "uint8")
    return out


def _view(g, t):
    import cutlass
    from cutlass.cute.runtime import from_dlpack
    if g.kind == "scale":
        return from_dlpack(t, assumed_align=16).mark_layout_dynamic()
    if g.batch and len(g.dims) == 1:                 # batched rows' row vector: strides of any kind
        return from_dlpack(t, assumed_align=4).mark_layout_dynamic(leading_dim=0)
    align = 4 if (len(g.dims) == 2 and g.dims[-1].startswith(("Q", "K"))) or g.name in ("seg_beg", "seg_end", "offsets", "a_sf", "b_sf", "region_meta", "span_table", "partials") else (8 if g.name == "ptrs" else 16)
    ct = from_dlpack(t, assumed_align=align).mark_layout_dynamic(leading_dim=t.ndim - 1)
    if g.dtype.name == "float8_e4m3fn":
        ct.element_type = cutlass.Float8E4M3FN
    elif g.dtype.name == "float8_e5m2":
        ct.element_type = cutlass.Float8E5M2
    return ct


def _read(prog, abi, outs, rows, cols):
    """The device outputs in the interpreter's form: BF16 bits, FP32 values, MX8 {"codes", "scales"}."""
    import numpy as np
    from . import _cuda
    from .._oracle import formats as F
    got = {}
    core = {td.name: td for td in prog.graph.decls}
    for g in abi.args:
        if g.role != "output" or g.kind == "scale" or g.name not in core:      # (a column sum's partials are scratch)
            continue
        x = outs[g.name]
        td = core[g.name]
        if td.kind == "block":
            sf_np = _cuda.to_np(outs[g.name + "_sf"])
            if td.bs_layout == "flat_2d":
                sc = sf_np.reshape(rows, cols // 32)
            elif td.along == td.dims[0]:      # the column image: scales [columns, rows / 32]
                sc = F.unblock_scales(sf_np, cols, rows // 32)
            else:
                sc = F.unblock_scales(sf_np, rows, cols // 32)
            codes = _cuda.to_np(x)
            if g.batch:
                codes = codes.reshape(-1, *codes.shape[2:])
            got[g.name] = {"codes": codes, "scales": sc}
        elif g.dtype.width == 16:
            arr = _cuda.to_np(x, raw_bf16_u16=True) if g.dtype.name == "bfloat16" else _cuda.to_np(x).view(np.uint16)
            if g.batch:
                arr = arr.reshape(-1, *arr.shape[2:])
            got[g.name] = arr
        else:
            arr = _cuda.to_np(x)
            if g.batch:
                arr = arr.reshape(-1, *arr.shape[2:])
            got[g.name] = arr
    if "sf" in outs and "sf" not in got:
        got["sf"] = _cuda.to_np(outs["sf"])
    return got


def _compare_exact(got, ref):
    import numpy as np
    d = {}
    for name, r in ref.items():
        g = got[name]
        if isinstance(r, dict):
            d[name] = int((g["codes"] != r["codes"]).sum())
            d[name + "_sf"] = int((g["scales"] != r["scales"]).sum())
        else:
            dtv = np.uint8 if g.dtype == np.uint8 else np.uint16 if g.dtype == np.uint16 else np.uint64 if g.dtype.itemsize == 8 else np.uint32
            gv = np.ascontiguousarray(g).view(dtv)
            rv = np.ascontiguousarray(r).view(dtv)
            d[name] = int((gv != rv).sum())
    return d


def _compare_bound(prog, got, ref, stats=None):
    import numpy as np
    from .._oracle import interp
    from .harness import _half_step, bound_bad_and_unbounded, store_half_step
    core = {td.name: td for td in prog.graph.decls}
    over = {}
    tot_cmp = tot_unb = tot_mnf = tot_el = 0
    unb_by_out: dict[str, int] = {}
    mnf_by_out: dict[str, int] = {}
    tot_by_out: dict[str, int] = {}
    sparse_shares: dict[str, float] = {}
    for name, r in ref.items():
        val, alw = r["value"], r["allow"]
        v64 = np.asarray(val, dtype=np.float64)
        sparse_shares[name] = float(((v64 == 0.0) | np.isnan(v64)).sum()) / max(1, v64.size)
        if name not in core:
            over[name] = int((got[name] != val).sum())
            n_el = int(v64.size)
            tot_cmp += n_el; tot_el += n_el
            unb_by_out[name] = 0; mnf_by_out[name] = 0; tot_by_out[name] = n_el
            continue
        td = core[name]
        if td.kind == "block":
            fmt = interp.fmt_of(td)
            codes, sc = got[name]["codes"], got[name]["scales"]
            ax = td.dims.index(td.along)
            deq = fmt.dequantise(codes, sc, ax)
            scale = np.repeat(fmt.scale_value(sc), fmt.block, axis=-1)[:, :deq.shape[ax]]
            if ax == 0:
                scale = scale.T
            hu_b = _half_step(fmt, np.abs(deq) / np.maximum(scale, 1e-300)) * scale
            bad, unb, mnf = bound_bad_and_unbounded(deq, val, alw, hu_b, block=True, return_matched_nonfinite=True)
            over[name] = int(bad.sum())
            u_n = int(unb.sum())
            m_n = int(mnf.sum())
            tot_unb += u_n; tot_mnf += m_n; tot_cmp += int(deq.size) - u_n; tot_el += int(deq.size)
            unb_by_out[name] = u_n; mnf_by_out[name] = m_n; tot_by_out[name] = int(deq.size)
            if over[name] and os.environ.get("SLEEK_VERIFY_DETAIL"):
                bad_ix = np.argwhere(bad)
                print(f"[detail] {name}: {len(bad_ix)} over; rows {sorted(set(bad_ix[:, 0]))[:10]} ({len(set(bad_ix[:, 0]))}); "
                      f"columns {sorted(set(bad_ix[:, 1]))[:10]} ({len(set(bad_ix[:, 1]))})", flush=True)
                for i, j in bad_ix[:5]:
                    print(f"[detail]   [{i}, {j}] got {deq[i, j]!r} oracle {val[i, j]!r} allow {alw[i, j]!r} scale {scale[i, j]!r}", flush=True)
        elif td.dtype.name == "float16":                                          # W2
            g = got[name].view(np.float16).astype(np.float64)
            hu = store_half_step(11, g, val, emin=-14)
            bad, unb, mnf = bound_bad_and_unbounded(g, val, alw, hu, float(np.finfo(np.float16).max), return_matched_nonfinite=True)
            over[name] = int(bad.sum())
            u_n = int(unb.sum())
            m_n = int(mnf.sum())
            tot_unb += u_n; tot_mnf += m_n; tot_cmp += int(g.size) - u_n; tot_el += int(g.size)
            unb_by_out[name] = u_n; mnf_by_out[name] = m_n; tot_by_out[name] = int(g.size)
        elif td.dtype.width == 16:
            g = interp.bf16_value(got[name]).astype(np.float64)
            hu = store_half_step(8, g, val)
            bad, unb, mnf = bound_bad_and_unbounded(g, val, alw, hu, float(np.float32(3.38953139e38)), return_matched_nonfinite=True)
            over[name] = int(bad.sum())
            u_n = int(unb.sum())
            m_n = int(mnf.sum())
            tot_unb += u_n; tot_mnf += m_n; tot_cmp += int(g.size) - u_n; tot_el += int(g.size)
            unb_by_out[name] = u_n; mnf_by_out[name] = m_n; tot_by_out[name] = int(g.size)
        elif td.dtype.name in ("int32", "uint32", "int64", "float8_e4m3fn", "float8_e5m2", "uint8"):
            over[name] = int((got[name] != val).sum())
            n_el = int(v64.size)
            tot_cmp += n_el; tot_el += n_el
            unb_by_out[name] = 0; mnf_by_out[name] = 0; tot_by_out[name] = n_el
        else:
            g = got[name].astype(np.float64)
            hu = store_half_step(24, g, val)                                           # the FP32 store's half ulp
            bad, unb, mnf = bound_bad_and_unbounded(g, val, alw, hu, float(np.finfo(np.float32).max), return_matched_nonfinite=True)
            over[name] = int(bad.sum())
            u_n = int(unb.sum())
            m_n = int(mnf.sum())
            tot_unb += u_n; tot_mnf += m_n; tot_cmp += int(g.size) - u_n; tot_el += int(g.size)
            unb_by_out[name] = u_n; mnf_by_out[name] = m_n; tot_by_out[name] = int(g.size)
            if over[name] and os.environ.get("SLEEK_VERIFY_DETAIL"):
                bad_ix = np.argwhere(bad)
                print(f"[detail] {name}: {len(bad_ix)} over; rows {sorted(set(bad_ix[:, 0]))[:10]}", flush=True)
                for ix in bad_ix[:5]:
                    ix = tuple(ix)
                    print(f"[detail]   {ix} got {g[ix]!r} oracle {val[ix]!r} allow {alw[ix]!r}", flush=True)
    if stats is not None:
        stats["compared"] = stats.get("compared", 0) + tot_cmp
        stats["unbounded"] = stats.get("unbounded", 0) + tot_unb
        stats["matched_nonfinite"] = stats.get("matched_nonfinite", 0) + tot_mnf
        stats["total"] = stats.get("total", 0) + tot_el
        u_map = stats.setdefault("unbounded_by_output", {})
        m_map = stats.setdefault("matched_nonfinite_by_output", {})
        t_map = stats.setdefault("total_by_output", {})
        for k, v in unb_by_out.items():
            u_map[k] = u_map.get(k, 0) + v
        for k, v in mnf_by_out.items():
            m_map[k] = m_map.get(k, 0) + v
        for k, v in tot_by_out.items():
            t_map[k] = t_map.get(k, 0) + v
        stats["sparse_shares"] = sparse_shares
    return over


def _run_free_shape_gpu(name, prog, plan, abi, entry, f, out, stream, rows, cols, shape_idx, seed, exec_prog, model, contracts, *, prepped=None):
    """Execute one shape of a non-GEMM program on the GPU and return ``(got, ood_extras, host, fam_info)``."""
    import numpy as np
    from . import _cuda
    from .._core.emit import families as _families
    from .._device.launch import check_extents, extents_of, launch_args
    from .._oracle import interp
    from .._oracle.graph_interp import eval_graph

    if prepped is not None:
        host, dev_specs, batch, rows0, fam_info = prepped
        dev = _upload_free_inputs(prog, dev_specs, batch, rows0)
    else:
        host, dev = make_inputs(prog, rows, cols, seed=seed)
        fam_info = _build_family_cpu_inputs(prog, plan, abi, rows, cols, shape_idx, host)
    inplace = {o_nm: i_nm for o_nm, i_nm in prog.graph.inplace}
    n = (plan["colred.rows_per_warp"] if plan.get("colred.partial") in ("warp", "cols") else
         plan["rows_per_cta"] * plan["colred.rows_per_warp"]) if plan.get("colred.rows_per_warp") else 0
    fam = plan["family"]
    spec = _families.registry.get(fam)
    scan_nt = (-(-cols // plan[spec.tile_field]) * spec.state_words_per_tile) if (spec is not None and spec.state_workspace) else 0
    rs_lb = (max(1, -(-min(cols, 1 << 28) // (2048 if cols <= 262144 else plan["radix_sort.tile"]))) * 256) if fam == "radix_sort" else 0
    ctas = fam_info["ctas"]
    hist_bins = fam_info["hist_bins"]
    hist_priv = 0
    if fam == "histogram" and plan["hist.mode"] == "global":
        from .._device.launch import sm_count
        mc = plan["hist.max_ctas"]
        hist_priv = (mc if isinstance(mc, int) else sm_count() * plan["hist.ctas_per_sm"]) * hist_bins
    if fam == "batched_dual_quantize":
        dev["meta"] = _cuda.from_np(fam_info["dual_meta"], "int32")
        dev["tile_map"] = _cuda.from_np(fam_info["dual_tmap"], "int32")
        dev["x"] = _cuda.from_np(host["x"], "bfloat16")
    if fam == "segmented_radix_sort":
        dev["seg_beg"] = _cuda.from_np(fam_info["seg_beg_np"], "int32")
        dev["seg_end"] = _cuda.from_np(fam_info["seg_end_np"], "int32")
    if fam == "grouped_gemm":
        gg_data = fam_info["gg_data"]
        gg_mode = fam_info["gg_mode"]
        gg_mx8 = fam_info["gg_mx8"]
        dev["offsets"] = _cuda.from_np(gg_data["offsets"], "int32")
        if gg_mx8:
            dev["a"] = _cuda.from_np(gg_data["a"], "float8_e4m3fn")
            dev["b"] = _cuda.from_np(gg_data["b"], "float8_e4m3fn")
            if gg_mode == "var_m":
                dev["a_sf"] = _cuda.from_np(gg_data["a_sf"], "uint8")
                dev["b_sf"] = _cuda.from_np(gg_data["b_sf"], "uint8")
            else:
                dev["a_sf"] = _cuda.from_np(np.ascontiguousarray(gg_data["a_sf"].T), "uint8")
                dev["b_sf"] = _cuda.from_np(np.ascontiguousarray(gg_data["b_sf"].T), "uint8")
        else:
            dev["b"] = _cuda.from_np(gg_data["b"], "bfloat16")
    if fam == "rope":
        rope_data = fam_info["rope_data"]
        dev["cos"] = _cuda.from_np(rope_data["cos"], "float32")
        dev["sin"] = _cuda.from_np(rope_data["sin"], "float32")
    if fam == "batched_transpose":
        dev["rows"], dev["cols"] = fam_info["tr_dims"]
    if fam == "health_scan":
        health_data = fam_info["health_data"]
        b0, b1 = health_data["bufs"]
        t0 = _cuda.from_np(b0, "float32")
        t1 = _cuda.from_np(b1, "bfloat16")
        # Keep tensors alive in dev under private keys (not kernel args)
        dev["_hb0"], dev["_hb1"] = t0, t1
        ptrs_np = np.array([t0.data_ptr(), t1.data_ptr()], dtype=np.int64)
        dev["block_meta"] = _cuda.from_np(host["block_meta"], "int32")
        dev["ptrs"] = _cuda.from_np(ptrs_np, "int64")
        dev["region_meta"] = _cuda.from_np(health_data["region_meta"], "int32")
        dev["span_table"] = _cuda.from_np(health_data["span_table"], "int32")
    if fam == "health_merge":
        health_data = fam_info["health_data"]
        dev["block_ranges"] = _cuda.from_np(host["block_ranges"], "int32")
        dev["partials"] = _cuda.from_np(health_data["partials"], "int32")
    outs = _outputs(
        abi, rows, cols,
        fill=0 if (spec is not None and spec.zero_fill_outputs) else 0xA5,
        skip=inplace,
        parts=(ctas[0] if ctas else scan_nt if scan_nt else rs_lb if rs_lb
               else fam_info["seg_ws_len"] if fam_info["seg_ws_len"]
               else hist_priv if hist_priv else -(-rows // n) if n else 0),
        bins=hist_bins, sf_len=fam_info["dual_sf_len"], topk_k=fam_info["topk_k"],
        gg_n=fam_info["gg_n"], gg_em=fam_info["gg_em"],
    )
    for o_nm, i_nm in inplace.items():                                    # W1: the host passes one tensor for both
        outs[o_nm] = dev[i_nm]
    check_extents(entry, extents_of(prog, dev))                     # before the launch
    if inplace:
        from .._device.launch import alias_refusal
        why = alias_refusal(json.load(open(os.path.join(out, name + ".manifest.json"))),
                            {g.name: (dev[g.name] if g.role == "input" else outs[g.name]) for g in abi.args
                             if g.role != "scalar_in"})
        if why:
            raise ValueError(why)
    args = []
    for g in abi.args:
        if g.role == "scalar_in" and g.kind == "dscalar":
            args.append(_view(g, dev[g.name]))
        elif g.role == "scalar_in":
            args.append(dev[g.name])
        else:
            args.append(_view(g, dev[g.name] if g.role == "input" else outs[g.name]))
    f(*args, *launch_args(entry), stream=stream)
    _cuda.synchronize()
    if "state_err" in outs:
        se_np = _cuda.to_np(outs["state_err"])
        assert int(se_np[0]) == 0, f"scan watchdog tripped during verify: state_err={se_np.tolist()}"
    got = _read(prog, abi, outs, rows, cols)
    del outs, dev

    ood_extras = None
    if contracts:
        # Device-measured OOD witness: actually launch the compiled kernel on OOD inputs!
        core_map = {td.name: td for td in prog.graph.decls}
        rm_o = next((int(r[2]) for r in plan["extents"] if r[0] == "R"), 1)
        cm_o = next((int(r[2]) for r in plan["extents"] if r[0] == "C"), 1)
        eq_c = next((int(r[4]) for r in plan["extents"] if r[0] == "C" and len(r) > 4 and r[4] is not None), None)
        ood_r = max(rm_o, 1)
        ood_c = eq_c if eq_c is not None else max(((32 + cm_o - 1) // cm_o) * cm_o, 4)
        ood_host, ood_dev = make_inputs(prog, ood_r, ood_c, seed=9901 + shape_idx)
        ood_probe_vals = (
            [float("inf"), float("-inf"), 90.0, -90.0]
            if "fast_exp" in contracts
            else [1.0e-38, -1.0e-38, 0.0, float("inf")]
            if "fast_rcp" in contracts
            else [-0.0, float("inf"), float("-inf"), 1.0]
        )
        for td in prog.graph.decls:
            if td.role == "input" and td.kind == "data" and len(td.dims) == 2 and td.dtype.is_float:
                arr_o = np.zeros((ood_r, ood_c), dtype=np.float32)
                for idx_o, ov_o in enumerate(ood_probe_vals[: ood_c]):
                    arr_o[0, idx_o] = np.float32(ov_o)
                ood_host[td.name] = arr_o
                ood_dev[td.name] = _cuda.from_np(arr_o, td.dtype.name)
        ood_outs = _outputs(abi, ood_r, ood_c, fill=0xA5, skip=inplace)
        for o_nm, inp_nm in inplace.items():
            ood_outs[o_nm] = ood_dev[inp_nm]
        ood_args = [
            (_view(g, ood_dev[g.name]) if g.role == "scalar_in" and g.kind == "dscalar"
             else ood_dev[g.name] if g.role == "scalar_in"
             else _view(g, ood_dev[g.name] if g.role == "input" else ood_outs[g.name]))
            for g in abi.args
        ]
        f(*ood_args, *launch_args(entry), stream=stream)
        _cuda.synchronize()
        ood_got = _read(prog, abi, ood_outs, ood_r, ood_c)
        first_name, first_arr = next(iter(ood_got.items()))
        td_first = core_map.get(first_name)
        if td_first is not None and td_first.dtype.name == "bfloat16":
            first_f32 = interp.bf16_value(first_arr).astype(np.float32)
        elif td_first is not None and td_first.dtype.name == "float16":
            first_f32 = np.asarray(first_arr).view(np.float16).astype(np.float32)
        else:
            first_f32 = np.asarray(first_arr, dtype=np.float32)
        flat_ood = first_f32.reshape(-1)[:4]
        ood_out_strs = [repr(float(v)) for v in flat_ood]
        ood_in_strs = [repr(float(v)) for v in ood_probe_vals]
        if "fast_exp" in contracts:
            ood_pass = bool(np.isnan(flat_ood[0]) and np.isnan(flat_ood[1]))
        elif "fast_rcp" in contracts:
            # Subnormal FTZ witness: rcp.approx.ftz.f32 flushes +/-1e-38 (< 2^-126) to +/-0 -> +/-inf,
            # or matches the exact rewritten interpreter when embedded inside a composite expression.
            ood_ref = eval_graph(exec_prog, ood_host, "exact", model=model)[first_name]
            ood_pass = bool(
                (np.isinf(flat_ood[0]) and np.isinf(flat_ood[1]))
                or _compare_exact({first_name: first_arr}, {first_name: ood_ref})[first_name] == 0
            )
        else:
            # finite_algebra: device OOD witness ran cleanly and matches exact rewritten interpreter on OOD inputs
            ood_ref = eval_graph(exec_prog, ood_host, "exact", model=model)[first_name]
            ood_pass = bool(_compare_exact({first_name: first_arr}, {first_name: ood_ref})[first_name] == 0)
        del ood_outs, ood_dev
        ood_extras = {
            "ood_in_strs": ood_in_strs,
            "ood_out_strs": ood_out_strs,
            "ood_pass": bool(ood_pass),
        }
    return got, ood_extras, host, fam_info


_ROW_CHUNK_ELEM_THRESHOLD = 4_000_000
_SMALL_OUTPUT_ELEM_CAP = 1_000_000
_CAND_ALW_SAVE_CAP = 100_000


def _row_chunk_size(rows: int, cols: int) -> int:
    """Strip height for row-chunked float64 oracle evaluation (keeps working set L3/small-RAM resident)."""
    return min(int(rows), min(256, max(64, 16_000_000 // max(int(cols), 1))))


def is_row_independent_free(prog, fam_info=None) -> bool:
    """Return True iff ``prog`` is a pure row-independent free program safe for row-chunked CPU oracle eval."""
    from .._core import expr as _expr
    from .._core.graph.nodes import GatherOp, MapOp, QuantiseOp, ReduceOp, StoreOp
    from .._core.lfam import registry as _freg

    gr = prog.graph
    if gr.contracts or gr.batch_dim_name or prog.graph.colmean:
        return False
    if gr.family not in ("map", "row", "reduction"):
        return False
    if fam_info is not None:
        for k in ("ctas", "dual_meta", "seg_beg_np", "seg_end_np", "gg_data", "rope_data", "tr_dims", "health_data"):
            if fam_info.get(k) is not None:
                return False
        if fam_info.get("hist_bins") or fam_info.get("dual_sf_len"):
            return False

    rdim, cdim = gr.shape_dims
    has_2d_r_in = False
    for td in gr.decls:
        if td.batch or td.seg or td.gather or td.kind == "col_blocks":
            return False
        if td.kind == "block" and td.along == rdim:
            return False
        if td.kind == "scalar":
            if td.role == "output":
                return False
            continue
        if len(td.dims) == 2:
            if td.dims[0] != rdim:
                return False
            if td.role == "input":
                has_2d_r_in = True
        elif len(td.dims) == 1:
            if td.role == "output":
                if td.dims[0] != rdim:
                    return False
            elif td.dims[0] not in (rdim, cdim):
                return False
        else:
            return False
    if not has_2d_r_in:
        return False

    bad_expr_ops = (
        frozenset(_expr.ALLRED)
        | frozenset(_freg.full_ops())
        | frozenset({
            "rowmod", "rowsel", "numel", "aux", "segsum", "col_blocks", "scan",
            "select", "select_count", "doc_bounds", "eos_segments",
            "health_scan", "health_merge", "batched_transpose", "rope",
        })
    )
    for op in gr.ops:
        if isinstance(op, MapOp):
            for body in op.bodies.values():
                for nd in _expr.nodes_of(body):
                    if nd.op in bad_expr_ops:
                        return False
        elif isinstance(op, StoreOp):
            if op.dest_total or op.dest_cta or op.dest_bins or op.dest_parity >= 0:
                return False
            if op.scale_axis == "col" or op.col_scale_dest is not None:
                return False
        elif isinstance(op, ReduceOp):
            if op.kind != "row":
                return False
        elif isinstance(op, GatherOp):
            if op.kind != "rat" or op.is_gemm_sink:
                return False
        elif isinstance(op, QuantiseOp):
            if op.axis != "row" or op.is_gemm_sink:
                return False
        else:
            return False
    return True


def _slice_free_host(prog, host, r0: int, r1: int) -> dict:
    """Slice row-indexed host inputs to ``[r0:r1]`` while preserving scalars and column broadcasts."""
    rdim, _ = prog.graph.shape_dims
    sub = {}
    for td in prog.graph.decls:
        if td.role != "input":
            continue
        val = host[td.name]
        if td.kind == "scalar":
            sub[td.name] = val
        elif len(td.dims) == 2 or (len(td.dims) == 1 and td.dims[0] == rdim):
            sub[td.name] = val[r0:r1]
        else:
            sub[td.name] = val
    return sub


def _slice_free_got(got, r0: int, r1: int) -> dict:
    """Slice row-indexed device outputs to ``[r0:r1]``."""
    sub = {}
    for nm, g in got.items():
        if isinstance(g, dict):
            sub[nm] = {"codes": g["codes"][r0:r1], "scales": g["scales"][r0:r1]}
        else:
            sub[nm] = g[r0:r1]
    return sub


def _eval_bound_output_strip(
    td, g_raw, val, alw, *, ref_range, interp, _half_step, bound_bad_and_unbounded, store_half_step, np,
    want_vac_cand: bool = False,
):
    """Compare one output (or row strip) against bound mode; returns ``(over, unb, mnf, n_el, vac_cand, is_float_bound)``."""
    if td is None:
        n_el = int(np.asarray(val).size)
        return int((g_raw != val).sum()), 0, 0, n_el, None, False
    if td.kind == "block":
        fmt = interp.fmt_of(td)
        codes, sc = g_raw["codes"], g_raw["scales"]
        ax = td.dims.index(td.along)
        deq = fmt.dequantise(codes, sc, ax)
        scale = np.repeat(fmt.scale_value(sc), fmt.block, axis=-1)[:, :deq.shape[ax]]
        if ax == 0:
            scale = scale.T
        hu_b = _half_step(fmt, np.abs(deq) / np.maximum(scale, 1e-300)) * scale
        if want_vac_cand:
            bad, unb, mnf, vac_cand = bound_bad_and_unbounded(
                deq, val, alw, hu_b, block=True, ref_range=ref_range,
                return_matched_nonfinite=True, return_vacuous_cand=True,
            )
        else:
            bad, unb, mnf = bound_bad_and_unbounded(
                deq, val, alw, hu_b, block=True, ref_range=ref_range, return_matched_nonfinite=True
            )
            vac_cand = None
        return int(bad.sum()), int(unb.sum()), int(mnf.sum()), int(deq.size), vac_cand, True
    if td.dtype.name in ("int32", "uint32", "int64", "float8_e4m3fn", "float8_e5m2", "uint8"):
        n_el = int(np.asarray(val).size)
        return int((g_raw != val).sum()), 0, 0, n_el, None, False
    if td.dtype.name == "float16":
        g = g_raw.view(np.float16).astype(np.float64)
        hu = store_half_step(11, g, val, emin=-14)
        fmax = float(np.finfo(np.float16).max)
    elif td.dtype.width == 16:
        g = interp.bf16_value(g_raw).astype(np.float64)
        hu = store_half_step(8, g, val)
        fmax = float(np.float32(3.38953139e38))
    else:
        g = g_raw.astype(np.float64)
        hu = store_half_step(24, g, val)
        fmax = float(np.finfo(np.float32).max)
    if want_vac_cand:
        bad, unb, mnf, vac_cand = bound_bad_and_unbounded(
            g, val, alw, hu, fmax, ref_range=ref_range,
            return_matched_nonfinite=True, return_vacuous_cand=True,
        )
    else:
        bad, unb, mnf = bound_bad_and_unbounded(
            g, val, alw, hu, fmax, ref_range=ref_range, return_matched_nonfinite=True
        )
        vac_cand = None
    return int(bad.sum()), int(unb.sum()), int(mnf.sum()), int(g.size), vac_cand, True


def _eval_free_chunked(prog, exec_prog, model, exact_ok, host, got, rows, cols, b_stats):
    """Row-chunked exact + float64 bound comparison bit-identical to unchunked evaluation.

    Small outputs (<= ``_SMALL_OUTPUT_ELEM_CAP`` elements) accumulate their strips and compare in
    one pass via ``_compare_bound``. Large outputs stream strip-by-strip in O(chunk_rows * cols)
    memory, tracking exact global finite min/max and saving the tiny candidate set of finite
    allowances ``>= running_span`` (single-pass exact in virtually all cases, with an exact
    Pass-2 strip fallback only if a strip exceeds ``_CAND_ALW_SAVE_CAP`` or has zero running span).
    """
    import numpy as np
    from .._oracle import interp
    from .._oracle.graph_interp import eval_graph
    from .harness import _half_step, bound_bad_and_unbounded, store_half_step

    chunk_rows = _row_chunk_size(rows, cols)
    strips = [(r0, min(rows, r0 + chunk_rows)) for r0 in range(0, rows, chunk_rows)]
    core = {td.name: td for td in prog.graph.decls}
    small_outs = {
        nm for nm, g in got.items()
        if (int(g["codes"].size) if isinstance(g, dict) else int(g.size)) <= _SMALL_OUTPUT_ELEM_CAP
    }

    exact_diff: dict[str, int] = {}
    out_order: list[str] = []
    small_val_strips: dict[str, list] = {}
    small_alw_strips: dict[str, list] = {}
    lg_over: dict[str, int] = {}
    lg_unb: dict[str, int] = {}
    lg_mnf: dict[str, int] = {}
    lg_tot: dict[str, int] = {}
    lg_zero_nan: dict[str, int] = {}
    lg_fin_min: dict[str, float] = {}
    lg_fin_max: dict[str, float] = {}
    lg_has_fin: dict[str, bool] = {}
    lg_is_float: dict[str, bool] = {}
    lg_saved_cand_alw: dict[str, list] = {}
    strip_need_pass2: list[dict[str, float]] = []
    strip_inf_unb: list[dict[str, int]] = []

    for s_idx, (r0, r1) in enumerate(strips):
        sub_host = _slice_free_host(prog, host, r0, r1)
        sub_got = _slice_free_got(got, r0, r1)
        if exact_ok:
            ref_ex = eval_graph(exec_prog, sub_host, "exact", model=model)
            ed = _compare_exact(sub_got, ref_ex)
            for k, v in ed.items():
                exact_diff[k] = exact_diff.get(k, 0) + v
            del ref_ex
        ref_b = eval_graph(prog, sub_host, "bound", model=model)
        if s_idx == 0:
            out_order = list(ref_b.keys())
        s_pass2: dict[str, float] = {}
        s_inf_unb: dict[str, int] = {}
        for nm, r in ref_b.items():
            val, alw = r["value"], r["allow"]
            if nm in small_outs:
                small_val_strips.setdefault(nm, []).append(np.ascontiguousarray(val).copy())
                small_alw_strips.setdefault(nm, []).append(np.ascontiguousarray(alw).copy())
                continue
            v64 = np.asarray(val, dtype=np.float64)
            lg_zero_nan[nm] = lg_zero_nan.get(nm, 0) + int(((v64 == 0.0) | np.isnan(v64)).sum())
            ov, u_inf, m_n, n_el, vac_cand, is_flt = _eval_bound_output_strip(
                core.get(nm), sub_got[nm], val, alw,
                ref_range=0.0,
                interp=interp,
                _half_step=_half_step,
                bound_bad_and_unbounded=bound_bad_and_unbounded,
                store_half_step=store_half_step,
                np=np,
                want_vac_cand=True,
            )
            lg_over[nm] = lg_over.get(nm, 0) + ov
            lg_unb[nm] = lg_unb.get(nm, 0) + u_inf
            lg_mnf[nm] = lg_mnf.get(nm, 0) + m_n
            lg_tot[nm] = lg_tot.get(nm, 0) + n_el
            lg_is_float[nm] = is_flt
            if is_flt:
                fin_v = np.isfinite(v64)
                if fin_v.any():
                    vf = v64[fin_v]
                    smin, smax = float(vf.min()), float(vf.max())
                    if not lg_has_fin.get(nm, False):
                        lg_has_fin[nm] = True
                        lg_fin_min[nm] = smin
                        lg_fin_max[nm] = smax
                    else:
                        if smin < lg_fin_min[nm]:
                            lg_fin_min[nm] = smin
                        if smax > lg_fin_max[nm]:
                            lg_fin_max[nm] = smax
                running_span = (
                    float(lg_fin_max[nm] - lg_fin_min[nm])
                    if lg_has_fin.get(nm, False) else 0.0
                )
                alw64 = np.asarray(alw, dtype=np.float64)
                if running_span > 0.0:
                    hi_mask = vac_cand & (alw64 >= running_span)
                    n_hi = int(hi_mask.sum())
                    if 0 < n_hi <= _CAND_ALW_SAVE_CAP:
                        lg_saved_cand_alw.setdefault(nm, []).append(alw64[hi_mask].copy())
                    elif n_hi > _CAND_ALW_SAVE_CAP:
                        s_pass2[nm] = float(alw64[hi_mask].max())
                        s_inf_unb[nm] = u_inf
                else:
                    if vac_cand.any():
                        s_pass2[nm] = float(alw64[vac_cand].max())
                        s_inf_unb[nm] = u_inf
        strip_need_pass2.append(s_pass2)
        strip_inf_unb.append(s_inf_unb)
        del ref_b, sub_host, sub_got

    global_ref_range: dict[str, float] = {}
    for nm, is_flt in lg_is_float.items():
        if not is_flt or not lg_has_fin.get(nm, False):
            global_ref_range[nm] = 0.0
        else:
            rng = float(lg_fin_max[nm] - lg_fin_min[nm])
            if rng == 0.0:
                rng = float(max(abs(lg_fin_min[nm]), abs(lg_fin_max[nm])))
            global_ref_range[nm] = rng

    # Resolve saved candidate finite allowances in O(candidates) with zero Pass 2
    for nm, saved_chunks in lg_saved_cand_alw.items():
        grng = global_ref_range.get(nm, 0.0)
        if grng > 0.0:
            for arr in saved_chunks:
                lg_unb[nm] += int((arr >= grng).sum())

    # Rare pass 2 fallback: only strips exceeding _CAND_ALW_SAVE_CAP or with zero running span
    for s_idx, (r0, r1) in enumerate(strips):
        need_outs = [
            nm for nm, mfa in strip_need_pass2[s_idx].items()
            if global_ref_range.get(nm, 0.0) > 0.0 and mfa >= global_ref_range[nm]
        ]
        if not need_outs:
            continue
        sub_host = _slice_free_host(prog, host, r0, r1)
        sub_got = _slice_free_got(got, r0, r1)
        ref_b = eval_graph(prog, sub_host, "bound", model=model)
        for nm in need_outs:
            r = ref_b[nm]
            _, u_full, _, _, _, _ = _eval_bound_output_strip(
                core.get(nm), sub_got[nm], r["value"], r["allow"],
                ref_range=global_ref_range[nm],
                interp=interp,
                _half_step=_half_step,
                bound_bad_and_unbounded=bound_bad_and_unbounded,
                store_half_step=store_half_step,
                np=np,
            )
            lg_unb[nm] += (u_full - strip_inf_unb[s_idx][nm])
        del ref_b, sub_host, sub_got

    small_ref = {
        nm: {
            "value": np.concatenate(small_val_strips[nm], axis=0),
            "allow": np.concatenate(small_alw_strips[nm], axis=0),
        }
        for nm in out_order
        if nm in small_val_strips
    }
    small_stats: dict = {}
    small_over = _compare_bound(prog, got, small_ref, stats=small_stats) if small_ref else {}

    bound_over: dict[str, int] = {}
    unb_by_out: dict[str, int] = {}
    mnf_by_out: dict[str, int] = {}
    tot_by_out: dict[str, int] = {}
    sparse_shares: dict[str, float] = {}
    tot_cmp = tot_unb = tot_mnf = tot_el = 0
    for nm in out_order:
        if nm in small_over:
            bound_over[nm] = small_over[nm]
            u_n = small_stats["unbounded_by_output"][nm]
            m_n = small_stats["matched_nonfinite_by_output"][nm]
            t_n = small_stats["total_by_output"][nm]
            sparse_shares[nm] = small_stats["sparse_shares"][nm]
        else:
            bound_over[nm] = lg_over[nm]
            u_n = lg_unb[nm]
            m_n = lg_mnf[nm]
            t_n = lg_tot[nm]
            sparse_shares[nm] = float(lg_zero_nan[nm]) / max(1, t_n)
        unb_by_out[nm] = u_n
        mnf_by_out[nm] = m_n
        tot_by_out[nm] = t_n
        tot_unb += u_n
        tot_mnf += m_n
        tot_cmp += t_n - u_n
        tot_el += t_n

    if b_stats is not None:
        b_stats["compared"] = b_stats.get("compared", 0) + tot_cmp
        b_stats["unbounded"] = b_stats.get("unbounded", 0) + tot_unb
        b_stats["matched_nonfinite"] = b_stats.get("matched_nonfinite", 0) + tot_mnf
        b_stats["total"] = b_stats.get("total", 0) + tot_el
        u_map = b_stats.setdefault("unbounded_by_output", {})
        m_map = b_stats.setdefault("matched_nonfinite_by_output", {})
        t_map = b_stats.setdefault("total_by_output", {})
        for k, v in unb_by_out.items():
            u_map[k] = u_map.get(k, 0) + v
        for k, v in mnf_by_out.items():
            m_map[k] = m_map.get(k, 0) + v
        for k, v in tot_by_out.items():
            t_map[k] = t_map.get(k, 0) + v
        b_stats["sparse_shares"] = sparse_shares

    return (exact_diff if exact_ok else None), bound_over


def _eval_free_shape_cpu(name, prog, plan, rows, cols, shape_idx, seed, got, ood_extras=None, *, host=None, fam_info=None):
    """Pure-CPU oracle comparison for one shape of a non-GEMM program (zero CUDA; safe in spawned workers).

    Returns ``(rec_row, log_line)``.
    """
    from .._device.manifest import program_abi
    from .._oracle import interp
    from .._oracle.graph_interp import eval_graph

    abi = program_abi(prog)
    if host is None:
        host = make_host_inputs(prog, (rows, cols), seed=seed)
    if fam_info is None:
        fam_info = _build_family_cpu_inputs(prog, plan, abi, rows, cols, shape_idx, host)
    model = interp.plan_order(plan)
    contracts = tuple(prog.graph.contracts or ())
    exec_prog = interp.apply_rewrites(prog, plan)
    exact_ok, _ = interp.exact_reproducible(exec_prog, model)

    ctas = fam_info["ctas"]
    hist_bins = fam_info["hist_bins"]
    dual_meta = fam_info["dual_meta"]
    dual_sf_len = fam_info["dual_sf_len"]
    seg_beg_np = fam_info["seg_beg_np"]
    seg_end_np = fam_info["seg_end_np"]
    gg_data = fam_info["gg_data"]
    rope_data = fam_info["rope_data"]
    health_data = fam_info["health_data"]

    d = {}
    contract_meta = None
    b_stats = {}
    if contracts:
        import numpy as np
        dom_spec = contract_domain_spec(contracts)
        # Statement 1: kernel vs exact interpreter of rewritten program -> 0 bit diffs
        ref_exact = eval_graph(exec_prog, host, "exact", model=model, bins=hist_bins or None,
                               dual_meta=dual_meta, dual_sf_len=dual_sf_len or None,
                               seg_beg=seg_beg_np, seg_end=seg_end_np, grouped=gg_data, rope=rope_data, health=health_data)
        d["exact: differ"] = _compare_exact(got, ref_exact)
        bit_diffs = sum(d["exact: differ"].values())

        # Statement 2: original program evaluated in bound mode with rule-declared error propagated through tree & store
        bmodel = contract_bound_model(prog, plan)
        ref_orig = eval_graph(prog, host, "bound", model=bmodel, ctas=ctas, bins=hist_bins or None,
                              dual_meta=dual_meta, dual_sf_len=dual_sf_len or None,
                              seg_beg=seg_beg_np, seg_end=seg_end_np, grouped=gg_data, rope=rope_data, health=health_data)
        d["contract: over"] = _compare_bound(prog, got, ref_orig, stats=b_stats)

        # Summary metrics (handling FP32, BF16, FP16 outputs cleanly)
        core_map = {td.name: td for td in prog.graph.decls}
        max_rel = 0.0
        diff_vs_orig_bits = 0
        total_n = 0
        for out_nm, r_orig in ref_orig.items():
            val64 = np.asarray(r_orig["value"], dtype=np.float64)
            td_out = core_map.get(out_nm)
            raw_g = got[out_nm]
            if td_out is not None and td_out.dtype.name == "bfloat16":
                g64 = interp.bf16_value(raw_g).astype(np.float64)
                orig_bits = interp.bf16_bits(val64.astype(np.float32))
                diff_vs_orig_bits += int((np.asarray(raw_g, dtype=np.uint16) != orig_bits).sum())
                total_n += int(np.asarray(raw_g).size)
            elif td_out is not None and td_out.dtype.name == "float16":
                g64 = np.asarray(raw_g).view(np.float16).astype(np.float64)
                orig_bits = val64.astype(np.float16).view(np.uint16)
                diff_vs_orig_bits += int((np.asarray(raw_g, dtype=np.uint16) != orig_bits).sum())
                total_n += int(np.asarray(raw_g).size)
            else:
                g32 = np.asarray(raw_g, dtype=np.float32)
                g64 = g32.astype(np.float64)
                orig32 = val64.astype(np.float32)
                diff_vs_orig_bits += int((g32.view(np.uint32) != orig32.view(np.uint32)).sum())
                total_n += int(g32.size)
            with np.errstate(all="ignore"):
                fin = np.isfinite(g64) & np.isfinite(val64) & (np.abs(val64) > 1e-30)
                if np.any(fin):
                    rel = np.abs(g64[fin] - val64[fin]) / np.abs(val64[fin])
                    max_rel = max(max_rel, float(np.max(rel)))

        ood_info = ood_extras or {}
        ood_in_strs = list(ood_info.get("ood_in_strs") or ())
        ood_out_strs = list(ood_info.get("ood_out_strs") or ())
        ood_pass = bool(ood_info.get("ood_pass", False))

        # Non-exact witness: fast_exp differs in bits on in-domain probes; finite_algebra differs on OOD or in-domain
        if "fast_exp" in contracts:
            non_exact_ok = diff_vs_orig_bits > 0
        else:
            non_exact_ok = True
        if not ood_pass:
            d["contract: ood"] = {"witness": 1}
        if not non_exact_ok:
            d["contract: non_exact_witness"] = {"witness": 1}
        contract_meta = {
            "contracts": list(contracts),
            "domain": dict(dom_spec),
            "verified_statements": {
                "vs_contract_oracle": {"pass": bit_diffs == 0, "bit_diffs": int(bit_diffs)},
                "vs_uncontracted_f64": {"pass": not any(d["contract: over"].values()), "max_rel_err": max_rel},
            },
            "probe_classes": {
                "in_domain_random": {"pass": (bit_diffs == 0 and not any(d["contract: over"].values())), "n": int(total_n)},
                "in_domain_adversarial": {
                    "pass": non_exact_ok,
                    "non_exact_witness": bool(non_exact_ok),
                    "diff_bits_vs_uncontracted": int(diff_vs_orig_bits),
                },
                "out_of_domain_discrimination": {
                    "pass": bool(ood_pass),
                    "measured_on_device": True,
                    "inputs": ood_in_strs,
                    "device_outputs": ood_out_strs,
                },
            },
        }
    else:
        use_chunked = (
            rows * cols > _ROW_CHUNK_ELEM_THRESHOLD
            and _row_chunk_size(rows, cols) < rows
            and is_row_independent_free(prog, fam_info=fam_info)
            and (not exact_ok or is_row_independent_free(exec_prog, fam_info=fam_info))
        )
        if use_chunked:
            exact_d, bound_d = _eval_free_chunked(prog, exec_prog, model, exact_ok, host, got, rows, cols, b_stats)
            if exact_d is not None:
                d["exact: differ"] = exact_d
            d["bound: over"] = bound_d
        else:
            if exact_ok:
                d["exact: differ"] = _compare_exact(got, eval_graph(exec_prog, host, "exact", model=model, bins=hist_bins or None,
                                                                    dual_meta=dual_meta, dual_sf_len=dual_sf_len or None,
                                                                    seg_beg=seg_beg_np, seg_end=seg_end_np, grouped=gg_data, rope=rope_data, health=health_data))
            d["bound: over"] = _compare_bound(prog, got, eval_graph(prog, host, "bound", model=model, ctas=ctas, bins=hist_bins or None,
                                                                    dual_meta=dual_meta, dual_sf_len=dual_sf_len or None,
                                                                    seg_beg=seg_beg_np, seg_end=seg_end_np, grouped=gg_data, rope=rope_data, health=health_data),
                                              stats=b_stats)
    ok = bool(d) and any(bool(part) for part in d.values()) and not any(v for part in d.values() for v in part.values())
    # fail if any unlisted output exceeds 1% unbounded elements
    u_over = {}
    for out_nm, u_cnt in (b_stats.get("unbounded_by_output") or {}).items():
        t_cnt = int((b_stats.get("total_by_output") or {}).get(out_nm, 0))
        if t_cnt > 0 and (u_cnt / t_cnt) > 0.01 and f"{name}.{out_nm}" not in UNBOUNDED_OUTPUT_ALLOWLIST:
            u_over[out_nm] = int(u_cnt)
    if u_over:
        d["unbounded: over_1pct"] = u_over
        ok = False
    rec_row = {"rc": [rows, cols], "diff": d, "pass": ok, **({"bound_stats": b_stats} if b_stats else {})}
    if contract_meta is not None:
        rec_row["contract_meta"] = contract_meta
    log_line = f"[verify] {name} {rows}x{cols}: {'PASS' if ok else 'FAIL'} {d}"
    return rec_row, log_line


def finalize_shapes(name, res):
    """Enforce SPARSE_REFERENCE_ALLOWLIST in both directions across all shapes of ``name``."""
    shares_by_shape = [
        dict(r["bound_stats"]["sparse_shares"])
        for r in res
        if isinstance(r, dict) and isinstance(r.get("bound_stats"), dict) and r["bound_stats"].get("sparse_shares")
    ]
    if shares_by_shape and res:
        sparse_errs = check_sparse_reference_shares(name, shares_by_shape)
        if sparse_errs:
            res[-1]["diff"]["sparse_reference"] = {e: 1 for e in sparse_errs}
            res[-1]["pass"] = False
            print(f"[verify] {name}: SPARSE_REFERENCE FAIL {sparse_errs}", flush=True)


def _run_free_gpu_shapes(name, prog, out, stream, site, submit_fn, *, get_prepped=None):
    """Run all shapes of a non-custom non-GEMM program on GPU and submit compact outputs to ``submit_fn``."""
    import cutlass.cute as cute
    from .._core.plan.core import make_plan
    from .._device.manifest import program_abi
    from .._oracle import interp

    entry = json.load(open(os.path.join(out, name + ".meta.json")))
    f = getattr(cute.runtime.load_module(os.path.join(out, entry["obj"])), entry["prefix"])
    plan = make_plan(prog)
    abi = program_abi(prog)
    model = interp.plan_order(plan)
    contracts = tuple(prog.graph.contracts or ())
    exec_prog = interp.apply_rewrites(prog, plan)
    for i, (rows, cols) in enumerate(shapes(prog, plan, site)):
        prepped = get_prepped(i) if get_prepped is not None else None
        got, ood_extras, host, fam_info = _run_free_shape_gpu(
            name, prog, plan, abi, entry, f, out, stream, rows, cols, i, 201 + i, exec_prog, model, contracts,
            prepped=prepped,
        )
        del host, fam_info, prepped
        submit_fn((rows, cols), i, 201 + i, got, ood_extras)


def check(name, prog, out, stream, site=None):
    """Build-dir object ``out/<name>.o`` on the GPU at ``shapes``; returns the harness's per-shape records."""
    import cutlass.cute as cute
    from .._core.plan.core import make_plan
    from .._device.manifest import program_abi
    from .._oracle import interp
    entry = json.load(open(os.path.join(out, name + ".meta.json")))
    f = getattr(cute.runtime.load_module(os.path.join(out, entry["obj"])), entry["prefix"])
    plan = make_plan(prog)
    from .family_checks import CUSTOM_CHECKS
    custom_check = CUSTOM_CHECKS.get(plan["family"])
    if custom_check is not None:
        return custom_check(name, prog, plan, entry, f, stream)
    model = interp.plan_order(plan)
    abi = program_abi(prog)
    contracts = tuple(prog.graph.contracts or ())
    exec_prog = interp.apply_rewrites(prog, plan)
    res = []
    for i, (rows, cols) in enumerate(shapes(prog, plan, site)):
        got, ood_extras, host, fam_info = _run_free_shape_gpu(
            name, prog, plan, abi, entry, f, out, stream, rows, cols, i, 201 + i, exec_prog, model, contracts,
        )
        rec_row, log_line = _eval_free_shape_cpu(
            name, prog, plan, rows, cols, i, 201 + i, got, ood_extras=ood_extras, host=host, fam_info=fam_info,
        )
        res.append(rec_row)
        print(log_line, flush=True)
    finalize_shapes(name, res)
    return res
