# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""GPU verification of a program's exported object against the interpreter (and, optionally, a reference adapter).

Each program is run on interpreter-quantised inputs (operands.py) at 1024 x 768 x 512 and 4096 x 3072 x
768 (more tiles than SMs: the persistent tile loop runs), and a site program also at its site shape.
Outputs start as 0xA5 bytes (taps as 0), so a passing comparison also shows every byte was written.

  exact    where the interpreter's exact mode reproduces the program (no transcendental function, no
           product feeding a sum: ``interp.exact_reproducible``), the program's sibling kernel -- the
           same operands and K loop, the FP32 accumulator stored exactly as three BF16 parts
           (``interp.sibling``) -- runs on the same inputs, and every output byte must equal the exact
           mode's on that accumulator: BF16 bits, every code, every scale byte, the tap's bits
  bound    always: every output within the interpreter's float64 bound (bound mode on the dequantised
           product, streamed by row chunks): |got - value| <= allowance + half an output step (a BF16
           ulp, or half the code spacing at the block's own scale); the tap within its allowance
  adapter  with ``--adapter`` and an adapter module configured via ``SLEEK_VERIFY_ADAPTER``, a program
           named in ``adapter.SITE`` is also compared with the adapter's output at its site shape

``python -m sleek.dsl verify`` (the parent, on the CPU) builds what is missing, then runs the GPU part as a
child process through the runner hook (runner.py); results go to build/verify_<stamp>.json.
"""
import datetime
import json
import os
import sys

SHAPES = [(1024, 768, 512), (4096, 3072, 768)]
SITE_SHAPE = {"up_projection": (32768, 3072, 768), "down_projection": (32768, 768, 3072), "attn_out_projection": (32768, 768, 768),

              "mlp_backward": (3072, 32768, 768), "up_projection_fp4": (32768, 3072, 768),
              "gemm_bf16_rr": (32768, 2304, 768), "gemm_bf16_rc": (4096, 51200, 768),
              "gemm_add_bf16_rr": (32768, 768, 3072), "gemm_act_bf16_rr": (32768, 3072, 768)}
# a program without a product at its user-catalog site: (rows, columns), from M0's step trace
# the launch grids of the hand-written kernel each replaces:
# - quantize_rows: QuantizeRows' costliest call, 4 a replay at 105 us, grid 6912 x 128 threads, one a 32-element
#   block: 28311552 elements, Muon's 48 Gram matrices of 768 x 768 as rows of 768;
# - rms_norm: RMSNormForward, grid 4096 x 8 rows: 32768 tokens of 768;
# - sum_squares: Muon's Norm.first, its most frequent call (12 a replay), grid (1152, 2) of 8 warps, one a
#   256-element chunk: 2 matrices of 3072 x 768 as 18432 rows of 256.
FREE_SITE_SHAPE = {"quantize_rows": (36864, 768), "rms_norm": (32768, 768), "sum_squares": (18432, 256)}


def _load_reference_adapter(spec: str | None = None):
    """Optionally load an external reference adapter from a file path (``spec`` or ``SLEEK_VERIFY_ADAPTER``)."""
    import importlib.util
    from pathlib import Path
    target = spec if isinstance(spec, str) and spec else os.environ.get("SLEEK_VERIFY_ADAPTER", "")
    if not target:
        return None
    p = Path(target)
    if not p.is_file():
        return None
    sp = importlib.util.spec_from_file_location("sleek_verify_adapter", str(p))
    mod = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(mod)
    return mod


def shapes_of(name, with_adapter=False):
    """The shapes a program is verified at: the two standard shapes, any site shape, and with
    an active reference adapter any additional site shape declared by that adapter."""
    out = SHAPES + ([SITE_SHAPE[name]] if name in SITE_SHAPE else [])
    if with_adapter:
        nl = _load_reference_adapter()
        if nl is not None and name in nl.SITE and nl.SHAPE[nl.SITE[name]] not in out:
            out.append(nl.SHAPE[nl.SITE[name]])
    return out


def describe(prog, name, with_adapter=False, cat=None, shapes=None, adapter_every=False):
    """The check a program's baseline records. ``shapes``, ``adapter_every``: as check_program's."""
    from .._device.manifest import program_abi
    from .._oracle.interp import apply_rewrites, exact_reproducible
    gr = prog.graph
    is_gemm = program_abi(prog).is_gemm
    if is_gemm and gr.batch:                                        # a batched program
        from . import batched
        return batched.describe(prog, name, cat, shapes)
    if not is_gemm:                                                 # map, row, reduction, model_ops, attention
        from .._core.plan.core import make_plan
        from . import free
        return free.describe(prog, make_plan(prog), FREE_SITE_SHAPE.get(name))
    nl = _load_reference_adapter() if with_adapter else None
    site_map = nl.SITE if nl is not None else {}
    shape_map = nl.SHAPE if nl is not None else {}
    from .._core.plan.core import make_plan
    from .._oracle.interp import plan_order
    plan = make_plan(prog)
    contracts = tuple(gr.contracts or ())
    sh = ", ".join(f"{m}x{n}x{k}" for m, n, k in (shapes if shapes is not None else
                                                  shapes_of(name, with_adapter and name in site_map)))
    if contracts:
        return (
            f"contract ({', '.join(contracts)}): statement 1 exact on sibling's accumulator vs rewritten program; "
            f"statement 2 bound mode with rule-declared error vs original program; device OOD witness (at {sh})"
        )
    ok, why = exact_reproducible(apply_rewrites(prog, plan), plan_order(plan))         # the epilogue's contraction
    parts = ["interpreter, exact mode on the sibling's accumulator: every output bit for bit"
             + (" (at the shapes the sibling's own rule admits)" if shapes is not None else "") if ok else
             f"interpreter, exact mode not applicable ({why})",
             "interpreter, bound mode: every output within the float64 bound"]
    if with_adapter and name in site_map and adapter_every:
        parts.append(f"adapter {site_map[name]} site bit for bit at every shape it takes (a refusal recorded, not failed)")
    elif with_adapter and name in site_map:
        m, n, k = shape_map[site_map[name]]
        parts.append(f"adapter {site_map[name]} site bit for bit at {m}x{n}x{k}")
    return "; ".join(parts) + f" (at {sh})"


# ------------------------------------------------------------------------------ comparisons
def _half_step(fmt, mag):
    """Half the code spacing at magnitude ``mag`` (in units of the block's scale)."""
    import numpy as np
    if fmt.elem == "e2m1":
        step = np.where(mag < 2, 0.5, np.where(mag < 4, 1.0, 2.0))
    elif fmt.elem == "e5m2":
        step = np.where(mag < 2.0 ** -14, 2.0 ** -16, np.ldexp(1.0, np.frexp(np.maximum(mag, 2.0 ** -14))[1] - 3))
    else:
        step = np.where(mag < 2.0 ** -6, 2.0 ** -9, np.ldexp(1.0, np.frexp(np.maximum(mag, 2.0 ** -6))[1] - 4))
    return step / 2


def store_half_step(bits, g, val, emin=-126):
    """Half the step of a BF16 (``bits`` 8), FP16 (11, ``emin`` -14) or FP32 (24) store at the larger of |g| and |value|:
    2^(e - bits - 1), e the frexp exponent, and at least half the subnormal spacing (2^(emin - bits): BF16 2^-134, FP16
    2^-25, FP32 2^-150), the step below the smallest normal (rms_norm's y meets it;
    evidence/store-subnormal-step.md)."""
    import numpy as np
    e = np.frexp(np.maximum(np.abs(g), np.abs(val)))[1]
    return np.ldexp(1.0, np.maximum(e - bits - 1, emin - bits))


FILL = 0xA5          # the byte every output is filled with before a launch (a pick's unwritten rows keep it)


def bound_bad_and_unbounded(
    g, val, alw, hu, fmax=None, *, block=False, ref_range=None,
    return_matched_nonfinite=False, return_vacuous_cand=False,
):
    """Strict non-finite-aware bound check shared by all bound-comparison branches.

    Returns ``(bad, unbounded)`` boolean arrays (or ``(bad, unbounded, matched_nonfinite)`` when
    ``return_matched_nonfinite=True``):
      - A NaN allowance ``alw`` is ALWAYS ``bad`` (oracle fault).
      - Device NaN where reference ``val`` is NaN (with non-NaN ``alw``), and device
        ``+-inf`` where ``val`` is the same ``+-inf`` (with non-NaN ``alw``), count as compared
        and equal (``bad=False, unbounded=False, matched_nonfinite=True``).
      - Any other NaN or infinity mismatch (NaN vs finite, +inf vs -inf, +-inf vs finite outside
        overflow) is ALWAYS ``bad``.
      - On finite elements (not matched non-finite), an explicit ``+inf`` allowance OR a vacuous
        finite allowance (``alw >= ref_range``, where ``ref_range`` is ``max(val) - min(val)``,
        or ``max(|val|)`` when constant non-zero) is counted as ``unbounded``.
    """
    import numpy as np
    g = np.asarray(g, dtype=np.float64)
    val = np.asarray(val, dtype=np.float64)
    alw = np.asarray(alw, dtype=np.float64)
    hu = np.asarray(hu, dtype=np.float64)
    with np.errstate(invalid="ignore"):
        alw_nan = np.isnan(alw)
        both_nan = (~alw_nan) & np.isnan(g) & np.isnan(val)
        both_inf = (~alw_nan) & np.isinf(g) & np.isinf(val) & (np.sign(g) == np.sign(val))
        matched_nonfinite = both_nan | both_inf
        if ref_range is None:
            fin_v = np.isfinite(val)
            if fin_v.any():
                v_fin = val[fin_v]
                rng = float(v_fin.max() - v_fin.min())
                if rng == 0.0:
                    rng = float(np.abs(v_fin).max())
            else:
                rng = 0.0
        else:
            rng = float(ref_range)
        nan_bad = alw_nan | ((~matched_nonfinite) & (np.isnan(g) | np.isnan(val) | np.isnan(hu)))
        vacuous = (alw >= rng) if rng > 0.0 else np.zeros(alw.shape, dtype=bool)
        unbounded = (~matched_nonfinite) & (~nan_bad) & (np.isinf(alw) | vacuous)
        if block:
            ok_num = matched_nonfinite | (
                (~np.isnan(g)) & (~np.isinf(g)) & (~np.isnan(val)) & (~alw_nan) & (~np.isnan(hu))
                & (np.abs(g - val) <= hu + alw)
            )
        else:
            if fmax is not None:
                valid_ovf = (~np.isnan(val)) & (~alw_nan) & (
                    ((g == np.inf) & ((val + alw) >= fmax))
                    | ((g == -np.inf) & ((val - alw) <= -fmax))
                )
            else:
                valid_ovf = False
            ok_num = matched_nonfinite | valid_ovf | (
                (~np.isnan(g)) & (~np.isinf(g)) & (~np.isnan(val)) & (~alw_nan) & (~np.isnan(hu))
                & (np.abs(g - val) <= hu + alw)
            )
        bad = nan_bad | (~ok_num)
    if return_vacuous_cand:
        vac_cand = (~matched_nonfinite) & (~nan_bad) & (~np.isinf(alw))
        if return_matched_nonfinite:
            return bad, unbounded, matched_nonfinite, vac_cand
        return bad, unbounded, vac_cand
    if return_matched_nonfinite:
        return bad, unbounded, matched_nonfinite
    return bad, unbounded


def _bound(prog, got, host, out, keep=None, model=None, stats=None):
    """Every output against bound mode, chunk by chunk (parallelized across CPU threads since NumPy releases the GIL);
    returns {name: elements over the bound}. If ``stats`` dict is given, accumulates compared/unbounded/total counts."""
    import math
    from concurrent.futures import ThreadPoolExecutor
    import numpy as np
    from .._core.graph.nodes import QuantiseOp
    from .._oracle import interp
    gr = prog.graph
    m_name = dict(gr.dim_names)["M"]
    core = {td.name: td for td in gr.decls}
    q_by_out = {op.out_codes: op for op in gr.ops if isinstance(op, QuantiseOp) and op.is_gemm_sink}

    def _eval_chunk(item):
        r0, r1, ref = item
        c_over, c_tv, c_ta = {}, {}, {}
        c_cmp, c_unb, c_mnf, c_tot = 0, 0, 0, 0
        c_uout: dict[str, int] = {}
        c_mout: dict[str, int] = {}
        c_tout: dict[str, int] = {}
        for name, r in ref.items():
            td = core[name]
            if isinstance(r, dict) and "written" in r:    # L2: a pick -- its rows, and the fill where it writes none
                g = np.ascontiguousarray(got[name][r0:r1], dtype=np.float32)
                w_ = r["written"]
                g64 = g.astype(np.float64)
                hu = store_half_step(24, g64, r["value"])
                b_raw, u_raw, m_raw = bound_bad_and_unbounded(
                    g64, r["value"], r["allow"], hu, float(np.finfo(np.float32).max), return_matched_nonfinite=True
                )
                bad = w_ & b_raw
                bad |= ~w_ & (g.view(np.uint32) != np.uint32(FILL * 0x01010101))
                c_over[name] = c_over.get(name, 0) + int(bad.sum())
                u_n = int((w_ & u_raw).sum())
                m_n = int((w_ & m_raw).sum())
                c_unb += u_n; c_mnf += m_n; c_cmp += int(g64.size) - u_n; c_tot += int(g64.size)
                c_uout[name] = c_uout.get(name, 0) + u_n
                c_mout[name] = c_mout.get(name, 0) + m_n
                c_tout[name] = c_tout.get(name, 0) + int(g64.size)
                continue
            if td.kind == "scalar":
                c_tv[name] = max(c_tv.get(name, 0.0), float(r["value"]))
                c_ta[name] = max(c_ta.get(name, 0.0), float(r["allow"]))
                continue
            ax = td.dims.index(m_name)
            sl = [slice(None), slice(None)]
            sl[ax] = slice(r0 // td.per, r1 // td.per) if td.kind == "col_blocks" else slice(r0, r1)
            val, alw = r["value"], r["allow"]
            if td.kind == "block":
                fmt = interp.fmt_of(td)
                axis = td.dims.index(td.along)
                codes = got[name]["codes"][tuple(sl)]
                sc = got[name]["scales"]
                sc = sc[:, r0 // fmt.block:-(-r1 // fmt.block)] if td.along == m_name else sc[r0:r1]
                deq = fmt.dequantise(codes, sc, axis)
                scale = np.moveaxis(np.repeat(fmt.scale_value(sc), fmt.block, axis=-1), -1, axis)
                scale = scale[:deq.shape[0], :deq.shape[1]] if axis == 1 else scale[:deq.shape[0], :deq.shape[1]]
                hu_b = _half_step(fmt, np.abs(deq) / np.maximum(scale, 1e-300)) * scale
                if fmt.name == "nvfp4_rne":
                    hu_b = np.maximum(hu_b, np.where(scale == 0, 6.0 * 2.0 ** -10, 3.0 * 2.0 ** -9))
                sat = fmt.emax * 448.0  # NVFP4 UE4M3 scale saturates at 448 (max representable +-2688)
                q_op = q_by_out.get(name)
                if q_op is not None and q_op.norm_const:
                    nc = float(np.asarray(host[q_op.norm_const]).ravel()[0])
                    if np.isfinite(nc) and nc > 0.0:
                        deq = deq / nc
                        hu_b = hu_b / nc
                        sat = (fmt.emax * 448.0) / nc
                tol = alw + hu_b
                bad, unb, mnf = bound_bad_and_unbounded(deq, val, alw, hu_b, block=True, return_matched_nonfinite=True)
                if fmt.scale == "ue4m3":
                    with np.errstate(invalid="ignore"):
                        nan_any = np.isnan(deq) | np.isnan(val) | np.isnan(alw) | np.isnan(hu_b)
                        bad &= nan_any | ~((deq == sat) & (val + alw >= sat - tol))
                        bad &= nan_any | ~((deq == -sat) & (val - alw <= -sat + tol))
                c_over[name] = c_over.get(name, 0) + int(bad.sum())
                u_n = int(unb.sum())
                m_n = int(mnf.sum())
                c_unb += u_n; c_mnf += m_n; c_cmp += int(deq.size) - u_n; c_tot += int(deq.size)
                c_uout[name] = c_uout.get(name, 0) + u_n
                c_mout[name] = c_mout.get(name, 0) + m_n
                c_tout[name] = c_tout.get(name, 0) + int(deq.size)
            else:
                dn, raw = td.dtype.name, got[name][tuple(sl)]
                g = (raw if dn == "float32" else np.asarray(raw).view(np.float16) if dn == "float16"
                     else interp.bf16_value(raw)).astype(np.float64)
                bits, emin = {"float32": (24, -126), "float16": (11, -14)}.get(dn, (8, -126))
                fmax = {"float32": float(np.finfo(np.float32).max), "float16": float(np.finfo(np.float16).max)}.get(dn, float(np.float32(3.38953139e38)))
                hu = store_half_step(bits, g, val, emin)
                bad, unb, mnf = bound_bad_and_unbounded(g, val, alw, hu, fmax, return_matched_nonfinite=True)
                if keep is not None:
                    k_mask = keep(r0, r1, bad.shape)
                    bad &= k_mask
                    unb &= k_mask
                    mnf &= k_mask
                c_over[name] = c_over.get(name, 0) + int(bad.sum())
                u_n = int(unb.sum())
                m_n = int(mnf.sum())
                c_unb += u_n; c_mnf += m_n; c_cmp += int(g.size) - u_n; c_tot += int(g.size)
                c_uout[name] = c_uout.get(name, 0) + u_n
                c_mout[name] = c_mout.get(name, 0) + m_n
                c_tout[name] = c_tout.get(name, 0) + int(g.size)
        return c_over, c_tv, c_ta, c_cmp, c_unb, c_mnf, c_tot, c_uout, c_mout, c_tout

    over = {}
    tap_val, tap_allow = {}, {}
    chunks = list(interp.iter_chunks(prog, host, "bound", model=model))
    if len(chunks) > 1 and not _gemm_eval._IN_VERIFY_WORKER:
        with ThreadPoolExecutor(max_workers=min(8, len(chunks), os.cpu_count() or 4)) as ex:
            results = list(ex.map(_eval_chunk, chunks))
    else:
        results = [_eval_chunk(c) for c in chunks]
    tot_cmp = tot_unb = tot_mnf = tot_el = 0
    u_by_out: dict[str, int] = {}
    m_by_out: dict[str, int] = {}
    t_by_out: dict[str, int] = {}
    for c_over, c_tv, c_ta, c_cmp, c_unb, c_mnf, c_tot, c_uout, c_mout, c_tout in results:
        for k, v in c_over.items():
            over[k] = over.get(k, 0) + v
        for k, v in c_tv.items():
            tap_val[k] = max(tap_val.get(k, 0.0), v)
        for k, v in c_ta.items():
            tap_allow[k] = max(tap_allow.get(k, 0.0), v)
        tot_cmp += c_cmp; tot_unb += c_unb; tot_mnf += c_mnf; tot_el += c_tot
        for k, v in c_uout.items():
            u_by_out[k] = u_by_out.get(k, 0) + v
        for k, v in c_mout.items():
            m_by_out[k] = m_by_out.get(k, 0) + v
        for k, v in c_tout.items():
            t_by_out[k] = t_by_out.get(k, 0) + v
    for name, v in tap_val.items():
        tap = float(got[name])
        ta = float(tap_allow[name])
        matched_nf = (not math.isnan(ta)) and (
            (math.isnan(tap) and math.isnan(v))
            or (math.isinf(tap) and math.isinf(v) and math.copysign(1.0, tap) == math.copysign(1.0, v))
        )
        bad_tap = (not matched_nf) and (
            math.isnan(tap) or math.isnan(v) or math.isnan(ta) or not (abs(tap - v) <= ta + abs(tap) * 2.0 ** -24)
        )
        over[name] = int(bad_tap)
        if matched_nf:
            tot_mnf += 1
            tot_cmp += 1
            u_by_out.setdefault(name, 0)
            m_by_out[name] = m_by_out.get(name, 0) + 1
        elif not (math.isnan(tap) or math.isnan(v)) and math.isinf(ta):
            tot_unb += 1
            u_by_out[name] = u_by_out.get(name, 0) + 1
            m_by_out.setdefault(name, 0)
        else:
            tot_cmp += 1
            u_by_out.setdefault(name, 0)
            m_by_out.setdefault(name, 0)
        tot_el += 1
        t_by_out[name] = t_by_out.get(name, 0) + 1
    if stats is not None:
        stats["compared"] = stats.get("compared", 0) + tot_cmp
        stats["unbounded"] = stats.get("unbounded", 0) + tot_unb
        stats["matched_nonfinite"] = stats.get("matched_nonfinite", 0) + tot_mnf
        stats["total"] = stats.get("total", 0) + tot_el
        um = stats.setdefault("unbounded_by_output", {})
        mm = stats.setdefault("matched_nonfinite_by_output", {})
        tm = stats.setdefault("total_by_output", {})
        for k, v in u_by_out.items():
            um[k] = um.get(k, 0) + v
        for k, v in m_by_out.items():
            mm[k] = mm.get(k, 0) + v
        for k, v in t_by_out.items():
            tm[k] = tm.get(k, 0) + v
    return over


def _exact(prog, got, host, acc, model=None, blocks=None):
    """Every output against exact mode on the sibling's accumulator (``model``: the plan's, interp.plan_order; ``blocks``:
    its block reductions' order, interp.block_order); returns {name: differing bytes}."""
    import numpy as np
    from .._oracle import interp
    ref = interp.run_chunked(prog, host, "exact", acc=acc, model=model, blocks=blocks)
    d = {}
    for name, r in ref.items():
        g = got[name]
        if isinstance(r, dict) and "written" in r:        # L2: a pick -- bits where it writes, the fill where it does not
            gb = np.ascontiguousarray(g, dtype=np.float32).view(np.uint32)
            want = np.where(r["written"], np.ascontiguousarray(r["value"], dtype=np.float32).view(np.uint32),
                            np.uint32(FILL * 0x01010101))
            d[name] = int((gb != want).sum())
        elif isinstance(r, dict):
            d[name] = int((g["codes"] != r["codes"]).sum())
            d[name + "_sf"] = int((g["scales"] != r["scales"]).sum())
        elif np.ndim(r) == 0:
            d[name] = int(np.float32(g).view(np.uint32) != np.float32(r).view(np.uint32))
        elif r.dtype == np.float32:                   # an FP32 store: bits, so a NaN or a zero's sign counts
            d[name] = int((np.ascontiguousarray(g).view(np.uint32) != np.ascontiguousarray(r).view(np.uint32)).sum())
        else:
            d[name] = int((g != r).sum())
    return d


from . import gemm_eval as _gemm_eval
from .gemm_eval import (
    _MAX_INFLIGHT_BYTES,
    _est_shape_working_bytes,
    _eval_gemm_shape_cpu,
    _gemm_extents,
    _load,
    _make_gemm_host_and_dev_cpu,
    _make_gemm_host_inputs,
    _nbytes,
    _prep_gemm_shape_cpu,
    _run_gemm_gpu_shapes,
    _run_gemm_shape_gpu,
    _upload_gemm_inputs,
    _verify_cpu_workers,
    _verify_worker_eval,
    _verify_worker_init,
    check_in_place,
)

_ADAPTER_DIFF_KEY = "adapter: differ"
_ADAPTER_REFUSED_KEY = "adapter: refused"
_ADAPTER_EXTRA_KEY = "adapter_diff"


def __getattr__(name: str):
    if name in ("_WORKER_CAT", "_IN_VERIFY_WORKER"):
        return getattr(_gemm_eval, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def check_program(name, prog, out, stream, use_adapter=False, cat=None, shapes=None, adapter_every=False):
    """The comparisons at ``shapes`` (default: shapes_of's) -- [{"mnk", "diff", "pass"}].  ``adapter_every``:
    compare a site program with the active reference adapter at every shape, recording refusals without failing.
    ``shapes`` applies to GEMM programs only: (m, n, k), or (L, m, n, k) for a batched one."""
    from .._device.manifest import program_abi
    gr = prog.graph
    is_gemm = program_abi(prog).is_gemm
    if is_gemm and gr.batch:                                        # a batched program: image by image
        from . import batched
        return batched.check(name, prog, out, stream, cat, _load, shapes)
    if not is_gemm:                                                 # map, row, reduction, model_ops, attention: no accumulator, no sibling
        from . import free
        return free.check(name, prog, out, stream, FREE_SITE_SHAPE.get(name))
    from .._core.plan.core import make_plan
    from .._oracle import interp
    nl = _load_reference_adapter() if use_adapter else None
    entry = json.load(open(os.path.join(out, name + ".meta.json")))
    f = _load(entry, out)
    plan = make_plan(prog)
    contracts = tuple(gr.contracts or ())
    exec_prog = interp.apply_rewrites(prog, plan)
    model = interp.plan_order(plan)                                    # the epilogue's contraction
    exact_ok, _ = interp.exact_reproducible(exec_prog, model)
    sib = sentry = fs = None
    if exact_ok:
        sib = interp.sibling(prog)
        sentry = json.load(open(os.path.join(out, sib.name + ".meta.json")))
        fs = _load(sentry, out)
    site = nl.SITE.get(name) if (use_adapter and nl is not None) else None
    res = []
    for i, (m, n, k) in enumerate(shapes if shapes is not None else shapes_of(name, site is not None)):
        got, acc_hw, extras, host = _run_gemm_shape_gpu(
            name, prog, entry, f, sib, sentry, fs, exact_ok, contracts, nl, site, adapter_every,
            shapes, out, stream, m, n, k, i, 101 + i,
        )
        row_rec, log_line = _eval_gemm_shape_cpu(
            name, prog, plan, (m, n, k), i, 101 + i, got, acc_hw, extras, host=host,
        )
        res.append(row_rec)
        print(log_line, flush=True)
        del host
    return res


def active_device_target() -> str:
    """Return the active CUDA device's canonical Sleek target name (e.g. 'sm_120a', 'sm_100a', 'sm_103a')."""
    import ctypes
    try:
        libcu = ctypes.CDLL("libcuda.so.1")
        libcu.cuInit(0)
        d0 = ctypes.c_int(0)
        libcu.cuDeviceGet(ctypes.byref(d0), 0)
        maj, mn = ctypes.c_int(0), ctypes.c_int(0)
        # CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR = 75, MINOR = 76
        libcu.cuDeviceGetAttribute(ctypes.byref(maj), 75, d0)
        libcu.cuDeviceGetAttribute(ctypes.byref(mn), 76, d0)
        if maj.value > 0:
            return f"sm_{maj.value}{mn.value}a"
    except Exception:
        pass
    return "sm_120a"


def check_unbounded_against_record(prog_name: str, run_by_out: dict[str, int], rec: dict | None) -> list[str]:
    """verify per-output unbounded element counts equal the committed record's counts."""
    if rec is None:
        return []
    ver = rec.get("verified") or {}
    rec_by_out = dict(ver.get("unbounded_by_output") or {})
    errs: list[str] = []
    if not rec_by_out and "unbounded:" in str(ver.get("check", "")):
        if sum(int(v) for v in run_by_out.values()) == 0:
            errs.append(f"{prog_name}: record check mentions unbounded elements but run has 0 (update baseline)")
            return errs
    for k in sorted(set(run_by_out.keys()) | set(rec_by_out.keys())):
        got_n = int(run_by_out.get(k, 0))
        want_n = int(rec_by_out.get(k, 0))
        if got_n != want_n:
            errs.append(f"{prog_name}.{k}: unbounded count {got_n} != record {want_n}")
    return errs


def check_matched_nonfinite_against_record(prog_name: str, run_by_out: dict[str, int], rec: dict | None) -> list[str]:
    """Verify per-output matched non-finite (NaN/inf) element counts equal the committed record's counts."""
    if rec is None:
        return []
    from .records import is_matched_nonfinite_not_counted
    if is_matched_nonfinite_not_counted(rec):
        return []
    ver = rec.get("verified") or {}
    rec_raw = ver.get("matched_nonfinite_by_output")
    rec_by_out = dict(rec_raw) if isinstance(rec_raw, dict) else {}
    errs: list[str] = []
    for k in sorted(set(run_by_out.keys()) | set(rec_by_out.keys())):
        got_n = int(run_by_out.get(k, 0))
        want_n = int(rec_by_out.get(k, 0))
        if got_n != want_n:
            errs.append(f"{prog_name}.{k}: matched_nonfinite count {got_n} != record {want_n}")
    return errs


def target_incompatible_reason(prog, active_target: str) -> str | None:
    """return a 'not run on this card' reason when ``prog.target`` cannot execute on ``active_target``."""
    pt = str(getattr(prog, "target", "sm_120a") or "sm_120a")
    at = str(active_target or "sm_120a")
    if pt == at:
        return None
    if pt == "sm_100f" and at in ("sm_100a", "sm_103a", "sm_100f"):
        return None
    return f"not run on this card (program targets {pt}, active card is {at})"


def _finalize_program_result(
    name, prog, detail, ok, results, jpath, dev_name, active_tgt, cat, use_adapter, shapes, adapter_every, allow_record_drift,
    *, flush_json: bool = True,
) -> int:
    """Aggregate per-shape records, check committed record drift, print summary, and write ``jpath``.

    Returns 1 if the committed baseline is ``not_counted``, else 0.
    """
    not_counted_inc = 0
    c_metas = [row["contract_meta"] for row in detail if isinstance(row, dict) and row.get("contract_meta")]
    contract_summary = None
    if c_metas:
        first_cm = c_metas[0]
        contract_summary = {
            "contracts": list(first_cm["contracts"]),
            "domain": dict(first_cm["domain"]),
            "verified_statements": {
                "vs_contract_oracle": {
                    "pass": all(m["verified_statements"]["vs_contract_oracle"]["pass"] for m in c_metas),
                    "bit_diffs": sum(m["verified_statements"]["vs_contract_oracle"]["bit_diffs"] for m in c_metas),
                },
                "vs_uncontracted_f64": {
                    "pass": all(m["verified_statements"]["vs_uncontracted_f64"]["pass"] for m in c_metas),
                    "max_rel_err": max(m["verified_statements"]["vs_uncontracted_f64"]["max_rel_err"] for m in c_metas),
                },
            },
            "probe_classes": {
                "in_domain_random": {
                    "pass": all(m["probe_classes"]["in_domain_random"]["pass"] for m in c_metas),
                    "n": sum(m["probe_classes"]["in_domain_random"]["n"] for m in c_metas),
                },
                "in_domain_adversarial": {
                    "pass": all(m["probe_classes"]["in_domain_adversarial"]["pass"] for m in c_metas),
                    "non_exact_witness": all(m["probe_classes"]["in_domain_adversarial"]["non_exact_witness"] for m in c_metas),
                    "diff_bits_vs_uncontracted": sum(m["probe_classes"]["in_domain_adversarial"]["diff_bits_vs_uncontracted"] for m in c_metas),
                },
                "out_of_domain_discrimination": dict(first_cm["probe_classes"]["out_of_domain_discrimination"]),
            },
        }
    check_txt = describe(prog, name, use_adapter, cat, None if shapes is None else shapes.get(name), adapter_every)
    unb_tot = sum(int(row.get("bound_stats", {}).get("unbounded", 0)) for row in detail if isinstance(row, dict))
    mnf_tot = sum(int(row.get("bound_stats", {}).get("matched_nonfinite", 0)) for row in detail if isinstance(row, dict))
    cmp_tot = sum(int(row.get("bound_stats", {}).get("compared", 0)) for row in detail if isinstance(row, dict))
    el_tot = sum(int(row.get("bound_stats", {}).get("total", 0)) for row in detail if isinstance(row, dict))
    unb_by_out: dict[str, int] = {}
    mnf_by_out: dict[str, int] = {}
    tot_by_out: dict[str, int] = {}
    for row in detail:
        if isinstance(row, dict) and isinstance(row.get("bound_stats"), dict):
            for k, v in (row["bound_stats"].get("unbounded_by_output") or {}).items():
                unb_by_out[k] = unb_by_out.get(k, 0) + int(v)
            for k, v in (row["bound_stats"].get("matched_nonfinite_by_output") or {}).items():
                mnf_by_out[k] = mnf_by_out.get(k, 0) + int(v)
            for k, v in (row["bound_stats"].get("total_by_output") or {}).items():
                tot_by_out[k] = tot_by_out.get(k, 0) + int(v)
    # Fail when run's per-output unbounded or matched non-finite counts differ from committed record (unless updating)
    if not allow_record_drift:
        from . import baseline as _vbase, records as _vrec
        rec_cur = _vbase.load_baseline(name, _vbase.baselines_of(cat), target=active_tgt)
        if _vrec.is_matched_nonfinite_not_counted(rec_cur):
            not_counted_inc = 1
        drift_errs = check_unbounded_against_record(name, unb_by_out, rec_cur)
        if drift_errs:
            ok = False
            detail.append({"mnk": None, "diff": {"unbounded_record_mismatch": {e: 1 for e in drift_errs}}, "pass": False})
        mnf_errs = check_matched_nonfinite_against_record(name, mnf_by_out, rec_cur)
        if mnf_errs:
            ok = False
            detail.append({"mnk": None, "diff": {"matched_nonfinite_record_mismatch": {e: 1 for e in mnf_errs}}, "pass": False})
    if unb_tot > 0:
        check_txt += f"; unbounded: {unb_tot}/{el_tot} elements ({cmp_tot} compared with finite bound)"
    results[name] = {
        "check": check_txt,
        "pass": ok,
        "detail": detail,
        "device": dev_name,
        **({"contract_summary": contract_summary} if contract_summary is not None else {}),
        **({
            "bound_stats": {
                "compared": cmp_tot,
                "unbounded": unb_tot,
                "matched_nonfinite": mnf_tot,
                "total": el_tot,
                "unbounded_by_output": unb_by_out,
                "matched_nonfinite_by_output": mnf_by_out,
                "total_by_output": tot_by_out,
            }
        } if el_tot > 0 else {}),
    }
    print(f"[verify] {name}: {'PASS' if ok else 'FAIL'} -- {results[name]['check']}", flush=True)
    if flush_json:
        with open(jpath, "w") as _jf:
            json.dump(results, _jf, indent=1)
    return not_counted_inc


def child(argv):
    """(GPU) python -m sleek.dsl._verify.harness CATALOG OUT JSON [--adapter [--adapter-every]] [--shapes FILE] NAME...
    --shapes FILE: {name: [[m, n, k], ...]} replaces a GEMM program's shapes;
    --adapter-every: see check_program."""
    use_adapter = "--adapter" in argv
    adapter_every = "--adapter-every" in argv
    allow_record_drift = "--allow-record-drift" in argv
    shapes = None
    if "--shapes" in argv:
        i = argv.index("--shapes")
        shapes = {k: [tuple(x) for x in v] for k, v in json.load(open(argv[i + 1])).items()}
        argv = argv[:i] + argv[i + 2:]
    argv = [a for a in argv if a not in ("--adapter", "--adapter-every", "--allow-record-drift")]
    cat_path, out, jpath, names = argv[0], argv[1], argv[2], argv[3:]
    if use_adapter:
        nl = _load_reference_adapter()
        note = "SLEEK_VERIFY_ADAPTER not configured or missing" if nl is None else nl.load()
        if note:
            print(f"[verify] reference adapter not available ({note}): its checks are skipped", flush=True)
            use_adapter = False
    import ctypes
    from .._core.catalog import load_catalog
    from . import _cuda as C, fast_erf
    fast_erf.install()
    cat = load_catalog(cat_path)
    stream = C.current_stream_cu()
    dev_name = "CUDA"
    active_tgt = active_device_target()
    try:
        libcu = ctypes.CDLL("libcuda.so.1")
        libcu.cuInit(0)
        d0 = ctypes.c_int(0)
        libcu.cuDeviceGet(ctypes.byref(d0), 0)
        nbuf = ctypes.create_string_buffer(256)
        libcu.cuDeviceGetName(nbuf, 256, d0)
        dev_name = nbuf.value.decode("utf-8", errors="replace")
    except Exception:
        pass
    import time as _time
    results = {}
    not_run_names = []
    not_counted_n = 0
    workers = _verify_cpu_workers()
    _last_flush_n = 0
    _last_flush_t = _time.monotonic()

    def _flush_results_json(force: bool = False) -> None:
        nonlocal _last_flush_n, _last_flush_t
        n_cur = len(results)
        now = _time.monotonic()
        if force or (n_cur - _last_flush_n >= 16) or (n_cur > _last_flush_n and now - _last_flush_t >= 5.0):
            with open(jpath, "w") as _jf:
                json.dump(results, _jf, indent=1)
            _last_flush_n = n_cur
            _last_flush_t = now

    if workers <= 1:
        try:
            for name in names:
                prog = cat.program(name)
                incompat = target_incompatible_reason(prog, active_tgt)
                if incompat is not None:
                    not_run_names.append(name)
                    results[name] = {
                        "check": incompat,
                        "pass": None,
                        "status": "not_run_on_card",
                        "target": prog.target,
                        "active_target": active_tgt,
                        "detail": [],
                        "device": dev_name,
                    }
                    print(f"[verify] {name}: NOT RUN ON THIS CARD -- {incompat}", flush=True)
                    _flush_results_json()
                    continue
                try:
                    detail = check_program(name, prog, out, stream, use_adapter, cat,
                                           shapes=None if shapes is None else shapes.get(name), adapter_every=adapter_every)
                    ok = bool(detail) and all(r["pass"] for r in detail)
                except Exception as e:  # noqa: BLE001 -- a failed check is a result
                    import traceback
                    traceback.print_exc()
                    detail, ok = [{"mnk": None, "diff": {"exception": repr(e)[:300]}, "pass": False}], False
                not_counted_n += _finalize_program_result(
                    name, prog, detail, ok, results, jpath, dev_name, active_tgt, cat,
                    use_adapter, shapes, adapter_every, allow_record_drift, flush_json=False,
                )
                _flush_results_json()
        finally:
            _flush_results_json(force=True)
    else:
        import collections
        import concurrent.futures
        import multiprocessing
        import traceback
        from .._core.plan.core import make_plan
        from .._device.manifest import program_abi
        from . import batched as _batched, family_checks as _fc, free as _free

        max_inflight = 2 * workers
        try:
            _mem_total = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
        except (ValueError, OSError, AttributeError):
            _mem_total = 32 * (1 << 30)
        max_inflight_bytes = max(_MAX_INFLIGHT_BYTES, min(28 * (1 << 30), int(_mem_total * 0.25)))
        max_prep_bytes = 1 << 30
        pool = None
        prep_threads = min(4, max(2, workers // 2))
        max_prep = min(8, prep_threads * 2)
        prep_pool = None
        pending = collections.deque()
        active_futures: dict = {}
        inflight_bytes = 0
        prep_bytes = 0

        # Pre-plan program dispatch metadata so a small CPU ThreadPoolExecutor can prefetch
        # GIL-releasing NumPy input generation across upcoming programs ahead of the GPU loop.
        nl_meta = _load_reference_adapter() if use_adapter else None
        prog_specs = []
        prep_specs = []
        for p_idx, name in enumerate(names):
            prog = cat.program(name)
            incompat = target_incompatible_reason(prog, active_tgt)
            if incompat is not None:
                prog_specs.append(("not_run", name, prog, incompat))
                continue
            gr = prog.graph
            abi = program_abi(prog)
            if abi.is_gemm and gr.batch:
                prog_specs.append(("batched", name, prog, None))
            elif abi.is_gemm:
                site = nl_meta.SITE.get(name) if (use_adapter and nl_meta is not None) else None
                sh_override = None if shapes is None else shapes.get(name)
                sh_list = sh_override if sh_override is not None else shapes_of(name, site is not None)
                prog_specs.append(("gemm", name, prog, None))
                for si, (m, n, k) in enumerate(sh_list):
                    prep_specs.append((p_idx, si, "gemm", prog, None, None, (m, n, k), 101 + si))
            else:
                plan = make_plan(prog)
                custom_check = _fc.CUSTOM_CHECKS.get(plan["family"])
                if custom_check is None:
                    sh_list = _free.shapes(prog, plan, FREE_SITE_SHAPE.get(name))
                    prog_specs.append(("free", name, prog, plan))
                    for si, (rows, cols) in enumerate(sh_list):
                        prep_specs.append((p_idx, si, "free", prog, plan, abi, (rows, cols), 201 + si))
                elif _fc.model_ops_supports_parallel(plan):
                    sh_list = _fc.model_ops_shapes_of(plan)
                    prog_specs.append(("model_ops", name, prog, plan))
                    for si, sh in enumerate(sh_list):
                        prep_specs.append((p_idx, si, "model_ops", prog, plan, None, sh, 201 + si))
                elif _fc.muon_arena_supports_parallel(plan):
                    prog_specs.append(("muon_arena", name, prog, plan))
                elif _fc.attention_supports_parallel(prog, plan):
                    prog_specs.append(("attention", name, prog, plan))
                else:
                    prog_specs.append(("custom_sync", name, prog, plan))

        def _prep_one(spec):
            _, si, kind, pr, pl, ab, sh, seed = spec
            if kind == "gemm":
                return _prep_gemm_shape_cpu(pr, sh[0], sh[1], sh[2], seed)
            if kind == "free":
                return _free._prep_free_shape_cpu(pr, pl, ab, sh[0], sh[1], si, seed)
            return _fc.prep_model_ops_shape_cpu(pr, pl, sh, si)

        prep_iter = iter(prep_specs)
        prep_window: collections.deque = collections.deque()

        def _fill_prep_window() -> None:
            nonlocal prep_pool, prep_bytes
            while len(prep_window) < max_prep:
                if prep_window and prep_bytes >= max_prep_bytes:
                    break
                try:
                    sp = next(prep_iter)
                except StopIteration:
                    break
                if prep_pool is None:
                    prep_pool = concurrent.futures.ThreadPoolExecutor(max_workers=prep_threads)
                est_p = max(1, _est_shape_working_bytes(sp[6]) // 4)
                prep_bytes += est_p
                prep_window.append((sp[0], sp[1], est_p, prep_pool.submit(_prep_one, sp)))

        def _pop_prepped(p_idx: int, si: int):
            nonlocal prep_bytes
            _fill_prep_window()
            if prep_window and prep_window[0][0] == p_idx and prep_window[0][1] == si:
                _, _, est_p, pft = prep_window.popleft()
                prep_bytes = max(0, prep_bytes - est_p)
                _fill_prep_window()
                return pft.result()
            return None

        def _discard_prepped_for(p_idx: int) -> None:
            nonlocal prep_bytes
            while prep_window and prep_window[0][0] == p_idx:
                _, _, est_p, pft = prep_window.popleft()
                prep_bytes = max(0, prep_bytes - est_p)
                pft.cancel()
            _fill_prep_window()

        def _reap_done(block: bool) -> None:
            nonlocal inflight_bytes
            if not active_futures:
                return
            if block:
                done, _ = concurrent.futures.wait(
                    active_futures.keys(), return_when=concurrent.futures.FIRST_COMPLETED,
                )
            else:
                done = [ft for ft in active_futures if ft.done()]
            for ft in done:
                inflight_bytes -= active_futures.pop(ft, 0)

        def _drain_ready(block_all: bool = False) -> None:
            nonlocal not_counted_n, inflight_bytes
            _reap_done(block=False)
            while pending:
                head = pending[0]
                mode = head["mode"]
                if mode == "not_run":
                    pending.popleft()
                    h_name, h_prog, incompat = head["name"], head["prog"], head["incompat"]
                    not_run_names.append(h_name)
                    results[h_name] = {
                        "check": incompat,
                        "pass": None,
                        "status": "not_run_on_card",
                        "target": h_prog.target,
                        "active_target": active_tgt,
                        "detail": [],
                        "device": dev_name,
                    }
                    print(f"[verify] {h_name}: NOT RUN ON THIS CARD -- {incompat}", flush=True)
                    _flush_results_json()
                    continue
                if mode == "sync_done":
                    pending.popleft()
                    if head["exc_tb"]:
                        sys.stderr.write(head["exc_tb"])
                        sys.stderr.flush()
                    not_counted_n += _finalize_program_result(
                        head["name"], head["prog"], head["detail"], head["ok"], results, jpath,
                        dev_name, active_tgt, cat, use_adapter, shapes, adapter_every, allow_record_drift,
                        flush_json=False,
                    )
                    _flush_results_json()
                    continue
                # mode == "async"
                futs = head["futures"]
                failed_exc = None
                while head["drained_idx"] < len(futs):
                    ft = futs[head["drained_idx"]]
                    if not block_all and not ft.done():
                        break
                    try:
                        row_rec, log_line = ft.result()
                    except Exception as e:  # noqa: BLE001 -- a failed check is a result
                        inflight_bytes -= active_futures.pop(ft, 0)
                        traceback.print_exc()
                        failed_exc = e
                        # Cancel/reap any remaining futures for this program
                        rem = futs[head["drained_idx"] + 1:]
                        still_running = []
                        for rft in rem:
                            if rft.cancel():
                                inflight_bytes -= active_futures.pop(rft, 0)
                            else:
                                still_running.append(rft)
                        if still_running:
                            concurrent.futures.wait(still_running)
                            for rft in still_running:
                                inflight_bytes -= active_futures.pop(rft, 0)
                        break
                    inflight_bytes -= active_futures.pop(ft, 0)
                    if log_line is not None:
                        print(log_line, flush=True)
                    head["detail"].append(row_rec)
                    head["drained_idx"] += 1
                if failed_exc is not None:
                    pending.popleft()
                    detail = [{"mnk": None, "diff": {"exception": repr(failed_exc)[:300]}, "pass": False}]
                    not_counted_n += _finalize_program_result(
                        head["name"], head["prog"], detail, False, results, jpath,
                        dev_name, active_tgt, cat, use_adapter, shapes, adapter_every, allow_record_drift,
                        flush_json=False,
                    )
                    _flush_results_json()
                    continue
                if not head["submitted_all"] or head["drained_idx"] < len(futs):
                    break
                pending.popleft()
                if head["gpu_exc"] is not None:
                    g_exc, g_tb = head["gpu_exc"]
                    sys.stderr.write(g_tb)
                    sys.stderr.flush()
                    detail = [{"mnk": None, "diff": {"exception": repr(g_exc)[:300]}, "pass": False}]
                    ok = False
                else:
                    detail = head["detail"]
                    if head["kind"] == "free":
                        _free.finalize_shapes(head["name"], detail)
                    ok = bool(detail) and all(r["pass"] for r in detail)
                not_counted_n += _finalize_program_result(
                    head["name"], head["prog"], detail, ok, results, jpath,
                    dev_name, active_tgt, cat, use_adapter, shapes, adapter_every, allow_record_drift,
                    flush_json=False,
                )
                _flush_results_json()

        def _submit_task(prog_entry, payload) -> None:
            nonlocal pool, inflight_bytes
            nbytes = max(
                _nbytes(payload[5]) + _nbytes(payload[6]),
                _est_shape_working_bytes(payload[2], prog=prog_entry["prog"], kind=payload[1]),
            )
            _drain_ready(block_all=False)
            while len(active_futures) >= max_inflight or (active_futures and inflight_bytes + nbytes > max_inflight_bytes):
                _reap_done(block=True)
                _drain_ready(block_all=False)
            if pool is None:
                ctx = multiprocessing.get_context("spawn")
                pool = concurrent.futures.ProcessPoolExecutor(
                    max_workers=workers,
                    mp_context=ctx,
                    initializer=_verify_worker_init,
                    initargs=(cat_path,),
                )
            ft = pool.submit(_verify_worker_eval, payload)
            active_futures[ft] = nbytes
            inflight_bytes += nbytes
            prog_entry["futures"].append(ft)

        try:
            _fill_prep_window()
            for p_idx, (p_kind, name, prog, extra_meta) in enumerate(prog_specs):
                if p_kind == "not_run":
                    pending.append({"mode": "not_run", "name": name, "prog": prog, "incompat": extra_meta})
                    _drain_ready(block_all=False)
                    continue
                if p_kind == "batched":
                    prog_entry = {
                        "mode": "async", "name": name, "prog": prog, "kind": "batched",
                        "futures": [], "drained_idx": 0, "detail": [], "submitted_all": False, "gpu_exc": None,
                    }
                    pending.append(prog_entry)
                    try:
                        _batched.run_batched_gpu_shapes(
                            name, prog, out, stream, cat, _load,
                            None if shapes is None else shapes.get(name),
                            lambda shape, si, seed, outs_np, accs, extras, _pe=prog_entry, _nm=name: _submit_task(
                                _pe, (_nm, "batched", shape, si, seed, outs_np, accs, extras),
                            ),
                        )
                    except Exception as e:  # noqa: BLE001
                        prog_entry["gpu_exc"] = (e, traceback.format_exc())
                    finally:
                        prog_entry["submitted_all"] = True
                    _drain_ready(block_all=False)
                elif p_kind == "gemm":
                    prog_entry = {
                        "mode": "async", "name": name, "prog": prog, "kind": "gemm",
                        "futures": [], "drained_idx": 0, "detail": [], "submitted_all": False, "gpu_exc": None,
                    }
                    pending.append(prog_entry)
                    try:
                        _run_gemm_gpu_shapes(
                            name, prog, out, stream, use_adapter,
                            None if shapes is None else shapes.get(name), adapter_every,
                            lambda shape, si, seed, got, acc_hw, extras, _pe=prog_entry, _nm=name: _submit_task(
                                _pe, (_nm, "gemm", shape, si, seed, got, acc_hw, extras),
                            ),
                            get_prepped=lambda si, _pi=p_idx: _pop_prepped(_pi, si),
                        )
                    except Exception as e:  # noqa: BLE001
                        prog_entry["gpu_exc"] = (e, traceback.format_exc())
                        _discard_prepped_for(p_idx)
                    finally:
                        prog_entry["submitted_all"] = True
                    _drain_ready(block_all=False)
                elif p_kind == "free":
                    prog_entry = {
                        "mode": "async", "name": name, "prog": prog, "kind": "free",
                        "futures": [], "drained_idx": 0, "detail": [], "submitted_all": False, "gpu_exc": None,
                    }
                    pending.append(prog_entry)
                    try:
                        _free._run_free_gpu_shapes(
                            name, prog, out, stream, FREE_SITE_SHAPE.get(name),
                            lambda shape, si, seed, got, extras, _pe=prog_entry, _nm=name: _submit_task(
                                _pe, (_nm, "free", shape, si, seed, got, None, extras),
                            ),
                            get_prepped=lambda si, _pi=p_idx: _pop_prepped(_pi, si),
                        )
                    except Exception as e:  # noqa: BLE001
                        prog_entry["gpu_exc"] = (e, traceback.format_exc())
                        _discard_prepped_for(p_idx)
                    finally:
                        prog_entry["submitted_all"] = True
                    _drain_ready(block_all=False)
                elif p_kind == "model_ops":
                    prog_entry = {
                        "mode": "async", "name": name, "prog": prog, "kind": "model_ops",
                        "futures": [], "drained_idx": 0, "detail": [], "submitted_all": False, "gpu_exc": None,
                    }
                    pending.append(prog_entry)
                    try:
                        _fc.run_model_ops_gpu(
                            name, prog, extra_meta, out, stream,
                            lambda shape, si, seed, got, extras, _pe=prog_entry, _nm=name: _submit_task(
                                _pe, (_nm, "model_ops", shape, si, seed, got, None, extras),
                            ),
                            get_prepped=lambda si, _pi=p_idx: _pop_prepped(_pi, si),
                        )
                    except Exception as e:  # noqa: BLE001
                        prog_entry["gpu_exc"] = (e, traceback.format_exc())
                        _discard_prepped_for(p_idx)
                    finally:
                        prog_entry["submitted_all"] = True
                    _drain_ready(block_all=False)
                elif p_kind == "muon_arena":
                    prog_entry = {
                        "mode": "async", "name": name, "prog": prog, "kind": "muon_arena",
                        "futures": [], "drained_idx": 0, "detail": [], "submitted_all": False, "gpu_exc": None,
                    }
                    pending.append(prog_entry)
                    try:
                        _fc.run_muon_arena_gpu(
                            name, prog, extra_meta, out, stream,
                            lambda shape, si, seed, got, extras, _pe=prog_entry, _nm=name: _submit_task(
                                _pe, (_nm, "muon_arena", shape, si, seed, got, None, extras),
                            ),
                        )
                    except Exception as e:  # noqa: BLE001
                        prog_entry["gpu_exc"] = (e, traceback.format_exc())
                    finally:
                        prog_entry["submitted_all"] = True
                    _drain_ready(block_all=False)
                elif p_kind == "attention":
                    prog_entry = {
                        "mode": "async", "name": name, "prog": prog, "kind": "attention",
                        "futures": [], "drained_idx": 0, "detail": [], "submitted_all": False, "gpu_exc": None,
                    }
                    pending.append(prog_entry)
                    try:
                        _fc.run_attention_gpu(
                            name, prog, extra_meta, out, stream,
                            lambda shape, si, seed, got, extras, _pe=prog_entry, _nm=name: _submit_task(
                                _pe, (_nm, "attention", shape, si, seed, got, None, extras),
                            ),
                        )
                    except Exception as e:  # noqa: BLE001
                        prog_entry["gpu_exc"] = (e, traceback.format_exc())
                    finally:
                        prog_entry["submitted_all"] = True
                    _drain_ready(block_all=False)
                else:
                    # Other family_checks print nothing to stdout; safe to run on GPU while pool computes earlier jobs
                    exc_tb = None
                    try:
                        detail = _free.check(name, prog, out, stream, FREE_SITE_SHAPE.get(name))
                        ok = bool(detail) and all(r["pass"] for r in detail)
                    except Exception as e:  # noqa: BLE001
                        exc_tb = traceback.format_exc()
                        detail, ok = [{"mnk": None, "diff": {"exception": repr(e)[:300]}, "pass": False}], False
                    pending.append({"mode": "sync_done", "name": name, "prog": prog, "detail": detail, "ok": ok, "exc_tb": exc_tb})
                    _drain_ready(block_all=False)
            _drain_ready(block_all=True)
        finally:
            if prep_pool is not None:
                prep_pool.shutdown(wait=True)
            if pool is not None:
                pool.shutdown(wait=True)
            _flush_results_json(force=True)

    from .records import result_passed as _result_passed, result_ran_and_passed as _result_ran_and_passed
    n_pass = sum(1 for r in results.values() if _result_ran_and_passed(r))
    n_fail = sum(1 for r in results.values() if not _result_passed(r))
    print(
        f"[verify] summary: {n_pass} passed, {n_fail} failed, {len(not_run_names)} not run on this card, "
        f"{not_counted_n} not_counted"
        + (f" ({', '.join(not_run_names)})" if not_run_names else ""),
        flush=True,
    )
    return 0 if all(_result_passed(r) for r in results.values()) else 1


# ------------------------------------------------------------------------------ the parent
def verify_programs(names=None, *, catalog=None, adapter=None, jobs=4, out=None, built=None, allow_record_drift=False):
    """Build what is missing (CPU), then verify on the GPU through the runner hook.  Returns
    {name: {"check", "pass", "detail"}}."""
    from .._core.catalog import load_catalog
    from .._core.paths import BUILD, baselines_of
    from . import baseline, records as _rec, runner
    if catalog is None:
        cat = load_catalog()
    elif isinstance(catalog, (str, os.PathLike)) or hasattr(catalog, "_mod"):
        cat = load_catalog(catalog)
    else:
        cat = catalog
    names = names or cat.names()
    from .._core.plan.core import make_plan as _make_plan
    from .._core.plan.schema import check_no_diagnostic_fields as _check_no_diag
    if hasattr(cat, "program"):
        for n in names:
            _prog = cat.program(n)
            try:
                _pl = _make_plan(_prog)
            except Exception:
                continue
            _check_no_diag(_pl, prog_name=n, where=getattr(_prog, "where", None))
    out = out or BUILD
    build_reasons: dict[str, str] = {}
    if built is None:
        b_res = baseline.build(cat, names, jobs, siblings=True, out=out, return_reasons=True)
        if len(b_res) == 3:
            built, failed, build_reasons = b_res
        else:
            built, failed = b_res
    else:
        failed = [n for n in names if n not in built]
    todo = [n for n in names if n in built]
    not_built = [n for n in names if n not in built]
    for n in not_built:
        reason = build_reasons.get(n) or "build failed"
        print(f"[verify] {n}: NOT BUILT -- {reason}", flush=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    jpath = os.path.join(out, f"verify_{stamp}.json")
    log = os.path.join(out, f"verify_{stamp}.log")
    if todo:
        pkg = __package__.rsplit(".", 1)[0]
        cmd = [sys.executable, "-u", "-m", f"{pkg}._verify.harness", cat.__file__, out, jpath]
        if allow_record_drift:
            cmd.append("--allow-record-drift")
        cmd += (["--adapter"] if adapter else []) + todo
        child_rc = runner.run_gpu(cmd, cls="light", mem_gib=12, label=f"verify {len(todo)} programs", timeout=7200, log=log)
    else:
        child_rc = 0
    from .records import result_passed as _result_passed, result_ran_and_passed as _result_ran_and_passed
    res = json.load(open(jpath)) if os.path.exists(jpath) else {}
    for n in todo:
        r = res.get(n)
        if r and r.get("status") == "not_run_on_card":
            st = "NOT RUN ON THIS CARD"
        elif _result_ran_and_passed(r):
            st = "PASS"
        elif r:
            st = "FAIL"
        else:
            st = "NO RESULT"
        print(f"[verify] {n}: {st}" + (f" -- {r['check']}" if r else ""), flush=True)
    n_nr = sum(1 for n in todo if (res.get(n) or {}).get("status") == "not_run_on_card")
    n_p = sum(1 for n in todo if _result_ran_and_passed(res.get(n)))
    n_f = sum(1 for n in todo if not _result_passed(res.get(n)))
    n_nb = len(not_built)
    n_not_counted = _rec.count_not_counted_records(baselines_of(cat), target=active_device_target())
    cmd_rc = 0 if (child_rc == 0 and n_nb == 0 and n_f == 0) else 1
    nb_detail = ""
    if not_built:
        parts = [f"{n} ({build_reasons.get(n) or 'build failed'})" for n in not_built[:10]]
        nb_detail = f" [{'; '.join(parts)}]"
    print(
        f"[verify] summary: {n_p} passed, {n_f} failed, {n_nb} not built{nb_detail}, "
        f"{n_nr} not run on this card, {n_not_counted} not_counted; "
        f"log {os.path.relpath(log)}; results {os.path.relpath(jpath)}; exit {cmd_rc}",
        flush=True,
    )
    out_map = {}
    for n in names:
        if n in not_built:
            reason = build_reasons.get(n) or "build failed"
            out_map[n] = {"pass": False, "status": "not_built", "check": f"not built: {reason}", "detail": []}
        else:
            out_map[n] = res.get(n, {"pass": False, "check": "no result", "detail": []})
    return out_map


if __name__ == "__main__":
    sys.exit(child(sys.argv[1:]))
