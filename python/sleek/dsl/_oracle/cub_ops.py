# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""NumPy reference oracles for CUB device families (scan, select, doc_bounds, rle, ntr, rbk, sbk, ubk, three_way)."""
from __future__ import annotations

import numpy as np

from .._core.base import dt
from .interp import U32, _NP_DT, _min_max, gamma


def _scan_int(x, sop, iv, inc, np_dt):
    R, C = x.shape
    if sop == "add":
        cs = np.cumsum(x, axis=-1, dtype=np_dt)
        if inc:
            return np.add(iv, cs, dtype=np_dt)
        out = np.empty((R, C), dtype=np_dt)
        out[:, 0] = iv
        if C > 1:
            out[:, 1:] = np.add(iv, cs[:, :-1], dtype=np_dt)
        return out
    fn = np.minimum if sop == "min" else np.maximum
    if inc:
        return fn(iv, fn.accumulate(x, axis=-1))
    out = np.empty((R, C), dtype=np_dt)
    out[:, 0] = iv
    if C > 1:
        out[:, 1:] = fn(iv, fn.accumulate(x[:, :-1], axis=-1))
    return out


def _scan_f32_exact(x, sop, iv, inc):
    R, C = x.shape
    out = np.empty((R, C), dtype=np.float32)
    with np.errstate(all="ignore"):
        for r in range(R):
            acc = np.float32(iv)
            for c in range(C):
                xi = np.float32(x[r, c])
                if inc:
                    acc = np.float32(acc + xi) if sop == "add" else np.float32(_min_max(sop, acc, xi))
                    out[r, c] = acc
                else:
                    out[r, c] = acc
                    acc = np.float32(acc + xi) if sop == "add" else np.float32(_min_max(sop, acc, xi))
    return out


def _scan_f64_bound(x, ex, sop, iv, ie, inc):
    R, C = x.shape
    if sop == "add":
        cs = np.cumsum(x, axis=-1, dtype=np.float64)
        ea = np.cumsum(ex, axis=-1, dtype=np.float64)
        ab = np.cumsum(np.abs(x), axis=-1, dtype=np.float64)
        if inc:
            v = iv + cs
            ks = np.arange(2, C + 2, dtype=np.float64)[None, :]
            e = ie + ea + gamma(ks) * (abs(iv) + ab)
        else:
            v = np.empty((R, C), dtype=np.float64)
            e = np.empty((R, C), dtype=np.float64)
            v[:, 0] = iv
            e[:, 0] = ie
            if C > 1:
                v[:, 1:] = iv + cs[:, :-1]
                ks = np.arange(2, C + 1, dtype=np.float64)[None, :]
                e[:, 1:] = ie + ea[:, :-1] + gamma(ks) * (abs(iv) + ab[:, :-1])
        return v, e
    v = _scan_f32_exact(x.astype(np.float32), sop, np.float32(iv), inc).astype(np.float64)
    if inc:
        e = np.maximum(ie, np.maximum.accumulate(ex, axis=-1))
    else:
        e = np.empty((R, C), dtype=np.float64)
        e[:, 0] = ie
        if C > 1:
            e[:, 1:] = np.maximum(ie, np.maximum.accumulate(ex[:, :-1], axis=-1))
    return v, e


def _select_eval(x, mode, pred, arg_or_flags, np_dt):
    """Exact NumPy oracle for CUB DeviceSelect ({If, Flagged, Unique}) and DevicePartition ({If, Flagged})."""
    x = np.asarray(x, dtype=np_dt)
    R, C = x.shape
    out = np.zeros((R, C), dtype=np_dt)
    cnt = np.zeros((R, 1), dtype=np.int32)
    for r in range(R):
        row = x[r]
        if mode == "unique":
            keep = np.empty(C, dtype=bool)
            if C:
                keep[0] = True
                keep[1:] = ~(row[1:] == row[:-1])
        elif pred in ("flagged", "expr"):
            keep = np.asarray(arg_or_flags, dtype=np.uint8)[r] != 0
        else:
            a = np_dt(arg_or_flags)
            keep = {"gt": row > a, "ge": row >= a, "lt": row < a, "le": row <= a, "ne": row != a}[pred]
        sel = row[keep]
        k = int(sel.shape[0])
        out[r, :k] = sel
        if mode == "partition":
            rej = row[~keep]
            out[r, k:] = rej[::-1]
        cnt[r, 0] = k
    return out, cnt


def _doc_bounds_eval(ids, eos, win):
    """Exact NumPy oracle for user-catalog W2 DocBounds: returns packed int64[S, T] (lo | hi << 32)."""
    x = np.asarray(ids, dtype=np.int64)
    S, T = x.shape
    pos = np.broadcast_to(np.arange(T, dtype=np.int32), (S, T))
    is_eos = x == np.int64(eos)
    start = np.maximum.accumulate(np.where(is_eos, pos, np.int32(0)), axis=1)
    nxt = np.where(is_eos, pos, np.int32(T))
    suffix = np.minimum.accumulate(nxt[:, ::-1], axis=1)[:, ::-1]
    after = np.concatenate([suffix[:, 1:], np.full((S, 1), T, dtype=np.int32)], axis=1)
    end = after - np.int32(1)
    w = int(np.asarray(win).ravel()[0])
    if w > 0:
        start = np.maximum(start, pos - np.int32(w) + np.int32(1))
        end = np.minimum(end, pos + np.int32(w) - np.int32(1))
    lo = start.astype(np.uint32).astype(np.uint64)
    hi = end.astype(np.uint32).astype(np.uint64)
    return (lo | (hi << np.uint64(32))).view(np.int64)


# _NP_DT imported from.interp


def _run_bounds(row):
    c = row.shape[0]
    if c == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    h = np.empty(c, dtype=bool)
    h[0] = True
    if c > 1:
        h[1:] = ~(row[1:] == row[:-1])
    starts = np.flatnonzero(h)
    ends = np.empty_like(starts)
    ends[:-1] = starts[1:]
    ends[-1] = c
    return starts, ends


def _rle_eval(keys, k_dt):
    keys = np.asarray(keys, dtype=k_dt)
    R, C = keys.shape
    uk = np.zeros((R, C), dtype=k_dt)
    lens = np.zeros((R, C), dtype=np.int32)
    num = np.zeros((R, 1), dtype=np.int32)
    for r in range(R):
        starts, ends = _run_bounds(keys[r])
        m = int(starts.shape[0])
        if m:
            uk[r, :m] = keys[r, ends - 1]
            lens[r, :m] = (ends - starts).astype(np.int32)
        num[r, 0] = m
    return uk, {"lengths": lens, "num": num}


def _ntr_eval(keys, k_dt):
    keys = np.asarray(keys, dtype=k_dt)
    R, C = keys.shape
    offs = np.zeros((R, C), dtype=np.int32)
    lens = np.zeros((R, C), dtype=np.int32)
    num = np.zeros((R, 1), dtype=np.int32)
    for r in range(R):
        starts, ends = _run_bounds(keys[r])
        rl = ends - starts
        keep = rl >= 2
        ks, kl = starts[keep], rl[keep]
        m = int(ks.shape[0])
        if m:
            offs[r, :m] = ks.astype(np.int32)
            lens[r, :m] = kl.astype(np.int32)
        num[r, 0] = m
    return offs, {"lengths": lens, "num": num}


def _seg_scan_vec(vrow, starts, ends, combine):
    """Vectorized O(log(max_run_len)) inclusive segmented scan over a 1-D array."""
    n = vrow.shape[0]
    if n == 0 or starts.shape[0] == 0:
        return vrow.copy()
    lens = ends - starts
    max_len = int(np.max(lens))
    out = vrow.copy()
    if max_len <= 1:
        return out
    seg_id = np.repeat(np.arange(starts.shape[0], dtype=np.int32), lens)
    step = 1
    while step < max_len:
        same = seg_id[step:] == seg_id[:-step]
        out[step:] = np.where(same, combine(out[:-step], out[step:]), out[step:])
        step <<= 1
    return out


def _rbk_eval(keys, vals, op, k_dt, v_dt, *, bound=False, ex=None):
    keys = np.asarray(keys, dtype=k_dt)
    R, C = keys.shape
    uk = np.zeros((R, C), dtype=k_dt)
    num = np.zeros((R, 1), dtype=np.int32)
    is_f = (v_dt == np.float32)
    if bound and is_f:
        vals64 = np.asarray(vals, dtype=np.float64)
        ex64 = np.zeros_like(vals64) if ex is None else np.broadcast_to(np.asarray(ex, dtype=np.float64), (R, C))
        aggs = np.zeros((R, C), dtype=np.float64)
        aerr = np.zeros((R, C), dtype=np.float64)
        for r in range(R):
            starts, ends = _run_bounds(keys[r])
            m = int(starts.shape[0])
            if m:
                uk[r, :m] = keys[r, ends - 1]
                vrow, erow = vals64[r], ex64[r]
                if op == "add":
                    rl = (ends - starts).astype(np.float64)
                    aggs[r, :m] = np.add.reduceat(vrow, starts)
                    aerr[r, :m] = np.add.reduceat(erow, starts) + gamma(rl) * np.add.reduceat(np.abs(vrow), starts)
                else:
                    v32 = vrow.astype(np.float32)
                    aggs[r, :m] = _seg_scan_vec(v32, starts, ends, lambda a, b: _min_max(op, a, b))[ends - 1].astype(np.float64)
                    aerr[r, :m] = np.maximum.reduceat(erow, starts)
            num[r, 0] = m
        return uk, {"aggs": (aggs, aerr), "num": num}
    vals = np.asarray(vals, dtype=v_dt)
    aggs = np.zeros((R, C), dtype=v_dt)
    with np.errstate(all="ignore"):
        for r in range(R):
            starts, ends = _run_bounds(keys[r])
            m = int(starts.shape[0])
            if m:
                uk[r, :m] = keys[r, ends - 1]
                vrow = vals[r]
                if not is_f:
                    fn = {"add": np.add, "min": np.minimum, "max": np.maximum}[op]
                    aggs[r, :m] = fn.reduceat(vrow, starts, dtype=v_dt) if op == "add" else fn.reduceat(vrow, starts)
                elif op != "add":
                    aggs[r, :m] = _seg_scan_vec(vrow, starts, ends, lambda a, b: _min_max(op, a, b))[ends - 1]
                else:
                    for i in range(m):
                        s, e = int(starts[i]), int(ends[i])
                        acc = np.float32(vrow[s])
                        for c in range(s + 1, e):
                            acc = np.float32(acc + np.float32(vrow[c]))
                        aggs[r, i] = acc
            num[r, 0] = m
    return uk, {"aggs": aggs, "num": num}


def _sbk_eval(keys, vals, op, inc, iv, k_dt, v_dt, *, bound=False, ex=None, ie=0.0):
    keys = np.asarray(keys, dtype=k_dt)
    R, C = keys.shape
    is_f = (v_dt == np.float32)
    if bound and is_f:
        vals64 = np.asarray(vals, dtype=np.float64)
        ex64 = np.zeros_like(vals64) if ex is None else np.broadcast_to(np.asarray(ex, dtype=np.float64), (R, C))
        out = np.empty((R, C), dtype=np.float64)
        err = np.empty((R, C), dtype=np.float64)
        for r in range(R):
            if C == 0:
                continue
            starts, ends = _run_bounds(keys[r])
            vrow, erow = vals64[r], ex64[r]
            if op == "add":
                cs = _seg_scan_vec(vrow, starts, ends, np.add)
                ea = _seg_scan_vec(erow, starts, ends, np.add)
                ab = _seg_scan_vec(np.abs(vrow), starts, ends, np.add)
                pos = np.arange(C, dtype=np.float64) - np.repeat(starts.astype(np.float64), ends - starts)
                if inc:
                    out[r] = cs
                    err[r] = ea + gamma(pos + 1.0) * ab
                else:
                    if C > 1:
                        out[r, 1:] = iv + cs[:-1]
                        err[r, 1:] = ie + ea[:-1] + gamma(pos[1:] + 1.0) * (abs(iv) + ab[:-1])
                    out[r, starts] = iv
                    err[r, starts] = ie
            else:
                v32 = vrow.astype(np.float32)
                iv32 = np.float32(iv)
                mm = lambda a, b: _min_max(op, a, b)
                inc_v = _seg_scan_vec(v32, starts, ends, mm)
                inc_e = _seg_scan_vec(erow, starts, ends, np.maximum)
                if inc:
                    out[r] = inc_v.astype(np.float64)
                    err[r] = inc_e
                else:
                    if C > 1:
                        out[r, 1:] = mm(iv32, inc_v[:-1]).astype(np.float64)
                        err[r, 1:] = np.maximum(ie, inc_e[:-1])
                    out[r, starts] = np.float64(iv32)
                    err[r, starts] = ie
        return out, err
    vals = np.asarray(vals, dtype=v_dt)
    out = np.empty((R, C), dtype=v_dt)
    with np.errstate(all="ignore"):
        for r in range(R):
            if C == 0:
                continue
            starts, ends = _run_bounds(keys[r])
            vrow = vals[r]
            if not is_f:
                if op == "add":
                    comb = lambda a, b: np.add(a, b, dtype=v_dt)
                else:
                    comb = np.minimum if op == "min" else np.maximum
                inc_v = _seg_scan_vec(vrow, starts, ends, comb)
                if inc:
                    out[r] = inc_v
                else:
                    iv_t = v_dt(iv)
                    if C > 1:
                        out[r, 1:] = comb(iv_t, inc_v[:-1])
                    out[r, starts] = iv_t
            elif op != "add":
                mm = lambda a, b: _min_max(op, a, b)
                inc_v = _seg_scan_vec(vrow, starts, ends, mm)
                if inc:
                    out[r] = inc_v
                else:
                    iv32 = np.float32(iv)
                    if C > 1:
                        out[r, 1:] = mm(iv32, inc_v[:-1])
                    out[r, starts] = iv32
            else:
                for i in range(starts.shape[0]):
                    s, e = int(starts[i]), int(ends[i])
                    L = e - s
                    seg = vrow[s:e]
                    acc = np.float32(seg[0])
                    if inc:
                        out[r, s] = acc
                        for j in range(1, L):
                            acc = np.float32(acc + np.float32(seg[j]))
                            out[r, s + j] = acc
                    else:
                        iv32 = np.float32(iv)
                        out[r, s] = iv32
                        for j in range(1, L):
                            out[r, s + j] = np.float32(iv32 + acc)
                            acc = np.float32(acc + np.float32(seg[j]))
    return out


def _ubk_eval(keys, vals, k_dt, v_dt):
    keys = np.asarray(keys, dtype=k_dt)
    vals = np.asarray(vals, dtype=v_dt)
    R, C = keys.shape
    uk = np.zeros((R, C), dtype=k_dt)
    uv = np.zeros((R, C), dtype=v_dt)
    num = np.zeros((R, 1), dtype=np.int32)
    for r in range(R):
        starts, _ = _run_bounds(keys[r])
        m = int(starts.shape[0])
        if m:
            uk[r, :m] = keys[r, starts]
            uv[r, :m] = vals[r, starts]
        num[r, 0] = m
    return uk, {"vals": uv, "num": num}


def _three_way_eval(x, pred1, pred2, a1, a2, np_dt):
    x = np.asarray(x, dtype=np_dt)
    R, C = x.shape
    out1 = np.zeros((R, C), dtype=np_dt)
    out2 = np.zeros((R, C), dtype=np_dt)
    outu = np.zeros((R, C), dtype=np_dt)
    cnt = np.zeros((R, 1), dtype=np.int64)
    v1, v2 = np_dt(a1), np_dt(a2)
    pfn = lambda row, p, a: {"gt": row > a, "ge": row >= a, "lt": row < a, "le": row <= a, "ne": row != a}[p]
    for r in range(R):
        row = x[r]
        m1 = pfn(row, pred1, v1)
        m2 = (~m1) & pfn(row, pred2, v2)
        mu = (~m1) & (~m2)
        s1, s2, su = row[m1], row[m2], row[mu]
        n1, n2, nu = int(s1.shape[0]), int(s2.shape[0]), int(su.shape[0])
        out1[r, :n1] = s1
        out2[r, :n2] = s2
        outu[r, :nu] = su
        packed = (np.uint64(np.uint32(n2)) << np.uint64(32)) | np.uint64(np.uint32(n1))
        cnt[r, 0] = packed.view(np.int64)
    return out1, {"second": out2, "unselected": outu, "counts": cnt}


def _histogram_even_eval(x, lower, upper, bins, np_dt):
    """Exact NumPy oracle for CUB DeviceHistogram::HistogramEven (integer 64-bit ScaleTransform & f32 D21 clamp)."""
    nb = int(bins)
    counts = np.zeros(nb, dtype=np.int32)
    flat = np.asarray(x, dtype=np_dt).ravel()
    if nb <= 0 or flat.size == 0:
        return counts
    with np.errstate(all="ignore"):
        if np_dt == np.float32:
            lo, hi = np.float32(lower), np.float32(upper)
            if not (hi > lo):
                return counts
            recip = np.float32(np.float32(nb) / np.float32(hi - lo))
            valid = (flat >= lo) & (flat < hi)
            if np.any(valid):
                b = ((flat[valid] - lo) * recip).astype(np.int32)
                b = np.minimum(b, np.int32(nb - 1))
                counts[:] = np.bincount(b, minlength=nb).astype(np.int32)
        else:
            lo, hi = int(lower), int(upper)
            if hi <= lo:
                return counts
            iv = flat.astype(np.int64)
            valid = (iv >= lo) & (iv < hi)
            if np.any(valid):
                rng = np.uint64(hi - lo)
                off = (iv[valid] - lo).astype(np.uint64)
                b = ((off * np.uint64(nb)) // rng).astype(np.int32)
                counts[:] = np.bincount(b, minlength=nb).astype(np.int32)
    return counts


def _batched_dual_quantize_eval(x, meta, sf_len, *, fmt="mxfp8"):
    """Exact NumPy oracle for multi-region flat-arena dual-orientation MX8 (E4M3 or E5M2)."""
    from .formats import FORMATS, block_scales
    qfmt = FORMATS[fmt]

    arr = np.asarray(x, dtype=np.float32)
    sh = arr.shape
    flat = arr.ravel()
    qr = np.zeros(flat.size, dtype=np.uint8)
    qc = np.zeros(flat.size, dtype=np.uint8)
    if meta is None:
        # Fallback for unit tests calling eval_graph without explicit region metadata: treat the 2-D matrix as 1 region.
        R, C = sh
        sr_bytes = ((R + 127) // 128) * (((C // 32) + 3) // 4) * 512 if R >= 32 and C >= 32 and R % 32 == 0 and C % 32 == 0 else 0
        sc_bytes = ((C + 127) // 128) * (((R // 32) + 3) // 4) * 512 if sr_bytes else 0
        if sr_bytes == 0:
            return qr.reshape(sh), {"qc": qc.reshape(sh), "sf": np.zeros(max(1, int(sf_len or 0)), dtype=np.uint8)}
        meta_arr = np.array([0, R, C, 0, sr_bytes, 0, 0, (C + 127) // 128], dtype=np.int32)
        sf_len = sr_bytes + sc_bytes
    else:
        meta_arr = np.asarray(meta, dtype=np.int32).ravel()
    sf = np.zeros(int(sf_len), dtype=np.uint8)
    nreg = meta_arr.size // 8
    for ri in range(nreg):
        off, rows, cols, sr0, sc0, col_kmajor = (int(meta_arr[8 * ri + k]) for k in range(6))
        mat = np.ascontiguousarray(flat[off:off + rows * cols].reshape(rows, cols))
        cr, sr = qfmt.quantise(mat, axis=1)
        cc, sc = qfmt.quantise(mat, axis=0)
        qr[off:off + rows * cols] = cr.ravel()
        qc[off:off + rows * cols] = np.ascontiguousarray(cc.T).ravel() if col_kmajor else cc.ravel()
        bsr = block_scales(sr)
        bsc = block_scales(sc)
        sf[sr0:sr0 + bsr.size] = bsr
        sf[sc0:sc0 + bsc.size] = bsc
    return qr.reshape(sh), {"qc": qc.reshape(sh), "sf": sf}


def _radix_sort_eval(keys, vals, descending: bool, begin_bit: int, end_bit: int, k_dt):
    """Exact CUB DeviceRadixSort oracle (u32/i32/f32 asc/desc, -0.0 stability, NaN bit order, bit range)."""
    arr = np.asarray(keys, dtype=k_dt)
    sh = arr.shape
    flat = np.ascontiguousarray(arr).ravel()
    n = flat.size
    b0, b1 = int(begin_bit), int(end_bit)
    if n <= 1 or b1 <= b0:
        out_k = flat.copy().reshape(sh)
        if vals is not None:
            return out_k, {"values": np.ascontiguousarray(vals).ravel().copy().reshape(sh)}
        return out_k, {}
    u = flat.view(np.uint32)
    if k_dt == np.uint32:
        tw = u.copy()
    elif k_dt == np.int32:
        tw = u ^ np.uint32(0x80000000)
    else:  # float32
        neg = (u & np.uint32(0x80000000)) != 0
        tw = np.where(neg, ~u, u ^ np.uint32(0x80000000))
    if descending:
        tw = ~tw
    if k_dt == np.float32:
        # CUB -0.0 / +0.0 stability: both map to 0x80000000 during digit comparison while preserving original bits
        tw = np.where(tw == np.uint32(0x7FFFFFFF), np.uint32(0x80000000), tw)
    width = b1 - b0
    mask = np.uint32(0xFFFFFFFF) if width >= 32 else np.uint32((1 << width) - 1)
    sort_key = (tw >> np.uint32(b0)) & mask
    order = np.argsort(sort_key, kind="stable")
    out_k = flat[order].reshape(sh)
    if vals is not None:
        out_v = np.ascontiguousarray(vals).ravel()[order].reshape(sh)
        return out_k, {"values": out_v}
    return out_k, {}


def _batched_topk_eval(keys, vals, k: int, largest: bool, indices: bool, k_dt):
    """Exact deterministic CUB DeviceBatchedTopK oracle (D40 order: 4-pass 8-bit MSB radix select with early stop,
    strictly-better keys in input order followed by pivot ties lowest-index-first; -0.0 below +0.0, NaNs by bits)."""
    arr = np.ascontiguousarray(np.asarray(keys, dtype=k_dt))
    R, L = arr.shape
    kk_out = min(max(0, int(k)), L)
    out_k = np.empty((R, kk_out), dtype=k_dt)
    v_arr = np.ascontiguousarray(vals) if vals is not None else None
    out_v = np.empty((R, kk_out), dtype=v_arr.dtype) if v_arr is not None else None
    out_i = np.empty((R, kk_out), dtype=np.int64) if indices else None
    if kk_out == 0:
        slots = {}
        if out_v is not None:
            slots["values"] = out_v
        if out_i is not None:
            slots["indices"] = out_i
        return out_k, slots
    u = arr.view(np.uint32)
    if k_dt == np.uint32:
        tw = (~u) if largest else u.copy()
    elif k_dt == np.int32:
        tw = u ^ np.uint32(0x7FFFFFFF if largest else 0x80000000)
    else:  # float32: -0.0 below +0.0, NaNs by their bits
        neg = (u & np.uint32(0x80000000)) != 0
        tw = np.where(neg, ~u, u ^ np.uint32(0x80000000))
        if largest:
            tw = ~tw
    for r in range(R):
        row_tw = tw[r]
        if kk_out >= L:
            sel = np.arange(L, dtype=np.int64)
        else:
            prefix = np.uint32(0)
            mask = np.uint32(0)
            rem = kk_out
            for p in range(4):
                sh = np.uint32(24 - 8 * p)
                cand = (row_tw & mask) == prefix
                digs = ((row_tw[cand] >> sh) & np.uint32(0xFF)).astype(np.int64)
                hist = np.bincount(digs, minlength=256)
                cs = np.cumsum(hist)
                b = int(np.searchsorted(cs, rem, side="left"))
                prev = int(cs[b - 1]) if b > 0 else 0
                prefix = np.uint32(int(prefix) | (b << int(sh)))
                mask = np.uint32(int(mask) | (0xFF << int(sh)))
                rem -= prev
                if int(hist[b]) == rem:
                    break
            mk = row_tw & mask
            idx1 = np.flatnonzero(mk < prefix)
            idx2 = np.flatnonzero(mk == prefix)[: kk_out - idx1.size]
            sel = np.concatenate([idx1, idx2]).astype(np.int64)
        out_k[r] = arr[r, sel]
        if out_v is not None:
            out_v[r] = v_arr[r, sel]
        if out_i is not None:
            out_i[r] = sel
    slots = {}
    if out_v is not None:
        slots["values"] = out_v
    if out_i is not None:
        slots["indices"] = out_i
    return out_k, slots


def _segmented_radix_sort_eval(keys, vals, seg_beg, seg_end, descending: bool, k_dt):
    """Exact CUB DeviceSegmentedRadixSort oracle: stable radix sort of each segment ``[seg_beg[s], seg_end[s])``."""
    arr = np.ascontiguousarray(np.asarray(keys, dtype=k_dt))
    sh = arr.shape
    flat_k = arr.ravel()
    out_k = flat_k.copy()
    flat_v = np.ascontiguousarray(vals).ravel() if vals is not None else None
    out_v = flat_v.copy() if flat_v is not None else None
    if seg_beg is None or seg_end is None:
        # Fallback for callers without explicit segment offsets: sort the single row [0, n)
        b_arr = np.array([0], dtype=np.int32)
        e_arr = np.array([flat_k.size], dtype=np.int32)
    else:
        b_arr = np.asarray(seg_beg, dtype=np.int32).ravel()
        e_arr = np.asarray(seg_end, dtype=np.int32).ravel()
    for s in range(b_arr.size):
        b, e = int(b_arr[s]), int(e_arr[s])
        if e > b:
            sk, slots = _radix_sort_eval(flat_k[b:e].reshape(1, e - b),
                                         None if flat_v is None else flat_v[b:e].reshape(1, e - b),
                                         descending, 0, 32, k_dt)
            out_k[b:e] = sk.ravel()
            if out_v is not None:
                out_v[b:e] = slots["values"].ravel()
    if out_v is not None:
        return out_k.reshape(sh), {"values": out_v.reshape(sh)}
    return out_k.reshape(sh), {}





