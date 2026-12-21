# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""The site programs: external MLP kernels, written as programs in the math form.

  up_projection       PRE = BF16(x @ W) and the MXFP8 row image of round_to(relu2(PRE), bf16)
                      (external: mlp_activation_producer.forward; 32768 x 3072 x 768)
  down_projection     out = BF16(act @ W + residual): one FP32 sum, one rounding
                      (external: mxfp8.residual_add; 32768 x 768 x 3072)
  mlp_backward        D = W @ dY^T; the relu^2 gradient against the stored PRE; three MXFP8 images
                      (external: mlp_activation_producer.backward; F x T x C = 3072 x 32768 x 768)
  up_projection_fp4   the up projection on MXFP4 operands with an MXFP4 image (no external kernel)

Programs without a product (design), each one hand-written external kernel's arithmetic with that kernel's
reduction order and launch pinned (external declares the same programs in external/sites/catalog.py):
  quantize_rows       the E4M3 MXFP8 row image of x (external: kernels.quantize.QuantizeRows)
  rms_norm            rstd = rsqrt(mean(x^2) + eps), y = BF16(x * rstd * gamma), C = 768
                      (external: kernels.norm.RMSNormForward)
  sum_squares         the FP32 sum of squares of each 256-element row: Muon's partial norms
                      (external: kernels.muon_h_batched.Norm.first)

Each builder returns a fresh core program; ``print(p.core_text())`` prints its core form, and
``explain(p)`` everything the generator chose (examples/explain/<name>.txt holds that text).  What each
replaces in external and the gate for adopting it: docs/CARRYOVER.md.
"""
import math

from sleek.dsl import BF16, E4M3, F16, F32, I32, U32, U16, U8, I64, MX8, MXFP4, dims, drelu_sq, dt, ex, f32, kernel, relu2, round_to


def up_projection():
    M, N, K = dims(M=None, N=None, K=None)

    @kernel(name="up_projection", pins=[_PDL_L6])
    def f(a: MX8[M, K], b: MX8[N, K]):
        pre = a @ b.T
        y = round_to(relu2(pre), dt.bf16)
        return {"c": BF16(pre), "q": MX8(y)}
    return f


def down_projection():
    M, N, K = dims(M=None, N=None, K=None)

    @kernel(name="down_projection", pins=[({"pdl": True, "values.r.load": "tma", "values.r.read": "ldmatrix",
                                            "tile_order": ("raster", "N", 8)},
            "verified release: l6 down_projection TMA+ldmatrix residual + L2 swz=8 + CLC + PDL (485.7 -> 481.8 us)", ("sm_120a",))])
    def f(a: MX8[M, K], b: MX8[N, K], r: BF16[M, N]):
        y = (a @ b.T) + f32(r)
        return {"c": BF16(y)}
    return f


def mlp_backward():
    F, T, C = dims(F=3072, T=32768, C=768)

    @kernel(name="mlp_backward", pins=[({"pdl": True, "recipe.mainloop": "gemm_first",
                                         "tile_order": ("raster", "M", 8)},
            "verified release: l6 mlp_backward gemm_first + L2 swz=8 + CLC + PDL (0B spills, 815.5 -> 790.5 us)", ("sm_120a",))])
    def f(w: MX8[F, C], dy: MX8[T, C], pre: BF16[F, T].major(F)):
        dx, a = drelu_sq(w @ dy.T, f32(pre))
        dx = round_to(dx, dt.bf16)
        act = round_to(a, dt.bf16)
        return {"main": MX8.along(F)(dx), "side": MX8.along(T)(dx), "act": MX8.along(T)(act)}
    return f


def up_projection_fp4():
    M, N, K = dims(M=None, N=None, K=None)

    @kernel(name="up_projection_fp4")
    def f(a: MXFP4[M, K], b: MXFP4[N, K]):
        pre = a @ b.T
        y = round_to(relu2(pre), dt.bf16)
        return {"c": BF16(pre), "q": MXFP4(y)}
    return f


QUANTIZE_ROWS_PIN = ({"threads": 128}, "QuantizeRows' block (kernel_calls/quantize.py THREADS): one 32-element "
                     "block per thread, 128 threads")
RMS_NORM_PIN = ({"reduce.vec": 8, "row.cols": 768, "rows_per_cta": 8},
                "RMSNormForward's order and launch (kernels/norm.py): 16-byte chunks (gcd(C, 8) elements, each "
                "reduced by TensorSSA.reduce), C = 768 compiled in with the row kept in registers, 8 rows per CTA "
                "(FWD_WARPS)")
SUM_SQUARES_PIN = ({"reduce.butterfly": "up", "row.cols": 256, "rows_per_cta": 8},
                   "Norm.first's order and launch (kernels/muon_h_batched.py): lane l sums elements l + 32 i, i < 8, "
                   "then a butterfly over offsets 1, 2, 4, 8, 16; one 256-element chunk per warp, 8 per CTA")


def quantize_rows():
    M, K = dims(M=None, K=None)

    @kernel(name="quantize_rows", pins=[QUANTIZE_ROWS_PIN])
    def f(x: BF16[M, K]):
        return {"q": MX8.along(K)(x)}
    return f


def rms_norm(c=768):
    """`c`: the row length compiled in (W1: external widths; 768 is `rms_norm`, the others `rms_norm_c<c>`)."""
    M, C = dims(M=None, C=c)
    pin = RMS_NORM_PIN if c == 768 else ({**RMS_NORM_PIN[0], "row.cols": c}, RMS_NORM_PIN[1].replace("C = 768", f"C = {c}"))

    @kernel(name="rms_norm" if c == 768 else f"rms_norm_c{c}", pins=[pin])
    def f(x: BF16[M, C], gamma: F32[C], eps: F32.scalar):
        rstd = ex.rsqrt(ex.mean(x * x, axis=-1) + eps)
        return {"y": BF16(x * rstd * gamma), "rstd": F32(rstd)}
    return f


MX_NORM_PIN = ({"reduce.vec": 8, "row.cols": 768, "rows_per_cta": 8, "row.rows_per_warp": 4},
               "RMSNormMX's order and launch (kernels/mx_norm.py): the rms_norm forward's arithmetic, 8 warps each walking 4 rows "
               "of the CTA's 32, the row image coded in the warp, the column image from the staged rows")


def mx_norm(publish=True):
    """RMSNormMX (external kernels/mx_norm.py): y = x * rstd * gamma rounded to BF16, rstd, and both E4M3 / E8M0 images of the
    rounded y (along the row; along the rows: the CTA's 32 rows staged in shared memory)."""
    M, C = dims(M=None, C=768)

    @kernel(name="mx_norm" if publish else "mx_norm_nopub", pins=[MX_NORM_PIN])
    def f(x: BF16[M, C], gamma: F32[C], eps: F32.scalar):
        rstd = ex.rsqrt(ex.mean(x * x, axis=-1) + eps)
        y = round_to(x * rstd * gamma, dt.bf16)
        if publish:
            return {"y": BF16(y), "rstd": F32(rstd), "qr": MX8.along(C)(y), "qc": MX8.along(M)(y)}
        return {"rstd": F32(rstd), "qr": MX8.along(C)(y), "qc": MX8.along(M)(y)}
    return f


MX_NORM_BWD_PIN = ({"reduce.vec": 8, "row.cols": 768, "rows_per_cta": 4, "row.rows_per_warp": 8, "colred.rows_per_warp": 8,
                    "colred.partial": "warp"},
                   "RMSNormBackwardMX's order and launch (kernels/mx_norm_backward.py): norm_bwd's arithmetic, 4 warps per CTA of 32 rows "
                   "each walking 8 rows, one dgamma partial row per warp merged in groups of 8 warps, the images coded as mx_norm's")


def mx_norm_backward(res=False):
    """RMSNormBackwardMX (external kernels/mx_norm_backward.py) at C = 768: dx (plus the skip gradient) rounded once to BF16,
    dgamma, and both E4M3 / E8M0 images of the rounded dx."""
    M, C = dims(M=None, C=768)
    name = "mx_norm_bwd_c768" + ("_res" if res else "")
    if res:
        @kernel(name=name, pins=[MX_NORM_BWD_PIN])
        def f(x: BF16[M, C], g: F32[C], rstd: F32[M], dy: BF16[M, C], skip: BF16[M, C]):
            xhat = f32(x) * rstd
            d = f32(dy)
            mean_dot = ex.mean(d * g * xhat, axis=-1)
            dxb = round_to(rstd * (d * g - xhat * mean_dot) + f32(skip), dt.bf16)
            dg = d * xhat
            return {"dx": BF16(dxb), "dgamma": BF16.colsum(dg), "qr": MX8.along(C)(dxb), "qc": MX8.along(M)(dxb)}
    else:
        @kernel(name=name, pins=[MX_NORM_BWD_PIN])
        def f(x: BF16[M, C], g: F32[C], rstd: F32[M], dy: BF16[M, C]):
            xhat = f32(x) * rstd
            d = f32(dy)
            mean_dot = ex.mean(d * g * xhat, axis=-1)
            dxb = round_to(rstd * (d * g - xhat * mean_dot), dt.bf16)
            dg = d * xhat
            return {"dx": BF16(dxb), "dgamma": BF16.colsum(dg), "qr": MX8.along(C)(dxb), "qc": MX8.along(M)(dxb)}
    return f


def embedding_gather():
    """Embedding forward (external kernels/embedding.py Gather): out[i] = E[ids[i]]: a table read through an index vector."""
    M, C, V = dims(M=None, C=768, V=None)

    @kernel(name="embedding_gather")
    def f(ids: I64[M], E: BF16[V, C].by("ids")):
        return {"out": BF16(E)}
    return f


def embedding_publish():
    """The tied-gradient publish (external kernels/embedding.py Publish): one rounding of the FP32 sum to BF16."""
    V, C = dims(V=None, C=768)

    @kernel(name="embedding_publish")
    def f(src: F32[V, C]):
        return {"dst": BF16(src)}
    return f


def embedding_ordered_scatter():
    """Embedding backward, tied (external kernels/embedding.py OrderedScatter): dE[v] = ((dE[v] + dx[p0]) + dx[p1]) + ... in FP32, the
    token's positions in ascending order; a token with no rows is neither read nor written."""
    V, C, S, W = dims(V=None, C=768, S=None, W=None)

    @kernel(name="embedding_ordered_scatter", inplace={"dE_out": "dE"},
            pins=[({"elems_per_thread": 8, "map.cols": 768}, "OrderedScatter's launch (kernels/embedding.py): 8 elements per thread (vec = gcd(C, 8)), "
                   "C = 768 compiled in (no runtime integer division), the FP32 table's rows read and written as two 16-byte accesses")])
    def f(offsets: I32[W], pos: I32[S], dx: BF16[S, C].segments("offsets", "pos", rows=V), dE: F32[V, C]):
        return {"dE_out": F32(ex.segsum(dx, dE))}
    return f


def embedding_ordered_publish():
    """Embedding backward, untied (external kernels/embedding.py OrderedPublish): dE[v] = bf16(((0 + dx[p0]) + dx[p1]) + ...)."""
    V, C, S, W = dims(V=None, C=768, S=None, W=None)

    @kernel(name="embedding_ordered_publish", pins=[({"map.cols": 768}, "OrderedPublish's launch (kernels/embedding.py): C = 768 compiled in (no runtime integer division)")])
    def f(offsets: I32[W], pos: I32[S], dx: BF16[S, C].segments("offsets", "pos", rows=V)):
        return {"dE": BF16(ex.segsum(dx))}
    return f


def value_embed_add(name, v_dtype):
    """Value-embedding forward (external kernels/value_embed.py ValueEmbedAdd): v[p] = round(f32(v[p]) l0 + E[ids[p]] l1) in place, the table
    FP32 read through the ids, the layer's published (l0, l1) two device scalars (views of the gains)."""
    M, C, V = dims(M=None, C=768, V=None)

    @kernel(name=name, inplace={"v_out": "v"},
            pins=[({"elems_per_thread": 8}, "ValueEmbedAdd's launch (kernels/value_embed.py): 8 columns per thread")])
    def f(v: v_dtype[M, C], ids: I64[M], E: F32[V, C].by("ids"), l0: F32.device_scalar, l1: F32.device_scalar):
        return {"v_out": v_dtype(f32(v) * l0 + E * l1)}
    return f


XENT_THREADS = {4096: 128, 51200: 640}      # external kernel_calls.xent.wide_block(V), or BLOCK
XENT_LOG2E, XENT_LN2 = 1.4426950408889634, 0.6931471805599453


def xent_pin(v, threads):
    return ({"row.threads": threads, "row.cols": v, "reduce.vec": 8},
            "CrossEntropy's launch (kernels/xent.py): one CTA of BLOCK threads per row (CrossEntropyWide: wide_block(V)), the row in "
            "chunks of 8 at tidx + THREADS i")


def margins_pin(v, threads):
    return ({"row.threads": threads, "row.cols": v, "reduce.vec": 8},
            "RowMargins' launch (kernels/margins.py): one CTA of threads(V) per row, the row in chunks of 8 at tidx + THREADS i")


def cross_entropy(V_, inplace):
    """Cross entropy forward and backward (external kernels/xent.py): per row `loss = lse - z[target]` and `dz = (softmax(z) - onehot(target))
    inv_m` in BF16, one CTA per row; the max and the sum of exp2 are the hand kernel's two reductions, exp2 and log2 on the device's fast
    path. With `inplace`, dz is written over z."""
    M, V = dims(M=None, V=V_)

    @kernel(name=f"xent{'_inplace' if inplace else ''}_v{V_}", **({"inplace": {"dz": "z"}} if inplace else {}),
            pins=[xent_pin(V_, XENT_THREADS[V_])])
    def f(z: BF16[M, V], t: I64[M], inv_m: F32.scalar):
        x = f32(z)
        mx = ex.max(x, axis=-1)
        s = ex.sum(ex.exp2((x - mx) * XENT_LOG2E), axis=-1)
        lse = mx + ex.log2(s) * XENT_LN2
        p = ex.exp2((x - lse) * XENT_LOG2E)
        g = ex.where(ex.column() == t, p - 1.0, p)
        loss = lse - ex.at(z, t)
        grad = g * inv_m
        return {"loss": F32(loss), "dz": BF16(grad)}
    return f


def mixture_loss(V_, inplace):
    """The pointer-copy mixture loss (external kernels/copy_sink.py MixtureLoss, V <= 4096): per row the dense softmax's log-sum-exp, the
    sink gate's softplus split, the mixture's log-probability `logp` (two `_logadd`s of the hand kernel's exp2 / log2 form) and its
    derivatives: `dz = (dense softmax - target_scale onehot) inv_m` in BF16 (over z when in place), the posterior `post[M, 2]` (u, v),
    `dgate` and `loss = -logp`. The pointer statistics arrive as `stats[M, 4]` (columns read with `ex.at(stats, k)`); a row whose
    fourth statistic is zero is ordinary cross entropy exactly (its auxiliary derivatives forced to zero)."""
    M, V, Q, P = dims(M=None, V=V_, Q=4, P=2)

    def logadd(a, b):
        hi = ex.max(a, b)
        return hi + ex.log2(ex.exp2((a - hi) * XENT_LOG2E) + ex.exp2((b - hi) * XENT_LOG2E)) * XENT_LN2

    @kernel(name=f"mixture_loss{'_inplace' if inplace else ''}_v{V_}", **({"inplace": {"dz": "z"}} if inplace else {}),
            pins=[xent_pin(V_, XENT_THREADS[V_])])
    def f(z: BF16[M, V], t: I64[M], gate: F32[M], stats: F32[M, Q], inv_m: F32.scalar):
        x = f32(z)
        zt = ex.at(z, t)
        mx = ex.max(x, axis=-1)
        s = ex.sum(ex.exp2((x - mx) * XENT_LOG2E), axis=-1)
        lse = mx + ex.log2(s) * XENT_LN2
        delta = gate - lse
        softplus = ex.max(delta, 0.0) + ex.log2(1.0 + ex.exp2(-ex.max(delta, -delta) * XENT_LOG2E)) * XENT_LN2
        loga, log1a = delta - softplus, -softplus
        s0 = ex.at(stats, 0)
        logs, logc = ex.at(stats, 2) - s0, ex.at(stats, 1) - s0
        logr = zt - lse
        logp = logadd(logadd(log1a, loga + logs) + logr, loga + logc)
        e = lambda v: ex.exp2(v * XENT_LOG2E)
        a = e(loga)
        tt = e(log1a + logr - logp)
        u = e(loga + logc - logp)
        v = e(loga + logs + logr - logp)
        dense, target_scale, gate_grad = e(log1a) + v, tt + v, a - (u + v)
        sink = ex.at(stats, 3) == 0.0
        dense, target_scale = ex.where(sink, 1.0, dense), ex.where(sink, 1.0, target_scale)
        logp, gate_grad = ex.where(sink, logr, logp), ex.where(sink, 0.0, gate_grad)
        u, v = ex.where(sink, 0.0, u), ex.where(sink, a, v)
        value = dense * ex.exp2((x - lse) * XENT_LOG2E)
        dz = ex.where(ex.column() == t, value - target_scale, value) * inv_m
        loss, dgate = -logp, gate_grad * inv_m
        return {"loss": F32(loss), "post": F32[M, P].columns(u, v), "dgate": F32(dgate), "dz": BF16(dz)}
    return f


def copy_normalize_backward():
    """COPY's normalisation backward, the parts-only route (kernels/copy_sink.py NormBackward, defer_merge): the raw projection and the saved
    `rstd` seen as [2M, 128] / [2M] rows, `n = x rstd`, `dot = sum(dn n)`, `draw = (dn - n dot / 128) rstd gain` (the key rows without the gain);
    the query rows' `dot` is the gain gradient's part of the row (`gain_part[M]`, element r // 2 of the even rows)."""
    M2, D, H = dims(M2=None, D=128, H=None)

    @kernel(name="copy_normalize_backward", pins=[({"reduce.vec": 4, "row.cols": 128, "rows_per_cta": 4},
                                                    "NormBackward's launch (kernels/copy_sink.py): one warp per half row (4 warps a CTA), 4 columns a lane, "
                                                    "the lanes combine at offsets 16 .. 1")])
    def f(x: BF16[M2, D], rstd: F32[M2], dn: F32[M2, D], gain: F32.device_scalar):
        n = f32(x) * rstd
        dot = ex.sum(dn * n, axis=-1)
        return {"draw": F32((dn - n * (dot / 128.0)) * (rstd * ex.row_select(gain, 1.0))), "part": F32[H].even(dot)}
    return f


def margins(V_):
    """Per-row logit margin statistics (external kernels/margins.py RowMargins): eight FP32 per row packed in `out[M, 8]`; the row read
    once with the target column excluded from the max and the sums of exp2 (the hand kernel overwrites it with -inf), the sums of z and
    z^2 over the whole row. One CTA per row, as `xent`."""
    M, V, Q = dims(M=None, V=V_, Q=8)

    @kernel(name=f"margins_v{V_}", pins=[margins_pin(V_, XENT_THREADS[V_])])
    def f(z: BF16[M, V], t: I64[M]):
        x = f32(z)
        zt = ex.at(z, t)
        xe = ex.where(ex.column() == t, -math.inf, x)
        mx_ex = ex.max(xe, axis=-1)
        mx_all = ex.max(mx_ex, zt)
        s_all = ex.sum(ex.exp2((xe - mx_all) * XENT_LOG2E), axis=-1)
        s_ex = ex.sum(ex.exp2((xe - mx_ex) * XENT_LOG2E), axis=-1)
        s_z = ex.sum(x, axis=-1)
        s_z2 = ex.sum(x * x, axis=-1)
        lse = mx_all + ex.log2(s_all + ex.exp2((zt - mx_all) * XENT_LOG2E)) * XENT_LN2
        lse_ex = mx_ex + ex.log2(s_ex) * XENT_LN2
        margin = zt - lse_ex
        g_std = ex.exp2((zt - lse) * XENT_LOG2E) - 1.0
        mean = s_z * (1.0 / V_)
        mean_sq = s_z2 * (1.0 / V_)
        return {"out": F32[M, Q].columns(margin, lse, g_std, mean, mean_sq, lse_ex, zt, mx_all)}
    return f


MIX_UPDATE_PIN = ({"row.threads": 192, "row.cols": 768, "reduce.vec": 4, "reduce.butterfly": "up"},
            "ValueEmbedMixUpdate's launch (kernels/value_embed.py): one CTA of C / 4 threads per vocabulary row, 4 columns each, the lanes combine at offsets 1, 2, 4, 8, 16")
MIX_UPDATE_DOMAINS = {"rowv": "nonneg", "b2": 0.95, "omb2": 1.0 - 0.95, "eps": 1e-10, "l1a": 0.9, "l1b": 0.8, "lr0": 1e-3, "lr2": 1.1, "scale": 1.0}


def value_embed_mix_update(c=768):
    """The value-embedding table update (external kernels/value_embed.py ValueEmbedMixUpdate), one CTA per vocabulary row: the row's two
    layers' gradients summed over its positions in order; `partial[t] = (<ga, E[t]>, <gb, E[t]>)`; `G = l1a ga + l1b gb`;
    `rowv[t] = b2 rowv[t] + omb2 mean(G^2)`; `E[t] -= lr0 scale G / (sqrt(rowv[t] lr2) + eps)`. An absent row writes zeros to `partial` and
    keeps its table row and state."""
    V, C, S, W, Q = dims(V=None, C=c, S=None, W=None, Q=2)
    name = "value_embed_mix_update" if c == 768 else f"value_embed_mix_update_c{c}"
    pin = ({**MIX_UPDATE_PIN[0], "row.threads": c // 4, "row.cols": c}, MIX_UPDATE_PIN[1])

    @kernel(name=name, inplace={"table_out": "table", "rowv_out": "rowv"}, domains=MIX_UPDATE_DOMAINS, pins=[pin])
    def f(offsets: I32[W], pos: I32[S], a: BF16[S, C].segments("offsets", "pos", rows=V), b: BF16[S, C].segments("offsets", "pos", rows=V),
          table: F32[V, C], rowv: F32[V], l1a: F32.device_scalar, l1b: F32.device_scalar, lr0: F32.device_scalar,
          lr2: F32.device_scalar, scale: F32.scalar, b2: F32.scalar, omb2: F32.scalar, eps: F32.scalar):
        ga = ex.segsum(a)
        gb = ex.segsum(b)
        da = ex.sum(ga * table, axis=-1)
        db = ex.sum(gb * table, axis=-1)
        g = l1a * ga + l1b * gb
        sq = ex.sum(g * g, axis=-1)
        second = b2 * rowv + omb2 * (sq / c)
        denom = ex.sqrt(second * lr2) + eps
        return {"partial": F32[V, Q].columns(da, db), "rowv_out": F32(second),
                "table_out": F32(table - (lr0 * scale) * g / denom)}
    return f


COPY_JOIN_PIN = ({"elems_per_thread": 8, "compile.fmad": False},
                 "GateHiddenJoin's launch (kernels/copy_join.py): 8 columns per thread; its multiply and its additions are rounded one by one "
                 "(explicit .rn in the hand kernel), so ptxas may not fuse them")


def copy_join(inplace):
    """COPY gate-adjoint / hidden join (external kernels/copy_join.py GateHiddenJoin): `out = bf16((f32(dense) + projection) + dgate weight)`,
    the gate term and the hidden term each rounded to FP32 before the last addition (no fused multiply-add across the removed global store)."""
    M, C = dims(M=None, C=768)

    @kernel(name="copy_join_inplace" if inplace else "copy_join", **({"inplace": {"out": "dense"}} if inplace else {}), pins=[COPY_JOIN_PIN])
    def f(dense: BF16[M, C], projection: F32[M, C], dgate: F32[M], weight: F32[C]):
        return {"out": BF16(f32(dense) + projection + dgate * weight)}
    return f


COPY_PUBLISH_PIN = ({"elems_per_thread": 8}, "Publish's rows are 256 columns: 8 columns per thread, 32 threads a row")


def copy_publish():
    """COPY pointer / RMS raw adjoints published once as BF16 (external kernels/copy_sink.py Publish): `dst = bf16(src)` over [M, 256]."""
    M, D = dims(M=None, D=256)

    @kernel(name="copy_publish", pins=[COPY_PUBLISH_PIN])
    def f(src: F32[M, D]):
        return {"dst": BF16(src)}
    return f


COPY_NORMALIZE_PIN = ({"reduce.vec": 4, "row.cols": 128, "rows_per_cta": 4},
                      "Normalize's launch (kernels/copy_sink.py): one warp per half row (4 warps a CTA), 4 columns a lane, the lanes combine at offsets 16 .. 1")


def copy_normalize():
    """COPY's query / key normalisation (external kernels/copy_sink.py Normalize): the [M, 256] raw projection seen as [2M, 128] rows, `x rsqrt(mean(x^2)
    + eps)`, the query rows (even) times the gain, the key rows (odd) as they are; `rstd[2M]` is the [M, 2] statistics."""
    M2, D = dims(M2=None, D=128)

    @kernel(name="copy_normalize", pins=[COPY_NORMALIZE_PIN])
    def f(x: BF16[M2, D], gain: F32.device_scalar, eps: F32.scalar):
        r = ex.rsqrt(ex.mean(x * x, axis=-1) + eps)
        return {"qk": BF16(x * r * ex.row_select(gain, 1.0)), "rstd": F32(r)}
    return f


def copy_gate_forward(C_=512):
    """COPY's gate (external kernels/copy_sink.py Gate.forward): `gate[m] = sum_c hidden[m, c] weight[c]`, a warp a row, a lane adding the columns
    lane, lane + 32, ... one at a time (a fused multiply-add each), the lanes combined at offsets 16 .. 1."""
    M, C = dims(M=None, C=C_)

    @kernel(name=f"copy_gate_forward_c{C_}",
            pins=[({"reduce.vec": 1, "reduce.contract": "fma", "row.cols": C_, "rows_per_cta": 4},
                   "Gate.forward's order (kernels/copy_sink.py): a warp a row, lane l adds columns l, l + 32, ... one at a time "
                   "(hidden * weight fused into the sum), the lanes combine at offsets 16 .. 1; 4 rows a CTA")])
    def f(hidden: BF16[M, C], weight: F32[C]):
        return {"gate": F32(ex.sum(f32(hidden) * weight, axis=-1))}
    return f


def copy_gate_dweight(C_=512):
    """COPY's gate weight gradient, parts-only (external kernels/copy_sink.py Gate.partial + Gate.merge): `dweight[c] = sum_m hidden[m, c] dgate[m]`;
    a partial row for each group of 256 rows, a column's rows added one at a time in order, and the merge adding the partials in order."""
    M, C = dims(M=None, C=C_)

    @kernel(name=f"copy_gate_dweight_c{C_}",
            pins=[({"reduce.vec": 1, "row.cols": C_, "rows_per_cta": 8, "colred.rows_per_warp": 256, "colred.partial": "cols", "colred.unroll": 32, "compile.static_stride": True, "colred.whole": True, "colred.merge_cols": 256, "colred.merge_slices": 1},
                   "Gate.partial / Gate.merge's order (kernels/copy_sink.py): a partial row for each group of 256 rows, a column's rows added "
                   "one at a time in order; the merge adds a column's partials one at a time in order")])
    def f(hidden: BF16[M, C], dgate: F32[M]):
        return {"dweight": F32.colsum(f32(hidden) * dgate)}
    return f


COPY_MERGE_PIN = ({"reduce.vec": 1, "row.cols": 128, "rows_per_cta": 4, "colred.rows_per_warp": 128, "colred.partial": "cols", "colred.unroll": 32,
                  "colred.merge_cols": 128, "colred.merge_slices": 1},
                 "SinkGainMerge's order (kernels/copy_merge.py): a partial for each group of 128 rows, a column's rows (and the gain values) "
                 "added one at a time in order; the merge adds the partials one at a time in order")


def copy_merge():
    """COPY's sink / gain merge (external kernels/copy_merge.py SinkGainMerge): `sink[c] = sum_m rows[m, c]` and `gain = sum_m values[m]`, a partial for each
    group of 128 rows (a column's rows, and the values, added one at a time in order), the partials added in order; one program, the gain's chain beside
    the sink's columns."""
    M, C, T = dims(M=None, C=128, T=1)

    @kernel(name="copy_merge", pins=[COPY_MERGE_PIN])
    def f(src: F32[M, C], vals: F32[M]):
        return {"dsum": F32.colsum(src), "dgain": F32[T].total(vals)}
    return f


MEAN_LOSS_PIN = ({"row.threads": 256, "row.stream": True, "reduce.vec": 1},
                 "MeanLoss's order (kernels/xent.py): one CTA, thread t adds the values t, t + 256, ... one at a time, the lanes "
                 "combine at offsets 16 .. 1, the 8 warps add in order from zero")
DELTA_SUM_PIN = ({"row.threads": 1024, "row.stream": True, "reduce.vec": 4, "reduce.slots": True, "reduce.butterfly": "up"},
                 "DeltaSum's order (kernels/value_embed.py): one CTA of 1024 threads, thread t adds the quads t, t + 1024, ... "
                 "into four accumulators, combined (a0 + a1) + (a2 + a3), the lanes at offsets 1 .. 16, the 32 warps in order from zero")


def mean_loss():
    """The mean of the per-row losses (external kernels/xent.py MeanLoss): one CTA of 256 threads, thread t adding the values t, t + 256, ... one at a time, the
    lanes at offsets 16 .. 1, the 8 warps in order, times 1 / M (a run-time scalar)."""
    R, C = dims(R=None, C=None)

    @kernel(name="mean_loss", pins=[MEAN_LOSS_PIN])
    def f(x: F32[R, C], inv_m: F32.scalar):
        return {"mean": F32(ex.sum(x) * inv_m)}
    return f


def delta_sum():
    """`out[0] = factor * sum(delta)` (external kernels/value_embed.py DeltaSum): one CTA of 1024 threads, thread t adding the quads t, t + 1024, ... into four
    accumulators (one for each element of a quad), those combined as (a0 + a1) + (a2 + a3), the lanes at offsets 1 .. 16, the 32 warps in order; the
    buffer of any length that is a multiple of 4 seen as one row, the factor a run-time scalar."""
    R, C = dims(R=None, C=None)

    @kernel(name="delta_sum", pins=[DELTA_SUM_PIN])
    def f(x: F32[R, C], factor: F32.scalar):
        return {"out": F32(ex.sum(x) * factor)}
    return f


def sum_squares():
    R, C = dims(R=None, C=256)

    @kernel(name="sum_squares", pins=[SUM_SQUARES_PIN])
    def f(x: BF16[R, C]):
        return {"partial": F32(ex.sum(x * x, axis=-1))}
    return f


RMS_NORM_WIDTHS = (256, 320, 384, 512, 1024, 1536, 2048)
ADAMW_OWNER_PIN = ({"elems_per_thread": 8, "threads": 256, "map.contract": "right+sub"},
                   "AdamWOwner's launch (kernels/optimizer.py): 8 elements per thread (VEC), 256 threads (THREADS)"
                   "; its contraction, what the compiler made of the hand kernel's constants, measured against it (both "
                   "gradient dtypes): `w (1 - lr decay) - update` is one fma(w, c, -update), and a sum of two products fuses "
                   "the right one: fma(1 - b1, g, rn(b1 m)), fma(rn((1 - b2) g), g, rn(b2 v))")
ADAMW_OWNER_DOMAINS = {"v": "nonneg", "inv_bc1": 1.25, "inv_bc2": 1.1, "lr": 1e-3, "b1": 0.9, "omb1": 1.0 - 0.9, "b2": 0.95,
                       "omb2": 1.0 - 0.95, "eps": 1e-8, "decay": 0.1}


def _adamw(name, g_dtype):
    """AdamWOwner's arithmetic (external kernels/optimizer.py), in its order; the constants arrive as scalars rounded once
    from Python doubles."""
    M, C = dims(M=None, C=8)

    @kernel(name=name, inplace={"w_out": "w", "m_out": "m", "v_out": "v"}, domains=ADAMW_OWNER_DOMAINS,
            pins=[ADAMW_OWNER_PIN])
    def f(w: F32[M, C], g: g_dtype[M, C], m: F32[M, C], v: F32[M, C], lr: F32.device_scalar,
          inv_bc1: F32.device_scalar, inv_bc2: F32.device_scalar, b1: F32.scalar, omb1: F32.scalar,
          b2: F32.scalar, omb2: F32.scalar, eps: F32.scalar, decay: F32.scalar):
        gg = f32(g)
        m1 = b1 * m + omb1 * gg
        v1 = b2 * v + omb2 * gg * gg
        upd = lr * (m1 * inv_bc1) / (ex.sqrt(v1 * inv_bc2) + eps)
        w1 = w * (1.0 - lr * decay) - upd
        return {"w_out": F32(w1), "p": BF16(w1), "m_out": F32(m1), "v_out": F32(v1)}
    return f


def adamw_owner():
    return _adamw("adamw_owner", BF16)


def adamw_owner_f32g():
    return _adamw("adamw_owner_f32g", F32)


ROWNORM_PIN = ({"reduce.vec": 8, "reduce.serial": True, "reduce.butterfly": "up", "reduce.contract": "fma", "row.cols": 768,
                "rows_per_cta": 8, "row.contract": "right+sub"},
               "RowNormM's order and launch (kernels/rownorm.py): a lane's 8-element chunks, each element added in turn (a serial "
               "loop, fma), the butterfly over offsets 1, 2, 4, 8, 16, 8 rows per CTA (WARPS), the row kept in registers; the "
               "hand kernel's contraction")
ROWNORM_DOMAINS = {"lr": 1e-3, "beta": 0.9, "omb": 1.0 - 0.9, "lr_ratio": 1.0, "decay": 0.1}


def rownorm(c=768):
    """RowNorm-M (external kernels/rownorm.py): m <- beta m + (1 - beta) g, each row's owner scaled by 1 / (|m| + 1e-8)."""
    M, C = dims(M=None, C=c)
    name = "rownorm" if c == 768 else f"rownorm_c{c}"
    pin = ({**ROWNORM_PIN[0], "row.cols": c}, ROWNORM_PIN[1])

    @kernel(name=name, inplace={"w_out": "w", "m_out": "m"}, domains=ROWNORM_DOMAINS, pins=[pin])
    def f(w: F32[M, C], g: BF16[M, C], m: F32[M, C], lr: F32.device_scalar, beta: F32.scalar, omb: F32.scalar,
          lr_ratio: F32.scalar, decay: F32.scalar):
        m1 = beta * m + omb * f32(g)
        scale = 1.0 / (ex.sqrt(ex.sum(m1 * m1, axis=-1)) + 1e-8)
        lr1 = lr * lr_ratio
        w1 = w * (1.0 - lr1 * decay) - lr1 * (scale * m1)
        return {"w_out": F32(w1), "p": BF16(w1), "m_out": F32(m1)}
    return f


HEAD_PIN = ({"reduce.vec": 8, "row.cols": 768, "rows_per_cta": 8, "colred.rows_per_warp": 8, "colred.merge_cols": 256,
            "colred.merge_slices": 1},
            "rownorm_head.py's launch: 8 warps per CTA each walking 8 rows (ROWS = 64), a lane's 8-element chunks, the CTA's column "
            "partials, Merge: one thread per column summing the partials in CTA order, divided by the rows")
HEAD_EMA_PIN = ({**HEAD_PIN[0], "row.contract": "right"}, HEAD_PIN[1])
HEAD_NORM_PIN = ({**HEAD_PIN[0], "reduce.serial": True, "reduce.butterfly": "up", "reduce.contract": "fma"}, HEAD_PIN[1])
HEAD_UPDATE_PIN = ({"map.contract": "right+sub"}, "rownorm_head.py's Update: the compiler's contraction of the hand kernel's products into sums")
HEAD_EMA_DOMAINS = {"beta": 0.9, "omb": 1.0 - 0.9}
HEAD_UPDATE_DOMAINS = {"lr": 1e-3, "lr_ratio": 1.0, "decay": 0.1}


def head_ema(c=768):
    """RowNorm-M head, ColumnPartials('ema') + Merge (external kernels/rownorm_head.py): m <- beta m + (1 - beta) g in place and mu =
    the column mean of the new m."""
    V, C = dims(V=None, C=c)
    name = "head_ema" if c == 768 else f"head_ema_c{c}"
    pin = ({**HEAD_EMA_PIN[0], "row.cols": c}, HEAD_EMA_PIN[1])

    @kernel(name=name, inplace={"m_out": "m"}, domains=HEAD_EMA_DOMAINS, pins=[pin])
    def f(m: F32[V, C], g: BF16[V, C], beta: F32.scalar, omb: F32.scalar):
        m1 = beta * m + omb * f32(g)
        return {"m_out": F32(m1), "mu": F32.colmean(m1)}
    return f


def head_norm(c=768):
    """RowNorm-M head, ColumnPartials('norm') + Merge: the row norms of m - mu and nu = the column mean of (m - mu) / (n + eps)."""
    V, C = dims(V=None, C=c)
    name = "head_norm" if c == 768 else f"head_norm_c{c}"
    pin = ({**HEAD_NORM_PIN[0], "row.cols": c}, HEAD_NORM_PIN[1])

    @kernel(name=name, pins=[pin])
    def f(m: F32[V, C], mu: F32[C]):
        c_ = m - mu
        n = ex.sqrt(ex.sum(c_ * c_, axis=-1))
        scale = 1.0 / (n + 1e-8)
        return {"norms": F32(n), "nu": F32.colmean(scale * c_)}
    return f


def head_update():
    """RowNorm-M head, Update: w <- w (1 - lr decay) - lr ((m - mu) / (n + eps) - nu), p = bf16(w)."""
    V, C = dims(V=None, C=768)

    @kernel(name="head_update", inplace={"w_out": "w"}, domains=HEAD_UPDATE_DOMAINS, pins=[HEAD_UPDATE_PIN])
    def f(w: F32[V, C], m: F32[V, C], mu: F32[C], nu: F32[C], norms: F32[V], lr: F32.device_scalar, lr_ratio: F32.scalar,
          decay: F32.scalar):
        lr1 = lr * lr_ratio
        u = (1.0 / (norms + 1e-8)) * (m - mu) - nu
        w1 = w * (1.0 - lr1 * decay) - lr1 * u
        return {"w_out": F32(w1), "p": BF16(w1)}
    return f


QUANTIZE_COLS_PIN = ({"threads": 128}, "QuantizeCols' block (kernel_calls/quantize.py THREADS): four lanes per (32-row block, 8 "
                     "columns), 128 threads")


def quantize_cols():
    """The column image: one E8M0 scale per 32 rows of a column (external QuantizeCols)."""
    M, K = dims(M=None, K=None)

    @kernel(name="quantize_cols", pins=[QUANTIZE_COLS_PIN])
    def f(x: BF16[M, K]):
        return {"q": MX8.along(M)(x)}
    return f


def norm_backward(c=768, res=False):
    """RMSNormBackward (external kernels/norm.py) at row length `c`, 8 rows per warp: dx (plus the skip gradient, FP32 sum,
    one rounding) and dgamma, a column sum over every row (lane accumulators, warps, per-CTA partials, a second launch)."""
    M, C = dims(M=None, C=c)
    pin = ({"reduce.vec": 8, "row.cols": c, "rows_per_cta": 8, "colred.rows_per_warp": 8},
           "RMSNormBackward's order and launch (kernels/norm.py): 8-element chunks, the row kept in registers, 8 warps per CTA each "
           "walking 8 rows, dgamma's two-launch merge")
    name = f"norm_bwd_c{c}" + ("_res" if res else "")
    if res:
        @kernel(name=name, pins=[pin])
        def f(x: BF16[M, C], g: F32[C], rstd: F32[M], dy: BF16[M, C], skip: BF16[M, C]):
            xhat = f32(x) * rstd
            d = f32(dy)
            mean_dot = ex.mean(d * g * xhat, axis=-1)
            dx = rstd * (d * g - xhat * mean_dot) + f32(skip)
            dg = d * xhat
            return {"dx": BF16(dx), "dgamma": BF16.colsum(dg)}
    else:
        @kernel(name=name, pins=[pin])
        def f(x: BF16[M, C], g: F32[C], rstd: F32[M], dy: BF16[M, C]):
            xhat = f32(x) * rstd
            d = f32(dy)
            mean_dot = ex.mean(d * g * xhat, axis=-1)
            dx = rstd * (d * g - xhat * mean_dot)
            dg = d * xhat
            return {"dx": BF16(dx), "dgamma": BF16.colsum(dg)}
    return f


NORM_BWD_WIDTHS = (768, 256, 320, 384, 512, 1024, 1536)


QK_NORM_POST_PIN = ({"reduce.vec": 2, "row.cols": 64, "rows_per_cta": 4, "reduce.butterfly": "up"},
                    "QKNormalize's launch (kernels/qk_norm_post.py): one warp per (row, head), 4 warps a CTA (the heads in blocks of four; any count of warps gives the same bits), two adjacent channels a lane, the lane's "
                    "pair added, then the butterfly at offsets 1 .. 16")


def qk_norm_post():
    """design QK-norm v2 (external kernels/qk_norm_post.py QKNormalize): the rotated FP16 Q and K heads of the packed qkv buffer normalised in place,
    `x = FP16(x rsqrt(mean(x^2) + eps))`, `rstd[row, head] = rsqrt(...)`.  The heads are the batch of rows: the host tensor is (G, M, 64) (the buffer's
    (M, G, 64) with the heads first: strides (64, row stride, 1)), `rstd` (G, M) (strides (1, rstd row stride))."""
    M, G, D = dims(M=None, G=12, D=64)

    @kernel(name="qk_norm_post", inplace={"x_out": "x"}, pins=[QK_NORM_POST_PIN])
    def f(x: F16[M, D].batched(G), eps: F32.scalar):
        r = ex.rsqrt(ex.mean(x * x, axis=-1) + eps)
        return {"x_out": F16(x * r), "rstd": F32(r)}
    return f


REDUCE_F32_CUB_PIN = ({"row.threads": 512, "row.stream": True, "reduce.vec": 2, "reduce.tile": 16},
                      "reference Reduce f32 add, order cub (kernels/reduce.py reduce_final over the input): 512 threads x 16 items, vector 2, "
                      "CUB's ThreadReduceBinaryTree, the warp reductions then the warp totals in order")


def reduce_f32_cub():
    """CUB-13.4's single-tile `DeviceReduce::Sum` of float32 (the CUB pilot's step 2a; reference `Reduce("f32", order="cub")` for n <= 8192): one CTA of
    512 threads, a thread folding 16 items a tile by CUB's binary tree (the vector path: 2 adjacent elements at (j 512 + tid) 2), the tail one element
    at a time, the lanes at offsets 1 .. 16, the 16 warps in order, then `init + total` (a run-time scalar).  An empty vector is the caller's
    (`out = init`)."""
    R, C = dims(R=None, C=None)

    @kernel(name="reduce_f32_cub", pins=[REDUCE_F32_CUB_PIN])
    def f(x: F32[R, C], init: F32.scalar):
        return {"out": F32(init + ex.sum(x))}
    return f



def reduce_f32_cub_blocks():
    """CUB-13.4's multi-tile `DeviceReduce::Sum` first kernel for float32 (reference `reduce_blocks`, order "cub"): CTA b of the launch takes the tiles b, b + G,
    b + 2G, ... of the vector (G the partials' extent, the caller's grid: CUB's min(tiles, occupancy x SMs x 5)), folds them as `reduce_f32_cub` does and
    writes its total into `part[b]`; the partial tile, if any, is the last of CTA (full tiles) % G.  The partials are summed by `reduce_f32_cub`."""
    R, C, G = dims(R=None, C=None, G=None)

    @kernel(name="reduce_f32_cub_blocks", pins=[REDUCE_F32_CUB_PIN])
    def f(x: F32[R, C]):
        return {"part": F32[G].per_cta(ex.sum(x))}
    return f


REDUCE_256_CUB_PIN = ({"row.threads": 256, "row.stream": True, "reduce.vec": 4, "reduce.tile": 16},
                      "reference Reduce 4-byte min / max / int policy (kernels/reduce.py): 256 threads x 16 items, vector 4, TILE = 4096")

_CUB_TYPES = {"f32": F32, "i32": I32, "u32": U32}
_CUB_REDUCE_2C = [("f32", "min"), ("f32", "max"),
                  ("i32", "add"), ("i32", "min"), ("i32", "max"),
                  ("u32", "add"), ("u32", "min"), ("u32", "max")]


def reduce_cub(dt_name, op_name):
    """CUB-13.4's single-tile `DeviceReduce` for 4-byte `f32`/`i32`/`u32` add / min / max (CUB pilot step 2c)."""
    T = _CUB_TYPES[dt_name]
    R, C = dims(R=None, C=None)

    @kernel(name=f"reduce_{dt_name}_{op_name}_cub", pins=[REDUCE_256_CUB_PIN])
    def f(x: T[R, C], init: T.scalar):
        if op_name == "add":
            return {"out": T(init + ex.sum(x))}
        if op_name == "min":
            return {"out": T(ex.min(init, ex.min(x)))}
        return {"out": T(ex.max(init, ex.max(x)))}
    return f


def reduce_cub_blocks(dt_name, op_name):
    """CUB-13.4's multi-tile `DeviceReduce` first kernel for 4-byte `f32`/`i32`/`u32` add / min / max (CUB pilot step 2c)."""
    T = _CUB_TYPES[dt_name]
    R, C, G = dims(R=None, C=None, G=None)

    @kernel(name=f"reduce_{dt_name}_{op_name}_cub_blocks", pins=[REDUCE_256_CUB_PIN])
    def f(x: T[R, C]):
        if op_name == "add":
            return {"part": T[G].per_cta(ex.sum(x))}
        if op_name == "min":
            return {"part": T[G].per_cta(ex.min(x))}
        return {"part": T[G].per_cta(ex.max(x))}
    return f


SCAN_CUB_PIN = ({"scan.threads": 256, "scan.items": 16, "scan.first_ns": 70, "scan.spin_ns": 64, "scan.delay_grid": 512},
                "CUB pilot step 3: 256 threads x 16 items (TILE=4096), warp-local 128-bit transpose, SM120 backoff >=512 tiles")
SCAN_CUB_WD_PIN = ({**SCAN_CUB_PIN[0], "scan.watchdog": True},
                   "CUB pilot step 3 watchdog build: bounded clock64 look-back & wrap-clear spin with state_err abort")
_CUB_SCAN_3 = [(d, o, inc) for d in ("f32", "i32", "u32") for o in ("add", "min", "max") for inc in (True, False)]


def scan_cub(dt_name, op_name, inclusive, *, watchdog=False):
    """CUB pilot step 3: single-pass decoupled look-back DeviceScan for 4-byte f32/i32/u32 add/min/max (inclusive/exclusive)."""
    T = _CUB_TYPES[dt_name]
    R, C = dims(R=None, C=None)
    tag = "inc" if inclusive else "exc"
    name = f"scan_{dt_name}_{op_name}_{tag}_cub" + ("_wd" if watchdog else "")
    pin = SCAN_CUB_WD_PIN if watchdog else ({**SCAN_CUB_PIN[0], "scan.threads": 128}, SCAN_CUB_PIN[1]) if op_name in ("min", "max") else SCAN_CUB_PIN

    @kernel(name=name, pins=[pin])
    def f(x: T[R, C], init: T.scalar):
        return {"y": T(ex.scan(x, op_name, init, inclusive=inclusive))}
    return f


PROGRAMS = {"up_projection": up_projection, "down_projection": down_projection,
            "mlp_backward": mlp_backward,
            "up_projection_fp4": up_projection_fp4, "quantize_rows": quantize_rows, "rms_norm": rms_norm, "mx_norm": mx_norm, "embedding_gather": embedding_gather, "embedding_publish": embedding_publish, "embedding_ordered_scatter": embedding_ordered_scatter, "embedding_ordered_publish": embedding_ordered_publish,
    "value_embed_mix_update": value_embed_mix_update, "value_embed_mix_update_c256": lambda: value_embed_mix_update(256), "copy_publish": copy_publish, "mean_loss": mean_loss, "reduce_f32_cub": reduce_f32_cub, "reduce_f32_cub_blocks": reduce_f32_cub_blocks,
    **{f"reduce_{d}_{o}_cub": (lambda d=d, o=o: reduce_cub(d, o)) for d, o in _CUB_REDUCE_2C},
    **{f"reduce_{d}_{o}_cub_blocks": (lambda d=d, o=o: reduce_cub_blocks(d, o)) for d, o in _CUB_REDUCE_2C},
    **{f"scan_{d}_{o}_{'inc' if inc else 'exc'}_cub": (lambda d=d, o=o, inc=inc: scan_cub(d, o, inc)) for d, o, inc in _CUB_SCAN_3},
    "scan_i32_add_inc_cub_wd": lambda: scan_cub("i32", "add", True, watchdog=True),
    "qk_norm_post": qk_norm_post, **{f"mixture_loss{i}_v4096": (lambda i=i: mixture_loss(4096, bool(i))) for i in ("", "_inplace")}, "delta_sum": delta_sum, "copy_merge": copy_merge, **{f"copy_gate_dweight_c{c}": (lambda c=c: copy_gate_dweight(c)) for c in (512, 768)}, **{f"copy_gate_forward_c{c}": (lambda c=c: copy_gate_forward(c)) for c in (256, 320, 384, 512, 768, 1024)}, "copy_normalize": copy_normalize, "copy_normalize_backward": copy_normalize_backward, "copy_join": lambda: copy_join(False), "copy_join_inplace": lambda: copy_join(True),
    **{f"margins_v{v}": (lambda v=v: margins(v)) for v in (4096, 51200)},
    **{f"xent{i}_v{v}": (lambda v=v, i=i: cross_entropy(v, bool(i))) for v in (4096, 51200) for i in ("", "_inplace")},
    "value_embed_add_bf16": lambda: value_embed_add("value_embed_add_bf16", BF16), "value_embed_add_fp16": lambda: value_embed_add("value_embed_add_fp16", F16), "head_ema": head_ema, "head_ema_c256": lambda: head_ema(256), "head_norm": head_norm, "head_norm_c256": lambda: head_norm(256), "head_update": head_update, "mx_norm_bwd_c768": lambda: mx_norm_backward(False), "mx_norm_bwd_c768_res": lambda: mx_norm_backward(True), "mx_norm_nopub": lambda: mx_norm(publish=False),
            "sum_squares": sum_squares, "adamw_owner": adamw_owner, "adamw_owner_f32g": adamw_owner_f32g,
            "rownorm": rownorm, "rownorm_c256": lambda: rownorm(256), "quantize_cols": quantize_cols,
            **{f"norm_bwd_c{c}{r}": (lambda c=c, r=r: norm_backward(c, r == "_res")) for c in NORM_BWD_WIDTHS for r in ("", "_res")},
            **{f"rms_norm_c{c}": (lambda c=c: rms_norm(c)) for c in RMS_NORM_WIDTHS}}


# ---------------------------------------------------------------------------------------------------- CUB pilot step 4: DeviceSelect & DevicePartition
SELECT_CUB_PIN = ({"select.threads": 256, "select.items": 16, "select.first_ns": 450, "select.spin_ns": 128, "select.delay_grid": 128},
                  "CUB pilot step 4: 256 threads x 16 items (TILE=4096), 128-bit vec4 flat 1-D loads, conflict-free smem, epoch look-back, SM120 backoff >=128 tiles")
SELECT_CUB_WD_PIN = ({**SELECT_CUB_PIN[0], "select.watchdog": True},
                     "CUB pilot step 4 watchdog build: bounded clock64 look-back & wrap-clear spin with state_err abort")
_CUB_SELECT_PREDS = ("gt", "ge", "lt", "le", "ne")


def select_if_cub(dt_name, pred, *, mode="select", watchdog=False):
    """CUB pilot step 4: single-pass decoupled look-back DeviceSelect::If / DevicePartition::If."""
    T = _CUB_TYPES[dt_name]
    R, C = dims(R=None, C=None)
    prefix = "select" if mode == "select" else "partition"
    name = f"{prefix}_{dt_name}_{pred}_cub" + ("_wd" if watchdog else "")
    pin = SELECT_CUB_WD_PIN if watchdog else SELECT_CUB_PIN

    @kernel(name=name, pins=[pin])
    def f(x: T[R, C], arg: T.scalar):
        s = ex.select(x, pred, arg, mode=mode)
        return {"out": T(s), "num": I32(ex.select_count(s))}
    return f


def select_flagged_cub(dt_name, *, mode="select"):
    """CUB pilot step 4: single-pass decoupled look-back DeviceSelect::Flagged / DevicePartition::Flagged."""
    T = _CUB_TYPES[dt_name]
    R, C = dims(R=None, C=None)
    prefix = "select" if mode == "select" else "partition"

    @kernel(name=f"{prefix}_{dt_name}_flagged_cub", pins=[SELECT_CUB_PIN])
    def f(x: T[R, C], flags: U8[R, C]):
        s = ex.select(x, flags=flags, mode=mode)
        return {"out": T(s), "num": I32(ex.select_count(s))}
    return f


def select_unique_cub(dt_name):
    """CUB pilot step 4: single-pass decoupled look-back DeviceSelect::Unique."""
    T = _CUB_TYPES[dt_name]
    R, C = dims(R=None, C=None)

    @kernel(name=f"select_{dt_name}_unique_cub", pins=[SELECT_CUB_PIN])
    def f(x: T[R, C]):
        s = ex.select(x, mode="unique")
        return {"out": T(s), "num": I32(ex.select_count(s))}
    return f


PROGRAMS.update({
    **{f"select_{d}_{pr}_cub": (lambda d=d, pr=pr: select_if_cub(d, pr, mode="select"))
       for d in ("f32", "i32", "u32") for pr in _CUB_SELECT_PREDS},
    **{f"select_{d}_flagged_cub": (lambda d=d: select_flagged_cub(d, mode="select")) for d in ("f32", "i32", "u32")},
    **{f"select_{d}_unique_cub": (lambda d=d: select_unique_cub(d)) for d in ("f32", "i32", "u32")},
    **{f"partition_{d}_{pr}_cub": (lambda d=d, pr=pr: select_if_cub(d, pr, mode="partition"))
       for d in ("f32", "i32", "u32") for pr in _CUB_SELECT_PREDS},
    **{f"partition_{d}_flagged_cub": (lambda d=d: select_flagged_cub(d, mode="partition")) for d in ("f32", "i32", "u32")},
    "select_i32_gt_cub_wd": lambda: select_if_cub("i32", "gt", mode="select", watchdog=True),
})


def doc_bounds():
    """Document bounds (external W2 kernels/doc_bounds.py DocBounds): per-sequence inclusive prefix max and
    exclusive suffix min of EOS positions with optional device-scalar attention window fold, packed as I64[S, T]."""
    S, T = dims(S=None, T=None)

    @kernel(name="doc_bounds", domains={"eos": 7, "window": 64})
    def f(ids: I64[S, T], eos: I64.scalar, window: I32.device_scalar):
        return {"bounds": I64(ex.doc_bounds(ids, eos, window))}
    return f


PROGRAMS["doc_bounds"] = doc_bounds


# -------------------------------------------------------------------------------------------------- CUB pilot step 5: RLE, ReduceByKey, ScanByKey, UniqueByKey, ThreeWayPartition
RLE_CUB_PIN = ({"rle.threads": 256, "rle.items": 16}, "CUB pilot step 5: 256 threads x 16 items (TILE = 4096, 16.9 KB aliased smem + 128-bit relaxed look-back)")
RLE_CUB_WD_PIN = ({"rle.threads": 256, "rle.items": 16, "rle.watchdog": True}, "CUB pilot step 5: bounded-spin watchdog RLE build")
NTR_CUB_PIN = ({"ntr.threads": 128, "ntr.items": 16}, "CUB pilot step 5: 128 threads x 16 items (TILE = 2048, 8.5 KB aliased smem, warp-transpose + 128-bit relaxed look-back)")
RBK_CUB_PIN = ({"rbk.threads": 256, "rbk.items": 16}, "CUB pilot step 5: 256 threads x 16 items (TILE = 4096, 16.9 KB aliased smem + 128-bit relaxed look-back)")
SBK_CUB_PIN = ({"sbk.threads": 256, "sbk.items": 16}, "CUB pilot step 5: 256 threads x 16 items (TILE = 4096, 128-bit relaxed look-back)")
UBK_CUB_PIN = ({"ubk.threads": 256, "ubk.items": 16}, "CUB pilot step 5: 256 threads x 16 items (TILE = 4096)")
THREE_WAY_CUB_PIN = ({"three_way.threads": 256, "three_way.items": 16}, "CUB pilot step 5: 256 threads x 16 items (TILE = 4096)")


def rle_cub(dt_name, *, watchdog=False):
    """CUB pilot step 5: single-pass decoupled look-back DeviceRunLengthEncode::Encode."""
    T = _CUB_TYPES[dt_name]
    R, C = dims(R=None, C=None)
    name = f"rle_{dt_name}_cub" + ("_wd" if watchdog else "")

    @kernel(name=name, pins=[RLE_CUB_WD_PIN if watchdog else RLE_CUB_PIN])
    def f(keys: T[R, C]):
        uk, lens, num = ex.rle(keys)
        return {"unique": T(uk), "lengths": I32(lens), "num": I32(num)}
    return f


def ntr_cub(dt_name):
    """CUB pilot step 5: single-pass decoupled look-back DeviceRunLengthEncode::NonTrivialRuns."""
    T = _CUB_TYPES[dt_name]
    R, C = dims(R=None, C=None)

    @kernel(name=f"ntr_{dt_name}_cub", pins=[NTR_CUB_PIN])
    def f(keys: T[R, C]):
        offs, lens, num = ex.non_trivial_runs(keys)
        return {"offsets": I32(offs), "lengths": I32(lens), "num": I32(num)}
    return f


def rbk_cub(k_dt, v_dt, op_name):
    """CUB pilot step 5: single-pass decoupled look-back DeviceReduce::ReduceByKey."""
    KT, VT = _CUB_TYPES[k_dt], _CUB_TYPES[v_dt]
    R, C = dims(R=None, C=None)

    @kernel(name=f"rbk_{k_dt}_{v_dt}_{op_name}_cub", pins=[RBK_CUB_PIN])
    def f(keys: KT[R, C], vals: VT[R, C]):
        uk, aggs, num = ex.reduce_by_key(keys, vals, op_name)
        return {"unique": KT(uk), "aggs": VT(aggs), "num": I32(num)}
    return f


def sbk_cub(k_dt, v_dt, op_name, inclusive):
    """CUB pilot step 5: single-pass decoupled look-back DeviceScan::{Inclusive,Exclusive}ScanByKey."""
    KT, VT = _CUB_TYPES[k_dt], _CUB_TYPES[v_dt]
    R, C = dims(R=None, C=None)
    tag = "inc" if inclusive else "exc"

    if inclusive:
        @kernel(name=f"sbk_{k_dt}_{v_dt}_{op_name}_{tag}_cub", pins=[SBK_CUB_PIN])
        def f(keys: KT[R, C], vals: VT[R, C]):
            return {"y": VT(ex.scan_by_key(keys, vals, op_name, inclusive=True))}
    else:
        @kernel(name=f"sbk_{k_dt}_{v_dt}_{op_name}_{tag}_cub", pins=[SBK_CUB_PIN])
        def f(keys: KT[R, C], vals: VT[R, C], init: VT.scalar):
            return {"y": VT(ex.scan_by_key(keys, vals, op_name, init, inclusive=False))}
    return f


def ubk_cub(k_dt, v_dt):
    """CUB pilot step 5: single-pass decoupled look-back DeviceSelect::UniqueByKey."""
    KT, VT = _CUB_TYPES[k_dt], _CUB_TYPES[v_dt]
    R, C = dims(R=None, C=None)

    @kernel(name=f"ubk_{k_dt}_{v_dt}_cub", pins=[UBK_CUB_PIN])
    def f(keys: KT[R, C], vals: VT[R, C]):
        uk, uv, num = ex.unique_by_key(keys, vals)
        return {"keys_out": KT(uk), "vals_out": VT(uv), "num": I32(num)}
    return f


_THREE_WAY_DOMAINS = {
    "f32": {"arg1": -0.5, "arg2": 0.5},
    "i32": {"arg1": -100, "arg2": 100},
    "u32": {"arg1": 1000000000, "arg2": 3000000000},
}


def three_way_cub(dt_name, pred1="lt", pred2="gt"):
    """CUB pilot step 5: single-pass decoupled look-back DevicePartition::If 3-way."""
    T = _CUB_TYPES[dt_name]
    R, C = dims(R=None, C=None)

    @kernel(name=f"three_way_{dt_name}_{pred1}_{pred2}_cub", domains=_THREE_WAY_DOMAINS[dt_name], pins=[THREE_WAY_CUB_PIN])
    def f(x: T[R, C], arg1: T.scalar, arg2: T.scalar):
        p1, p2, pu, cnt = ex.partition_three_way(x, pred1, arg1, pred2, arg2)
        return {"first": T(p1), "second": T(p2), "unselected": T(pu), "counts": I64(cnt)}
    return f


PROGRAMS.update({
    **{f"rle_{d}_cub": (lambda d=d: rle_cub(d)) for d in ("f32", "i32", "u32")},
    "rle_i32_cub_wd": lambda: rle_cub("i32", watchdog=True),
    **{f"ntr_{d}_cub": (lambda d=d: ntr_cub(d)) for d in ("f32", "i32", "u32")},
    **{f"rbk_{kd}_{vd}_{op}_cub": (lambda kd=kd, vd=vd, op=op: rbk_cub(kd, vd, op))
       for kd in ("i32", "f32") for vd in ("f32", "i32", "u32") for op in ("add", "min", "max")},
    **{f"sbk_{kd}_{vd}_{op}_{'inc' if inc else 'exc'}_cub": (lambda kd=kd, vd=vd, op=op, inc=inc: sbk_cub(kd, vd, op, inc))
       for kd in ("i32", "f32") for vd in ("f32", "i32", "u32") for op in ("add", "min", "max") for inc in (True, False)},
    **{f"ubk_{kd}_i32_cub": (lambda kd=kd: ubk_cub(kd, "i32")) for kd in ("i32", "f32")},
    **{f"three_way_{d}_lt_gt_cub": (lambda d=d: three_way_cub(d, "lt", "gt")) for d in ("f32", "i32", "u32")},
})


# -------------------------------------------------------------------------------------------------- L2 step 3b/3c: external qkv_rope & qkv_qkn_rope (N-major B, zero reference)
def _rope_expr(x1, x2, pos, freq):
    fh, fl = ex.pairs(freq)
    t = pos * fh
    terr = ex.fma(pos, fh, -t)
    lo = ex.fma(pos, fl, terr)
    q = ex.fma(t, 1.0, 12582912.0) - 12582912.0
    r = (t - q) + lo
    rr = r * 6.283185307179586
    s, c = ex.sin_approx(rr), ex.cos_approx(rr)
    return ex.interleave(x1 * c - x2 * s, x1 * s + x2 * c)


def qkv_rope_projection():
    """L2 step 3b: external qkv_rope.forward (reference rope_posfreq_epi): N-major MX8 weight B, RoPE in epilogue, FP16 output."""
    M, N, K = dims(M=None, N=None, K=None)

    @kernel(name="qkv_rope_projection")
    def f(a: MX8[M, K], b: MX8.along(K)[N, K].major(N), pos: F32[M], freq: F32[N]):
        x1, x2 = ex.pairs(a @ b.T)
        y = _rope_expr(x1, x2, pos, freq)
        return {"d": F16(y)}
    return f


def qkv_qkn_rope_projection():
    """L2 step 3b/3c: external qkv_rope.forward_qkn (reference qkn_rope_posfreq_epi): per-head 64-col RMS norm prepass + RoPE, FP16 output + FP32 rstd_out."""
    M, N, K = dims(M=None, N=None, K=None)

    @kernel(name="qkv_qkn_rope_projection", pins=[({"pdl": True, "tile_order": ("raster", "N", 4)},
            "verified release: l6 qkv_qkn_rope_projection L2 swz=4 + CLC + PDL (444.7 -> 440.1 us)", ("sm_120a",))])
    def f(a: MX8[M, K], b: MX8.along(K)[N, K].major(N), pos: F32[M], freq: F32[N], qk_mask: F32[N], v_mask: F32[N]):
        z = a @ b.T
        z2 = z * z
        r = ex.block_rstd(ex.blocks(z2, 64), eps=1e-6)
        x1, x2 = ex.pairs(z)
        r1, r2 = ex.pairs(ex.spread(r))
        q1, q2 = ex.pairs(qk_mask)
        v1, v2 = ex.pairs(v_mask)
        y = _rope_expr(x1 * (r1 * q1 + v1), x2 * (r2 * q2 + v2), pos, freq)
        return {"d": F16(y), "rstd_out": r}
    return f


PROGRAMS.update({
    "qkv_rope_projection": qkv_rope_projection,
    "qkv_qkn_rope_projection": qkv_qkn_rope_projection,
})


# -------------------------------------------------------------------------------------------------- CUB pilot step 6a: DeviceHistogram::HistogramEven
_HIST_TYPES = {"u8": (U8, I32), "u16": (U16, I32), "i32": (I32, I32), "f32": (F32, F32)}
_HIST_DOMAINS = {
    "u8": {"lower": 0, "upper": 256},
    "u16": {"lower": 0, "upper": 65536},
    "i32": {"lower": -500, "upper": 500},
    "f32": {"lower": -1.0, "upper": 1.0},
}


def histogram_even_cub(dt_name, mode):
    """CUB pilot step 6a: DeviceHistogram::HistogramEven (``raw`` / ``priv`` / ``smem`` / ``global``)."""
    ST, LT = _HIST_TYPES[dt_name]
    R, C, B = dims(R=None, C=None, B=None)
    pin = ({"hist.mode": mode, "hist.threads": 512}, f"CUB pilot step 6a: DeviceHistogram::HistogramEven mode={mode!r}")

    @kernel(name=f"hist_{dt_name}_{mode}_cub", domains=_HIST_DOMAINS[dt_name], pins=[pin])
    def f(x: ST[R, C], lower: LT.scalar, upper: LT.scalar):
        return {"counts": I32[B].bins(ex.histogram_even(x, lower, upper))}
    return f


PROGRAMS.update({
    "hist_u8_raw_cub": lambda: histogram_even_cub("u8", "raw"),
    **{f"hist_{d}_{m}_cub": (lambda d=d, m=m: histogram_even_cub(d, m))
       for d in ("u16", "i32", "f32") for m in ("priv", "smem", "global")},
})


# -------------------------------------------------------------------------------------------------- external W3: dual-orientation MXFP8 producers
def dual_quantize():
    """external W3: single-matrix dual-orientation MX8 producer (row + column E4M3 codes & blocked E8M0 scales)."""
    M, K = dims(M=None, K=None)

    @kernel(name="dual_quantize")
    def f(x: BF16[M, K]):
        return {"qr": MX8.along(K)(x), "qc": MX8.along(M)(x)}
    return f


def batched_dual_quantize():
    """external W3: multi-region flat-arena dual-orientation MX8 producer (one kernel for all region layouts)."""
    R, N = dims(R=1, N=None)

    @kernel(name="batched_dual_quantize")
    def f(x: BF16[R, N]):
        qr, qc = ex.batched_dual_quantize(x)
        return {"qr": E4M3(qr), "qc": E4M3(qc)}
    return f


PROGRAMS.update({
    "dual_quantize": dual_quantize,
    "batched_dual_quantize": batched_dual_quantize,
})
_PDL_L6 = ({"pdl": True}, "verified release: l6 MX8 GEMM with Blackwell PDL (matching reference SM120 use_pdl=True)", ("sm_120a",))


# -------------------------------------------------------------------------------------------------- CUB pilot step 6b: DeviceRadixSort (Onesweep PDL)
_RS_KEY_TYPES = {"u32": U32, "i32": I32, "f32": F32}
_RS_VAL_TYPES = {"u32": U32, "i64": I64}


def radix_sort_cub(key_dt, descending=False, val_dt=None):
    """CUB pilot step 6b: DeviceRadixSort Onesweep PDL (keys-only or key-value pairs)."""
    KT = _RS_KEY_TYPES[key_dt]
    dir_tag = "desc" if descending else "asc"
    R, C = dims(R=1, C=None)
    dom = {"begin_bit": 0, "end_bit": 32}
    if val_dt is None:
        @kernel(name=f"radix_sort_{key_dt}_{dir_tag}_cub", domains=dom)
        def f(x: KT[R, C], begin_bit: I32.scalar, end_bit: I32.scalar):
            return {"y": KT(ex.radix_sort(x, descending=descending, begin_bit=begin_bit, end_bit=end_bit))}
        return f
    VT = _RS_VAL_TYPES[val_dt]

    @kernel(name=f"radix_sort_{key_dt}_{dir_tag}_pairs_{val_dt}_cub", domains=dom)
    def fp(x: KT[R, C], v: VT[R, C], begin_bit: I32.scalar, end_bit: I32.scalar):
        yk, yv = ex.radix_sort(x, v, descending=descending, begin_bit=begin_bit, end_bit=end_bit)
        return {"y": KT(yk), "vy": VT(yv)}
    return fp


PROGRAMS.update({
    **{f"radix_sort_{k}_{d}_cub": (lambda k=k, desc=(d == "desc"): radix_sort_cub(k, descending=desc))
       for k in ("u32", "i32", "f32") for d in ("asc", "desc")},
    **{f"radix_sort_{k}_{d}_pairs_{v}_cub": (lambda k=k, desc=(d == "desc"), v=v: radix_sort_cub(k, descending=desc, val_dt=v))
       for k in ("u32", "i32", "f32") for d in ("asc", "desc") for v in ("u32", "i64")},
})


# -------------------------------------------------------------------------------------------------- verified release: head_gradient_producer & copy_eos_segments
def copy_eos_segments():
    """COPY EOS segment metadata (external copy_sink.Metadata): per-sequence inclusive integer prefix sum of (ids == eos)."""
    S, T = dims(S=None, T=None)

    @kernel(name="copy_eos_segments", domains={"eos": 3})
    def f(ids: I64[S, T], eos: I64.scalar):
        return {"segments": I32(ex.eos_segments(ids, eos))}
    return f


def head_dual_grad(fixed=False, mixture=False, store=False):
    """Fused head-gradient dual MX8 producer (external head_gradient_producer.DualGradient): dynamic V."""
    M, V, W = dims(M=None, V=None, W=4 if fixed else 3)
    tag = ("_fixed_mix" if mixture else "_fixed") if fixed else ""
    name = f"head_dual_grad{tag}{'_dz' if store else ''}"

    @kernel(name=name)
    def f(z: BF16[M, V], targets: I64[M], coeff: F32[M, W], inv_m: F32.scalar):
        lse, dense, ts = ex.at(coeff, 0), ex.at(coeff, 1), ex.at(coeff, 2)
        val = dense * ex.exp2((f32(z) - lse) * XENT_LOG2E)
        if fixed:
            q = ex.at(coeff, 3)
            tv = ts - ex.mul_rn(dense, q) if mixture else -q
            g = ex.where(ex.column() == targets, tv, val)
        else:
            g = ex.where(ex.column() == targets, val - ts, val)
        y = round_to(g * inv_m, dt.bf16)
        out = {"qr": MX8.along(V)(y), "qc": MX8.along(M)(y)}
        if store:
            out["dz"] = BF16(y)
        return out
    return f


def head_row_coeff(mixture=False, fixed=False):
    """Warp-per-row LSE partial reduction + CE/COPY/design coefficients (external head_gradient_producer.RowCoefficients)."""
    M, T, K, W, P = dims(M=None, T=None, K=4, W=4 if fixed else 3, P=2)
    tag = ("_fixed_mix" if fixed else "_mix") if mixture else ("_fixed" if fixed else "")
    name = f"head_row_coeff{tag}"
    pins = [({"rows_per_cta": 4, "reduce.vec": 1, "reduce.butterfly": "down"},
             "RowCoefficients' launch (kernels/head_gradient_producer.py): 4 warps/CTA, lane-strided over dynamic tiles, butterfly down (16..1)")]
    e = lambda v: ex.exp2(v * XENT_LOG2E)

    def logadd(a, b):
        hi = ex.max(a, b)
        return hi + ex.log2(e(a - hi) + e(b - hi)) * XENT_LN2

    if mixture:
        @kernel(name=name, pins=pins)
        def f(parts: F32[M, T], zt: F32[M], gate: F32[M], stats: F32[M, K], inv_m: F32.scalar):
            mx = ex.max(parts, axis=-1)
            s = ex.sum(e(parts - mx), axis=-1)
            lse = mx + ex.log2(s) * XENT_LN2
            if fixed:
                lse_excl = lse
                margin = zt - lse_excl
                sp = ex.max(-margin, 0.0) + ex.log1p(e(-ex.max(margin, -margin)))
                lse = zt + sp
                logr = -sp
                q = e(lse_excl - lse)
            else:
                logr = zt - lse
            delta = gate - lse
            gsp = ex.max(delta, 0.0) + ex.log2(1.0 + e(-ex.max(delta, -delta))) * XENT_LN2
            loga, log1a = delta - gsp, -gsp
            s0 = ex.at(stats, 0)
            logs, logc = ex.at(stats, 2) - s0, ex.at(stats, 1) - s0
            logp = logadd(logadd(log1a, loga + logs) + logr, loga + logc)
            alpha = e(loga)
            u = e(loga + logc - logp)
            v = e(loga + logs + logr - logp)
            dense = e(log1a) + v
            gate_grad = alpha - (u + v)
            sink = ex.at(stats, 3) == 0.0
            logp = ex.where(sink, logr, logp)
            dense = ex.where(sink, 1.0, dense)
            gate_grad = ex.where(sink, 0.0, gate_grad)
            u = ex.where(sink, 0.0, u)
            v = ex.where(sink, alpha, v)
            row_loss = -logp
            dg = gate_grad * inv_m
            if fixed:
                gap = ex.where(sink, 0.0, e(log1a + loga - logp) * (e(logc) + ex.expm1(logs) * e(logr)))
                return {"loss": F32(row_loss), "coeff": F32[M, W].columns(lse, dense, gap, q),
                        "post": F32[M, P].columns(u, v), "dg": F32(dg)}
            tt = e(log1a + logr - logp)
            target_scale = ex.where(sink, 1.0, tt + v)
            return {"loss": F32(row_loss), "coeff": F32[M, W].columns(lse, dense, target_scale),
                    "post": F32[M, P].columns(u, v), "dg": F32(dg)}
    else:
        @kernel(name=name, pins=pins)
        def f(parts: F32[M, T], zt: F32[M]):
            mx = ex.max(parts, axis=-1)
            s = ex.sum(e(parts - mx), axis=-1)
            lse = mx + ex.log2(s) * XENT_LN2
            if fixed:
                lse_excl = lse
                margin = zt - lse_excl
                sp = ex.max(-margin, 0.0) + ex.log1p(e(-ex.max(margin, -margin)))
                lse = zt + sp
                row_loss = sp
                q = e(lse_excl - lse)
                one = lse * 0.0 + 1.0
                zero = lse * 0.0
                return {"loss": F32(row_loss), "coeff": F32[M, W].columns(lse, one, zero, q)}
            row_loss = lse - zt
            one = lse * 0.0 + 1.0
            return {"loss": F32(row_loss), "coeff": F32[M, W].columns(lse, one, one)}
    return f


def head_loss_only(V_, mixture=False, fixed=False):
    """Forward-only CE/COPY/design row loss (external head_gradient_producer.RowStatistics loss_only)."""
    M, V, K = dims(M=None, V=V_, K=4)
    tag = ("_fixed_mix" if fixed else "_mix") if mixture else ("_fixed" if fixed else "")
    name = f"head_loss_only{tag}_v{V_}"
    pins = [({"row.threads": XENT_THREADS[V_], "row.cols": V_, "reduce.vec": 8},
             "RowStatistics' launch (kernels/head_gradient_producer.py): one CTA of wide_block(V) threads per row")]
    e = lambda v: ex.exp2(v * XENT_LOG2E)

    def logadd(a, b):
        hi = ex.max(a, b)
        return hi + ex.log2(e(a - hi) + e(b - hi)) * XENT_LN2

    if mixture:
        @kernel(name=name, pins=pins)
        def f(z: BF16[M, V], t: I64[M], gate: F32[M], stats: F32[M, K]):
            x = f32(z)
            zt = ex.at(z, t)
            vals = ex.where(ex.column() == t, float("-inf"), x) if fixed else x
            mx = ex.max(vals, axis=-1)
            s = ex.sum(e(vals - mx), axis=-1)
            lse = mx + ex.log2(s) * XENT_LN2
            if fixed:
                margin = zt - lse
                sp = ex.max(-margin, 0.0) + ex.log1p(e(-ex.max(margin, -margin)))
                lse = zt + sp
                logr = -sp
            else:
                logr = zt - lse
            delta = gate - lse
            gsp = ex.max(delta, 0.0) + ex.log2(1.0 + e(-ex.max(delta, -delta))) * XENT_LN2
            loga, log1a = delta - gsp, -gsp
            s0 = ex.at(stats, 0)
            logs, logc = ex.at(stats, 2) - s0, ex.at(stats, 1) - s0
            logp = logadd(logadd(log1a, loga + logs) + logr, loga + logc)
            sink = ex.at(stats, 3) == 0.0
            row_loss = -ex.where(sink, logr, logp)
            return {"loss": F32(row_loss)}
    else:
        @kernel(name=name, pins=pins)
        def f(z: BF16[M, V], t: I64[M]):
            x = f32(z)
            zt = ex.at(z, t)
            vals = ex.where(ex.column() == t, float("-inf"), x) if fixed else x
            mx = ex.max(vals, axis=-1)
            s = ex.sum(e(vals - mx), axis=-1)
            lse = mx + ex.log2(s) * XENT_LN2
            if fixed:
                margin = zt - lse
                row_loss = ex.max(-margin, 0.0) + ex.log1p(e(-ex.max(margin, -margin)))
            else:
                row_loss = lse - zt
            return {"loss": F32(row_loss)}
    return f


PROGRAMS.update({
    "copy_eos_segments": copy_eos_segments,
    "head_dual_grad": lambda: head_dual_grad(False, False, False),
    "head_dual_grad_dz": lambda: head_dual_grad(False, False, True),
    "head_dual_grad_fixed": lambda: head_dual_grad(True, False, False),
    "head_dual_grad_fixed_dz": lambda: head_dual_grad(True, False, True),
    "head_dual_grad_fixed_mix": lambda: head_dual_grad(True, True, False),
    "head_dual_grad_fixed_mix_dz": lambda: head_dual_grad(True, True, True),
    "head_row_coeff": lambda: head_row_coeff(False, False),
    "head_row_coeff_mix": lambda: head_row_coeff(True, False),
    "head_row_coeff_fixed": lambda: head_row_coeff(False, True),
    "head_row_coeff_fixed_mix": lambda: head_row_coeff(True, True),
    **{f"head_loss_only{tag}_v{v}": (lambda v=v, m=m, fx=fx: head_loss_only(v, m, fx))
       for v in (4096, 51200)
       for tag, m, fx in (("", False, False), ("_mix", True, False), ("_fixed", False, True), ("_fixed_mix", True, True))},
})


# -------------------------------------------------------------------------------------------------- CUB pilot step 7: DeviceBatchedTopK & DeviceSegmentedRadixSort
def batched_topk_cub(key_dt, largest=True, val_dt=None, indices=False, index32=False):
    """CUB pilot step 7a: DeviceBatchedTopK (deterministic D40, keys-only, pairs, or I64/I32 indices)."""
    KT = _RS_KEY_TYPES[key_dt]
    dir_tag = "max" if largest else "min"
    R, C = dims(R=None, C=None)
    if indices:
        if index32:
            @kernel(name=f"batched_topk_{key_dt}_{dir_tag}_index32_cub")
            def fi32(x: KT[R, C], k: I32.scalar):
                yk, yi = ex.batched_topk(x, k, indices=True, largest=largest, index_dtype=dt.i32)
                return {"y": KT(yk), "vi": I32(yi)}
            return fi32
        @kernel(name=f"batched_topk_{key_dt}_{dir_tag}_index_cub")
        def fi(x: KT[R, C], k: I32.scalar):
            yk, yi = ex.batched_topk(x, k, indices=True, largest=largest)
            return {"y": KT(yk), "vi": I64(yi)}
        return fi
    if val_dt is None:
        @kernel(name=f"batched_topk_{key_dt}_{dir_tag}_cub")
        def f(x: KT[R, C], k: I32.scalar):
            return {"y": KT(ex.batched_topk(x, k, largest=largest))}
        return f
    VT = _RS_VAL_TYPES[val_dt]

    @kernel(name=f"batched_topk_{key_dt}_{dir_tag}_pairs_{val_dt}_cub")
    def fp(x: KT[R, C], v: VT[R, C], k: I32.scalar):
        yk, yv = ex.batched_topk(x, k, values=v, largest=largest)
        return {"y": KT(yk), "vy": VT(yv)}
    return fp


def segmented_radix_sort_cub(key_dt, descending=False, val_dt=None):
    """CUB pilot step 7b: DeviceSegmentedRadixSort (3-tier adaptive zero-host-sync, keys-only or pairs)."""
    KT = _RS_KEY_TYPES[key_dt]
    dir_tag = "desc" if descending else "asc"
    R, C = dims(R=1, C=None)
    if val_dt is None:
        @kernel(name=f"segmented_radix_sort_{key_dt}_{dir_tag}_cub")
        def f(x: KT[R, C]):
            return {"y": KT(ex.segmented_radix_sort(x, descending=descending))}
        return f
    VT = _RS_VAL_TYPES[val_dt]

    @kernel(name=f"segmented_radix_sort_{key_dt}_{dir_tag}_pairs_{val_dt}_cub")
    def fp(x: KT[R, C], v: VT[R, C]):
        yk, yv = ex.segmented_radix_sort(x, v, descending=descending)
        return {"y": KT(yk), "vy": VT(yv)}
    return fp


PROGRAMS.update({
    **{f"batched_topk_{k}_{d}_cub": (lambda k=k, lg=(d == "max"): batched_topk_cub(k, largest=lg))
       for k in ("u32", "i32", "f32") for d in ("max", "min")},
    **{f"batched_topk_{k}_{d}_pairs_{v}_cub": (lambda k=k, lg=(d == "max"), v=v: batched_topk_cub(k, largest=lg, val_dt=v))
       for k in ("u32", "i32", "f32") for d in ("max", "min") for v in ("u32", "i64")},
    **{f"batched_topk_{k}_{d}_index_cub": (lambda k=k, lg=(d == "max"): batched_topk_cub(k, largest=lg, indices=True))
       for k in ("u32", "i32", "f32") for d in ("max", "min")},
    **{f"batched_topk_{k}_{d}_index32_cub": (lambda k=k, lg=(d == "max"): batched_topk_cub(k, largest=lg, indices=True, index32=True))
       for k in ("u32", "i32", "f32") for d in ("max", "min")},
    **{f"segmented_radix_sort_{k}_{d}_cub": (lambda k=k, desc=(d == "desc"): segmented_radix_sort_cub(k, descending=desc))
       for k in ("u32", "i32", "f32") for d in ("asc", "desc")},
    **{f"segmented_radix_sort_{k}_{d}_pairs_{v}_cub": (lambda k=k, desc=(d == "desc"), v=v: segmented_radix_sort_cub(k, descending=desc, val_dt=v))
       for k in ("u32", "i32", "f32") for d in ("asc", "desc") for v in ("u32", "i64")},
})


# -------------------------------------------------------------------------------------------------- verified release: Device-offset Grouped GEMM (BF16 + MXFP8)
def grouped_gemm_prog(name, *, mode="var_m", act=None, mx8=False):
    """Device-offset SM120 grouped GEMM (BF16 MmaF16BF16Op or MXFP8 MmaMXF8Op), zero host sync."""
    from sleek.dsl import E4M3
    R, C = dims(R=None, C=None)
    IT = E4M3 if mx8 else BF16
    if act == "relu2":
        @kernel(name=name)
        def fa(a: IT[R, C]):
            pre, y = ex.grouped_matmul(a, mode=mode, act="relu2", precision="mxfp8" if mx8 else "bf16")
            return {"pre": BF16(pre), "y": BF16(y)}
        return fa

    @kernel(name=name)
    def f(a: IT[R, C]):
        return {"y": BF16(ex.grouped_matmul(a, mode=mode, precision="mxfp8" if mx8 else "bf16"))}
    return f


def moe_permute_bf16():
    """MoE token permute (gather rows by int32 slot->token index): out[p, c] = x[ids[p], c]."""
    M, C, V = dims(M=None, C=None, V=None)

    @kernel(name="moe_permute_bf16")
    def f(ids: I32[M], x: BF16[V, C].by("ids")):
        return {"out": BF16(x)}
    return f


def moe_gather_1d(name, T):
    """MoE 1D index gather (e.g., tok_of_slot[p], g_perm[p], dgates[s]): out[i, 0] = x[ids[i], 0]."""
    M, V, C = dims(M=None, V=None, C=1)

    @kernel(name=name, pins=[({"elems_per_thread": 1}, "1D vector gather (C = 1)")])
    def f(ids: I32[M], x: T[V, C].by("ids")):
        return {"out": T(x)}
    return f


def moe_scale_rows(name, out_t):
    """MoE per-row gate scaling: out[p, c] = out_t(f32(x[p, c]) * s[p])."""
    M, C = dims(M=None, C=None)

    @kernel(name=name)
    def f(x: BF16[M, C], s: F32[M]):
        return {"out": out_t(f32(x) * s)}
    return f


def moe_unpermute_bf16():
    """MoE deterministic zero-atomic unpermute-combine: y[t, c] = BF16(sum_{j=0..K-1} y_scaled[inv_perm[t*K + j], c])."""
    V, C, S, W = dims(V=None, C=None, S=None, W=None)

    @kernel(name="moe_unpermute_bf16")
    def f(offsets: I32[W], pos: I32[S], src: F32[S, C].segments("offsets", "pos", rows=V)):
        return {"out": BF16(ex.segsum(src))}
    return f


def moe_unpermute_add_bf16():
    """MoE deterministic zero-atomic dx unpermute + router residual (in-place): base[t, c] = BF16(f32(base) + sum_j dx_perm[inv_perm[t*K + j]])."""
    V, C, S, W = dims(V=None, C=None, S=None, W=None)

    @kernel(name="moe_unpermute_add_bf16", inplace={"out": "base"})
    def f(offsets: I32[W], pos: I32[S], src: BF16[S, C].segments("offsets", "pos", rows=V), base: BF16[V, C]):
        return {"out": BF16(ex.segsum(src, f32(base)))}
    return f


def moe_relu2_bwd():
    """MoE ReLU^2 backward: dpre = BF16(2 * max(f32(pre), 0) * f32(dact))."""
    M, C = dims(M=None, C=None)

    @kernel(name="moe_relu2_bwd")
    def f(pre: BF16[M, C], dact: BF16[M, C]):
        return {"dpre": BF16(2.0 * ex.max(f32(pre), 0.0) * f32(dact))}
    return f


def moe_row_dot_bf16():
    """MoE gate gradient per packed slot: out[p] = sum_c(f32(a[p, c]) * f32(b[p, c]))."""
    M, C = dims(M=None, C=None)

    @kernel(name="moe_row_dot_bf16")
    def f(a: BF16[M, C], b: BF16[M, C]):
        return {"out": F32(ex.sum(f32(a) * f32(b), axis=-1))}
    return f


def moe_gate_softmax():
    """MoE top-k router softmax over arbitrary small K (reduce.vec = 1)."""
    M, K = dims(M=None, K=None)

    @kernel(name="moe_gate_softmax", pins=[({"reduce.vec": 1}, "arbitrary small top-k width K")])
    def f(x: F32[M, K]):
        m = ex.max(x, axis=-1, keepdims=True)
        e = ex.exp(x - m)
        return {"gates": F32(e / ex.sum(e, axis=-1, keepdims=True))}
    return f


def moe_gate_bwd():
    """MoE top-k router softmax backward over arbitrary small K (reduce.vec = 1)."""
    M, K = dims(M=None, K=None)

    @kernel(name="moe_gate_bwd", pins=[({"reduce.vec": 1}, "arbitrary small top-k width K")])
    def f(gates: F32[M, K], dgates: F32[M, K]):
        dot = ex.sum(gates * dgates, axis=-1, keepdims=True)
        return {"dtopk": F32(gates * (dgates - dot))}
    return f


def moe_bf16_to_f32():
    """MoE router logits cast BF16 -> FP32."""
    M, C = dims(M=None, C=None)

    @kernel(name="moe_bf16_to_f32")
    def f(x: BF16[M, C]):
        return {"out": F32(f32(x))}
    return f


def moe_dlogits_k2():
    """MoE zero-atomic K=2 dtopk -> dlogits [T, E] scatter (exact for any E)."""
    M, E, K = dims(M=None, E=None, K=2)

    @kernel(name="moe_dlogits_k2")
    def f(z: BF16[M, E], topk_idx: I32[M, K], dtopk: F32[M, K]):
        col = ex.column()
        i0, i1 = ex.at(topk_idx, 0), ex.at(topk_idx, 1)
        v0, v1 = ex.at(dtopk, 0), ex.at(dtopk, 1)
        out = ex.where(col == i0, v0, 0.0) + ex.where(col == i1, v1, 0.0)
        return {"dlogits": BF16(out)}
    return f


def rope_eval():
    """Standalone eval RoPE (external kernels/rope.py): BF16 -> FP16 interleaved-pair rotation (arbitrary even D >= 2)."""
    M, C = dims(M=None, C=None)

    @kernel(name="rope_eval")
    def f(x: BF16[M, C]):
        return {"out": F16(ex.rope(x))}
    return f


def moe_quantize_rows_flat():
    """On-device flat-2D-scale MXFP8 row quantizer for SM120 grouped_mx8_* (zero host syncs, CUDA-Graph safe)."""
    M, K = dims(M=None, K=None)

    @kernel(name="moe_quantize_rows_flat", pins=[({"threads": 128}, "128 threads/CTA, 1 thread per 32-element MX block")])
    def f(x: BF16[M, K]):
        return {"q": MX8.flat()(x)}
    return f


def _tiled_ptr_prog(name, op):
    R, C = dims(R=None, C=None)

    @kernel(name=name)
    def f(x: BF16[R, C]):
        return {"out": F32(ex.windowed_pointer(x, op))}
    return f


# --------------------------------------------------------------------------- CODA GEMM-Epilogue & Aux Reduction Kernels (verified)
def coda_rms_partial_fwd():
    """CODA Kernel 4: BF16 GEMM + residual + gamma-scaled side output + partialRMS row-block sum."""
    M, N, K = dims(M=None, N=None, K=None)

    @kernel(name="coda_rms_partial_fwd")
    def f(a: BF16[M, K], b: BF16[N, K], r_in: BF16[M, N], gamma: F32[N]):
        h1 = (a @ b.T) + f32(r_in)
        h2 = h1 * gamma
        sq = h1 * h1
        return {
            "h1": BF16(h1),
            "h2": BF16(h2),
            "r_part": ex.sum(ex.blocks(sq, 128), axis=-1),
        }
    return f


def coda_rms_scale_fwd():
    """CODA Kernel 5: BF16 GEMM + deferred row-wise RMSNorm scale r[M]."""
    M, N, K = dims(M=None, N=None, K=None)

    @kernel(name="coda_rms_scale_fwd")
    def f(a: BF16[M, K], b: BF16[N, K], r: F32[M]):
        y = (a @ b.T) * r
        return {"o": BF16(y)}
    return f


def coda_swiglu_fwd():
    """CODA Kernel 6: BF16 GEMM + deferred RMSNorm r[M] + compact SwiGLU (2N -> N)."""
    M, N2, K = dims(M=None, N2=None, K=None)

    @kernel(name="coda_swiglu_fwd")
    def f(a: BF16[M, K], b: BF16[N2, K], r: F32[M]):
        g0, u0 = ex.pairs(a @ b.T)
        g = g0 * r
        u = u0 * r
        o = (g / (1.0 + ex.exp(-g))) * u
        return {"o": BF16.compact_pairs(o)}
    return f


def coda_swiglu_bwd():
    """CODA Kernel 10: BF16 GEMM + SwiGLU backward (N -> 2N) + s_prev row-block sum."""
    M, N, K = dims(M=None, N=None, K=None)

    @kernel(name="coda_swiglu_bwd")
    def f(a: BF16[M, K], b: BF16[N, K], z: BF16[M, N].paired()):
        d = a @ b.T
        g, u = ex.pairs(z)
        sig = 1.0 / (1.0 + ex.exp(-g))
        silu_g = g * sig
        du = d * silu_g
        dg = d * u * (sig + silu_g * (1.0 - sig))
        dz_p = ex.pack_pairs(dg, du)
        s_val = g * dg + u * du
        return {
            "dz": BF16.paired(dz_p),
            "s_part": ex.sum(ex.blocks(s_val, 128), axis=-1),
        }
    return f


def coda_rms_bwd_colsum():
    """CODA Kernel 9: BF16 GEMM + RMSNorm backward + residual + fused dgamma col-block sum [M/128, N]."""
    M, N, K = dims(M=None, N=None, K=None)

    @kernel(name="coda_rms_bwd_colsum")
    def f(a: BF16[M, K], b: BF16[N, K], h1: BF16[M, N], skip: BF16[M, N], r: F32[M], gamma: F32[N], s: F32[M]):
        d = a @ b.T
        c_norm = f32(h1) * r
        dx = f32(skip) + (d * gamma - c_norm * s) * r
        dg = d * c_norm
        return {
            "dx": BF16(dx),
            "dgamma_part": ex.sum(ex.col_blocks(dg, 128), axis=0),
        }
    return f


def coda_down_partial_rms_mx8():
    """CODA MXFP8 down/attn_out + residual + fused MX8(h1*gamma) + partialRMS row-block sum."""
    M, N, K = dims(M=None, N=None, K=None)

    @kernel(name="coda_down_partial_rms_mx8")
    def f(a: MX8[M, K], b: MX8[N, K], r_in: BF16[M, N], gamma: F32[N]):
        h1 = (a @ b.T) + f32(r_in)
        h2 = round_to(h1 * gamma, dt.bf16)
        sq = h1 * h1
        return {
            "h1": BF16(h1),
            "q_h2": MX8(h2),
            "r_part": ex.sum(ex.blocks(sq, 128), axis=-1),
        }
    return f


def coda_up_rms_swiglu_mx8():
    """CODA MXFP8 gate/up + deferred r[M] + compact SwiGLU (2N -> N) -> BF16 + MX8.compact_pairs."""
    M, N2, K = dims(M=None, N2=None, K=None)

    @kernel(name="coda_up_rms_swiglu_mx8")
    def f(a: MX8[M, K], b: MX8[N2, K], r: F32[M]):
        g0, u0 = ex.pairs(a @ b.T)
        g = g0 * r
        u = u0 * r
        o = round_to((g / (1.0 + ex.exp(-g))) * u, dt.bf16)
        return {
            "o": BF16.compact_pairs(o),
            "q": MX8.compact_pairs(o),
        }
    return f


def coda_up_rms_relu2_mx8():
    """CODA external MXFP8 up + deferred r[M] + ReLU^2 -> BF16 pre-act + MX8(relu2(pre))."""
    M, N, K = dims(M=None, N=None, K=None)

    @kernel(name="coda_up_rms_relu2_mx8")
    def f(a: MX8[M, K], b: MX8[N, K], r: F32[M]):
        pre = (a @ b.T) * r
        y = round_to(relu2(pre), dt.bf16)
        return {
            "c": BF16(pre),
            "q": MX8(y),
        }
    return f


def coda_reduce_rstd():
    """CODA auxiliary row reduction: [M, d/128] partial sum-of-squares -> r[M] = rsqrt(sum * inv_d + eps)."""
    R, B = dims(R=None, B=None)

    @kernel(name="coda_reduce_rstd", domains={"parts": "nonneg", "inv_d": 1.0 / 768.0, "eps": 1e-6})
    def f(parts: F32[R, B], inv_d: F32.scalar, eps: F32.scalar):
        r = ex.rsqrt(ex.sum(parts, axis=-1) * inv_d + eps)
        return {"r": F32(r)}
    return f


def coda_reduce_s_prev():
    """CODA auxiliary row reduction: [M, N/128] partial dot-products -> s[M] = sum * inv_d."""
    R, B = dims(R=None, B=None)

    @kernel(name="coda_reduce_s_prev", domains={"inv_d": 1.0 / 768.0})
    def f(parts: F32[R, B], inv_d: F32.scalar):
        s = ex.sum(parts, axis=-1) * inv_d
        return {"s": F32(s)}
    return f


def coda_reduce_dgamma():
    """CODA auxiliary column reduction: [M/128, N] dgamma partials -> dgamma[N]."""
    Mb, N = dims(Mb=None, N=None)

    @kernel(
        name="coda_reduce_dgamma",
        pins=[({"colred.partial": "cols", "reduce.vec": 1, "colred.rows_per_warp": 32},
               "CODA dynamic-width column sum over M/128 partial rows (32 partial rows per CTA)")],
    )
    def f(parts: F32[Mb, N]):
        return {"dgamma": F32.colsum(parts)}
    return f


PROGRAMS.update({
    "copy_pointer_tiled_forward": lambda: _tiled_ptr_prog("copy_pointer_tiled_forward", "tiled_forward"),
    "copy_pointer_tiled_query": lambda: _tiled_ptr_prog("copy_pointer_tiled_query", "tiled_query"),
    "copy_pointer_tiled_key": lambda: _tiled_ptr_prog("copy_pointer_tiled_key", "tiled_key"),
    "grouped_bf16_gemm": lambda: grouped_gemm_prog("grouped_bf16_gemm", mode="var_m", mx8=False),
    "grouped_bf16_relu2": lambda: grouped_gemm_prog("grouped_bf16_relu2", mode="var_m", act="relu2", mx8=False),
    "grouped_bf16_dgrad": lambda: grouped_gemm_prog("grouped_bf16_dgrad", mode="var_m_nn", mx8=False),
    "grouped_bf16_wgrad": lambda: grouped_gemm_prog("grouped_bf16_wgrad", mode="var_k", mx8=False),
    "grouped_mx8_gemm": lambda: grouped_gemm_prog("grouped_mx8_gemm", mode="var_m", mx8=True),
    "grouped_mx8_relu2": lambda: grouped_gemm_prog("grouped_mx8_relu2", mode="var_m", act="relu2", mx8=True),
    "grouped_mx8_wgrad": lambda: grouped_gemm_prog("grouped_mx8_wgrad", mode="var_k", mx8=True),
    "rope_eval": rope_eval,
    "moe_permute_bf16": moe_permute_bf16,
    "moe_gather_f32_1d": lambda: moe_gather_1d("moe_gather_f32_1d", F32),
    "moe_gather_i32_1d": lambda: moe_gather_1d("moe_gather_i32_1d", I32),
    "moe_scale_rows_f32": lambda: moe_scale_rows("moe_scale_rows_f32", F32),
    "moe_scale_rows_bf16": lambda: moe_scale_rows("moe_scale_rows_bf16", BF16),
    "moe_unpermute_bf16": moe_unpermute_bf16,
    "moe_unpermute_add_bf16": moe_unpermute_add_bf16,
    "moe_relu2_bwd": moe_relu2_bwd,
    "moe_row_dot_bf16": moe_row_dot_bf16,
    "moe_gate_softmax": moe_gate_softmax,
    "moe_gate_bwd": moe_gate_bwd,
    "moe_bf16_to_f32": moe_bf16_to_f32,
    "moe_dlogits_k2": moe_dlogits_k2,
    "moe_quantize_rows_flat": moe_quantize_rows_flat,
    "coda_rms_partial_fwd": coda_rms_partial_fwd,
    "coda_rms_scale_fwd": coda_rms_scale_fwd,
    "coda_swiglu_fwd": coda_swiglu_fwd,
    "coda_swiglu_bwd": coda_swiglu_bwd,
    "coda_rms_bwd_colsum": coda_rms_bwd_colsum,
    "coda_down_partial_rms_mx8": coda_down_partial_rms_mx8,
    "coda_up_rms_swiglu_mx8": coda_up_rms_swiglu_mx8,
    "coda_up_rms_relu2_mx8": coda_up_rms_relu2_mx8,
    "coda_reduce_rstd": coda_reduce_rstd,
    "coda_reduce_s_prev": coda_reduce_s_prev,
    "coda_reduce_dgamma": coda_reduce_dgamma,
})

# verified C3: One owner per kernel. These 73 consumer-specific site programs live exclusively
# in external own catalog (`external/sites/catalog.py` + `external/sites/baselines/sm_120a/`),
# eliminating duplicate definitions and cross-catalog name overlap.
_external_OWNED_RETIRED = frozenset({
    "adamw_owner", "adamw_owner_f32g",
    "copy_gate_dweight_c512", "copy_gate_dweight_c768",
    "copy_gate_forward_c1024", "copy_gate_forward_c256", "copy_gate_forward_c320",
    "copy_gate_forward_c384", "copy_gate_forward_c512", "copy_gate_forward_c768",
    "copy_join", "copy_join_inplace", "copy_normalize", "copy_normalize_backward", "copy_publish",
    "delta_sum",
    "head_dual_grad", "head_dual_grad_dz", "head_dual_grad_fixed", "head_dual_grad_fixed_dz",
    "head_dual_grad_fixed_mix", "head_dual_grad_fixed_mix_dz",
    "head_ema", "head_ema_c256",
    "head_loss_only_fixed_mix_v4096", "head_loss_only_fixed_mix_v51200",
    "head_loss_only_fixed_v4096", "head_loss_only_fixed_v51200",
    "head_loss_only_mix_v4096", "head_loss_only_mix_v51200",
    "head_loss_only_v4096", "head_loss_only_v51200",
    "head_norm", "head_norm_c256",
    "head_row_coeff", "head_row_coeff_fixed", "head_row_coeff_fixed_mix", "head_row_coeff_mix",
    "head_update",
    "margins_v4096", "margins_v51200",
    "mixture_loss_inplace_v4096", "mixture_loss_v4096",
    "mx_norm", "mx_norm_bwd_c768", "mx_norm_bwd_c768_res", "mx_norm_nopub",
    "norm_bwd_c1024", "norm_bwd_c1024_res", "norm_bwd_c1536", "norm_bwd_c1536_res",
    "norm_bwd_c256", "norm_bwd_c256_res", "norm_bwd_c320", "norm_bwd_c320_res",
    "norm_bwd_c384", "norm_bwd_c384_res", "norm_bwd_c512", "norm_bwd_c512_res",
    "norm_bwd_c768", "norm_bwd_c768_res",
    "qk_norm_post", "quantize_cols",
    "rownorm", "rownorm_c256",
    "value_embed_add_bf16", "value_embed_add_fp16",
    "value_embed_mix_update", "value_embed_mix_update_c256",
    "xent_inplace_v4096", "xent_inplace_v51200", "xent_v4096", "xent_v51200",
})
for _k in _external_OWNED_RETIRED:
    PROGRAMS.pop(_k, None)
