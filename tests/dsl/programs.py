# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""The test programs, in the math form: each exists to cover a part of the emitter (a skeleton, a node
body, a quantiser placement, an input form, a format).  The site programs are in examples/sites.py.
tests/programs_core.py spells every program in the core form; tests/test_mathform.py checks that both
spellings give the same core program.

  bf16_gemm, bf16_gelu, bf16_gelu_residual, bf16_gemm_tap
        BF16 operands (the cooperative skeleton, MmaF16BF16Op): the plain store, an erf epilogue, an
        epilogue input, an abs-max tap
  mx8_gemm, mx8_relu2, mx8_gemm_coop
        MXFP8 operands: the plain store on ping-pong and cooperative, a relu^2 epilogue
  mx8_quant_shuffle_rows, mx8_quant_shuffle_cols, mx8_quant_smem_rows, mx8_quant_smem_cols
        an MXFP8 output only: both quantisers (warp shuffles / a shared-memory round trip), blocks
        along rows (N) or columns (M)
  mx8_up_shuffle, mx8_up_coop, mx8_up_tap
        the up-projection epilogue (PRE + the MXFP8 image of relu^2) with the shuffle quantiser, on the
        cooperative skeleton, and with a tap on a value no store reads
  mx8_gelu_residual_tap, mx8_gelu_residual_tap_coop
        erf + an epilogue input + a tap, on both skeletons
  mxfp4_gemm, nvfp4_gemm, mx8_up_fp4_out
        FP4 operands (MXFP4, NVFP4) with a BF16 output; MXFP8 operands with an MXFP4 output
  map_quantize_rows, map_affine, map_axpy_inplace, row_rms_norm, reduction_sum_squares
        programs without a product (design, notes/design/04-families.md): a map storing an MXFP8 row
        image, a map with column vectors and a BF16 store, a row program (a mean, a run-time scalar, a full
        and a row output), a reduction (one sum per row)
"""
from sleek.dsl import BF16, F16, F32, I32, I64, MX8, MXFP4, NVFP4, absmax, dims, dt, ex, f32, gelu, kernel, relu2, round_to  # noqa: I001

# pin reasons (shared with the core-form spellings)
SHUFFLE_LAYOUT = ("the shuffle quantiser's block -> (warp, lane) map is written for one 8-warp group, atom "
                  "(4, 2, 1); ping-pong groups have 4 warps")
COOP = "covers the cooperative skeleton"
COOP_SMEM = "covers the smem quantiser on the cooperative skeleton"
COOP_INPUT_TAP = ("covers the cooperative skeleton with an epilogue input and an abs-max tap (on ping-pong it is "
                  "mx8_gelu_residual_tap)")


def gemm(name, *, epilogue="identity", tap=False):
    """BF16 operands."""
    M, N, K = dims(M=None, N=None, K=None)
    if epilogue == "gelu_res":
        @kernel(name=name)
        def f(a: BF16[M, K], b: BF16[N, K], r: BF16[M, N]):
            y = gelu(a @ b.T) + f32(r)
            return {"c": BF16(y)}
        return f
    fn = gelu if epilogue == "gelu" else (lambda x: x)

    @kernel(name=name)
    def g(a: BF16[M, K], b: BF16[N, K]):
        y = fn(a @ b.T)
        return {"c": BF16(y), "t": absmax(y)} if tap else {"c": BF16(y)}
    return g


def mx(name, *, epilogue="identity", quant=None, pre=False):
    """MXFP8 operands; quant = (via, along): an MXFP8 output by that quantiser, blocks along N or M."""
    M, N, K = dims(M=None, N=None, K=None)
    fn = relu2 if epilogue == "relu2" else (lambda x: x)
    pins = []
    if quant is not None:
        via, along = quant
        blocks = N if along == "N" else M
        if via == "shuffle":
            pins.append(({"shape": "cooperative"}, SHUFFLE_LAYOUT, ("sm_120a",)))
        else:
            pins.append(({"sink.q.via": "smem"}, "test coverage of the smem quantiser on ping-pong", ("sm_120a",)))
    if quant is None:
        @kernel(name=name, pins=pins)
        def c(a: MX8[M, K], b: MX8[N, K]):
            y = fn(a @ b.T)
            return {"c": BF16(y)}
        return c
    if pre:
        @kernel(name=name, pins=pins)
        def d_pre(a: MX8[M, K], b: MX8[N, K]):
            pre = a @ b.T
            y = round_to(fn(pre), dt.bf16)
            return {"c": BF16(pre), "q": MX8.along(blocks)(y)}
        return d_pre

    @kernel(name=name, pins=pins)
    def d(a: MX8[M, K], b: MX8[N, K]):
        y = round_to(fn(a @ b.T), dt.bf16)
        return {"q": MX8.along(blocks)(y)}
    return d


def mx_gemm(name, *, up=False, coop=False):
    """MXFP8 with the plan's defaults: C = BF16(acc), or the up-projection epilogue."""
    M, N, K = dims(M=None, N=None, K=None)
    pins = [] if (coop or up) else [({"pdl": True}, "verified release: l6 MX8 GEMM with Blackwell PDL", ("sm_120a",))]
    if coop:
        pins.append(({"shape": "cooperative"}, COOP, ("sm_120a",)))
        if up:
            pins.append(({"sink.q.via": "smem"}, COOP_SMEM, ("sm_120a",)))
    if up:
        @kernel(name=name, pins=pins)
        def up_(a: MX8[M, K], b: MX8[N, K]):
            pre = a @ b.T
            y = round_to(relu2(pre), dt.bf16)
            return {"c": BF16(pre), "q": MX8(y)}
        return up_

    @kernel(name=name, pins=pins)
    def plain(a: MX8[M, K], b: MX8[N, K]):
        y = a @ b.T
        return {"c": BF16(y)}
    return plain


def up_tap_f32(name):
    """The up projection with an abs-max tap on the FP32 relu2(pre), a value no store reads."""
    M, N, K = dims(M=None, N=None, K=None)

    @kernel(name=name)
    def f(a: MX8[M, K], b: MX8[N, K]):
        pre = a @ b.T
        z = relu2(pre)
        y = round_to(z, dt.bf16)
        return {"c": BF16(pre), "q": MX8(y), "t": absmax(z)}
    return f


def fp4_gemm(name, fmt):
    """FP4 operands, C = BF16(a @ b.T)."""
    M, N, K = dims(M=None, N=None, K=None)

    @kernel(name=name)
    def f(a: fmt[M, K], b: fmt[N, K]):
        y = a @ b.T
        return {"c": BF16(y)}
    return f


def mx8_fp4_out(name, out_fmt=MXFP4, in_fmt=MX8):
    """Block-scaled operands, the up-projection epilogue with an FP4 image (MXFP4 or NVFP4)."""
    M, N, K = dims(M=None, N=None, K=None)

    @kernel(name=name)
    def up_(a: in_fmt[M, K], b: in_fmt[N, K]):
        pre = a @ b.T
        y = round_to(relu2(pre), dt.bf16)
        return {"c": BF16(pre), "q": out_fmt(y)}
    return up_


def mx8_f32_quant(name, pre=False):
    """MXFP8 operands, direct FP32 quantisation via the smem quantiser on ping-pong (no bf16 roundtrip)."""
    M, N, K = dims(M=None, N=None, K=None)
    pins = [({"sink.q.via": "smem"}, "covers direct FP32 staging in the smem quantiser on ping-pong", ("sm_120a",))]

    @kernel(name=name, pins=pins)
    def f(a: MX8[M, K], b: MX8[N, K]):
        p = a @ b.T
        y = relu2(p)
        return {"c": BF16(p), "q": MX8(y)} if pre else {"q": MX8(y)}
    return f


def gelu_res_tap(name, coop=False):
    M, N, K = dims(M=None, N=None, K=None)

    @kernel(name=name, pins=[({"shape": "cooperative"}, COOP_INPUT_TAP, ("sm_120a",))] if coop else [])
    def f(a: MX8[M, K], b: MX8[N, K], r: BF16[M, N]):
        y = gelu(a @ b.T) + f32(r)
        return {"c": BF16(y), "t": absmax(y)}
    return f


def bf16_node(name, node):
    """BF16 operands, an epilogue of one node new to the GEMM epilogue in design (the one tree), one
    program each (defined after the others: the programs above keep their source lines, which the emitted
    modules name):

      bf16_min_residual   min with an epilogue input (widened where it enters arithmetic, as f32(r))
      bf16_max_relu       max with a literal
      bf16_where_leaky    where on a comparison
      bf16_compare_code   the six comparisons, each a where into a power of two, summed: a code per element
    """
    M, N, K = dims(M=None, N=None, K=None)
    if node == "min":
        @kernel(name=name)
        def f(a: BF16[M, K], b: BF16[N, K], r: BF16[M, N]):
            y = ex.min(a @ b.T, r)
            return {"c": BF16(y)}
        return f
    if node == "compare":
        @kernel(name=name)
        def g(a: BF16[M, K], b: BF16[N, K], r: BF16[M, N]):
            acc = a @ b.T
            y = (ex.where(acc < r, 1.0, 0.0) + ex.where(acc <= r, 2.0, 0.0) + ex.where(acc > r, 4.0, 0.0)
                 + ex.where(acc >= r, 8.0, 0.0) + ex.where(acc == r, 16.0, 0.0) + ex.where(acc != r, 32.0, 0.0))
            return {"c": BF16(y)}
        return g
    fn = (lambda x: ex.max(x, 0.0)) if node == "max" else (lambda x: ex.where(x > 0.0, x, x * 0.125))

    @kernel(name=name)
    def h(a: BF16[M, K], b: BF16[N, K]):
        y = fn(a @ b.T)
        return {"c": BF16(y)}
    return h


def map_quantize_rows(name):
    """The MXFP8 row image of a BF16 matrix (external QuantizeRows)."""
    M, K = dims(M=None, K=None)

    @kernel(name=name)
    def f(x: BF16[M, K]):
        return {"q": MX8.along(K)(x)}
    return f


def map_affine(name):
    """y = BF16(x * g + b), g and b one value per column."""
    M, C = dims(M=None, C=None)

    @kernel(name=name)
    def f(x: BF16[M, C], g: F32[C], b: F32[C]):
        return {"y": BF16(x * g + b)}
    return f


def row_rms_norm(name):
    """RMSNorm forward (external RMSNormForward): rstd per row, y = BF16(x * rstd * gamma)."""
    M, C = dims(M=None, C=None)

    @kernel(name=name)
    def f(x: BF16[M, C], gamma: F32[C], eps: F32.scalar):
        rstd = ex.rsqrt(ex.mean(x * x, axis=-1) + eps)
        return {"y": BF16(x * rstd * gamma), "rstd": F32(rstd)}
    return f


def reduction_sum_squares(name):
    """The sum of squares of each row (external muon_h_batched Norm.first, one row per 256-element chunk)."""
    R, C = dims(R=None, C=None)

    @kernel(name=name)
    def f(x: BF16[R, C]):
        return {"partial": F32(ex.sum(x * x, axis=-1))}
    return f


def f32_gemm(name, *, mx, acc=False):
    """Dense FP32 output, the accumulator stored without rounding (design); ``acc``: in place, C = A @ B.T + C."""
    M, N, K = dims(M=None, N=None, K=None)
    if mx and acc:
        @kernel(name=name, inplace={"d": "c"})
        def f(a: MX8[M, K], b: MX8[N, K], c: F32[M, N]):
            y = a @ b.T + c
            return {"d": F32(y)}
    elif mx:
        @kernel(name=name)
        def f(a: MX8[M, K], b: MX8[N, K]):
            y = a @ b.T
            return {"c": F32(y)}
    elif acc:
        @kernel(name=name, inplace={"d": "c"})
        def f(a: BF16[M, K], b: BF16[N, K], c: F32[M, N]):
            y = a @ b.T + c
            return {"d": F32(y)}
    else:
        @kernel(name=name)
        def f(a: BF16[M, K], b: BF16[N, K]):
            y = a @ b.T
            return {"c": F32(y)}
    return f


ROW, COL = "N", "M"
def mx8_blocks(name):
    """L2 step 1 (notes/l2/epilogue-reductions.md): MXFP8 operands, the BF16 logits d stored, and per row and 128-column
    block of their FP32 value the sum and the maximum (one FP32 per row and tile, reference ColVecReduce order)."""
    M, N, K = dims(M=None, N=None, K=None)

    @kernel(name=name)
    def f(a: MX8[M, K], b: MX8[N, K]):
        z = f32(round_to(a @ b.T, dt.bf16))
        return {"d": BF16(z), "rsum": ex.sum(ex.blocks(z, 128), axis=-1), "rmax": ex.max(ex.blocks(z, 128), axis=-1)}
    return f


def mx8_lse(name):
    """L2 step 2: MXFP8 operands, the BF16 logits d stored, and per row and 128-column block of their FP32 value the
    logsumexp (reference OnlineLSEReduce: head_lse's partials)."""
    M, N, K = dims(M=None, N=None, K=None)

    @kernel(name=name)
    def f(a: MX8[M, K], b: MX8[N, K]):
        z = f32(round_to(a @ b.T, dt.bf16))
        return {"d": BF16(z), "lse": ex.logsumexp(ex.blocks(z, 128), axis=-1)}
    return f


def mx8_pick(name):
    """L2 step 2b: the BF16 logits d and, per row, the FP32 value at the column the row's target names (reference
    ColVecSelect: head_lse's target logit); exact (a gather)."""
    M, N, K = dims(M=None, N=None, K=None)

    @kernel(name=name)
    def f(a: MX8[M, K], b: MX8[N, K], target: I64[M]):
        z = f32(round_to(a @ b.T, dt.bf16))
        return {"d": BF16(z), "target_logit": ex.pick(z, target)}
    return f


def mx8_head_lse(name):
    """L2 step 2b: external head_lse (reference bf16_lse_target_epi): the BF16 logits, the logsumexp of each row's
    128-column tiles (the partials) and the target logit, all of the BF16-rounded value."""
    # tuned (Q-lse2, owner 6 Dec 2026): the head's typical sizes, so the planner walks M fastest (lm_head read once, not once per row of
    # tiles); the schedule is CLC by SCHEDULE_IN_CONTEXT. verified's sweep: tile order M + CLC 1.0589 of reference per call, the default 1.407.
    # external catalog states the same text (one baseline). The sizes are a planning hint: the kernel takes any extent.
    M, N, K = dims(M=4096, N=51200, K=768)

    @kernel(name=name, pins=[({"pdl": True, "recipe.mainloop": "gemm_first", "sink.d.epi_stage": 2},
            "verified release: l6 head_lse gemm_first + epi_stage=2 + CLC + PDL (1151.1 -> 1142.9 us)", ("sm_120a",))])
    def f(a: MX8[M, K], b: MX8[N, K], target: I64[M]):
        z = f32(round_to(a @ b.T, dt.bf16))
        return {"d": BF16(z), "lse": ex.logsumexp(ex.blocks(z, 128), axis=-1), "target_logit": ex.pick(z, target)}
    return f


def mx8_head_lse_excl(name):
    """L2 step 2b: design's fixed-loss head_lse (reference bf16_lse_excl_target_epi): the partials exclude each row's target
    column (-inf where the column index equals the target, both read as FP32); the logits and the target logit unmasked."""
    M, N, K = dims(M=None, N=None, K=None)

    @kernel(name=name)
    def f(a: MX8[M, K], b: MX8[N, K], target: I64[M], column: I32[N]):
        z = f32(round_to(a @ b.T, dt.bf16))
        excluded = ex.where(f32(column) == f32(target), float("-inf"), z)
        return {"d": BF16(z), "lse": ex.logsumexp(ex.blocks(excluded, 128), axis=-1), "target_logit": ex.pick(z, target)}
    return f


def _rope(acc, pos, freq):
    x1, x2 = ex.pairs(acc)
    fh, fl = ex.pairs(freq)
    t = pos * fh
    terr = ex.fma(pos, fh, -t)
    lo = ex.fma(pos, fl, terr)
    q = ex.fma(t, 1.0, 12582912.0) - 12582912.0
    r = (t - q) + lo
    rr = r * 6.283185307179586
    s, c = ex.sin_approx(rr), ex.cos_approx(rr)
    return ex.interleave(x1 * c - x2 * s, x1 * s + x2 * c)


def mx8_rope(name):
    """L2 step 3a: reference rope_posfreq_epi (external qkv_rope.forward): per column pair (2j, 2j + 1) of the product,
    the rotation by pos * freq turns -- freq a float-float (hi, lo) per pair, the angle as reference spells it (an fma residual,
    the 1.5 * 2^23 rounding trick, the fast sine and cosine of r * 2pi) -- stored as FP16."""
    M, N, K = dims(M=None, N=None, K=None)

    @kernel(name=name)
    def f(a: MX8[M, K], b: MX8[N, K], pos: F32[M], freq: F32[N]):
        y = _rope(a @ b.T, pos, freq)
        return {"d": F16(y)}
    return f


def map_axpy_inplace(name):
    """w <- w * (1 - lr) - lr * g stored over w (FP32), and its BF16 shadow p: the optimizer's shape (W1: a map's in-place pair
    and a device scalar: the learning rate lives in device memory)."""
    M, C = dims(M=None, C=None)

    @kernel(name=name, inplace={"w_out": "w"})
    def f(w: F32[M, C], g: BF16[M, C], lr: F32.device_scalar):
        value = w * (1.0 - lr) - lr * f32(g)
        return {"w_out": F32(value), "p": BF16(value)}
    return f


PROGRAMS = {
    "mx8_blocks": lambda: mx8_blocks("mx8_blocks"),
    "mx8_pick": lambda: mx8_pick("mx8_pick"),
    "mx8_head_lse": lambda: mx8_head_lse("mx8_head_lse"),
    "mx8_head_lse_excl": lambda: mx8_head_lse_excl("mx8_head_lse_excl"),
    "mx8_lse": lambda: mx8_lse("mx8_lse"),
    "mx8_rope": lambda: mx8_rope("mx8_rope"),
    "bf16_gemm": lambda: gemm("bf16_gemm"),
    "bf16_gelu": lambda: gemm("bf16_gelu", epilogue="gelu"),
    "bf16_gelu_residual": lambda: gemm("bf16_gelu_residual", epilogue="gelu_res"),
    "bf16_gemm_tap": lambda: gemm("bf16_gemm_tap", tap=True),
    "bf16_gemm_f32": lambda: f32_gemm("bf16_gemm_f32", mx=False),
    "mx8_gemm_f32": lambda: f32_gemm("mx8_gemm_f32", mx=True),
    "bf16_gemm_f32_acc": lambda: f32_gemm("bf16_gemm_f32_acc", mx=False, acc=True),
    "mx8_gemm_f32_acc": lambda: f32_gemm("mx8_gemm_f32_acc", mx=True, acc=True),
    "mx8_gemm": lambda: mx_gemm("mx8_gemm"),
    "mx8_relu2": lambda: mx("mx8_relu2", epilogue="relu2"),
    "mx8_gemm_coop": lambda: mx_gemm("mx8_gemm_coop", coop=True),
    "mx8_quant_shuffle_rows": lambda: mx("mx8_quant_shuffle_rows", quant=("shuffle", ROW)),
    "mx8_quant_shuffle_cols": lambda: mx("mx8_quant_shuffle_cols", quant=("shuffle", COL)),
    "mx8_quant_smem_rows": lambda: mx("mx8_quant_smem_rows", quant=("smem", ROW)),
    "mx8_quant_smem_cols": lambda: mx("mx8_quant_smem_cols", quant=("smem", COL)),
    "mx8_up_shuffle": lambda: mx("mx8_up_shuffle", quant=("shuffle", ROW), pre=True, epilogue="relu2"),
    "mx8_up_coop": lambda: mx_gemm("mx8_up_coop", up=True, coop=True),
    "mx8_up_tap": lambda: up_tap_f32("mx8_up_tap"),
    "mx8_gelu_residual_tap": lambda: gelu_res_tap("mx8_gelu_residual_tap"),
    "mx8_gelu_residual_tap_coop": lambda: gelu_res_tap("mx8_gelu_residual_tap_coop", coop=True),
    "mxfp4_gemm": lambda: fp4_gemm("mxfp4_gemm", MXFP4),
    "nvfp4_gemm": lambda: fp4_gemm("nvfp4_gemm", NVFP4),
    "mx8_up_fp4_out": lambda: mx8_fp4_out("mx8_up_fp4_out"),
    "up_projection_nvfp4": lambda: mx8_fp4_out("up_projection_nvfp4", out_fmt=NVFP4, in_fmt=NVFP4),
    "mx8_up_nvfp4_out": lambda: mx8_fp4_out("mx8_up_nvfp4_out", out_fmt=NVFP4, in_fmt=MX8),
    "mx8_quant_smem_f32_rows": lambda: mx8_f32_quant("mx8_quant_smem_f32_rows", pre=False),
    "mx8_up_f32_quant": lambda: mx8_f32_quant("mx8_up_f32_quant", pre=True),
    "bf16_min_residual": lambda: bf16_node("bf16_min_residual", "min"),
    "bf16_max_relu": lambda: bf16_node("bf16_max_relu", "max"),
    "bf16_where_leaky": lambda: bf16_node("bf16_where_leaky", "where"),
    "bf16_compare_code": lambda: bf16_node("bf16_compare_code", "compare"),
    "map_quantize_rows": lambda: map_quantize_rows("map_quantize_rows"),
    "map_affine": lambda: map_affine("map_affine"),
    "row_rms_norm": lambda: row_rms_norm("row_rms_norm"),
    "reduction_sum_squares": lambda: reduction_sum_squares("reduction_sum_squares"),
}


PROGRAMS.update({
    "map_axpy_inplace": lambda: map_axpy_inplace("map_axpy_inplace"),
})
