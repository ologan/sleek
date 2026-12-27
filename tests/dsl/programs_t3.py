# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""design (notes/design/05-splitk-layout.md): BF16 programs whose operands are not both contiguous along K, each in the
math form (``PROGRAMS``) and the core form (``CORE``); tests/test_mathform.py checks that both give the same core program.
The site programs (``SITE_NAMES``: the catalog lists them with the sites, their explanation under examples/) are the
external calls the generated kernel takes over; the others cover a layout.  Layouts are reference: ``rr`` = A and B
``row`` (B [K, N] contiguous along N), ``rc`` = A row, B ``col`` (both K-major), ``cr``, ``cc``.

  gemm_bf16_rr, gemm_bf16_rc      c = BF16(a @ b): external ``ops.gemm_overwrite`` with a BF16 output, B as a weight is held
                                  ([K, N], rr) and as the head's ``lm_head.T`` is (rc)
  gemm_add_bf16_rr                out = BF16(a @ b + r): ``ops.gemm_residual_add`` (one FP32 sum, one rounding)
  gemm_act_bf16_rr                out = BF16(relu2(a @ b)): ``ops.gemm_act_forward_only``
  bf16_gemm_amajor, bf16_gemm_mn  A contiguous along M; both A along M and B along N (a weight gradient's operands)
"""
from sleek.dsl import BF16, dims, dt, f32, kernel, relu2

_FORMS = {"rr": (False, True), "rc": (False, False), "amajor": (True, False), "mn": (True, True)}
NO_TYPICAL = {"M": None, "N": None, "K": None}
# tuned (5 Dec 2026) + verified release (CP-10 / G1): production BF16 eval GEMMs use pingpong + CLC + Blackwell PDL
# (matching reference 128x128 pingpong + is_dynamic_persistent + use_pdl). external site catalog states the same text.
_PDL_PP_WHY = "verified release: m0_eval BF16 GEMM (pingpong + CLC + Blackwell PDL, matching reference SM120)"
HEAD = {
    "gemm_bf16_rc": ({"M": 4096, "N": 51200, "K": 768},
                     ({"shape": "pingpong", "pdl": True},
                      "tuned + verified release: evaluation head (pingpong, raster M, CLC, Blackwell PDL)", ("sm_120a",))),
    "gemm_bf16_rr": (NO_TYPICAL, ({"shape": "pingpong", "pdl": True}, _PDL_PP_WHY, ("sm_120a",))),
    "gemm_add_bf16_rr": (NO_TYPICAL, ({"shape": "pingpong", "pdl": True}, _PDL_PP_WHY, ("sm_120a",))),
    "gemm_act_bf16_rr": (NO_TYPICAL, ({"shape": "pingpong", "pdl": True}, _PDL_PP_WHY, ("sm_120a",))),
}


def _t(base, major):
    return base.major(major) if major is not None else base


def layout_gemm(name, form, epilogue="plain"):
    """BF16 operands, A contiguous along M and / or B along N by ``form``; ``epilogue``: plain, residual, relu2."""
    am, bn = _FORMS[form]
    typical, pin = HEAD.get(name, (NO_TYPICAL, None))
    M, N, K = dims(**typical)
    A = BF16[M, K].major(M) if am else BF16[M, K]
    B = BF16[N, K].major(N) if bn else BF16[N, K]
    pins = [pin] if pin else []
    if epilogue == "residual":
        @kernel(name=name, pins=pins)
        def f(a: A, b: B, r: BF16[M, N]):
            y = (a @ b.T) + f32(r)
            return {"c": BF16(y)}
        return f
    if epilogue == "relu2":
        @kernel(name=name, pins=pins)
        def g(a: A, b: B):
            y = relu2(a @ b.T)
            return {"c": BF16(y)}
        return g

    @kernel(name=name, pins=pins)
    def h(a: A, b: B):
        y = a @ b.T
        return {"c": BF16(y)}
    return h


# (layout_gemm_core retired in refactor Step 3 — lines preserved for @node source maps)





















_SPEC = {"gemm_bf16_rr": ("rr", "plain"), "gemm_bf16_rc": ("rc", "plain"), "gemm_add_bf16_rr": ("rr", "residual"),
         "gemm_act_bf16_rr": ("rr", "relu2"), "bf16_gemm_amajor": ("amajor", "plain"), "bf16_gemm_mn": ("mn", "plain")}
SITE_NAMES = ("gemm_bf16_rr", "gemm_bf16_rc", "gemm_add_bf16_rr", "gemm_act_bf16_rr")
PROGRAMS = {n: (lambda n=n: layout_gemm(n, *_SPEC[n])) for n in _SPEC}
CORE = PROGRAMS


# ---- design (the weight-gradient products): operands contiguous along M (A) and / or N (B), MX8 or BF16, BF16 or FP32 output
# ``<fmt>_gemm[_f32[_acc]]_<am|bn|mn>``: am = A contiguous along M, bn = B along N, mn = both.  The FP32 forms are t2's
# (mx8_gemm_f32, mx8_gemm_f32_acc, bf16_gemm_f32) with the layout of the weight gradients (head.wgrad, copy.wgrad).
_LAYOUT_PINS = {
    "bf16_gemm_f32_mn": [({"tile_mnk": (64, 64, 64)}, "verified release: copy.wgrad (64x64x64 cooperative + CLC + PDL; 48 CTAs vs 12 CTAs on 70 SMs)"),
                         ({"pdl": True}, "verified release: copy.wgrad (64x64x64 cooperative + CLC + PDL; 48 CTAs vs 12 CTAs on 70 SMs)", ("sm_120a",))],
    "mx8_gemm_am": ({"shape": "cooperative", "pdl": True}, "verified release: l6 MX8 wgrad (cooperative + CLC + PDL)", ("sm_120a",)),
    "mx8_gemm_bn": ({"shape": "cooperative", "pdl": True}, "verified release: l6 MX8 wgrad (cooperative + CLC + PDL)", ("sm_120a",)),
    "mx8_gemm_mn": ({"shape": "cooperative", "pdl": True}, "verified release: l6 MX8 wgrad (cooperative + CLC + PDL)", ("sm_120a",)),
    "mx8_gemm_f32_mn": ({"pdl": True, "tile_order": ("raster", "N", 8)},
                        "verified release: l6 head.wgrad (2400 tiles, K=4096: pingpong + L2 swz=8 + CLC + PDL, 1110.9 -> 1099.5 us)", ("sm_120a",)),
    "mx8_gemm_f32_acc_mn": ({"pdl": True, "values.c.load": "tma", "values.c.read": "scalar",
                             "sink.d.epi_tile": (32, 32), "sink.d.epi_stage": 4, "tile_order": ("raster", "N", 8)},
                            "verified release: l6 head.wgrad acc 32-bit TMA c-load + 32x32 epi + L2 swz=8 + CLC + PDL (1147.0 -> 1131.1 us)", ("sm_120a",)),
}


def layout_prog(name, mx, form, out="bf16"):
    from sleek.dsl import F32, MX8
    M, N, K = dims(M=None, N=None, K=None)
    ty = MX8.along(K) if mx else BF16
    A = ty[M, K].major(M) if form in ("am", "mn") else ty[M, K]
    B = ty[N, K].major(N) if form in ("bn", "mn") else ty[N, K]
    pins = _LAYOUT_PINS[name] if isinstance(_LAYOUT_PINS.get(name), list) else ([_LAYOUT_PINS[name]] if name in _LAYOUT_PINS else [])
    if out == "f32_acc":
        @kernel(name=name, inplace={"d": "c"}, pins=pins)
        def f(a: A, b: B, c: F32[M, N]):
            y = a @ b.T + c
            return {"d": F32(y)}
        return f
    if out == "f32":
        @kernel(name=name, pins=pins)
        def g(a: A, b: B):
            y = a @ b.T
            return {"c": F32(y)}
        return g

    @kernel(name=name, pins=pins)
    def h(a: A, b: B):
        y = a @ b.T
        return {"c": BF16(y)}
    return h


# (layout_prog_core retired in refactor Step 3 — lines preserved for @node source maps)



















_LAYOUT = {"mx8_gemm_am": (True, "am", "bf16"), "mx8_gemm_bn": (True, "bn", "bf16"), "mx8_gemm_mn": (True, "mn", "bf16"),
           "mx8_gemm_f32_mn": (True, "mn", "f32"), "mx8_gemm_f32_acc_mn": (True, "mn", "f32_acc"),
           "bf16_gemm_f32_mn": (False, "mn", "f32")}
for _n, _a in _LAYOUT.items():
    PROGRAMS[_n] = lambda _n=_n, _a=_a: layout_prog(_n, *_a)
    # CORE aliases PROGRAMS (builder retired in Step 3)


# ---- tuned (5 Dec 2026): reference swap_ab for the evaluation head, as a program. reference swaps on the host (A <-> B, out -> out.mT,
# reference/gemm_interface.py); here the product's rows are the embedding's (R = V) and its columns the head's rows (C), and the output
# is contiguous along R: the same bytes as external logits [C, V] row-major. A screen binds it as e = lm_head, x = the head's rows,
# c = logits.mT (scripts/bench/a1/role_hook.py, bind "swap"). Its candidates (ping-pong, CLC, the default's tile) are pins.
def swap_gemm(name):
    R, C, K = dims(R=None, C=None, K=None)

    @kernel(name=name)
    def f(e: BF16[R, K], x: BF16[C, K]):
        z = e @ x.T
        return {"c": BF16.major(R)(z)}
    return f


# (swap_gemm_core retired in refactor Step 3 — lines preserved for @node source maps)








PROGRAMS["gemm_bf16_rc_swap"] = lambda: swap_gemm("gemm_bf16_rc_swap")
# CORE aliases PROGRAMS (builder retired in Step 3)


# ---- verified release + refactor Step 5b (check-check): 23 sleek.models & attention primitives
# (12 model ops as pure data-flow @kernel + 11 typed opaque @kernel with real inputs/outputs, zero driver x)
_PDL_ATTN_DECODE = frozenset({"attn_decode_gqa_split", "attn_decode_gqa_merge"})
_PDL_MODEL_DECODE = frozenset({
    "embed_gather_bf16",
    "rms_gemv_bf16",
    "rope_kv_write_bf16",
    "gemv_residual_bf16",
    "rms_swiglu_gemv_bf16",
    "argmax_step_bf16",
})
_PDL_REASON = "verified quiet-GPU PDL A/B (+4.31% L=6, +2.28% L=1024, 0 logit bit diffs)"
_NOPDL_REASON = "Verified non-PDL decode switch-back (SLEEK_DECODE_PDL=0)"


def _with_pdl_pin(p, *, key: str, default_on: bool, pdl_override=None):
    if pdl_override is not None:
        p.pin({key: bool(pdl_override)}, _PDL_REASON if pdl_override else _NOPDL_REASON)
    elif default_on:
        p.pin({key: True}, _PDL_REASON)
    return p


# (23 Step 5b program definitions placed at bottom of file to preserve @node source-map lines below)
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#


# ---- verified release + verified Proposal 5.1: drop-in GEMM epilogue derived via epilogue_vjp + forward act store
def mlp_backward_vjp():
    from sleek.dsl import MX8, f32, relu2, round_to
    from sleek.dsl._core.grad import epilogue_vjp
    F, T, C = dims(F=3072, T=32768, C=768)

    @kernel(name="mlp_backward_vjp", pins=[({"pdl": True, "pdl.release": "load",
                                             "recipe.mainloop": "gemm_first", "tile_order": ("raster", "M", 8)},
            "verified Proposal 5.1: drop-in l6 mlp_backward_vjp (epilogue_vjp dx + hand-written forward act, 0B spills)", ("sm_120a",))])
    def f(w: MX8[F, C], dy: MX8[T, C], pre: BF16[F, T].major(F)):
        p = f32(pre)
        dx = round_to(epilogue_vjp(relu2(p), p, w @ dy.T), dt.bf16)
        act = round_to(relu2(p), dt.bf16)  # forward activation written by hand (Proposal 5.1)
        return {"main": MX8.along(F)(dx), "side": MX8.along(T)(dx), "act": MX8.along(T)(act)}
    return f


PROGRAMS["mlp_backward_vjp"] = mlp_backward_vjp


# ---- release refactor Step 1d (check): small OPT_CONTRACT('fast_exp') catalog program
def map_fast_exp():
    from sleek.dsl import F32, ex
    R, C = dims(R=None, C=None)

    @kernel(name="map_fast_exp", contracts=("fast_exp",))
    def f(x: F32[R, C]):
        return {"out": F32(ex.exp(x))}
    return f


PROGRAMS["map_fast_exp"] = map_fast_exp


# ---- release refactor Step 1e (check): contracted GEMM epilogue catalog program
def gemm_fast_exp():
    from sleek.dsl import F32, ex
    M, N, K = dims(M=None, N=None, K=None)

    @kernel(name="gemm_fast_exp", contracts=("fast_exp",))
    def f(a: BF16[M, K], b: BF16[N, K]):
        return {"out": F32(ex.exp(a @ b.T))}
    return f


PROGRAMS["gemm_fast_exp"] = gemm_fast_exp


# ---- release refactor Step 5a (check-check): 5 causal GQA prefill attention programs as pure data-flow
def _prefill_scalar_prog(name):
    import math  # noqa: I001
    from sleek.dsl import F32, I32, ex
    T, TKV, HQ, HKV, D = dims(T=None, TKV=None, HQ=None, HKV=None, D=None)

    @kernel(name=name)
    def f(
        q: BF16[T, HQ, D],
        k: BF16[TKV, HKV, D],
        v: BF16[TKV, HKV, D],
        q_offset: I32.scalar,
        scale: F32.scalar,
    ):
        s = q @ k.T
        sm = ex.where(ex.causal_mask(s, q_offset), s * scale, -math.inf)
        p = ex.row_softmax(sm)
        o = p @ v
        return {"o": BF16(o)}
    return f


def _prefill_tc_prog(name, *, head_dim: int, block: int = 64, target: str = "sm_120a"):
    import math  # noqa: I001
    from sleek.dsl import F32, I32, dt, ex, round_to
    from sleek.dsl._core.softmax_order import SoftmaxOrder
    T, TKV, HQ, HKV, D = dims(T=None, TKV=None, HQ=None, HKV=None, D=head_dim)
    order = SoftmaxOrder(block=block)

    @kernel(name=name, target=target)
    def f(
        q: BF16[T, HQ, D],
        k: BF16[TKV, HKV, D],
        v: BF16[TKV, HKV, D],
        q_offset: I32.scalar,
        window: I32.scalar,
        scale: F32.scalar,
    ):
        s = q @ k.T
        sm = ex.where(ex.causal_mask(s, q_offset, window), s * scale, -math.inf)
        p, lse = ex.row_softmax(sm, order=order, return_lse=True)
        o = round_to(p, dt.bf16) @ v
        return {"o": BF16(o), "lse": F32(lse)}
    return f


PROGRAMS["attn_prefill_gqa"] = lambda: _prefill_scalar_prog("attn_prefill_gqa")
PROGRAMS["attn_prefill_tc_gqa_d64"] = lambda: _prefill_tc_prog("attn_prefill_tc_gqa_d64", head_dim=64, block=64)
PROGRAMS["attn_prefill_tc_gqa_d128"] = lambda: _prefill_tc_prog("attn_prefill_tc_gqa_d128", head_dim=128, block=64)
PROGRAMS["attn_prefill_tc_gqa_b128_d64"] = lambda: _prefill_tc_prog("attn_prefill_tc_gqa_b128_d64", head_dim=64, block=128)
PROGRAMS["attn_prefill_tc_gqa_b128_d128"] = lambda: _prefill_tc_prog("attn_prefill_tc_gqa_b128_d128", head_dim=128, block=128, target="sm_100f")


# ---- release refactor Step 5b (check-check): 12 pure data-flow model ops + 11 typed opaque ops (zero driver x)
def _embed_gather_bf16_prog(name, *, pdl_override=None):
    from sleek.dsl import I32
    R, C, V = dims(R=None, C=None, V=None)

    @kernel(name=name)
    def f(tokens: I32[R], table: BF16[V, C].by("tokens")):
        return {"out": BF16(table)}
    return _with_pdl_pin(f, key="model.pdl", default_on=(name in _PDL_MODEL_DECODE), pdl_override=pdl_override)


def _rms_norm_bf16_prog(name):
    from sleek.dsl import F32, ex
    R, C = dims(R=None, C=None)

    @kernel(name=name)
    def f(x: BF16[R, C], weight: BF16[C], eps: F32.scalar):
        xf = f32(x)
        rstd = ex.rsqrt(ex.mean(xf * xf, axis=-1) + eps)
        return {"out": BF16((xf * rstd) * f32(weight))}
    return f


def _swiglu_bf16_prog(name):
    from sleek.dsl import ex
    R, C = dims(R=None, C=None)

    @kernel(name=name)
    def f(gate: BF16[R, C], up: BF16[R, C]):
        g = f32(gate)
        return {"out": BF16((g / (1.0 + ex.exp(-g))) * f32(up))}
    return f


def _residual_add_bf16_prog(name):
    R, C = dims(R=None, C=None)

    @kernel(name=name)
    def f(a: BF16[R, C], b: BF16[R, C]):
        return {"out": BF16(f32(a) + f32(b))}
    return f


def _bf16_gemv_prog(name):
    R1, N, K = dims(R1=1, N=None, K=None)

    @kernel(name=name)
    def f(x: BF16[R1, K], w: BF16[N, K]):
        return {"y": BF16(x @ w.T)}
    return f


def _rms_gemv_bf16_prog(name, *, pdl_override=None):
    from sleek.dsl import F32, ex, round_to
    R1, N, K = dims(R1=1, N=None, K=None)

    @kernel(name=name)
    def f(x: BF16[R1, K], rms_w: BF16[K], w: BF16[N, K], eps: F32.scalar):
        xf = f32(x)
        rstd = ex.rsqrt(ex.mean(xf * xf, axis=-1) + eps)
        xn = round_to((xf * rstd) * f32(rms_w), dt.bf16)
        return {"y": BF16(xn @ w.T)}
    return _with_pdl_pin(f, key="model.pdl", default_on=(name in _PDL_MODEL_DECODE), pdl_override=pdl_override)


def _rms_swiglu_gemv_bf16_prog(name, *, pdl_override=None):
    from sleek.dsl import F32, ex, round_to
    R1, N, N2, K = dims(R1=1, N=None, N2=None, K=None)

    @kernel(name=name)
    def f(x: BF16[R1, K], rms_w: BF16[K], w_gu: BF16[N2, K], eps: F32.scalar):
        xf = f32(x)
        rstd = ex.rsqrt(ex.mean(xf * xf, axis=-1) + eps)
        xn = round_to((xf * rstd) * f32(rms_w), dt.bf16)
        gu = xn @ w_gu.T
        g, u = ex.split_halves(gu)
        gf, uf = f32(round_to(g, dt.bf16)), f32(round_to(u, dt.bf16))
        return {"y": BF16[R1, N]((gf / (1.0 + ex.exp(-gf))) * uf)}
    return _with_pdl_pin(f, key="model.pdl", default_on=(name in _PDL_MODEL_DECODE), pdl_override=pdl_override)


def _gemv_residual_bf16_prog(name, *, pdl_override=None):
    from sleek.dsl import round_to
    R1, N, K = dims(R1=1, N=None, K=None)

    @kernel(name=name)
    def f(x: BF16[R1, K], w: BF16[N, K], residual: BF16[R1, N]):
        return {"y": BF16(f32(residual) + f32(round_to(x @ w.T, dt.bf16)))}
    return _with_pdl_pin(f, key="model.pdl", default_on=(name in _PDL_MODEL_DECODE), pdl_override=pdl_override)


def _rope_kv_write_bf16_prog(name, *, pdl_override=None):
    from sleek.dsl import F32, I32, ex
    R, HQD, HKVD, MS, HD, P1 = dims(R=None, HQD=None, HKVD=None, MS=None, HD=None, P1=None)

    @kernel(name=name)
    def f(
        q_in: BF16[R, HQD], k_in: BF16[R, HKVD], v_in: BF16[R, HKVD],
        cos_sin: F32[MS, HD], pos_dev: I32[P1],
        t_len: I32.scalar, h_q: I32.scalar, h_kv: I32.scalar, head_dim: I32.scalar, interleaved: I32.scalar,
    ):
        return ex.rope_kv_write(
            q_in, k_in, v_in, cos_sin, pos_dev, t_len, h_q, h_kv, head_dim, interleaved,
            q_out=BF16[R, HQD], k_cache=BF16[MS, HKVD], v_cache=BF16[MS, HKVD],
        )
    return _with_pdl_pin(f, key="model.pdl", default_on=(name in _PDL_MODEL_DECODE), pdl_override=pdl_override)


def _argmax_step_bf16_prog(name, *, pdl_override=None):
    from sleek.dsl import I32, ex
    R1, V, P1, MO = dims(R1=None, V=None, P1=None, MO=None)

    @kernel(name=name)
    def f(logits: BF16[R1, V], vocab_size: I32.scalar, max_out: I32.scalar):
        return ex.argmax_step(
            logits, vocab_size, max_out,
            cur_tok=I32[P1], pos_dev=I32[P1], out_tokens=I32[MO],
        )
    return _with_pdl_pin(f, key="model.pdl", default_on=(name in _PDL_MODEL_DECODE), pdl_override=pdl_override)


def _decode_gqa_split_prog(name, *, pdl_override=None):
    from sleek.dsl import F32, I32, ex
    R1, HQD, MS, HKVD, P1, HQS, HD, C2 = dims(R1=None, HQD=None, MS=None, HKVD=None, P1=None, HQS=None, HD=None, C2=2)

    @kernel(name=name)
    def f(
        q: BF16[R1, HQD], k_cache: BF16[MS, HKVD], v_cache: BF16[MS, HKVD], pos_dev: I32[P1],
        h_q: I32.scalar, h_kv: I32.scalar, head_dim: I32.scalar, n_splits: I32.scalar, scale: F32.scalar,
    ):
        return ex.decode_gqa_split(
            q, k_cache, v_cache, pos_dev, h_q, h_kv, head_dim, n_splits, scale,
            part_o=F32[HQS, HD], part_ml=F32[HQS, C2],
        )
    return _with_pdl_pin(f, key="attn.pdl", default_on=(name in _PDL_ATTN_DECODE), pdl_override=pdl_override)


def _decode_gqa_merge_prog(name, *, pdl_override=None):
    from sleek.dsl import F32, I32, ex
    HQS, HD, C2, R1, HQD = dims(HQS=None, HD=None, C2=2, R1=None, HQD=None)

    @kernel(name=name)
    def f(part_o: F32[HQS, HD], part_ml: F32[HQS, C2], h_q: I32.scalar, head_dim: I32.scalar, n_splits: I32.scalar):
        return ex.decode_gqa_merge(part_o, part_ml, h_q, head_dim, n_splits, o=BF16[R1, HQD])
    return _with_pdl_pin(f, key="attn.pdl", default_on=(name in _PDL_ATTN_DECODE), pdl_override=pdl_override)


def _lowp_attn_prog(name, op_name):
    from sleek.dsl import lowp_attention_program
    return lowp_attention_program(name, op_name)


PROGRAMS["attn_decode_gqa_split"] = lambda: _decode_gqa_split_prog("attn_decode_gqa_split")
PROGRAMS["attn_decode_gqa_split_nopdl"] = lambda: _decode_gqa_split_prog("attn_decode_gqa_split_nopdl", pdl_override=False)
PROGRAMS["attn_decode_gqa_merge"] = lambda: _decode_gqa_merge_prog("attn_decode_gqa_merge")
PROGRAMS["attn_decode_gqa_merge_nopdl"] = lambda: _decode_gqa_merge_prog("attn_decode_gqa_merge_nopdl", pdl_override=False)
PROGRAMS["attn_lowp_fwd"] = lambda: _lowp_attn_prog("attn_lowp_fwd", "lowp_fwd")
PROGRAMS["attn_lowp_dq"] = lambda: _lowp_attn_prog("attn_lowp_dq", "lowp_dq")
PROGRAMS["attn_lowp_dkdv"] = lambda: _lowp_attn_prog("attn_lowp_dkdv", "lowp_dkdv")

PROGRAMS["embed_gather_bf16"] = lambda: _embed_gather_bf16_prog("embed_gather_bf16")
PROGRAMS["embed_gather_bf16_nopdl"] = lambda: _embed_gather_bf16_prog("embed_gather_bf16_nopdl", pdl_override=False)
PROGRAMS["rms_norm_bf16"] = lambda: _rms_norm_bf16_prog("rms_norm_bf16")
PROGRAMS["rope_kv_write_bf16"] = lambda: _rope_kv_write_bf16_prog("rope_kv_write_bf16")
PROGRAMS["rope_kv_write_bf16_nopdl"] = lambda: _rope_kv_write_bf16_prog("rope_kv_write_bf16_nopdl", pdl_override=False)
PROGRAMS["swiglu_bf16"] = lambda: _swiglu_bf16_prog("swiglu_bf16")
PROGRAMS["residual_add_bf16"] = lambda: _residual_add_bf16_prog("residual_add_bf16")
PROGRAMS["bf16_gemv"] = lambda: _bf16_gemv_prog("bf16_gemv")
PROGRAMS["rms_gemv_bf16"] = lambda: _rms_gemv_bf16_prog("rms_gemv_bf16")
PROGRAMS["rms_gemv_bf16_nopdl"] = lambda: _rms_gemv_bf16_prog("rms_gemv_bf16_nopdl", pdl_override=False)
PROGRAMS["rms_swiglu_gemv_bf16"] = lambda: _rms_swiglu_gemv_bf16_prog("rms_swiglu_gemv_bf16")
PROGRAMS["rms_swiglu_gemv_bf16_nopdl"] = lambda: _rms_swiglu_gemv_bf16_prog("rms_swiglu_gemv_bf16_nopdl", pdl_override=False)
PROGRAMS["gemv_residual_bf16"] = lambda: _gemv_residual_bf16_prog("gemv_residual_bf16")
PROGRAMS["gemv_residual_bf16_nopdl"] = lambda: _gemv_residual_bf16_prog("gemv_residual_bf16_nopdl", pdl_override=False)
PROGRAMS["argmax_step_bf16"] = lambda: _argmax_step_bf16_prog("argmax_step_bf16")
PROGRAMS["argmax_step_bf16_nopdl"] = lambda: _argmax_step_bf16_prog("argmax_step_bf16_nopdl", pdl_override=False)


# ---- SM100/SM103 5-MMA KV-outer tcgen05 causal GQA attention backward (v2, 1-CTA D=64 & 2-CTA D=128)
# Exposed in ATTN_BWD_PROGRAMS (standalone Plan descriptors; B200 Schema-3 records stamped in baselines/sm_100f/).
def _attn_bwd_tc_gqa_spec(
    name: str,
    *,
    head_dim: int,
    nondet_dq: bool = False,
    cta_group: int | None = None,
    target: str = "sm_100f",
):
    """Build a standalone plan descriptor for ``attn_bwd_tc_gqa_{d64,d128}[_nondet]``."""
    from sleek.dsl._core.plan.attn_bwd import plan_attn_bwd
    from sleek.dsl._core.ws.tcgen05_attn_bwd import ATTN_BWD_NONDET_CONTRACT

    contracts = (ATTN_BWD_NONDET_CONTRACT,) if nondet_dq else ()
    return plan_attn_bwd(
        head_dim,
        target=target,
        cta_group=cta_group,
        nondet_dq=nondet_dq,
        contracts=contracts,
        name=name,
    )


ATTN_BWD_PROGRAMS = {
    "attn_bwd_tc_gqa_d64": lambda: _attn_bwd_tc_gqa_spec("attn_bwd_tc_gqa_d64", head_dim=64, nondet_dq=False, cta_group=1),
    "attn_bwd_tc_gqa_d128": lambda: _attn_bwd_tc_gqa_spec("attn_bwd_tc_gqa_d128", head_dim=128, nondet_dq=False, cta_group=2),
    "attn_bwd_tc_gqa_d64_nondet": lambda: _attn_bwd_tc_gqa_spec("attn_bwd_tc_gqa_d64_nondet", head_dim=64, nondet_dq=True, cta_group=1),
    "attn_bwd_tc_gqa_d128_nondet": lambda: _attn_bwd_tc_gqa_spec("attn_bwd_tc_gqa_d128_nondet", head_dim=128, nondet_dq=True, cta_group=2),
}


# ---- First-class declarative BF16 GEMV catalog (importable by sleek.models.layers / tests)
def bf16_gemv_program(
    name: str,
    *,
    b_tile: int = 1,
    epilogue: str = "none",
    has_bias: bool = False,
    warps_per_row: int = 1,
    lanes_per_row: int = 32,
    pdl: bool = True,
    target: str = "sm_120a",
):
    """Build a declarative ``@kernel`` BF16 small-batch GEMV (``none``/``relu2``/``row_mul``/``res_add`` + optional bias)."""
    M, N, K = dims(M=None, N=None, K=None)
    pins = [(
        {
            "schedule": "gemv",
            "gemv.b_tile": int(b_tile),
            "gemv.warps_per_row": int(warps_per_row),
            "gemv.lanes_per_row": int(lanes_per_row),
            "gemv.pdl": bool(pdl),
        },
        "declarative BF16 GEMV schedule",
    )]
    if epilogue == "none" and not has_bias:
        @kernel(name=name, target=target, pins=pins)
        def _f(x: BF16[M, K], w: BF16[N, K]):
            return {"y": BF16(x @ w.T)}
        return _f
    if epilogue == "none" and has_bias:
        @kernel(name=name, target=target, pins=pins)
        def _f(x: BF16[M, K], w: BF16[N, K], bias: BF16[N]):
            return {"y": BF16((x @ w.T) + f32(bias))}
        return _f
    if epilogue == "relu2" and not has_bias:
        @kernel(name=name, target=target, pins=pins)
        def _f(x: BF16[M, K], w: BF16[N, K]):
            return {"y": BF16(relu2(x @ w.T))}
        return _f
    if epilogue == "relu2" and has_bias:
        @kernel(name=name, target=target, pins=pins)
        def _f(x: BF16[M, K], w: BF16[N, K], bias: BF16[N]):
            return {"y": BF16(relu2((x @ w.T) + f32(bias)))}
        return _f
    if epilogue == "row_mul" and not has_bias:
        @kernel(name=name, target=target, pins=pins)
        def _f(x: BF16[M, K], w: BF16[N, K], scale: BF16[N]):
            return {"y": BF16((x @ w.T) * f32(scale))}
        return _f
    if epilogue == "row_mul" and has_bias:
        @kernel(name=name, target=target, pins=pins)
        def _f(x: BF16[M, K], w: BF16[N, K], bias: BF16[N], scale: BF16[N]):
            return {"y": BF16(((x @ w.T) + f32(bias)) * f32(scale))}
        return _f
    if epilogue == "res_add" and not has_bias:
        @kernel(name=name, target=target, pins=pins)
        def _f(x: BF16[M, K], w: BF16[N, K], res: BF16[M, N]):
            return {"y": BF16((x @ w.T) + f32(res))}
        return _f
    if epilogue == "res_add" and has_bias:
        @kernel(name=name, target=target, pins=pins)
        def _f(x: BF16[M, K], w: BF16[N, K], bias: BF16[N], res: BF16[M, N]):
            return {"y": BF16(((x @ w.T) + f32(bias)) + f32(res))}
        return _f
    raise ValueError(f"unsupported GEMV epilogue {epilogue!r}")


GEMV_PROGRAMS = {
    f"bf16_gemv_bt{bt}" + ("" if epi == "none" else f"_{epi}") + ("_bias" if hb else ""): (
        lambda _bt=bt, _epi=epi, _hb=hb: bf16_gemv_program(
            f"bf16_gemv_bt{_bt}" + ("" if _epi == "none" else f"_{_epi}") + ("_bias" if _hb else ""),
            b_tile=_bt, epilogue=_epi, has_bias=_hb,
        )
    )
    for bt in (1, 4, 8)
    for epi in ("none", "relu2", "row_mul", "res_add")
    for hb in (False, True)
}

