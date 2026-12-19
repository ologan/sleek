# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""``attention`` family: causal GQA prefill and split-KV CUDA-Graph decode attention (``D <= 128``).

Pure Python (no ``cutlass`` / ``numpy`` / ``torch`` imports)."""

from __future__ import annotations

from ...lfam.attention_lowp import LOWP_SPECS
from ...softmax_order import SoftmaxOrder
from .common import _args, _params, _slot_map
from .registry import FamilySpec, register
from ...plan.family_plans import _extents_attention
from ...lfam.attention import ATTENTION_DECL

def _example_ext_attention(prog, plan):
    from ...graph.program import opaque_lowp_spec
    if opaque_lowp_spec(prog) is not None:
        return '{"R": rows, "C": cols, "R1": 1, "P1": 1, "HQD": 576, "HKVD": 192, "HQ": 9, "TKV": 64, "MS": 128, "HQS": 72, "HD": 256, "HD3": 768, "BT": 128, "BH": 8, "T": 64, "H2": 8, "D32": 32, "SFR": 1024, "SFC": 1024, "OSC": 1024, "K1": 1, "C2": 2}'
    return '{"R": rows, "C": cols, "R1": 1, "P1": 1, "HQD": 576, "HKVD": 192, "HQ": 9, "TKV": 64, "MS": 128, "HQS": 72, "HD": 64, "C2": 2}'
def emit_attention(w, prog, plan, tensors, scalars):
    from ...graph.program import opaque_lowp_spec
    op = plan["attn.op"]
    if op == "bwd_tc_gqa":
        from ..sm10x.attn_bwd import emit_tcgen05_attn_bwd
        emit_tcgen05_attn_bwd(
            w, prog, plan, _params(tensors, scalars), _args(tensors, scalars),
            allow_racy=False,
        )
        return
    _sm = _slot_map(prog, plan)
    def _s(canon: str) -> str:
        return _sm.get(canon, canon)
    q_n, k_n, v_n, o_n, lse_n = _s("q"), _s("k"), _s("v"), _s("o"), _s("lse")
    qo_n, win_n, sc_n = _s("q_offset"), _s("window"), _s("scale")
    lowp_spec = opaque_lowp_spec(prog)
    if lowp_spec is not None:
        if str(plan.get("mma_op", "")).startswith("tcgen05."):
            from ..sm10x.attn_lowp import emit_tcgen05_attn_lowp
            emit_tcgen05_attn_lowp(
                w, prog, plan, _params(tensors, scalars), _args(tensors, scalars),
                spec=lowp_spec,
            )
            return
        from ..sm12x.attn_lowp import emit_lowp_hosted
        emit_lowp_hosted(w, op, _params(tensors, scalars), _args(tensors, scalars), spec=lowp_spec)
        return
    if op == "prefill_tc":
        if str(plan.get("mma_op", "")).startswith("tcgen05."):
            from ..sm10x.attn import emit_tcgen05_attn
            emit_tcgen05_attn(
                w, prog, plan, _params(tensors, scalars), _args(tensors, scalars),
                allow_racy=False, diag_mode=str(plan.get("attn.diag_mode", "")),
            )
            return
        from ..sm12x.attn import emit_sm12x_attn
        emit_sm12x_attn(w, prog, plan, op, tensors, scalars, _sm)
        return
    from ..sm12x.attn import emit_sm12x_attn
    emit_sm12x_attn(w, prog, plan, op, tensors, scalars, _sm)
def _explain_flow_attention(plan) -> str:
    op = plan["attn.op"]
    if op == "prefill_gqa":
        return "scalar warp-per-(row, head) causal GQA online-softmax prefill (no tensor cores, no shared memory, no LSE/window, D<=128)"
    if op == "bwd_tc_gqa":
        mode = str(plan.get("attn.bwd_dq_mode", "deterministic"))
        cg = int(plan.get("tcgen05.bwd_cta_group", 1))
        return (
            f"SM100/SM103 {cg}-CTA 5-MMA KV-outer tcgen05 causal GQA attention backward "
            f"(16w setmaxnreg, D={plan.get('attn.head_dim', 128)}, dQ={mode})"
        )
    if op == "prefill_tc":
        d_val = plan["attn.head_dim"]
        br, bc, _ = plan["attn.tile_qkv"]
        so = SoftmaxOrder.from_dict(plan["attn.softmax_order"])
        if str(plan.get("mma_op", "")).startswith("tcgen05."):
            return (
                f"Tensor-Core tcgen05 ({br}x{bc}x{d_val}) causal GQA prefill FlashAttention: "
                f"3-D TMA Q/K/V + TMEM S/P/O (P OperandSource.TMEM), single-thread online exp2 softmax "
                f"({so.canonical_text()}) with LSE output; sliding window W attends W keys "
                f"including query's own position (FlashAttention left = W - 1; window == 0 means full causal)"
            )
        return (
            f"Tensor-Core warp-MMA ({br}x{bc}x{d_val}) causal GQA prefill FlashAttention: "
            f"swizzled SMEM Q/K/V (cp.async 128-bit), ldmatrix + BF16->FP32 MMA, "
            f"online exp2 softmax ({so.canonical_text()}) with LSE output; sliding window W attends W keys "
            f"including query's own position (FlashAttention left = W - 1; window == 0 means full causal)"
        )
    if op not in ("prefill_gqa", "prefill_tc", "decode_gqa_split", "decode_gqa_merge"):
        desc = LOWP_SPECS[op]["desc"] if op in LOWP_SPECS else "general D=64 low-precision attention"
        if str(plan.get("mma_op", "")).startswith("tcgen05."):
            br, bc, bd = plan["attn.tile_qkv"]
            tmem_cols = plan.get("tcgen05.tmem_cols", 256)
            kv_st = plan.get("tcgen05.kv_stages", 2)
            return (
                f"Tensor-Core tcgen05 ({br}x{bc}x{bd}, {tmem_cols} TMEM cols, {kv_st} KV stages) "
                f"low-precision MHA ({op}): {desc}. "
                f"1-CTA FP16->FP32 UMMA with Swizzle(3,4,3) zero-transpose SMEM and single-thread-per-row TMEM epilogue; "
                f"supports document bounds [B,T,2] and/or sliding window with tile skipping"
            )
        return (
            f"Tensor-Core warp-MMA (64x64x64) low-precision MHA ({op}): {desc}. "
            f"Semantics vs prefill_tc_gqa: MHA D=64 with FP16 operands and FP16-acc MMA promoted per 64-tile to FP32; "
            f"supports document bounds [B,T,2] (k >= bounds[b,q,0]) and/or window (k >= q - window + 1, "
            f"same inclusive W-key window, left = W - 1; window == 0 uses bounds/full causal only) with tile skipping"
        )
    return f"scalar warp-per-(split/head) causal GQA decode attention ({op}), FP32 online softmax, D<=128"
def _explain_launch_attention(plan) -> str:
    if plan["attn.op"] == "prefill_tc":
        if str(plan.get("mma_op", "")).startswith("tcgen05."):
            return ", 192 threads (6 warps: 4 softmax + 1 MMA/TMEM + 1 TMA) per CTA"
        return ", 128 threads (4 warps, 4x1x1 MMA) per CTA"
    if plan["attn.op"] not in ("prefill_gqa", "prefill_tc", "decode_gqa_split", "decode_gqa_merge"):
        if str(plan.get("mma_op", "")).startswith("tcgen05."):
            return ", 288 threads (9 warps: 4 epilogue + 1 MMA/TMEM + 4 async loader) per CTA"
        return ", 128 threads (4 warps, 4x1x1 MMA) per CTA"
    return ", 32 threads (1 warp) per CTA"
ATTENTION_SPEC = register(FamilySpec(
    decl=ATTENTION_DECL,
    emit_fn=emit_attention,
    explain_flow_fn=_explain_flow_attention,
    explain_launch_fn=_explain_launch_attention,
    verify_shapes_fn=lambda prog, plan: ((16, 64), (32, 128)),
    example_ext_fn=_example_ext_attention,
    describe_fn=lambda prog, plan, site=None: f"causal GQA attention oracle ({plan['attn.op']}): float64 softmax parity",
))
