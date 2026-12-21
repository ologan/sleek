# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Tests for sleek.compile, BlockMask/FlexAttention parity, skeleton emitter, and sleek audit."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from sleek.__main__ import main as cli_main
from sleek._hosted_launch import _dtype_itemsize, _dtype_name, _is_foreign_cuda_tensor
from sleek.dsl._core.score_mod import (
    trace_mask_mod,
    trace_score_mod,
)
from sleek.dsl._oracle.model_oracles import eval_cond_numpy
from sleek.dsl.attention import (
    AttentionVariant,
    BlockMask,
    causal_block_mask,
    create_block_mask,
    document_block_mask,
    prefix_lm_block_mask,
    sliding_window_block_mask,
    strided_block_mask,
)
from sleek.dsl.inspect import inspect_artifact
from sleek.dsl.schedule import (
    RoleSchedule,
    SchedStep,
    Tcgen05Channel,
    Tcgen05Role,
    Tcgen05Spec,
    auto_attention_bwd_schedule,
    auto_attention_schedule,
    auto_gemm_schedule,
    emit_schedule_skeleton,
)


# --------------------------------------------------------------------------- Section: Duck Typing & Core API
class _FakeCudaTensor:
    is_cuda = True

    def __init__(self, shape=(4, 4), dtype_str="torch.bfloat16", itemsize=2):
        self.shape = shape
        self.dtype = dtype_str
        self._itemsize = itemsize
        self._strides = (shape[1], 1)

    def stride(self):
        return self._strides

    def data_ptr(self):
        return 0x10000

    def element_size(self):
        return self._itemsize


def test_foreign_cuda_tensor_duck_typing():
    ft = _FakeCudaTensor(dtype_str="torch.bfloat16", itemsize=2)
    assert _dtype_name(ft.dtype) == "bfloat16"
    assert _dtype_itemsize(ft) == 2
    assert _is_foreign_cuda_tensor(ft) is True

    ft_f32 = _FakeCudaTensor(dtype_str="torch.float32", itemsize=4)
    assert _dtype_name(ft_f32.dtype) == "float32"
    assert _dtype_itemsize(ft_f32) == 4


def test_sleek_compile_export():
    import sleek

    assert callable(sleek.compile)
    assert hasattr(AttentionVariant, "compile")


# --------------------------------------------------------------------------- Section: BlockMask, mask_mod, Oracles
def _assert_q_sem_ranks_invariant(bm: BlockMask) -> None:
    """Every active (b, h, qb) across all kb receives exact contiguous ranks 0..deg(qb)-1."""
    B, H, n_kv = bm.q_num_blocks.shape
    for b in range(B):
        for h in range(H):
            seen: dict[int, list[int]] = {}
            for kb in range(n_kv):
                cnt = int(bm.q_num_blocks[b, h, kb])
                for step in range(cnt):
                    qb = int(bm.q_indices[b, h, kb, step]) & 0x7FFFFFFF
                    rk = int(bm.q_sem_ranks[b, h, kb, step])
                    seen.setdefault(qb, []).append(rk)
            for qb, ranks in seen.items():
                assert ranks == list(range(len(ranks))), f"b={b} h={h} qb={qb}: bad ranks {ranks}"


def test_block_mask_constructors_and_sem_ranks():
    T = 512
    bm_c = causal_block_mask(T, batch=2, heads=1, q_block_size=128, kv_block_size=128)
    assert bm_c.kv_num_blocks.shape == (2, 1, 4)
    assert 0.0 < bm_c.sparsity < 0.5
    assert bm_c.full_fraction > 0.0
    _assert_q_sem_ranks_invariant(bm_c)

    bm_w = sliding_window_block_mask(128, T, batch=1, heads=1, q_block_size=64, kv_block_size=64)
    assert bm_w.sparsity > 0.5
    _assert_q_sem_ranks_invariant(bm_w)

    bm_p = prefix_lm_block_mask(128, T, batch=1, heads=1, q_block_size=64, kv_block_size=64)
    assert bm_p.full_fraction > 0.0
    _assert_q_sem_ranks_invariant(bm_p)

    # Unaligned document boundaries
    cu = [0, 53, 197, 341, 512]
    bm_d = document_block_mask(cu, T, batch=2, heads=1, q_block_size=64, kv_block_size=64)
    assert bm_d.sparsity > 0.5
    _assert_q_sem_ranks_invariant(bm_d)

    # Adapt to SM10x 2-CTA forward (512 x 128) and 2-CTA backward (128 x 256)
    bm_f = bm_d.adapt(256, 128)
    assert bm_f.q_block_size == 256 and bm_f.kv_block_size == 128
    _assert_q_sem_ranks_invariant(bm_f)

    bm_b2 = bm_d.adapt(128, 256, h_kv=2)
    assert bm_b2.q_block_size == 128 and bm_b2.kv_block_size == 256
    _assert_q_sem_ranks_invariant(bm_b2)

    bm_s = strided_block_mask(T, stride=4, causal=True, batch=1, heads=1, q_block_size=64, kv_block_size=64)
    assert bm_s.sparsity >= 0.70
    _assert_q_sem_ranks_invariant(bm_s)

    # Lossless refinement of strided_block_mask(256, 256) -> fwd (256, 128) & bwd (128, 256)
    bm_s256 = strided_block_mask(1024, stride=4, causal=True, batch=1, heads=1, q_block_size=256, kv_block_size=256)
    dense_ref = bm_s256.materialize_dense_mask()
    assert np.array_equal(bm_s256.adapt(256, 128).materialize_dense_mask(), dense_ref)
    assert np.array_equal(bm_s256.adapt(128, 256).materialize_dense_mask(), dense_ref)

    # Custom predicate via create_block_mask
    bm_custom = create_block_mask(
        lambda b, h, q, k: (k <= q) & ((q - k) < 192),
        B=1, H=1, Q_LEN=256, KV_LEN=256,
        q_block_size=64, kv_block_size=64,
    )
    _assert_q_sem_ranks_invariant(bm_custom)


def test_symbolic_mask_mod_and_head_bias_tracing():
    cond = trace_mask_mod(lambda q, k, h, h_q: (k <= q) | (k < 64))
    q_idx = np.arange(128, dtype=np.int32)[:, None]
    k_idx = np.arange(128, dtype=np.int32)[None, :]
    m = eval_cond_numpy(cond, q_pos=q_idx, k_pos=k_idx, head=0, h_q=4)
    expected = (k_idx <= q_idx) | (k_idx < 64)
    assert np.array_equal(m, expected)

    cond_inv = trace_mask_mod(lambda q, k, h, h_q: (~(k > q)) & (k >= 0))
    m_inv = eval_cond_numpy(cond_inv, q_pos=q_idx, k_pos=k_idx, head=0, h_q=4)
    assert np.array_equal(m_inv, k_idx <= q_idx)

    # 6-argument score_mod using head_bias
    sm_expr = trace_score_mod(lambda s, q, k, h, h_q, hb: s + hb * 0.5)
    assert sm_expr is not None


def test_flex_attention_4d_oracles_fwd_and_bwd():
    rng = np.random.default_rng(48)
    B, Hq, Hkv, T, D = 2, 4, 2, 128, 64
    q = rng.normal(0.0, 0.25, size=(B, Hq, T, D)).astype(np.float32)
    k = rng.normal(0.0, 0.25, size=(B, Hkv, T, D)).astype(np.float32)
    v = rng.normal(0.0, 0.25, size=(B, Hkv, T, D)).astype(np.float32)
    do = rng.normal(0.0, 0.25, size=(B, Hq, T, D)).astype(np.float32)

    # 1. Unaligned document packed causal: verify ZERO cross-document leakage!
    cu = [0, 37, 89, 128]
    doc_row = np.zeros((T,), dtype=np.int32)
    doc_row[37:89] = 1
    doc_row[89:128] = 2
    doc_id = np.broadcast_to(doc_row[None, :], (B, T)).copy()
    bm_doc = document_block_mask(cu, T, batch=B, heads=1, q_block_size=64, kv_block_size=64)
    v_doc = AttentionVariant(name="doc_test", head_dim=D, causal=True, batched=True, block_mask=True, doc_mask=True)
    o1, lse1 = v_doc.oracle(q, k, v, block_mask=bm_doc, doc_id=doc_id)
    # Perturb doc 0's K/V wildly; doc 1 and doc 2 outputs MUST remain bit-identical!
    k2, v2 = k.copy(), v.copy()
    k2[:, :, :37, :] += 50.0
    v2[:, :, :37, :] -= 50.0
    o2, lse2 = v_doc.oracle(q, k2, v2, block_mask=bm_doc, doc_id=doc_id)
    assert np.array_equal(o1[:, :, 37:, :], o2[:, :, 37:, :])
    assert np.array_equal(lse1[:, :, 37:], lse2[:, :, 37:])

    # Backward oracle finite & expected shapes
    dq, dk, dv, delta = v_doc.backward_oracle(q, k, v, do, block_mask=bm_doc, doc_id=doc_id)
    assert dq.shape == q.shape and dk.shape == k.shape and dv.shape == v.shape and delta.shape == (B, Hq, T)
    assert np.all(np.isfinite(dq)) and np.all(np.isfinite(dk)) and np.all(np.isfinite(dv))

    # 2. Prefix-LM + softcap + mask_mod
    bm_pre = prefix_lm_block_mask(32, T, batch=B, heads=1, q_block_size=64, kv_block_size=64)
    v_pre = AttentionVariant(
        name="prefix_test", head_dim=D, causal=False, softcap=50.0, batched=True, block_mask=True,
        mask_mod=lambda q_pos, k_pos, h, h_q: (k_pos <= q_pos) | (k_pos < 32),
    )
    o_p, lse_p = v_pre.oracle(q, k, v, block_mask=bm_pre)
    assert np.all(np.isfinite(o_p)) and np.all(np.isfinite(lse_p))

    # 3. Captured head_bias
    hb = np.array([-0.5, 0.0, 0.25, 0.75], dtype=np.float32)
    v_hb = AttentionVariant(
        name="hb_test", head_dim=D, causal=True, batched=True, head_bias=True,
        score_mod=lambda s, q_pos, k_pos, h, h_q, head_bias: s + head_bias,
    )
    dq_hb, dk_hb, dv_hb, delta_hb = v_hb.backward_oracle(q, k, v, do, head_bias=hb)
    assert np.all(np.isfinite(dq_hb)) and np.all(np.isfinite(dk_hb)) and np.all(np.isfinite(dv_hb))


def test_zero_lock_drift_on_legacy_3d_attention():
    from sleek.dsl._core.catalog import load_catalog
    from sleek.dsl._core.plan.core import make_plan

    cat = load_catalog()
    for name, tgt in [("attn_prefill_tc_gqa_d128", "sm_120a"), ("attn_prefill_tc_gqa_b128_d128", "sm_100f")]:
        prog = cat.program(name)
        prog.target = tgt
        p = make_plan(prog)
        # New FlexAttention bits fields MUST be omitted when unpinned/False
        for k in ("attn.batched_4d", "attn.block_mask", "attn.mask_mod", "attn.doc_mask", "attn.head_bias"):
            assert k not in p.lock_dict(), f"Unexpected FlexAttention key {k!r} leaked into legacy 3-D plan!"


# --------------------------------------------------------------------------- Section: Skeleton Emitter & sleek audit
def test_tcgen05_emit_skeleton_and_refusal():
    spec_gemm = auto_gemm_schedule("skel_gemm", target="sm_100f")
    src_gemm = spec_gemm.emit_skeleton()
    assert "@cute.kernel" in src_gemm and "TmemAllocator" in src_gemm and "launch_skel_gemm" in src_gemm
    compile(src_gemm, "<skel_gemm>", "exec")

    spec_attn = auto_attention_schedule("skel_attn", target="sm_100f", head_dim=128)
    src_attn = emit_schedule_skeleton(spec_attn)
    assert "@cute.kernel" in src_attn and "SharedStorage" in src_attn and "TMEM_" in src_attn
    compile(src_attn, "<skel_attn>", "exec")

    spec_bwd = auto_attention_bwd_schedule("skel_bwd", target="sm_100f", head_dim=128)
    src_bwd = spec_bwd.emit_skeleton()
    assert "@cute.kernel" in src_bwd and "TmemAllocator" in src_bwd
    compile(src_bwd, "<skel_bwd>", "exec")

    spec_sm120 = auto_attention_schedule("skel_sm120", target="sm_120a", head_dim=128)
    src_sm120 = spec_sm120.emit_skeleton()
    assert "@cute.kernel" in src_sm120 and "TmemAllocator" not in src_sm120
    compile(src_sm120, "<skel_sm120>", "exec")

    # Broken/deadlocking spec MUST be refused before emitting code!
    bad_spec = Tcgen05Spec(
        name="bad_deadlock",
        roles=(
            Tcgen05Role("prod", "load", warps=1, regs=0, warp_offset=0),
            Tcgen05Role("cons", "mma", warps=1, regs=0, warp_offset=1),
        ),
        tmem_residents=(),
        channels=(
            Tcgen05Channel("a", "threads_to_threads", "prod", ("cons",), stages=1, scope="cta"),
            Tcgen05Channel("b", "threads_to_threads", "cons", ("prod",), stages=1, scope="cta"),
        ),
        named_barriers=(),
        schedules=(
            RoleSchedule("prod", per_k=(SchedStep("wait", "b"), SchedStep("commit", "a"))),
            RoleSchedule("cons", per_k=(SchedStep("wait", "a"), SchedStep("commit", "b"))),
        ),
        smem_bytes=4096,
        smem_cap=232448,
        tmem_cols=0,
        cta_group=1,
        target="sm_100f",
    )
    from sleek.dsl._core.base import EmitError

    with pytest.raises((EmitError, ValueError, RuntimeError)):
        bad_spec.emit_skeleton()


_VALID_FENCED_PTX = """\
.version 8.7
.target sm_100f
.address_size 64

.visible .entry valid_fenced_kernel(.param .u64 p0)
{
    .reg .b32 %r<8>;
    .reg .b64 %rd<4>;
    ld.param.u64 %rd1, [p0];
    tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%r1], 128;
    tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;
    tcgen05.ld.sync.aligned.32x32b.x1.b32 {%r2}, [%r1];
    tcgen05.wait::ld.sync.aligned;
    tcgen05.dealloc.cta_group::1.sync.aligned.b32 %r1, 128;
    ret;
}
"""

_UNFENCED_RACY_PTX = """\
.version 8.7
.target sm_100f
.address_size 64

.visible .entry unfenced_racy_kernel(.param .u64 p0)
{
    .reg .b32 %r<8>;
    .reg .b64 %rd<4>;
    ld.param.u64 %rd1, [p0];
    tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%r1], 128;
    tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;
    tcgen05.ld.sync.aligned.32x32b.x1.b32 {%r2}, [%r1];
    tcgen05.dealloc.cta_group::1.sync.aligned.b32 %r1, 128;
    ret;
}
"""


def test_sleek_audit_cli_on_raw_ptx(tmp_path: Path, capsys):
    ok_ptx = tmp_path / "ok.ptx"
    ok_ptx.write_text(_VALID_FENCED_PTX, encoding="utf-8")
    rep_ok = inspect_artifact(ok_ptx)
    assert rep_ok.fence_lint == "pass"
    assert rep_ok.preflight_ok is True

    rc_ok = cli_main(["audit", str(ok_ptx), "--json"])
    assert rc_ok == 0
    out_ok = json.loads(capsys.readouterr().out)
    assert out_ok["audit"]["preflight_ok"] is True
    assert out_ok["audit"]["fence_lint"] == "pass"

    bad_ptx = tmp_path / "racy.ptx"
    bad_ptx.write_text(_UNFENCED_RACY_PTX, encoding="utf-8")
    rep_bad = inspect_artifact(bad_ptx)
    assert rep_bad.fence_lint == "fail"
    assert rep_bad.preflight_ok is False

    rc_bad = cli_main(["audit", str(bad_ptx), "--json"])
    assert rc_bad == 1
    out_bad = json.loads(capsys.readouterr().out)
    assert out_bad["audit"]["preflight_ok"] is False
    assert out_bad["audit"]["fence_lint"] == "fail"


# --------------------------------------------------------------------------- Compile-time Preflight (0 B stack + fence_lint)
@pytest.mark.compile
@pytest.mark.parametrize("target", ["sm_120a", "sm_100f", "sm_103f"])
def test_flex_attention_cpu_aot_preflight(target: str, tmp_path: Path):
    from sleek.remote.aot_cache import compile_program_aot

    variants = [
        AttentionVariant(name="r48_c_dense4d", head_dim=128, causal=True, batched=True),
        AttentionVariant(name="r48_c_docbm", head_dim=128, causal=True, batched=True, block_mask=True, doc_mask=True),
        AttentionVariant(
            name="r48_c_prefix", head_dim=128, causal=False, softcap=50.0, batched=True, block_mask=True,
            mask_mod=lambda q, k, h, h_q: (k <= q) | (k < 64),
        ),
        AttentionVariant(
            name="r48_c_hbias", head_dim=128, causal=True, batched=True, head_bias=True,
            score_mod=lambda s, q, k, h, h_q, hb: s + hb,
        ),
    ]
    for var in variants:
        art = compile_program_aot(var.program(target=target), target=target, cache_dir=tmp_path)
        rep = inspect_artifact(art, max_stack_bytes=0)
        assert rep.preflight_ok, f"{var.name}@{target} failed preflight: {rep.errors}"
        assert rep.stack_bytes == 0, f"{var.name}@{target} spilled {rep.stack_bytes} B"
        assert rep.fence_lint == "pass", f"{var.name}@{target} fence_lint={rep.fence_lint}"


@pytest.mark.compile
def test_flex_attention_bwd_cpu_aot_preflight(tmp_path: Path):
    from sleek.remote.attn_bwd import compile_attention_bwd_aot, preflight_attention_bwd

    for var in [
        AttentionVariant(name="r48_cb_docbm", head_dim=128, causal=True, batched=True, block_mask=True, doc_mask=True),
        AttentionVariant(
            name="r48_cb_prefix", head_dim=128, causal=False, softcap=50.0, batched=True, block_mask=True,
            mask_mod=lambda q, k, h, h_q: (k <= q) | (k < 64),
        ),
        AttentionVariant(
            name="r48_cb_hbias", head_dim=128, causal=True, batched=True, head_bias=True,
            score_mod=lambda s, q, k, h, h_q, hb: s + hb,
        ),
    ]:
        art = compile_attention_bwd_aot(var, target="sm_100f", from_thd=False, cache_dir=tmp_path)
        rep = preflight_attention_bwd(art, allow_spill=False)
        assert rep.ok, f"{var.name} bwd failed: {rep}"
        assert art.stack_bytes == 0
        assert (art.lint or {}).get("lint") == "pass"


@pytest.mark.compile
def test_emitted_skeleton_compiles_zero_spill_on_sm100f(tmp_path: Path):
    """Compile emitted CuTe DSL skeletons for GEMM & Attention on CPU (sm_100f) and verify 0 B stack + fence_lint."""
    for name, spec in [
        ("skel_gemm", auto_gemm_schedule("skel_gemm", target="sm_100f")),
        ("skel_attn", auto_attention_schedule("skel_attn", target="sm_100f", head_dim=128)),
    ]:
        src = spec.emit_skeleton(include_host=True)
        py_path = tmp_path / f"{name}.py"
        py_path.write_text(src, encoding="utf-8")
        cubin_check = (
            "import importlib.util, os, sys; "
            "import cutlass, cutlass.cute as cute, cuda.bindings.driver as cuda; "
            f"spec = importlib.util.spec_from_file_location('m', {str(py_path)!r}); "
            "mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); "
            f"fn = getattr(mod, 'launch_{name}'); "
            "out = cute.runtime.make_fake_compact_tensor(cutlass.Float32, (16,), stride_order=(0,)); "
            "stream = cuda.CUstream(0); "
            f"c = cute.compile(fn, out, cutlass.Int32(4), stream, options='--keep-ptx --dump-dir {str(tmp_path)}');"
        )
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["CUTE_DSL_ARCH"] = "sm_100f"
        proc = subprocess.run([sys.executable, "-c", cubin_check], env=env, capture_output=True, text=True)
        assert proc.returncode == 0, f"cute.compile failed for {name}:\n{proc.stdout}\n{proc.stderr}"
        ptxs = sorted(tmp_path.glob(f"*{name}*.ptx"))
        assert ptxs, f"No PTX dumped for {name} in {list(tmp_path.iterdir())}"
        rep = inspect_artifact(ptxs[0], target="sm_100f", max_stack_bytes=0)
        assert rep.preflight_ok, f"Skeleton {name} audit failed: {rep.errors}"
        assert rep.fence_lint == "pass"
        if rep.stack_bytes is not None:
            assert rep.stack_bytes == 0


# --------------------------------------------------------------------------- Unified sleek.attention & score_bias
from _helpers import bf16_round_f32, has_cuda, has_torch, to_gpu_bf16  # noqa: E402

import sleek  # noqa: E402
import sleek.autograd as ag  # noqa: E402
from sleek.dsl._core.base import EmitError  # noqa: E402
from sleek.dsl._core.score_mod import (  # noqa: E402
    BATCH,
    K_POS,
    Q_POS,
    SCORE,
    format_score_cond,
    format_score_expr,
    tanh,
    where,
)
from sleek.dsl._oracle.model_oracles import (  # noqa: E402
    attention_prefill_oracle,
    attn_bwd_gqa_f64,
    resolve_score_bias_strides,
)


def _from_cuda_f32_r71(t: sleek.Tensor) -> np.ndarray:
    return t.cpu().to(sleek.float32).numpy()


# --------------------------------------------------------------------------- 1. Zero-footgun static guards
def test_r71_footgun_python_branching_refused():
    with pytest.raises(EmitError) as ei1:
        trace_score_mod(lambda score, b, h, q_idx, kv_idx: score if score > 0.0 else -score)
    assert ei1.value.code == "E-SCORE-MOD-BRANCH"

    with pytest.raises(EmitError) as ei2:
        trace_mask_mod(lambda b, h, q_idx, kv_idx: (kv_idx <= q_idx) and (q_idx < 64))
    assert ei2.value.code == "E-SCORE-MOD-BRANCH"

    with pytest.raises(EmitError) as ei3:
        trace_mask_mod(lambda b, h, q_idx, kv_idx: not (kv_idx <= q_idx))
    assert ei3.value.code == "E-SCORE-MOD-BRANCH"


def test_r71_footgun_causal_conflict_refused():
    q = np.zeros((1, 4, 64, 64), dtype=np.float32)
    k = np.zeros((1, 4, 64, 64), dtype=np.float32)
    v = np.zeros((1, 4, 64, 64), dtype=np.float32)
    bm = prefix_lm_block_mask(32, 64)

    with pytest.raises(EmitError) as ei1:
        sleek.attention(q, k, v, causal=True, mask_mod=lambda b, h, q_idx, kv_idx: kv_idx <= q_idx)
    assert ei1.value.code == "E-ATTN-CONFLICT"

    with pytest.raises(EmitError) as ei2:
        sleek.attention(q, k, v, causal=True, block_mask=bm)
    assert ei2.value.code == "E-ATTN-CONFLICT"

    with pytest.raises(EmitError) as ei3:
        ag.value_and_grad(
            lambda qv, kv, vv: ag.sum_all(ag.attention(qv, kv, vv, causal=True, block_mask=bm)),
            specs={"qv": ((1, 2, 16, 16), "float32"), "kv": ((1, 2, 16, 16), "float32"), "vv": ((1, 2, 16, 16), "float32")},
        )
    assert ei3.value.code == "E-ATTN-CONFLICT"


def test_r71_footgun_layout_validation():
    # Pass (B, T, H, D) with mismatched Hq % Hkv != 0 (T=128 vs Hkv=8) or bad head_dim=32
    q_bad_d = np.zeros((1, 4, 64, 32), dtype=np.float32)
    with pytest.raises(ValueError, match="head_dim=32"):
        sleek.attention(q_bad_d, q_bad_d, q_bad_d)

    q_bthd = np.zeros((2, 65, 8, 64), dtype=np.float32)
    k_bthd = np.zeros((2, 64, 2, 64), dtype=np.float32)
    with pytest.raises(ValueError, match="Hq=65"):
        sleek.attention(q_bthd, k_bthd, k_bthd)

    # Non-CUDA array with valid shape raises clear TypeError
    q_cpu = np.zeros((1, 4, 64, 64), dtype=np.float32)
    with pytest.raises(TypeError, match="CUDA tensors"):
        sleek.attention(q_cpu, q_cpu, q_cpu)


# --------------------------------------------------------------------------- 2. PyTorch & Sleek signatures + infix formatting
def test_r71_torch_and_sleek_signature_detection_and_format():
    # PyTorch FlexAttention signatures
    sm_torch = trace_score_mod(lambda score, b, h, q_idx, kv_idx: score + 0.05 * b - 0.1 * abs(q_idx - kv_idx))
    sm_expected = SCORE + 0.05 * BATCH - 0.1 * abs(Q_POS - K_POS)
    assert sm_torch == sm_expected
    assert "batch" in format_score_expr(sm_torch)

    mm_torch = trace_mask_mod(lambda b, h, q_idx, kv_idx: (kv_idx < 32) | (kv_idx <= q_idx))
    mm_sleek = trace_mask_mod(lambda q, k, h, h_q: (k < 32) | (k <= q))
    assert mm_torch == mm_sleek
    assert format_score_cond(mm_torch) == "(k_pos < 32.0) | (k_pos <= q_pos)"

    # Symbolic derivative formatting
    sm_nl = trace_score_mod(lambda score, b, h, q_idx, kv_idx: 10.0 * tanh(score / 10.0) + where(q_idx >= kv_idx, 0.0, -1.0))
    diff_s = format_score_expr(sm_nl.diff_score())
    assert "tanh" in diff_s


# --------------------------------------------------------------------------- 3. score_bias broadcast strides + oracles + empty rows
def test_r71_score_bias_strides_and_empty_row_oracles():
    assert resolve_score_bias_strides((64, 64), B=2, Hq=4, T=64, TKV=64) == (1, 0, 0, 64)
    assert resolve_score_bias_strides((4, 64, 64), B=2, Hq=4, T=64, TKV=64) == (1, 0, 4096, 64)
    assert resolve_score_bias_strides((2, 4, 64, 64), B=2, Hq=4, T=64, TKV=64) == (1, 16384, 4096, 64)
    # 5-D triangle_attention (B_outer=2, 1, H=4, Q=64, K=64) folded over B = B_outer * N = 2 * 3 = 6
    assert resolve_score_bias_strides((2, 1, 4, 64, 64), B=6, Hq=4, T=64, TKV=64) == (3, 16384, 4096, 64)
    # Key-only broadcast (B, 1, 1, K)
    assert resolve_score_bias_strides((2, 1, 1, 64), B=2, Hq=4, T=64, TKV=64) == (1, 64, 0, 0)

    # Empty rows (q < 8 completely masked): finite O=0, LSE=-inf, dQ=dK=dV=0 with zero NaNs
    rng = np.random.default_rng(71)
    B, Hq, Hkv, T, D = 2, 4, 2, 16, 16
    q = rng.standard_normal((B, Hq, T, D)) * 0.25
    k = rng.standard_normal((B, Hkv, T, D)) * 0.25
    v = rng.standard_normal((B, Hkv, T, D)) * 0.25
    do = rng.standard_normal((B, Hq, T, D)) * 0.25
    sb = rng.standard_normal((B, 1, T, T)) * 0.2
    mm = lambda b, h, q_idx, kv_idx: (q_idx >= 8) & (kv_idx <= q_idx)

    o, lse = attention_prefill_oracle(q, k, v, causal=False, mask_mod=mm, score_bias=sb)
    assert np.all(np.isfinite(o))
    assert np.all(o[:, :, :8, :] == 0.0)
    assert np.all(np.isneginf(lse[:, :, :8]))

    # Check backward with AND without explicit lse containing -inf
    for pass_lse in (None, lse):
        dq, dk, dv, delta = attn_bwd_gqa_f64(
            q, k, v, do, lse=pass_lse, o=(o if pass_lse is not None else None),
            causal=False, mask_mod=mm, score_bias=sb,
        )
        assert np.all(np.isfinite(dq)) and np.all(np.isfinite(dk)) and np.all(np.isfinite(dv))
        assert np.all(dq[:, :, :8, :] == 0.0)
        assert np.all(delta[:, :, :8] == 0.0)


# --------------------------------------------------------------------------- 4. sleek.explain() clarity
def test_r71_explain_variant_with_block_mask():
    var = AttentionVariant(
        head_dim=128,
        causal=False,
        softcap=30.0,
        score_mod=lambda score, b, h, q_idx, kv_idx: score - 0.05 * abs(q_idx - kv_idx),
        mask_mod=lambda b, h, q_idx, kv_idx: (kv_idx < 128) | (kv_idx <= q_idx),
        score_bias=True,
        batched=True,
    )
    bm = strided_block_mask(1024, stride=4, causal=True)
    txt = sleek.explain(var, target="sm_100f", block_mask=bm)
    assert txt.startswith("Attention:")
    assert "d(f)/d(score)" in txt
    assert "tanh" in txt
    assert "score_bias" in txt
    assert "skipped" in txt
    assert "FULL branchless fast-path" in txt
    assert "O = 0.0, LSE = -inf" in txt
    assert "0 B local-memory stack" in txt


# --------------------------------------------------------------------------- 5. autograd.attention check_grad + checkpoint
def test_r71_autograd_attention_check_grad_and_checkpoint():
    rng = np.random.default_rng(7101)
    B, Hq, Hkv, T, D = 1, 2, 1, 8, 8
    specs = {
        "q": ((B, Hq, T, D), "float32"),
        "k": ((B, Hkv, T, D), "float32"),
        "v": ((B, Hkv, T, D), "float32"),
    }
    inputs = {
        "q": (rng.standard_normal((B, Hq, T, D)) * 0.3).astype(np.float32),
        "k": (rng.standard_normal((B, Hkv, T, D)) * 0.3).astype(np.float32),
        "v": (rng.standard_normal((B, Hkv, T, D)) * 0.3).astype(np.float32),
    }

    def loss_fn(q, k, v):
        o = ag.checkpoint(
            lambda q_, k_, v_: ag.attention(
                q_,
                k_,
                v_,
                softcap=15.0,
                score_mod=lambda score, b, h, q_idx, kv_idx: 2.0 * tanh(0.5 * score) - 0.05 * abs(q_idx - kv_idx),
                mask_mod=lambda b, h, q_idx, kv_idx: (kv_idx < 3) | (kv_idx <= q_idx),
            ),
            q,
            k,
            v,
            name="attn_ckpt",
        )
        return ag.mean_all(ag.mul(o, o))

    step = ag.value_and_grad(loss_fn, specs=specs, name="r71_attn_ag")
    rep = step.check_grad(inputs, rtol=1e-4, atol=1e-4)
    assert rep.passed, rep.summary()


# --------------------------------------------------------------------------- 6. SM10x CPU AOT compile & preflight (0 B spills)
@pytest.mark.compile
def test_r71_sm100f_and_sm103f_score_bias_cpu_preflight():
    from sleek.remote.attn_bwd import compile_attention_bwd_aot, preflight_attention_bwd

    var = AttentionVariant(
        head_dim=64,
        causal=False,
        batched=True,
        score_bias=True,
        name="r71_sbias_d64",
    )
    for tgt in ("sm_100f", "sm_103f"):
        ca = sleek.compile(var, target=tgt)
        rep = ca.inspect()
        assert rep.preflight_ok, rep.errors
        assert rep.stack_bytes == 0
        assert rep.fence_lint in ("pass", "vacuous")
        txt = sleek.explain(ca)
        assert f"target={tgt}" in txt and "stack=0 B" in txt

        bwd_art = compile_attention_bwd_aot(var, target=tgt, cta_group=1, nondet_dq=False)
        pf = preflight_attention_bwd(bwd_art, allow_spill=False)
        assert pf.ok, pf.errors
        assert bwd_art.stack_bytes == 0


# --------------------------------------------------------------------------- 7. Live RTX 5070 Ti (sm_120a) attention tests
@pytest.mark.gpu
@pytest.mark.skipif(not has_cuda(), reason="No local CUDA GPU visible")
def test_r71_live_sm120_attention_full_suite():
    rng = np.random.default_rng(7171)

    # A. PyTorch-style score_mod (using batch + q_idx + kv_idx) + prefix-LM mask_mod (auto-cached BlockMask)
    B, Hq, Hkv, T, D = 2, 8, 2, 256, 64
    q_f = bf16_round_f32(rng.standard_normal((B, Hq, T, D)) * 0.25)
    k_f = bf16_round_f32(rng.standard_normal((B, Hkv, T, D)) * 0.25)
    v_f = bf16_round_f32(rng.standard_normal((B, Hkv, T, D)) * 0.25)
    q_d, k_d, v_d = to_gpu_bf16(q_f), to_gpu_bf16(k_f), to_gpu_bf16(v_f)

    sm_fn = lambda score, b, h, q_idx, kv_idx: score + 0.05 * b - 0.002 * abs(q_idx - kv_idx)
    mm_fn = lambda b, h, q_idx, kv_idx: (kv_idx < 64) | (kv_idx <= q_idx)

    o_d, lse_d = sleek.attention(
        q_d, k_d, v_d, score_mod=sm_fn, mask_mod=mm_fn, softcap=25.0, return_lse=True,
    )
    # Second call hits both kernel cache & auto BlockMask cache
    o_d2 = sleek.attention(q_d, k_d, v_d, score_mod=sm_fn, mask_mod=mm_fn, softcap=25.0)
    sleek.cuda.synchronize()

    ref_o, ref_lse = attention_prefill_oracle(
        q_f, k_f, v_f, causal=False, softcap=25.0, score_mod=sm_fn, mask_mod=mm_fn,
    )
    o_got = _from_cuda_f32_r71(o_d)
    lse_got = lse_d.cpu().numpy()
    assert np.allclose(o_got, _from_cuda_f32_r71(o_d2), atol=0.0, rtol=0.0)
    assert np.max(np.abs(o_got - ref_o)) < 1.5e-2
    assert np.max(np.abs(lse_got - ref_lse)) < 2.0e-2

    # B. 5-D zero-copy triangle_attention score_bias broadcast: (B_outer=2, 1, H=4, Q=128, K=128) on (B_outer*N=6, H=4, Q=128, D=64)
    B_out, N_tri, Ht, Tt, Dt = 2, 3, 4, 128, 64
    Bf = B_out * N_tri
    qt_f = bf16_round_f32(rng.standard_normal((Bf, Ht, Tt, Dt)) * 0.25)
    kt_f = bf16_round_f32(rng.standard_normal((Bf, Ht, Tt, Dt)) * 0.25)
    vt_f = bf16_round_f32(rng.standard_normal((Bf, Ht, Tt, Dt)) * 0.25)
    bias5 = (rng.standard_normal((B_out, 1, Ht, Tt, Tt)) * 0.35).astype(np.float32)

    qt_d, kt_d, vt_d = to_gpu_bf16(qt_f), to_gpu_bf16(kt_f), to_gpu_bf16(vt_f)
    bias5_d = sleek.from_numpy(bias5).to("cuda")
    ot_d, lset_d = sleek.attention(
        qt_d, kt_d, vt_d, causal=False, score_bias=bias5_d, return_lse=True,
    )
    sleek.cuda.synchronize()
    reft_o, reft_lse = attention_prefill_oracle(qt_f, kt_f, vt_f, causal=False, score_bias=bias5)
    assert np.max(np.abs(_from_cuda_f32_r71(ot_d) - reft_o)) < 1.5e-2
    assert np.max(np.abs(lset_d.cpu().numpy() - reft_lse)) < 2.0e-2

    # C. Empty rows on GPU (rows 0..63 completely masked) -> finite 0.0 output, -inf LSE, zero NaNs
    mm_empty = lambda b, h, q_idx, kv_idx: (q_idx >= 64) & (kv_idx <= q_idx)
    oe_d, lsee_d = sleek.attention(q_d, k_d, v_d, mask_mod=mm_empty, return_lse=True)
    sleek.cuda.synchronize()
    oe = _from_cuda_f32_r71(oe_d)
    lsee = lsee_d.cpu().numpy()
    assert np.all(np.isfinite(oe))
    assert np.all(oe[:, :, :64, :] == 0.0)
    assert np.all(np.isneginf(lsee[:, :, :64]))
    refe_o, refe_lse = attention_prefill_oracle(q_f, k_f, v_f, causal=False, mask_mod=mm_empty)
    assert np.max(np.abs(oe[:, :, 64:, :] - refe_o[:, :, 64:, :])) < 1.5e-2
    assert np.max(np.abs(lsee[:, :, 64:] - refe_lse[:, :, 64:])) < 2.0e-2
    assert "torch" not in sys.modules


# --------------------------------------------------------------------------- 1. Clean break: attention API surface
def test_r77_clean_break_attention_surface():
    assert "attention" in sleek.__all__
    assert "flex_attention" not in sleek.__all__
    assert not hasattr(sleek, "flex_attention")

    assert "attention" in ag.__all__
    assert "flex_attention" not in ag.__all__
    assert not hasattr(ag, "flex_attention")

    q = np.zeros((1, 4, 64, 64), dtype=np.float32)
    with pytest.raises(TypeError, match="attn_bias"):
        sleek.attention(q, q, q, attn_bias=q)  # type: ignore[call-arg]

    var = AttentionVariant(head_dim=64, causal=True, batched=True)
    # Conflict between explicit variant=... and individual variant kwargs fails loudly
    class _FakeCuda:
        is_cuda = True
        shape = (1, 4, 64, 64)

        def dim(self):
            return 4

    fc = _FakeCuda()
    with pytest.raises(ValueError, match="not both"):
        sleek.attention(fc, fc, fc, variant=var, softcap=20.0)


# --------------------------------------------------------------------------- 4. BlockMask.adapt preserves doc causal & window
def test_r77_block_mask_adapt_preserves_doc_causal_and_window():
    # Two documents: [0..127] (doc 0, spans two 64-tok blocks) and [128..255] (doc 1)
    doc_id = np.array([0] * 128 + [1] * 128, dtype=np.int32)

    # Bidirectional document mask built at 128x128 with one partial split doc, then refined to 64x64
    doc_unaligned = np.array([0] * 96 + [1] * 160, dtype=np.int32)
    bm_bidir = document_block_mask(doc_id=doc_unaligned, causal=False, q_block_size=128, kv_block_size=128)
    assert bm_bidir.doc_causal is False and bm_bidir.doc_window == 0
    ref_bidir = bm_bidir.adapt(64, 64)
    # Block (q=0 [0..63], k=1 [64..127]) shares doc 0 in [64..95] -> MUST be active (upper triangle!)
    assert ref_bidir.block_state[0, 0, 0, 1] > 0, "Bidirectional document_block_mask lost upper triangle on adapt()!"
    # Block (q=0 [0..63], k=2 [128..191]) is doc 0 vs doc 1 -> MUST stay empty
    assert ref_bidir.block_state[0, 0, 0, 2] == 0

    # Windowed causal document mask refined from 128x128 -> 64x64 preserves window=64
    bm_win = document_block_mask(doc_id=doc_id, causal=True, window=64, q_block_size=128, kv_block_size=128)
    assert bm_win.doc_causal is True and bm_win.doc_window == 64
    ref_win = bm_win.adapt(64, 64)
    # q=1 [64..127], k=0 [0..63]: distances 1..127 -> partially inside window=64 (state=1)
    # q=0 [0..63], k=1 [64..127]: k > q -> empty (state=0)
    assert ref_win.block_state[0, 0, 0, 1] == 0
    assert ref_win.block_state[0, 0, 1, 0] == 1


# --------------------------------------------------------------------------- 6. Autograd BF16 attention slab reclamation + mask_mod prebuild
def test_r77_autograd_bf16_attention_reclaims_slabs_and_prebuilds_block_mask():
    from sleek.autograd._gpu import _predeclare_scratches
    from sleek.autograd._gpu_kernels import _KernelCache
    from sleek.autograd._gpu_lower import _GpuLowerState
    from sleek.dsl._core.graph.slabs import StepGraph

    B, Hq, Hkv, T, D = 1, 2, 2, 128, 64

    def loss_fn(q, k, v):
        o = ag.attention(q, k, v, mask_mod=lambda b, h, q_idx, kv_idx: (kv_idx < 32) | (kv_idx <= q_idx))
        return ag.mean_all(ag.mul(o, o))

    step = ag.value_and_grad(
        loss_fn,
        specs={
            "q": ((B, Hq, T, D), "bfloat16"),
            "k": ((B, Hkv, T, D), "bfloat16"),
            "v": ((B, Hkv, T, D), "bfloat16"),
        },
        name="r77_attn_scratches",
    )

    def _run_predeclare(dtype_overrides: dict[str, str]):
        sg = StepGraph(name="r77_bf16_check")
        for tname, sp in step.step_graph.specs.items():
            dt = dtype_overrides.get(tname, sp.dtype)
            sg.declare(tname, sp.shape, dt, persistent=sp.persistent, align=sp.align, pool=sp.pool)
        st = _GpuLowerState(sg=sg, cache=_KernelCache(target="sm_100f", allow_spill=False), device="cuda", precompile_only=True)
        _predeclare_scratches(st, step.block_meta)
        return set(sg.specs)

    # Case A: Standard FP32 master grads -> dq16/dk16/dv16 cast buffers are declared
    fp32_specs = _run_predeclare({})
    assert any(n.startswith("_attn_dq16_") for n in fp32_specs)
    assert any(n.startswith("_attn_dk16_") for n in fp32_specs)
    assert any(n.startswith("_attn_dv16_") for n in fp32_specs)

    # Case B: BF16 grad targets -> ZERO redundant _attn_{dq,dk,dv}16 scratch buffers!
    bf16_specs = _run_predeclare({"d_q": "bfloat16", "d_k": "bfloat16", "d_v": "bfloat16"})
    assert not any(n.startswith(("_attn_dq16_", "_attn_dk16_", "_attn_dv16_")) for n in bf16_specs)

    # Case C: Asymmetric d_k=bfloat16, d_v=float32 -> only dv16 is declared (independent dk/dv handling)
    asym_specs = _run_predeclare({"d_q": "bfloat16", "d_k": "bfloat16", "d_v": "float32"})
    assert not any(n.startswith("_attn_dq16_") for n in asym_specs)
    assert not any(n.startswith("_attn_dk16_") for n in asym_specs)
    assert any(n.startswith("_attn_dv16_") for n in asym_specs)


# --------------------------------------------------------------------------- 7. Live RTX 5070 Ti GPU tests (torch-free)
@pytest.mark.gpu
@pytest.mark.skipif(not has_cuda(), reason="No local CUDA GPU visible")
def test_r77_live_gpu_variant_and_mask_mod_cudagraph():
    rng = np.random.default_rng(77)
    B, Hq, Hkv, T, D = 1, 4, 2, 128, 64
    q_d = sleek.from_numpy((rng.standard_normal((B, Hq, T, D)) * 0.25).astype(np.float32)).to(sleek.bfloat16).to("cuda")
    k_d = sleek.from_numpy((rng.standard_normal((B, Hkv, T, D)) * 0.25).astype(np.float32)).to(sleek.bfloat16).to("cuda")
    v_d = sleek.from_numpy((rng.standard_normal((B, Hkv, T, D)) * 0.25).astype(np.float32)).to(sleek.bfloat16).to("cuda")

    # A. sleek.attention(..., variant=var) bit-identical to kwargs form
    var = AttentionVariant(head_dim=D, causal=True, softcap=20.0, batched=True)
    o1 = sleek.attention(q_d, k_d, v_d, softcap=20.0)
    o2 = sleek.attention(q_d, k_d, v_d, variant=var)
    sleek.cuda.synchronize()
    np.testing.assert_array_equal(o1.cpu().to(sleek.float32).numpy(), o2.cpu().to(sleek.float32).numpy())

    # B. ag.attention(..., mask_mod=...) without explicit block_mask captures cleanly in CUDAGraph (0 allocs)
    def fwd_only(q, k, v):
        return ag.mean_all(
            ag.attention(q, k, v, mask_mod=lambda b, h, q_idx, kv_idx: (kv_idx < 32) | (kv_idx <= q_idx))
        )

    step = ag.value_and_grad(
        fwd_only,
        specs={
            "q": ((B, Hq, T, D), "bfloat16"),
            "k": ((B, Hkv, T, D), "bfloat16"),
            "v": ((B, Hkv, T, D), "bfloat16"),
        },
        argnums=(),
        name="r77_mask_mod_graph",
    )
    runner = step.compile_gpu({"q": q_d, "k": k_d, "v": v_d})
    parity = runner.verify_graph_parity()
    assert parity.passed, parity.explain()
    assert np.isfinite(runner.loss())


# --------------------------------------------------------------------------- 8. Live GPU PyTorch interop tests (sleek-ref)
@pytest.mark.gpu
@pytest.mark.skipif(not has_cuda(), reason="No local CUDA GPU visible")
def test_r77_live_gpu_torch_attention_compile_and_dedup():
    if not has_torch():
        pytest.skip("PyTorch unavailable or blocked via SLEEK_DSL_BLOCK=torch")
    import torch

    import sleek.torch as st
    from sleek import _attention as core_attn

    assert "attention" in st.__all__
    assert "flex_attention" not in st.__all__
    assert not hasattr(st, "flex_attention")

    # Layout footgun hint works on sleek.torch.attention too
    q_bad = torch.zeros((1, 4, 64, 32), device="cuda", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="head_dim=32"):
        st.attention(q_bad, q_bad, q_bad)

    B, Hq, Hkv, T, D = 1, 4, 2, 128, 64
    torch.manual_seed(77)
    q = torch.randn((B, Hq, T, D), device="cuda", dtype=torch.bfloat16) * 0.25
    k = torch.randn((B, Hkv, T, D), device="cuda", dtype=torch.bfloat16) * 0.25
    v = torch.randn((B, Hkv, T, D), device="cuda", dtype=torch.bfloat16) * 0.25
    sb_frozen = torch.randn((B, Hq, T, T), device="cuda", dtype=torch.float32, requires_grad=False) * 0.2

    # 1. attn_bias rejected cleanly
    with pytest.raises(TypeError, match="attn_bias"):
        st.attention(q, k, v, causal=False, attn_bias=sb_frozen)  # type: ignore[call-arg]

    # 2. Explicit variant conflict with requires_grad=True fails loudly
    var_no_grad = AttentionVariant(head_dim=D, causal=False, batched=True, score_bias=True, score_bias_grad=False)
    sb_req = sb_frozen.detach().clone().requires_grad_(True)
    with pytest.raises(ValueError, match="score_bias_grad=True"):
        st.attention(q, k, v, score_bias=sb_req, variant=var_no_grad)

    # 3. _ATTN_REGISTRY deduplicates repeated equivalent BlockMask instances
    from sleek.torch import _attention as _st_attn

    reg_before = len(_st_attn._ATTN_REGISTRY)
    outs_bm = []
    for _ in range(4):
        bm_fresh = prefix_lm_block_mask(32, T)
        outs_bm.append(st.attention(q, k, v, block_mask=bm_fresh))
    reg_after = len(_st_attn._ATTN_REGISTRY)
    assert reg_after - reg_before <= 1, f"_ATTN_REGISTRY leaked duplicate BlockMasks: {reg_before} -> {reg_after}"
    assert torch.equal(outs_bm[0], outs_bm[-1])

    # 4. mask_mod without explicit block_mask hits shared _BM_CACHE & matches sleek.attention bit-for-bit
    mm_fn = lambda b, h, q_idx, kv_idx: (kv_idx < 32) | (kv_idx <= q_idx)
    o_st = st.attention(q, k, v, mask_mod=mm_fn)
    o_core = sleek.attention(q, k, v, mask_mod=mm_fn)
    torch.cuda.synchronize()
    assert len(core_attn._BM_CACHE) >= 1
    assert torch.equal(o_st, o_core)

    # 5. Frozen score_bias (requires_grad=False) passes torch.compile(fullgraph=True) + fake backward shape check
    fn_c = torch.compile(lambda q_, k_, v_, sb_: st.attention(q_, k_, v_, causal=False, score_bias=sb_), fullgraph=True)
    o_eager = st.attention(q, k, v, causal=False, score_bias=sb_frozen)
    o_comp = fn_c(q, k, v, sb_frozen)
    torch.cuda.synchronize()
    assert torch.equal(o_eager, o_comp)

    # Directly verify _attn_bwd_fake returns shape (0,) for frozen score_bias op_key
    from torch._subclasses.fake_tensor import FakeTensorMode

    sb_op_keys = [k_ for k_, (ca, _bm) in _st_attn._ATTN_REGISTRY.items() if ca.variant.score_bias and not ca.variant.score_bias_grad]
    assert sb_op_keys
    with FakeTensorMode():
        fq = torch.empty((B, Hq, T, D), device="cuda", dtype=torch.bfloat16)
        fk = torch.empty((B, Hkv, T, D), device="cuda", dtype=torch.bfloat16)
        fv = torch.empty((B, Hkv, T, D), device="cuda", dtype=torch.bfloat16)
        fo = torch.empty((B, Hq, T, D), device="cuda", dtype=torch.bfloat16)
        flse = torch.empty((B, Hq, T), device="cuda", dtype=torch.float32)
        fdo = torch.empty((B, Hq, T, D), device="cuda", dtype=torch.bfloat16)
        fsb = torch.empty((B, Hq, T, T), device="cuda", dtype=torch.float32)
        _fdq, _fdk, _fdv, fdsb = torch.ops.sleek.attention_bwd(
            fq, fk, fv, fo, flse, fdo, sb_op_keys[0], 0.125, False, None, None, None, fsb
        )
        assert tuple(fdsb.shape) == (0,), f"Expected fake dsb shape (0,) for frozen score_bias, got {tuple(fdsb.shape)}"
