# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Tests for sleek.autograd.transpose, causal Transformer CPU gradcheck, and SLEEK_AOT_OFFLINE=1."""
import json

import numpy as np
import pytest

import sleek.autograd as ag


@pytest.mark.parametrize(
    "shape,d0,d1",
    [
        ((6, 8), 0, 1),
        ((2, 4, 6), 0, 1),
        ((2, 5, 3, 4), 1, 2),
    ],
)
def test_transpose_cpu_gradcheck(shape, d0, d1):
    rng = np.random.default_rng(620 + len(shape))
    x = (rng.standard_normal(shape) * 0.5).astype(np.float32)
    out_sh = list(shape)
    out_sh[d0], out_sh[d1] = out_sh[d1], out_sh[d0]
    w = (rng.standard_normal(tuple(out_sh)) * 0.4).astype(np.float32)

    step = ag.value_and_grad(
        lambda a, b: ag.mean_all(ag.transpose(a, d0, d1) * b),
        specs={"a": (shape, "float32"), "b": (tuple(out_sh), "float32")},
        argnums=(0,),
        name=f"transpose_check_{len(shape)}d",
    )
    rep = step.check_grad({"a": x, "b": w}, eps=1e-4, rtol=1e-3, atol=1e-5, max_samples_per_param=24)
    assert rep.passed, rep.explain()


def test_causal_transformer_block_cpu_gradcheck():
    rng = np.random.default_rng(621)
    B, T, H, Dh = 2, 4, 2, 4
    Dm, Hmlp, V = H * Dh, 8, 10
    cos, sin = ag.rope_cos_sin(T, Dh)
    ids = rng.integers(0, V, size=(B * T,), dtype=np.int32)
    targets = rng.integers(0, V, size=(B * T,), dtype=np.int32)

    def transformer_loss(
        ids_v, tgt_v, cos_v, sin_v,
        emb_w, ln1_w, ln1_b, w_q, w_k, w_v, w_o,
        ln2_w, ln2_b, w_g, w_u, w_d, w_lm,
    ):
        h0 = ag.embedding(emb_w, ids_v)
        n1 = ag.layer_norm(h0, ln1_w, ln1_b)
        q = ag.rope(ag.transpose(ag.reshape(ag.linear(n1, w_q), (B, T, H, Dh)), 1, 2), cos_v, sin_v)
        k = ag.rope(ag.transpose(ag.reshape(ag.linear(n1, w_k), (B, T, H, Dh)), 1, 2), cos_v, sin_v)
        v = ag.transpose(ag.reshape(ag.linear(n1, w_v), (B, T, H, Dh)), 1, 2)
        ao = ag.attention(q, k, v, causal=True)
        h1 = h0 + ag.linear(ag.reshape(ag.transpose(ao, 1, 2), (B * T, Dm)), w_o)
        n2 = ag.layer_norm(h1, ln2_w, ln2_b)
        h2 = h1 + ag.linear(ag.swiglu(ag.linear(n2, w_g), ag.linear(n2, w_u)), w_d)
        return ag.cross_entropy(ag.linear(h2, w_lm), tgt_v)

    params = {
        "emb_w": (rng.standard_normal((V, Dm)) * 0.25).astype(np.float32),
        "ln1_w": np.ones((Dm,), dtype=np.float32),
        "ln1_b": np.zeros((Dm,), dtype=np.float32),
        "w_q": (rng.standard_normal((Dm, Dm)) * 0.2).astype(np.float32),
        "w_k": (rng.standard_normal((Dm, Dm)) * 0.2).astype(np.float32),
        "w_v": (rng.standard_normal((Dm, Dm)) * 0.2).astype(np.float32),
        "w_o": (rng.standard_normal((Dm, Dm)) * 0.2).astype(np.float32),
        "ln2_w": np.ones((Dm,), dtype=np.float32),
        "ln2_b": np.zeros((Dm,), dtype=np.float32),
        "w_g": (rng.standard_normal((Hmlp, Dm)) * 0.2).astype(np.float32),
        "w_u": (rng.standard_normal((Hmlp, Dm)) * 0.2).astype(np.float32),
        "w_d": (rng.standard_normal((Dm, Hmlp)) * 0.2).astype(np.float32),
        "w_lm": (rng.standard_normal((V, Dm)) * 0.2).astype(np.float32),
    }
    specs = {
        "ids_v": ((B * T,), "int32"),
        "tgt_v": ((B * T,), "int32"),
        "cos_v": ((T, Dh // 2), "float32"),
        "sin_v": ((T, Dh // 2), "float32"),
        **{k: (v.shape, "float32") for k, v in params.items()},
    }
    step = ag.value_and_grad(
        transformer_loss,
        specs=specs,
        argnums=tuple(range(4, 4 + len(params))),
        name="cpu_transformer_check",
    )
    rep = step.check_grad(
        {"ids_v": ids, "tgt_v": targets, "cos_v": cos, "sin_v": sin, **params},
        eps=1e-4,
        rtol=2e-3,
        atol=2e-5,
        max_samples_per_param=6,
    )
    assert rep.passed, rep.explain()


def test_offline_aot_cache_lookup_and_miss_without_compiler(tmp_path, monkeypatch):
    from sleek.dsl import F32, dims, f32, kernel
    from sleek.dsl._core.plan.core import make_plan
    from sleek.remote.aot_cache import compile_program_aot

    M, N = dims(M=16, N=16)

    @kernel(name="offline_cached_add1")
    def prog_a(x: F32[M, N]):
        return {"y": F32(f32(x) + 1.0)}

    @kernel(name="offline_missing_add2")
    def prog_b(x: F32[M, N]):
        return {"y": F32(f32(x) + 2.0)}

    prog_a.target = "sm_100f"
    plan_a = make_plan(prog_a)
    entry = tmp_path / "sm_100f" / "offline_cached_add1_deadbeef1234"
    entry.mkdir(parents=True, exist_ok=True)
    (entry / "offline_cached_add1.so").write_bytes(b"\x7fELF")
    (entry / "offline_cached_add1.h").write_text("// stub\n", encoding="utf-8")
    (entry / "offline_cached_add1.manifest.json").write_text("{}", encoding="utf-8")
    (entry / "aot_meta.json").write_text(
        json.dumps(
            {
                "name": "offline_cached_add1",
                "target": "sm_100f",
                "program_hash": str(plan_a["program.core"]),
                "plan_hash": plan_a.hash(),
                "toolchain_sig": "different-build-host",
                "cache_key": "deadbeef1234",
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setenv("SLEEK_AOT_OFFLINE", "1")
    art = compile_program_aot(prog_a, target="sm_100f", cache_dir=tmp_path)
    assert art.cached is True
    assert art.so_path == entry / "offline_cached_add1.so"

    with pytest.raises(RuntimeError, match="SLEEK_AOT_OFFLINE=1"):
        compile_program_aot(prog_b, target="sm_100f", cache_dir=tmp_path)
