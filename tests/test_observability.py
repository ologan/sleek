# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""CPU + GPU tests for region checkpointing, replay safety, liveness introspection,
CUDA Graph observability (regions, DOT export, parity, profiling), and CPU VRAM dry-run planning.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import sleek
from sleek import autograd as ag, memory_plan

# ---------------------------------------------------------------------------
# Named regions, nested save sub-regions, replay safety & liveness introspection
# ---------------------------------------------------------------------------


def test_named_regions_recompute_and_nested_save_subregion_parity():
    """ag.region(..., recompute=True) with nested ag.region(..., recompute=False) matches uncheckpointed grads."""
    rng = np.random.default_rng(7)
    m, d, f = 8, 8, 16
    inputs = {
        "x": rng.standard_normal((m, d)).astype(np.float32),
        "w1": (rng.standard_normal((d, d)) * 0.2).astype(np.float32),
        "w2": (rng.standard_normal((f, d)) * 0.2).astype(np.float32),
        "w3": (rng.standard_normal((d, f)) * 0.2).astype(np.float32),
        "target": rng.standard_normal((m, d)).astype(np.float32),
    }
    specs = {k: (v.shape, "float32") for k, v in inputs.items()}

    def base_loss(x, w1, w2, w3, target):
        a = ag.silu(ag.linear(x, w1))
        h = ag.linear(ag.silu(ag.linear(a, w2)), w3)
        return ag.mse_loss(x + h, target)

    def mixed_region_loss(x, w1, w2, w3, target):
        with ag.region("layer_0", recompute=True):
            with ag.region("keep_proj", recompute=False):
                a = ag.silu(ag.linear(x, w1))
            with ag.region("mlp"):
                h = ag.linear(ag.silu(ag.linear(a, w2)), w3)
            out = x + h
        return ag.mse_loss(out, target)

    step_base = ag.value_and_grad(base_loss, specs=specs, argnums=(1, 2, 3))
    step_reg = ag.value_and_grad(mixed_region_loss, specs=specs, argnums=(1, 2, 3))

    loss_b, grads_b = step_base.run_numpy(inputs)
    loss_r, grads_r = step_reg.run_numpy(inputs)
    assert np.isclose(loss_b, loss_r, rtol=1e-5, atol=1e-6)
    for k in grads_b:
        assert np.allclose(grads_b[k], grads_r[k], rtol=1e-5, atol=1e-6), f"grad mismatch on {k}"

    # Verify nested recompute=False sub-region was NOT rematerialized while mlp WAS
    rep = step_reg.liveness_report()
    assert len(rep.regions) == 1
    r0 = rep.regions[0]
    assert r0.name == "layer_0"
    assert r0.recompute is True
    assert r0.ops_saved_subregion == 2  # linear + silu inside keep_proj
    assert r0.ops_recomputed >= 2       # mlp ops rematerialized
    assert r0.ops_pruned >= 1           # trailing linear/add pruned by early-stop
    assert "layer_0/keep_proj" in step_reg.explain(liveness=True)
    assert "layer_0/mlp" in step_reg.explain(liveness=True)


def test_checkpoint_recompute_false_and_nested_recompute_true_rejected():
    """ag.checkpoint(..., recompute=False) saves without recompute; nested recompute=True raises."""
    specs = {"x": ((4, 4), "float32"), "w": ((4, 4), "float32")}

    def saved_fn(x, w):
        return ag.checkpoint(lambda a, b: ag.silu(ag.linear(a, b)), x, w, name="proj_save", recompute=False).sum()

    step = ag.value_and_grad(saved_fn, specs=specs, argnums=(1,))
    rep = step.liveness_report()
    assert len(rep.regions) == 1
    assert rep.regions[0].name == "proj_save"
    assert rep.regions[0].recompute is False
    assert rep.regions[0].ops_recomputed == 0

    def nested_bad(x, w):
        with ag.region("outer", recompute=True):
            with ag.region("inner", recompute=True):
                return ag.silu(ag.linear(x, w)).sum()

    with pytest.raises(ValueError, match="nested checkpoints"):
        ag.value_and_grad(nested_bad, specs=specs, argnums=(1,))


def test_custom_vjp_nondeterministic_guard_and_recomputing_flag():
    """deterministic=False custom_vjp is blocked inside recompute=True, allowed in recompute=False; is_recomputing() tracks replay."""
    specs = {"x": ((4, 4), "float32")}
    seen_recompute_flags: list[bool] = []

    def _fwd(ctx, outs):
        seen_recompute_flags.append(ag.is_recomputing())
        ctx[outs[0]][...] = ctx[next(iter(ctx))] * 2.0

    def _bwd(ctx, douts, dins):
        if dins[0] is not None:
            ctx[dins[0]][...] = ctx[douts[0]] * 2.0

    # 1. Non-deterministic op rejected inside recompute=True checkpoint
    def bad_nondet(x):
        with ag.region("moe_layer", recompute=True):
            (y,) = ag.custom_vjp(
                "noisy_router",
                inputs=(x,),
                out_specs=(("y", x.shape, x.dtype),),
                fwd_numpy=_fwd,
                bwd_numpy=_bwd,
                deterministic=False,
            )
            return y.sum()

    with pytest.raises(ValueError, match="deterministic=False"):
        ag.value_and_grad(bad_nondet, specs=specs, argnums=(0,))

    # 2. Non-deterministic op ALLOWED inside nested recompute=False sub-region
    def ok_saved_nondet(x):
        with ag.region("moe_layer", recompute=True):
            with ag.region("router", recompute=False):
                assert not ag.in_checkpoint_region()
                assert ag.current_region() == "moe_layer/router"
                (y,) = ag.custom_vjp(
                    "noisy_router",
                    inputs=(x,),
                    out_specs=(("y", x.shape, x.dtype),),
                    fwd_numpy=_fwd,
                    bwd_numpy=_bwd,
                    deterministic=False,
                )
            assert ag.in_checkpoint_region()
            return ag.silu(y).sum()

    step_ok = ag.value_and_grad(ok_saved_nondet, specs=specs, argnums=(0,))
    assert step_ok is not None

    # 3. Deterministic op inside recompute=True triggers is_recomputing() == True ONLY on replay
    seen_recompute_flags.clear()

    def det_recomp(x):
        def _blk(v):
            (y,) = ag.custom_vjp(
                "double_op",
                inputs=(v,),
                out_specs=(("y", v.shape, v.dtype),),
                fwd_numpy=lambda ctx, outs: (seen_recompute_flags.append(ag.is_recomputing()), ctx[outs[0]].__setitem__(..., ctx[v.name] * 2.0)),
                bwd_numpy=_bwd,
                deterministic=True,
            )
            return ag.silu(y)

        return ag.checkpoint(_blk, x, name="det_blk").sum()

    step_det = ag.value_and_grad(det_recomp, specs=specs, argnums=(0,))
    assert ag.is_recomputing() is False
    step_det.run_numpy({"x": np.ones((4, 4), dtype=np.float32)})
    assert ag.is_recomputing() is False
    assert seen_recompute_flags == [False, True]


def test_counter_rng_keys_deterministic_and_independent():
    """Stateless counter RNG keys never mutate global state and produce distinct independent children."""
    k0 = ag.rng_key(42, 0, 1)
    k1 = ag.rng_key(42, 0, 1)
    k2 = ag.rng_key(42, 0, 2)
    assert k0 == k1
    assert k0 != k2
    assert ag.fold_in(k0, 7) == ag.fold_in(k1, 7)
    assert ag.fold_in(k0, 7) != ag.fold_in(k0, 8)
    children = ag.split_key(k0, 4)
    assert len(children) == 4
    assert len(set(children)) == 4
    with pytest.raises(ValueError):
        ag.split_key(k0, 0)


def test_liveness_report_reasons_and_bloat_warning():
    """liveness_report() classifies CHECKPOINT_INPUT / SAVED_FOR_BACKWARD / RECOMPUTE_TEMP and flags bloat."""
    specs = {
        "x": ((16, 16), "float32"),
        "w1": ((16, 16), "float32"),
        "w2": ((16, 16), "float32"),
    }

    # Tiny checkpoint that frees 0 internal bytes (single op): triggers bloat/empty warning
    def single_op_ckpt(x, w1, w2):
        h = ag.silu(ag.linear(x, w1))
        z = ag.checkpoint(lambda v, w: ag.linear(v, w), h, w2, name="tiny_ckpt")
        return ag.silu(z).sum()

    step_bloat = ag.value_and_grad(single_op_ckpt, specs=specs, argnums=(1, 2))
    rep_b = step_bloat.liveness_report()
    assert rep_b.warnings, "expected warning when checkpoint frees 0 B of internal activations"
    assert "tiny_ckpt" in rep_b.warnings[0]

    # Multi-op checkpoint: has CHECKPOINT_INPUT + RECOMPUTE_TEMP + valid to_dict() / format()
    def multi_op_ckpt(x, w1, w2):
        h = ag.silu(ag.linear(x, w1))
        with ag.region("big_blk", recompute=True):
            a = ag.silu(ag.linear(h, w2))
            b = ag.silu(ag.linear(a, w2))
            c = ag.silu(b)
        return c.sum()

    step_ok = ag.value_and_grad(multi_op_ckpt, specs=specs, argnums=(1, 2))
    rep = step_ok.liveness_report()
    reasons = {e.reason for e in rep.entries}
    assert "CHECKPOINT_INPUT" in reasons
    assert "RECOMPUTE_TEMP" in reasons
    assert rep.peak_live_bytes > 0
    assert rep.slab_peak_bytes >= rep.peak_live_bytes
    doc = rep.to_dict()
    assert doc["peak_live_bytes"] == rep.peak_live_bytes
    text = rep.explain(top=5)
    assert "LivenessReport(" in text
    assert "big_blk" in text
    assert str(rep) == rep.explain()


# ---------------------------------------------------------------------------
# SLEEK_LINEINFO, memory_plan presets, Trainer 100% VRAM accounting & dry-run
# ---------------------------------------------------------------------------


def test_sleek_lineinfo_forwarding(monkeypatch, tmp_path):
    """SLEEK_LINEINFO=1 sets CUTE_DSL_LINEINFO=1 in compile._env()."""
    from sleek.dsl._device import compile as dsl_compile

    monkeypatch.setenv("SLEEK_LINEINFO", "1")
    monkeypatch.delenv("CUTE_DSL_LINEINFO", raising=False)
    dsl_compile._env(str(tmp_path / "ptx"), target="sm_120a")
    assert os.environ.get("CUTE_DSL_LINEINFO") == "1"


def test_memory_plan_device_presets_and_regions():
    """memory_plan.device_preset() supports nominal Blackwell profiles and tags Plan.by_region()."""
    b200 = memory_plan.device_preset("B200")
    b300 = memory_plan.device_preset("b300")
    rtx = memory_plan.device_preset("rtx-5070-ti")
    assert b200["major"] == 10 and b200["minor"] == 0
    assert b300["major"] == 10 and b300["minor"] == 3
    assert rtx["major"] == 12 and rtx["minor"] == 0
    with pytest.raises(ValueError, match="unknown device preset"):
        memory_plan.device_preset("unknown_gpu_999")

    if not sleek.cuda.is_initialized():
        with memory_plan.planning(b200) as p:
            with sleek.cuda.graph_region("weights"):
                t1 = sleek.empty((64, 64), dtype=sleek.bfloat16, device="cuda")
            with sleek.cuda.graph_region("activations"):
                t2 = sleek.empty((128, 64), dtype=sleek.float32, device="cuda")
            _ = (t1, t2)
        by_reg = p.by_region()
        assert "weights" in by_reg and "activations" in by_reg
        assert by_reg["weights"][1] == 64 * 64 * 2
        assert by_reg["activations"][1] == 128 * 64 * 4
        s = p.summary()
        assert s["fits"] is True
        assert s["cuda_graph_private_pool_bytes"] == 0
        assert "MemoryPlan(" in p.explain()


def test_trainer_100pct_vram_accounting_and_cpu_plan_memory():
    """Trainer.summary() and pure-CPU Trainer.plan_memory() account for 100% of bytes and detect OOM."""
    def loss_fn(x, targets, w1, w2):
        with ag.region("mlp", recompute=True):
            h = ag.silu(ag.linear(x, w1))
            logits = ag.linear(h, w2)
        return ag.cross_entropy(logits, targets)

    rng = np.random.default_rng(12)
    params = {
        "w1": (rng.standard_normal((32, 16)) * 0.1).astype(np.float32),
        "w2": (rng.standard_normal((16, 32)) * 0.1).astype(np.float32),
    }
    batch_specs = {"x": ((8, 16), "float32"), "targets": ((8,), "int32")}
    tr = ag.Trainer(loss_fn, params=params, batch_specs=batch_specs, micro_steps=2, max_grad_norm=1.0)
    info = tr.summary()

    assert "Trainer(" in tr.explain()
    assert "graph_private_pool=0 B" in tr.explain()
    assert info["cuda_graph_private_pool_bytes"] == 0
    assert info["checkpoint_regions"] == ["mlp"]
    assert info["params_bytes"] + info["grads_bytes"] + info["loss_bytes"] + info["static_inputs_bytes"] + info["batch_slots_bytes"] == tr.compiled.slab_plan.persistent_bytes
    assert info["total_accounted_bytes"] == (
        tr.compiled.slab_plan.persistent_bytes
        + info["slab_peak_bytes"]
        + info["optimizer_state_bytes"]
        + info["accum_arena_bytes"]
    )

    # Pure-CPU hero-run predictor on B200 preset vs tiny custom budget (OOM detection)
    param_specs = {"w1": ((32, 16), "bfloat16"), "w2": ((16, 32), "bfloat16")}
    plan_b200 = ag.Trainer.plan_memory(
        loss_fn,
        param_specs=param_specs,
        batch_specs={"x": ((8, 16), "bfloat16"), "targets": ((8,), "int32")},
        device="b200",
        micro_steps=2,
        max_grad_norm=1.0,
    )
    assert plan_b200["fits"] is True
    assert plan_b200["cuda_graph_private_pool_bytes"] == 0
    assert plan_b200["accum_arena_bytes"] > 0
    assert plan_b200["liveness_report"].regions[0].name == "mlp"

    tiny_dev = dict(memory_plan.device_preset("rtx5070ti"), total_memory=4096)
    plan_oom = ag.Trainer.plan_memory(
        loss_fn,
        param_specs=param_specs,
        batch_specs={"x": ((8, 16), "bfloat16"), "targets": ((8,), "int32")},
        device=tiny_dev,
        reserve_bytes=0,
    )
    assert plan_oom["fits"] is False
    assert plan_oom["headroom_bytes"] < 0


def test_canonical_blueprint_showcase08_cpu_ci():
    """Showcase 08 --mode trainer (CPU & --dry-run-device b200) runs cleanly end-to-end as canonical blueprint."""
    repo_root = Path(__file__).resolve().parent.parent
    script = repo_root / "showcases" / "08-static-autograd-blackwell" / "run.py"
    if not script.exists():
        pytest.skip("showcase 08 script not present in this checkout")
    env = {**os.environ, "SLEEK_DSL_BLOCK": "torch"}

    r_cpu = subprocess.run(
        [sys.executable, str(script), "--backend", "cpu", "--mode", "trainer", "--layers", "2", "--checkpoint", "--steps", "3"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert r_cpu.returncode == 0, f"showcase08 CPU failed:\n{r_cpu.stdout}\n{r_cpu.stderr}"
    assert "LivenessReport(" in r_cpu.stdout
    assert "graph_pool=0" in r_cpu.stdout
    assert "layer_0" in r_cpu.stdout and "layer_1" in r_cpu.stdout

    r_dry = subprocess.run(
        [sys.executable, str(script), "--backend", "cpu", "--mode", "trainer", "--layers", "2", "--checkpoint", "--dry-run-device", "b200"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert r_dry.returncode == 0, f"showcase08 dry-run failed:\n{r_dry.stdout}\n{r_dry.stderr}"
    assert "fits=True" in r_dry.stdout


# ---------------------------------------------------------------------------
# GPU Tests: CUDAGraph.regions, debug_dot, verify_graph_parity, profile_regions
# ---------------------------------------------------------------------------


@pytest.mark.gpu
def test_gpu_cuda_graph_regions_summary_and_debug_dot(tmp_path):
    """Live Blackwell GPU: CUDAGraph.regions captures exact node spans and debug_dot writes valid Graphviz DOT."""
    if not sleek.cuda.is_available():
        pytest.skip("no CUDA GPU available")

    a = sleek.zeros((64, 64), dtype=sleek.float32, device="cuda")
    b = sleek.zeros((64, 64), dtype=sleek.float32, device="cuda")
    g = sleek.cuda.CUDAGraph()
    with sleek.cuda.graph(g):
        with sleek.cuda.graph_region("outer"):
            with sleek.cuda.graph_region("fill_a"):
                a.fill_(1.5)
            with sleek.cuda.graph_region("copy_b"):
                b.copy_(a)
    g.upload()
    g.replay()
    sleek.cuda.synchronize()

    assert g.nodes >= 2
    regs = g.regions
    names = [r.name for r in regs]
    assert names == ["outer", "fill_a", "copy_b"]
    assert regs[0].depth == 0 and regs[1].depth == 1 and regs[2].depth == 1
    assert regs[0].node_count == g.nodes
    assert regs[1].node_count >= 1 and regs[2].node_count >= 1
    assert "private_pool_bytes=0" in g.explain()
    gdoc = g.to_dict()
    assert gdoc["nodes"] == g.nodes and gdoc["private_pool_bytes"] == 0 and len(gdoc["regions"]) == 3

    dot_path = g.debug_dot(tmp_path / "sub" / "graph.dot", verbose=True)
    assert dot_path.exists()
    content = dot_path.read_text(encoding="utf-8")
    assert "digraph" in content


@pytest.mark.gpu
def test_gpu_trainer_regions_parity_profile_and_dot(tmp_path):
    """Live Blackwell GPU: Trainer with named ag.checkpoint verifies 0-bit parity, regions, profiling, and DOT export."""
    if not sleek.cuda.is_available():
        pytest.skip("no CUDA GPU available")

    rng = np.random.default_rng(101)
    m, d, f, v = 64, 64, 128, 64

    def _to_bf16(arr: np.ndarray):
        from sleek._dtype import f32_to_bf16_u16

        return sleek.from_numpy(f32_to_bf16_u16(arr)).to("cuda").view(sleek.bfloat16).view(*arr.shape)

    def _layer(h, g, wg, wu, wd):
        xn = ag.rms_norm(h, g, eps=1e-5)
        return h + ag.linear(ag.swiglu(ag.linear(xn, wg), ag.linear(xn, wu)), wd)

    def loss_fn(x, targets, g0, wg0, wu0, wd0, g1, wg1, wu1, wd1, w_head):
        h = ag.checkpoint(_layer, x, g0, wg0, wu0, wd0, name="layer_0", recompute=True)
        h = ag.checkpoint(_layer, h, g1, wg1, wu1, wd1, name="layer_1", recompute=False)
        with ag.region("head"):
            return ag.cross_entropy(ag.linear(h, w_head), targets)

    sd, sf = 1.0 / np.sqrt(d), 1.0 / np.sqrt(f)
    params = {
        "g0": sleek.from_numpy(np.ones((d,), dtype=np.float32)).to("cuda"),
        "wg0": _to_bf16(rng.standard_normal((f, d)) * sd),
        "wu0": _to_bf16(rng.standard_normal((f, d)) * sd),
        "wd0": _to_bf16(rng.standard_normal((d, f)) * sf),
        "g1": sleek.from_numpy(np.ones((d,), dtype=np.float32)).to("cuda"),
        "wg1": _to_bf16(rng.standard_normal((f, d)) * sd),
        "wu1": _to_bf16(rng.standard_normal((f, d)) * sd),
        "wd1": _to_bf16(rng.standard_normal((d, f)) * sf),
        "w_head": _to_bf16(rng.standard_normal((v, d)) * sd),
    }
    batch = {
        "x": _to_bf16(rng.standard_normal((m, d)) * 0.5),
        "targets": sleek.from_numpy(rng.integers(0, v, size=(m,), dtype=np.int32)).to("cuda"),
    }

    tr = ag.Trainer(
        loss_fn,
        params=params,
        batch_specs={"x": ((m, d), "bfloat16"), "targets": ((m,), "int32")},
        lr=1e-2,
        max_grad_norm=1.0,
        name="gpu_obs_test",
    )

    # 1. Bit-exact eager vs CUDAGraph parity (zero-mutation, zero-fill isolation)
    parity = tr.verify_graph_parity(batch)
    assert parity.passed is True
    assert parity.loss_bit_exact is True
    assert parity.mismatched_grads == ()
    assert parity.max_abs_diff == 0.0
    assert parity.to_dict()["passed"] is True
    assert str(parity) == parity.explain()

    # 2. Named regions present inside train_graph + DOT export works
    tg = tr.runner.train_graph
    assert tg is not None and tg.nodes > 0
    reg_names = [r.name for r in tg.regions]
    assert "fwd_bwd" in reg_names and "adamw_step" in reg_names
    assert any("layer_0" in n for n in reg_names)
    assert any("recompute/layer_0" in n for n in reg_names)
    assert any("layer_1" in n for n in reg_names)
    dot_p = tg.debug_dot(tmp_path / "train_step.dot")
    assert "digraph" in dot_p.read_text(encoding="utf-8")

    # 3. Low-overhead CUDA-event per-region profiler
    prof = tr.runner.profile_regions(warmup=2, iters=5)
    assert prof["eager_total_ms"] > 0.0
    assert prof["graph_replay_ms"] > 0.0
    assert prof["regions"]
    assert any("layer_0" in r["name"] for r in prof["regions"])

    # 4. 100% accounted VRAM breakdown
    info = tr.summary()
    assert "Trainer(" in tr.explain()
    assert "graph_private_pool=0 B" in tr.explain()
    assert info["cuda_graph_private_pool_bytes"] == 0
    assert info["graph_nodes"] == tg.nodes
    assert info["total_accounted_bytes"] > 0

from _helpers import has_cuda, to_gpu_bf16 as _to_sleek_bf16  # noqa: E402

from sleek.cuda import TimingReport  # noqa: E402
from sleek.dsl.attention import AttentionVariant, prefix_lm_block_mask  # noqa: E402


def test_r77_polymorphic_explain_and_reports():
    from sleek.autotune import MultiShapeTuneReport, TuneReport, TuneResult
    from sleek.dsl.external import ExternalKernel
    from sleek.memory_plan import device_preset, planning
    from sleek.remote.tune import AutotuneCandidate, AutotuneReport

    var = AttentionVariant(head_dim=64, causal=False, batched=True, score_bias=True, score_bias_grad=True)
    v_txt = sleek.explain(var, target="sm_100f")
    assert v_txt.startswith("Attention:")
    assert "dBias backward: fused FP32 L2 atomic" in v_txt

    bm = prefix_lm_block_mask(64, 256)
    bm_txt = sleek.explain(bm)
    assert bm_txt.startswith("BlockMask:") and bm_txt == str(bm) and "sparsity" in bm_txt

    ek = ExternalKernel(
        "demo_ext",
        lambda _d, _t: {},
        target="sm_100f",
        default_dims={"N": 1024},
        default_scalars={"scale": 1.0},
    )
    ek_txt = sleek.explain(ek)
    assert ek_txt.startswith("ExternalKernel: demo_ext") and ek_txt == str(ek)

    step = ag.value_and_grad(
        lambda x, w: ag.mean_all(ag.linear(x, w)),
        specs={"x": ((4, 8), "float32"), "w": ((4, 8), "float32")},
        argnums=(1,),
    )
    assert "AutogradStep" in sleek.explain(step) or "step" in sleek.explain(step).lower()

    with planning(device_preset("b200")) as plan:
        _t = sleek.empty((16, 16), dtype=sleek.bfloat16, device="cuda")
    assert "peak" in sleek.explain(plan).lower()

    tr = TuneReport(
        program="demo",
        target="sm_120a",
        card="rtx5070ti",
        driver="13.2",
        dsl_version="0.1",
        source_hash="abc",
        shape=(64, 64, 64),
        dims={"M": 64},
        results=(
            TuneResult(
                label="default",
                pins={},
                plan_hash="h1",
                program_hash="p1",
                target="sm_120a",
                card="rtx5070ti",
                compile_s=0.1,
                lint="pass",
                regs=64,
                lmem_bytes=0,
                smem_bytes=1024,
                correct=True,
                max_abs_err=0.0,
                digest="d1",
                median_us=12.5,
                ci95_low_us=12.0,
                ci95_high_us=13.0,
            ),
        ),
    )
    assert "WINNER: default" in sleek.explain(tr) and sleek.explain(tr) == str(tr)
    msr = MultiShapeTuneReport(program="demo", target="sm_120a", card="rtx5070ti", reports=(tr,))
    assert "[tune_shapes]" in sleek.explain(msr) and sleek.explain(msr) == str(msr)
    ar = AutotuneReport(
        program="demo",
        backend="local",
        target="sm_120a",
        dry_run=False,
        best_label="default",
        best_pins={},
        best_median_us=12.5,
        speedup_vs_default=1.0,
        candidates=(AutotuneCandidate("default", {}, "h1", "ptx1", 64, 0, median_us=12.5, status="ok"),),
    )
    assert "WINNER: default" in sleek.explain(ar) and sleek.explain(ar) == str(ar)


def test_r78_timing_report_explain_and_dict():
    rep = TimingReport(
        median_us=12.5,
        min_us=12.1,
        max_us=14.0,
        p95_us=13.2,
        iqr_us=0.4,
        reps=30,
        graph_iters=1,
        graph_nodes=4,
        flush_l2_mb=64,
        label="demo_k",
    )
    assert abs(rep.median_ms - 0.0125) < 1e-9
    d = rep.to_dict()
    assert d["flush_l2_mb"] == 64 and d["graph_nodes"] == 4
    s = sleek.explain(rep)
    assert "demo_k" in s and "64 MiB" in s


@pytest.mark.gpu
def test_r78_time_graph_gpu():
    if not has_cuda():
        pytest.skip("local Blackwell GPU unavailable")
    from sleek.autograd._gpu_kernels import _KernelCache, _make_rmsnorm_fwd

    M, D = 512, 256
    rng = np.random.default_rng(7803)
    x = _to_sleek_bf16(rng.standard_normal((M, D)).astype(np.float32))
    w = sleek.from_numpy(np.ones((D,), dtype=np.float32)).to("cuda")
    y = sleek.empty((M, D), dtype=sleek.bfloat16, device="cuda")
    rstd = sleek.empty((M,), dtype=sleek.float32, device="cuda")
    fk = _make_rmsnorm_fwd(_KernelCache(target=None, allow_spill=False), "bfloat16", "float32", "bfloat16", M, D, 1e-5)

    rep_cold = sleek.cuda.time_graph(lambda: fk(x=x, w=w, y=y, rstd=rstd), warmup=4, reps=10, flush_l2_mb=16, label="rms_cold")
    rep_hot = sleek.cuda.time_graph(lambda: fk(x=x, w=w, y=y, rstd=rstd), warmup=4, reps=10, flush_l2_mb=0, label="rms_hot")
    assert rep_cold.median_us > 0.0 and rep_cold.graph_iters == 1 and rep_cold.flush_l2_mb == 16
    assert rep_hot.median_us > 0.0 and rep_hot.graph_iters == 5
