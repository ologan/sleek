# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Unit & CPU-AOT tests: SM103 monotonic softcap ld.red fast path, 0 B sm_103f bwd,
automatic sm_103f -> sm_103a block-scaled resolution, and first-class PipelineSpec / attn_bwd."""
from __future__ import annotations

import json
import subprocess
import sys

import pytest

from sleek.dsl import make_plan
from sleek.dsl._core.base import is_blockscaled_program, resolve_compile_target
from sleek.dsl._core.catalog import load_catalog
from sleek.dsl._core.emit.sm12x.gemm import emit
from sleek.dsl.attention import AttentionVariant
from sleek.remote import (
    Executor,
    PipelineSpec,
    PipelineStageSpec,
    compile_attention_bwd_aot,
    compile_program_aot,
    preflight_attention_bwd,
)


def test_sm103_softcap_packed_fmul2_and_ld_red_gate():
    """Softcap uses packed FMUL2 scale_inv_cap/cap_log2 on sm_100f/sm_103f and gates ld.red to non-MUFU-bound plain attn."""
    v_cap = AttentionVariant(name="r45_softcap_test", head_dim=128, causal=True, softcap=50.0)
    src_100 = emit(v_cap.program(target="sm_100f"), make_plan(v_cap.program(target="sm_100f")))
    src_103 = emit(v_cap.program(target="sm_103f"), make_plan(v_cap.program(target="sm_103f")))

    # Both sm_100f and sm_103f use precomputed scale_inv_cap / cap_log2 packed mul_packed_f32x2
    for src in (src_100, src_103):
        assert "scale_inv_cap = _mul_rn(scale," in src
        assert "cap_log2 = _mul_rn(F32(50.0), F32(LOG2_E))" in src
        assert "mul_packed_f32x2((row_s[c], row_s[c + 1]), scale_inv_cap_pair" in src
        assert "mul_packed_f32x2((t0, t1), cap_log2_pair" in src
        # MUFU-bound softcap gates off tcgen05.ld.red (proven +3.9%-6.6% faster on B300 without extra serialized MUFU.TANH)
        assert "tiled_ld_s_red" not in src

    # Plain attention on sm_103f keeps hardware tcgen05.ld.red (+1.4% on B300 T=2048)
    v_base = AttentionVariant(name="r45_plain_test", head_dim=128, causal=True)
    src_base_103 = emit(v_base.program(target="sm_103f"), make_plan(v_base.program(target="sm_103f")))
    assert "tiled_ld_s_red" in src_base_103


def test_sm120_softcap_two_mul_parity():
    """sm_120a pure softcap matches the two-multiply scale_inv_cap / cap_log2 form."""
    v = AttentionVariant(name="r45_softcap_120", head_dim=128, causal=True, softcap=50.0)
    p = v.program(target="sm_120a")
    src = emit(p, make_plan(p))
    assert "scale_inv_cap = _mul_rn(" in src
    assert "cap_log2 = _mul_rn(F32(50.0), F32(LOG2_E))" in src
    assert "val = _mul_rn(cap_log2, _tanh_approx(_mul_rn(s[r, c], scale_inv_cap)))" in src


def test_resolve_compile_target_blockscaled():
    """Block-scaled FP4/MXFP8 programs resolve sm_103f -> sm_103a; dense/quantizer programs stay sm_103f."""
    cat = load_catalog()
    for bs_name in ("nvfp4_gemm", "mxfp4_gemm", "mx8_gemm", "grouped_mx8_gemm", "up_projection"):
        p = cat.program(bs_name)
        assert is_blockscaled_program(p), bs_name
        assert resolve_compile_target(p, "sm_103f") == "sm_103a", bs_name
        assert resolve_compile_target(p, "sm_100f") == "sm_100f", bs_name
        assert resolve_compile_target(p, "sm_120a") == "sm_120a", bs_name

    for non_bs in ("bf16_gemm", "bf16_gelu_residual", "grouped_bf16_gemm", "rms_norm_bf16", "quantize_rows"):
        p = cat.program(non_bs)
        assert not is_blockscaled_program(p), non_bs
        assert resolve_compile_target(p, "sm_103f") == "sm_103f", non_bs


@pytest.mark.compile
def test_nvfp4_aot_compile_auto_sm103a(tmp_path):
    """compile_program_aot('nvfp4_gemm', target='sm_103f') auto-resolves to sm_103a with 0 B stack."""
    art = compile_program_aot("nvfp4_gemm", target="sm_103f", cache_dir=tmp_path)
    assert art.target == "sm_103a"
    assert art.requested_target == "sm_103f"
    assert art.stack_bytes == 0
    assert art.so_path.is_file()
    # Second call hits cache cleanly
    art2 = compile_program_aot("nvfp4_gemm", target="sm_103f", cache_dir=tmp_path)
    assert art2.cached is True
    assert art2.target == "sm_103a"
    assert art2.requested_target == "sm_103f"


@pytest.mark.compile
def test_attn_bwd_aot_and_dry_run_pipeline(tmp_path):
    """3-kernel softcap backward compiles with 0 B stack on sm_103f and packs cleanly into dry-run verify/compare."""
    v_cap = AttentionVariant(name="r45_cap_bwd", head_dim=128, causal=True, softcap=50.0)
    art = compile_attention_bwd_aot(v_cap, target="sm_103f", cache_dir=tmp_path)
    assert art.target == "sm_103f"
    assert art.cta_group == 2
    assert art.stack_bytes == 0, f"expected 0 B stack on sm_103f softcap bwd, got {art.stack_bytes}"
    pf = preflight_attention_bwd(art, allow_spill=False)
    assert pf.ok, pf.errors

    # Cache hit on repeat compile
    art_hit = compile_attention_bwd_aot(v_cap, target="sm_103f", cache_dir=tmp_path)
    assert art_hit.cached is True

    # Executor.verify_attention_bwd dry_run + Executor.compare_attention_bwd dry_run
    ex = Executor(backend="modal:B300", target="sm_103f", cache_dir=tmp_path)
    res_v = ex.verify_attention_bwd(v_cap, dims={"T": 256}, bench_dims={"T": 1024}, dry_run=True)
    assert res_v["dry_run"] is True
    assert res_v["preflight"]["ok"] is True
    assert res_v["bundle_bytes"] > 10_000

    res_c = ex.compare_attention_bwd(
        v_cap, v_cap, base_target="sm_100f", cand_target="sm_103f", dims={"T": 256}, bench_dims={"T": 1024}, dry_run=True
    )
    assert res_c["dry_run"] is True
    assert res_c["target"] == "sm_100f vs sm_103f"
    assert all(p["ok"] for p in res_c["preflights"])

    # CLI sleek verify --backward --dry-run on a user file exporting an AttentionVariant
    vfile = tmp_path / "my_attn.py"
    vfile.write_text(
        "from sleek.dsl.attention import AttentionVariant, log2, tanh\n"
        "gemma_cap = AttentionVariant(name='r45_cap_bwd', head_dim=128, causal=True, softcap=50.0)\n"
        "log_smod = AttentionVariant(name='r45_smod_bwd', head_dim=64, causal=True,\n"
        "    score_mod=lambda s, q, k, h, h_q: 12.0 * tanh(s / 12.0) - 0.1 * log2(1.0 + abs(q - k)))\n",
        encoding="utf-8",
    )
    proc = subprocess.run(
        [
            sys.executable, "-m", "sleek", "verify", f"{vfile}:gemma_cap",
            "--backward", "--backend", "modal:B300", "--target", "sm_103f",
            "--dims", "T=256", "--bench-dims", "T=1024",
            "--cache-dir", str(tmp_path), "--dry-run", "--json",
        ],
        capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 0, f"CLI verify --backward failed:\n{proc.stderr}\n{proc.stdout}"
    data = json.loads(proc.stdout)
    assert data["dry_run"] is True and data["preflight"]["ok"] is True

    # PipelineStageSpec / PipelineSpec dataclass sanity
    st = PipelineStageSpec(name="main_bwd", so_rel="shared_so/a.so", header_rel="shared_so/a.h")
    ps = PipelineSpec(stages=(st,), buffers=[], outputs=["dq"])
    assert ps.stages[0].name == "main_bwd"


# --------------------------------------------------------------------------- Multicast, fwd->bwd pipelines & bwd autotune
import tarfile  # noqa: E402
from io import BytesIO  # noqa: E402
from pathlib import Path  # noqa: E402

from sleek.dsl._core.base import EmitError  # noqa: E402
from sleek.dsl._core.ws import build_tcgen05_attn_spec  # noqa: E402
from sleek.dsl.schedule import default_attention_bwd_candidates, enumerate_attention_bwd_schedules  # noqa: E402
from sleek.remote import TuneCache, preflight_artifact  # noqa: E402
from sleek.remote.aot_cache import resolve_program  # noqa: E402
from sleek.remote.tune import _clone_program_with_pins  # noqa: E402


def _compile_in_subproc(code: str, out_dir: Path) -> dict:
    """Run ``sleek.dsl.build`` in a fresh child process (avoiding CUTLASS dump-dir lock)."""
    import os

    root = Path(__file__).resolve().parents[2]
    script = out_dir / "_build_driver.py"
    script.write_text(code, encoding="utf-8")
    env = dict(os.environ)
    py_paths = os.pathsep.join([str(root / "python"), str(root)])
    env["PYTHONPATH"] = py_paths + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    proc = subprocess.run(
        [sys.executable, str(script), str(out_dir)],
        capture_output=True,
        text=True,
        env=env,
    )
    if proc.returncode != 0:
        raise AssertionError(f"compile failed:\nSTDOUT:\n{proc.stdout[-1500:]}\nSTDERR:\n{proc.stderr[-2000:]}")
    return json.loads(proc.stdout.strip().splitlines()[-1])


def test_multicast_cluster_plan_legality_and_guards():
    """SM10x GEMM accepts legal multicast cluster shapes and rejects incompatible cta_group / >16 CTA clusters."""
    base_p, _ = resolve_program("bf16_gemm", target="sm_100f")
    # Default remains (2, 1) for 2-CTA
    pl_def = make_plan(_clone_program_with_pins(base_p, "sm_100f", {}))
    assert pl_def["tcgen05.cluster_shape_mn"] == (2, 1)

    for cg, cshape in ((2, (2, 2)), (2, (2, 4)), (2, (4, 2)), (2, (4, 4)), (1, (1, 2)), (1, (1, 4))):
        pl = make_plan(_clone_program_with_pins(base_p, "sm_100f", {"tcgen05.cta_group": cg, "tcgen05.cluster_shape_mn": cshape}))
        assert pl["tcgen05.cluster_shape_mn"] == cshape

    # Incompatible: cluster_m=1 with cta_group=2 must raise E-PIN
    with pytest.raises(EmitError) as ei:
        make_plan(_clone_program_with_pins(base_p, "sm_100f", {"tcgen05.cta_group": 2, "tcgen05.cluster_shape_mn": (1, 2)}))
    assert ei.value.code == "E-PIN"


@pytest.mark.compile
def test_multicast_cluster_cpu_aot_zero_spill():
    """TMA multicast GEMM clusters compile on CPU with 0 B stack and fence_lint PASS on sm_100f & sm_103a."""
    for name, tgt, pins, exp_tgt in (
        ("bf16_gemm", "sm_100f", {"tcgen05.cluster_shape_mn": (2, 2)}, "sm_100f"),
        ("nvfp4_gemm", "sm_103f", {"tcgen05.cluster_shape_mn": (2, 4)}, "sm_103a"),
    ):
        base_p, _ = resolve_program(name, target=tgt)
        p = _clone_program_with_pins(base_p, tgt, pins)
        art = compile_program_aot(p, target=tgt)
        pf = preflight_artifact(art, allow_spill=False)
        assert art.target == exp_tgt
        assert pf.ok, pf.errors
        assert art.stack_bytes == 0


def test_enumerate_attention_bwd_schedules_and_candidates():
    """enumerate_attention_bwd_schedules and default_attention_bwd_candidates produce Peled-POR-verified schedules."""
    specs = enumerate_attention_bwd_schedules(target="sm_100f", head_dim=128)
    assert len(specs) >= 2
    assert any(s.cta_group == 2 for s in specs)
    assert any(s.cta_group == 1 for s in specs)

    cands = default_attention_bwd_candidates(head_dim=128, target="sm_100f", max_candidates=5)
    assert cands[0][0] == "default"
    assert len(cands) >= 3


@pytest.mark.compile
def test_alibi_bwd_hoisted_fma2_sm103f_zero_stack():
    """Hoisted packed-FMA2 ALiBi backward compiles with 0 B stack and fence_lint PASS on sm_100f & sm_103f."""
    v = AttentionVariant(name="r46_test_alibi", head_dim=128, causal=True, alibi=True)
    for tgt in ("sm_100f", "sm_103f"):
        art = compile_attention_bwd_aot(v, target=tgt)
        pf = preflight_attention_bwd(art, allow_spill=False)
        assert pf.ok, (tgt, pf.errors)
        assert art.stack_bytes == 0


@pytest.mark.compile
def test_fwd_bwd_4stage_pipeline_bundle_dry_run():
    """End-to-end 4-stage fwd -> bwd PipelineSpec packs arg_map, phases, and 5-tensor oracle cleanly."""
    v = AttentionVariant(name="r46_test_softcap", head_dim=128, causal=True, softcap=50.0)
    ex = Executor(backend="local", target="sm_100f")
    res = ex.verify_attention_fwd_bwd(v, dims={"T": 256, "Hq": 4, "Hkv": 2}, bench_dims={"T": 512, "Hq": 4, "Hkv": 2}, dry_run=True)
    assert res["dry_run"] is True
    assert res["preflight"]["ok"] is True
    assert res["bundle_bytes"] > 0


@pytest.mark.compile
def test_autotune_attention_bwd_dry_run_and_tune_cache(tmp_path: Path):
    """3-kernel attn_bwd autotuner compiles/preflights/dedups on CPU at $0.00 and TuneCache round-trips."""
    v = AttentionVariant(name="r46_test_softcap", head_dim=128, causal=True, softcap=50.0)
    tc = TuneCache(tmp_path / "tune")
    ex = Executor(backend="local", target="sm_100f", tune_cache_dir=tmp_path / "tune")
    rep = ex.autotune_attention_bwd(
        v,
        dims={"T": 256, "Hq": 4, "Hkv": 2},
        bench_dims={"T": 512, "Hq": 4, "Hkv": 2},
        max_candidates=3,
        dry_run=True,
        jobs=3,
    )
    assert rep.dry_run is True
    assert len(rep.candidates) >= 2
    assert all(c.stack_bytes == 0 for c in rep.candidates)
    tbl = rep.format_table()
    assert "r46_test_softcap_bwd" in tbl

    # Verify TuneCache key round-trip
    k = TuneCache.make_key(core_hash="attn_bwd:test", target="sm_100f", backend="modal:B200", dims={"T": 1024})
    tc.store(k, {"best_pins": {"cta_group": 2, "q_stages": 2}})
    assert tc.lookup(k)["best_pins"] == {"cta_group": 2, "q_stages": 2}


@pytest.mark.compile
def test_pipeline_shared_so_no_basename_collision():
    """Distinct pipeline variants sharing a variant name (e.g. cta_group=1 vs 2, from_thd vs BHTD) never clobber in tar."""
    v = AttentionVariant(name="r46_test_softcap", head_dim=128, causal=True, softcap=50.0)
    ex = Executor(backend="local", target="sm_100f")
    with ex.session(job="test-no-clobber", jobs=3, dry_run=True) as sess:
        sess.add_attention_fwd_bwd(v, label="fb", dims={"T": 256, "Hq": 4, "Hkv": 2})
        sess.add_attention_bwd(v, label="b2", cta_group=2, dims={"T": 256, "Hq": 4, "Hkv": 2})
        sess.add_attention_bwd(v, label="b1", cta_group=1, q_stages=2, dims={"T": 256, "Hq": 4, "Hkv": 2})
    b = sess.bundles[0]
    by_name = {k.name: k for k in b.kernels}
    fb_pre = next(s["so_rel"] for s in by_name["fb"].pipeline["stages"] if s["name"] == "preprocess")
    b2_pre = next(s["so_rel"] for s in by_name["b2"].pipeline["stages"] if s["name"] == "preprocess")
    b1_main = next(s["so_rel"] for s in by_name["b1"].pipeline["stages"] if s["name"] == "main_bwd")
    b2_main = next(s["so_rel"] for s in by_name["b2"].pipeline["stages"] if s["name"] == "main_bwd")
    assert fb_pre != b2_pre, "from_thd=True preprocess collided with from_thd=False preprocess"
    assert b1_main != b2_main, "1-CTA main_bwd collided with 2-CTA main_bwd"
    with tarfile.open(fileobj=BytesIO(b.archive_bytes), mode="r:gz") as tf:
        names = tf.getnames()
        assert len(names) == len(set(names)), "duplicate tar members found!"
        assert fb_pre in names and b2_pre in names and b1_main in names and b2_main in names


# --------------------------------------------------------------------------- Section
@pytest.mark.compile
def test_d256_attention_guards_por_and_zero_stack(tmp_path):
    # sm_120a must refuse head_dim=256 with E-TARGET
    with pytest.raises(EmitError) as exc_120:
        AttentionVariant(head_dim=256).program(target="sm_120a")
    assert exc_120.value.code == "E-TARGET"

    # Pinning q_stage=2 at head_dim=256 must be refused cleanly
    prog_bad = AttentionVariant(head_dim=256).program(name="r47_d256_badq2", target="sm_100f")
    prog_bad.pin({"tcgen05.q_stage": 2}, "test illegal q2 for d256")
    with pytest.raises(EmitError) as exc_q2:
        make_plan(prog_bad)
    assert exc_q2.value.code in ("E-PIN", "E-WS")

    # Uncapped Peled-POR BFS check
    prog_ok = AttentionVariant(head_dim=256, causal=True, softcap=50.0).program(name="r47_d256_por", target="sm_100f")
    plan = make_plan(prog_ok)
    assert plan["tcgen05.q_stage"] == 1
    assert plan["tcgen05.tmem_cols"] == 512
    spec = build_tcgen05_attn_spec(prog_ok, plan)
    assert spec.tmem_offset("tO") == 128
    vr = spec.verify(stage_cap=None)
    assert vr["ok"] is True and vr["bfs"]["truncated"] is False

    # Compile & 0 B stack check on sm_100f and sm_103f
    driver = '''
import json, sys
from pathlib import Path
from sleek.dsl import build
from sleek.dsl.attention import AttentionVariant
from tests.dsl.test_dsl_mixed_fp4_grouped import _ptxas_stack_bytes

var = AttentionVariant({vargs})
prog = var.program(name="{name}", target="{target}")
out_dir = Path(sys.argv[1])
res = build(prog, out_dir)
ptx = next(p for p in out_dir.rglob("*.ptx") if p.is_file())
stack, regs = _ptxas_stack_bytes(ptx, res["target"])
print(json.dumps({{
    "target": res["target"],
    "lint": res["lint"]["kernel"],
    "stack": stack,
    "regs": regs,
}}))
'''
    cases = [
        ("r47_d256_causal_100", "sm_100f", "head_dim=256, causal=True"),
        ("r47_d256_softcap_100", "sm_100f", "head_dim=256, causal=True, softcap=50.0"),
        ("r47_d256_full_alibi_103", "sm_103f", "head_dim=256, causal=False, alibi=True, sink_logit=0.5"),
    ]
    for name, tgt, vargs in cases:
        d = tmp_path / name
        d.mkdir()
        out = _compile_in_subproc(driver.format(name=name, target=tgt, vargs=vargs), d)
        assert out["target"] == tgt, out
        assert out["lint"] == "pass", out
        assert out["stack"] == 0, f"{name} spilled {out['stack']} B stack"
