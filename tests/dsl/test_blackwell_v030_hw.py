# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""v0.3.0 Blackwell hardware feature tests (Wave 2b):
  - FIELD_ALIASES backward-compat (tcgen05.attn_ptx_softmax -> tcgen05.attn_softmax_v2, 0 lock churn)
  - MoE Grouped GEMM: online_tma_desc (SLK-FENCE-006 pass / control fail), clc, zero-pad threads=192/256,
    explicit refusal of var_k FP4 (E-LAYOUT)
  - sm10x/gemm & sm12x/gemm: fallback_cluster_shape_mn, tma_cache_policy, tma_prefetch (0 B spills, lint PASS)
  - Rust driver FFI constant: CU_CLUSTER_SCHEDULING_POLICY_RUBIN_DSMEM_LOCALITY = 3
"""
import json
import sys
import tempfile
from pathlib import Path

import pytest

from sleek.dsl import EmitError, make_plan
from sleek.dsl._core.emit.sm12x.gemm import emit
from sleek.dsl._core.plan.core import FIELD_ALIASES, LOCK_SCHEMA
from sleek.dsl._core.ws.tcgen05_grouped import build_tcgen05_grouped_spec
from sleek.remote.aot_cache import compile_program_aot, resolve_program

REPO = Path(__file__).resolve().parents[2]
DSL_TESTS = REPO / "tests" / "dsl"
if str(DSL_TESTS) not in sys.path:
    sys.path.insert(0, str(DSL_TESTS))


def test_attn_softmax_v2_alias_and_zero_lock_churn():
    assert FIELD_ALIASES["tcgen05.attn_softmax_v2"] == "tcgen05.attn_ptx_softmax"
    assert LOCK_SCHEMA == 15
    lock_names = (
        "attn_prefill_tc_gqa_d64",
        "attn_prefill_tc_gqa_d128",
        "attn_prefill_tc_gqa_b128_d64",
        "attn_prefill_tc_gqa_b128_d128",
    )
    for nm in lock_names:
        lock_path = REPO / "locks" / "sm_100f" / f"{nm}.lock.json"
        lock = json.loads(lock_path.read_text(encoding="utf-8"))
        assert lock["fields"]["tcgen05.attn_ptx_softmax"] is True
        prog, _ = resolve_program(nm, target="sm_100f")
        prog.target = "sm_100f"
        pl = make_plan(prog)
        assert pl["tcgen05.attn_ptx_softmax"] is True
        assert pl["tcgen05.attn_softmax_v2"] is True
        if nm == "attn_prefill_tc_gqa_b128_d128":
            assert pl.hash() == "93c19d6451cd8d9d"
        pl.check_schedule_lock(lock)
        # Forward alias accepted in overrides
        pl_alias = make_plan(prog, overrides={"tcgen05.attn_softmax_v2": True})
        assert pl_alias.hash() == pl.hash()


def test_rubin_dsmem_locality_driver_constant():
    ffi_rs = (REPO / "crates" / "sleek-native" / "src" / "driver" / "ffi.rs").read_text(encoding="utf-8")
    assert "pub const CU_CLUSTER_SCHEDULING_POLICY_RUBIN_DSMEM_LOCALITY: c_uint = 3;" in ffi_rs


def test_grouped_gemm_v030_plans_por_and_refusals():
    for nm, pins, exp_threads, exp_clc in [
        ("grouped_bf16_gemm", {}, 288, False),
        ("grouped_bf16_gemm", {"grouped_gemm.threads": 192}, 192, False),
        ("grouped_bf16_gemm", {"grouped_gemm.tile_schedule": "clc"}, 288, True),
        ("grouped_mx8_gemm", {"grouped_gemm.threads": 256}, 256, False),
        ("grouped_mx8_gemm", {"grouped_gemm.tile_schedule": "clc"}, 288, True),
    ]:
        prog, _ = resolve_program(nm, target="sm_100f")
        prog.target = "sm_100f"
        pl = make_plan(prog, overrides=pins)
        assert int(pl["grouped_gemm.threads"]) == exp_threads
        assert int(pl["threads"]) == exp_threads
        spec = build_tcgen05_grouped_spec(prog.graph, pl)
        assert spec.use_clc is exp_clc
        por = spec.verify(stage_cap=None)
        assert por["ok"] and not por["bfs"]["truncated"], f"{nm} {pins} POR failed: {por}"

    # Invalid pairings must fail loud
    prog_bf, _ = resolve_program("grouped_bf16_gemm", target="sm_100f")
    prog_bf.target = "sm_100f"
    with pytest.raises((ValueError, EmitError)):
        make_plan(prog_bf, overrides={"grouped_gemm.tile_schedule": "clc", "grouped_gemm.threads": 192})

    prog_d, _ = resolve_program("grouped_bf16_dgrad", target="sm_100f")
    prog_d.target = "sm_100f"
    with pytest.raises((ValueError, EmitError)):
        make_plan(prog_d, overrides={"grouped_gemm.cta_group": 2, "grouped_gemm.tile_schedule": "clc"})


def test_grouped_gemm_var_k_fp4_refused():
    from sleek.dsl import BF16, E2M1, dims, ex, kernel

    TK, K = dims(TK=1024, K=1024)
    with pytest.raises(EmitError) as exc_mx:
        @kernel(target="sm_100f")
        def _bad_mx(a: E2M1[TK, K]):
            return {"y": BF16(ex.grouped_matmul(a, mode="var_k", precision="mxfp4"))}
    assert exc_mx.value.code == "E-LAYOUT"
    with pytest.raises(EmitError) as exc_nv:
        @kernel(target="sm_100f")
        def _bad_nv(a: E2M1[TK, K]):
            return {"y": BF16(ex.grouped_matmul(a, mode="var_k", precision="nvfp4"))}
    assert exc_nv.value.code in ("E-LAYOUT", "E-TYPE")


@pytest.mark.compile
def test_grouped_gemm_v030_aot_zero_spill_and_lint():
    for nm, pins in [
        ("grouped_bf16_gemm", {"grouped_gemm.threads": 192}),
        ("grouped_bf16_gemm", {"grouped_gemm.tile_schedule": "clc"}),
        ("grouped_bf16_gemm", {"grouped_gemm.pdl": True}),
        ("grouped_mx8_gemm", {"grouped_gemm.threads": 256}),
        ("grouped_mx8_gemm", {"grouped_gemm.tile_schedule": "clc"}),
    ]:
        art = compile_program_aot(nm, target="sm_100f", pins=pins, with_sass=False)
        assert int(art.stack_bytes or 0) == 0, f"{nm} {pins} stack={art.stack_bytes}"
        assert art.lint and art.lint.get("lint") == "pass", f"{nm} {pins} lint={art.lint}"


@pytest.mark.compile
def test_grouped_gemm_online_tma_desc_slk_fence_006_pass_and_control_fail():
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream

    import sleek_ptx.fence_lint as fl

    for nm in ("grouped_bf16_gemm", "grouped_bf16_wgrad"):
        prog, _ = resolve_program(nm, target="sm_100f")
        prog.target = "sm_100f"
        pl = make_plan(prog, overrides={"grouped_gemm.online_tma_desc": True})
        src = emit(prog.graph, pl)
        tmp = Path(tempfile.mkdtemp(prefix=f"sleek_otma_{nm}_"))
        mod_p = tmp / f"{nm}_otma.py"
        mod_p.write_text(src, encoding="utf-8")
        ns: dict = {}
        exec(compile(src, str(mod_p), "exec"), ns)

        for racy in (False, True):
            host = ns["make_kernel"](allow_racy=racy)
            out_d = tmp / f"racy_{racy}"
            out_d.mkdir()
            a = make_fake_compact_tensor(cutlass.BFloat16, (256, 128), stride_order=(1, 0), assumed_align=16)
            b = make_fake_compact_tensor(cutlass.BFloat16, (512, 128), stride_order=(1, 0), assumed_align=16)
            offs = make_fake_compact_tensor(cutlass.Int32, (5,), assumed_align=16)
            y = make_fake_compact_tensor(cutlass.BFloat16, (256, 256), stride_order=(1, 0), assumed_align=16)
            tma_ws = make_fake_compact_tensor(cutlass.Int64, (256, 16), stride_order=(1, 0), assumed_align=128)
            s = make_fake_stream()
            cute.compile(
                host, a, b, offs, y, cutlass.Int32(8), tma_ws, s,
                options=f"--keep-ptx --dump-dir={out_d} --gpu-arch=sm_100f",
            )
            ptx_text = next(out_d.glob("*.ptx")).read_text(encoding="utf-8")
            assert "tensormap.replace" in ptx_text
            rep = fl.lint_text(ptx_text)
            assert rep and rep[0]["tensormap"]["updates"] > 0
            violations = rep[0]["tensormap"]["violations"]
            if not racy:
                assert violations == [], f"{nm} fenced online_tma_desc failed SLK-FENCE-006: {violations}"
                assert "tensormap.cp_fenceproxy" in ptx_text
                assert "fence.proxy.tensormap::generic.acquire.gpu" in ptx_text
            else:
                assert violations, f"{nm} unfenced control unexpectedly passed SLK-FENCE-006"


@pytest.mark.compile
def test_gemm_tma_cache_policy_prefetch_and_fallback_cluster():
    import re
    import subprocess

    import catalog
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream

    import sleek_ptx.fence_lint as fl

    for nm, tgt, pins, must_contain in [
        (
            "bf16_gemm_f32_acc",
            "sm_100f",
            {
                "tcgen05.cta_group": 1,
                "tcgen05.cluster_shape_mn": (1, 1),
                "tcgen05.fallback_cluster_shape_mn": (1, 1),
                "tcgen05.tma_cache_policy": "evict_first",
                "tcgen05.tma_prefetch": True,
            },
            ("L2::evict_first", "cp.async.bulk.prefetch.tensor"),
        ),
        (
            "bf16_gemm_f32_acc",
            "sm_120a",
            {"tma_cache_policy": "evict_last", "tma_prefetch": True},
            ("L2::evict_last", "cp.async.bulk.prefetch.tensor"),
        ),
    ]:
        prog = catalog.program(nm)
        prog.target = tgt
        pl = make_plan(prog, overrides=pins)
        src = emit(prog.graph, pl)
        out_d = Path(tempfile.mkdtemp(prefix=f"sleek_gemm_v030_{tgt}_"))
        mod_p = out_d / f"{nm}.py"
        mod_p.write_text(src, encoding="utf-8")
        ns: dict = {}
        exec(compile(src, str(mod_p), "exec"), ns)
        host = ns["make_kernel"]()
        a = make_fake_compact_tensor(cutlass.BFloat16, (1024, 1024, 1), stride_order=(1, 0, 2), assumed_align=16)
        b = make_fake_compact_tensor(cutlass.BFloat16, (1024, 1024, 1), stride_order=(1, 0, 2), assumed_align=16)
        c = make_fake_compact_tensor(cutlass.Float32, (1024, 1024, 1), stride_order=(1, 0, 2), assumed_align=16)
        d = make_fake_compact_tensor(cutlass.Float32, (1024, 1024, 1), stride_order=(1, 0, 2), assumed_align=16)
        s = make_fake_stream()
        comp_fn = cute.compile[cute.FrontendNext] if hasattr(cute, "FrontendNext") else cute.compile
        comp_fn(host, a, b, c, d, cutlass.Int32(70), s, options=f"--keep-ptx --dump-dir={out_d} --gpu-arch={tgt}")
        ptx_files = sorted(out_d.glob("*.ptx"))
        assert ptx_files, f"{nm}@{tgt}: no PTX emitted"
        ptx_txt = "\n".join(p.read_text(encoding="utf-8") for p in ptx_files)
        for tok in must_contain:
            assert tok in ptx_txt, f"{nm}@{tgt} missing {tok!r} in emitted PTX"
        rep = fl.lint_text(ptx_txt)
        for krep in rep:
            assert krep.get("bulk", {}).get("violations", []) == [], f"{nm}@{tgt} bulk violations: {krep}"
        pr = subprocess.run(
            ["ptxas", f"-arch={tgt}", "-v", "-o", str(out_d / "k.cubin"), str(ptx_files[0])],
            capture_output=True, text=True, check=True,
        )
        m_stk = re.search(r"(\d+)\s+bytes stack frame", pr.stderr)
        assert (int(m_stk.group(1)) if m_stk else 0) == 0, f"{nm}@{tgt} stack spill: {pr.stderr}"


def test_sm10x_fallback_cluster_invalid_divisor_rejected():
    import catalog

    prog = catalog.program("bf16_gemm_f32_acc")
    prog.target = "sm_100f"
    with pytest.raises((ValueError, EmitError)):
        make_plan(
            prog,
            overrides={
                "tcgen05.cluster_shape_mn": (1, 1),
                "tcgen05.fallback_cluster_shape_mn": (2, 1),
            },
        )
    # Multicast cluster (2,1) with cta_group=1 cannot shrink to fallback (1,1).
    with pytest.raises((ValueError, EmitError), match="multicast cluster"):
        make_plan(
            prog,
            overrides={
                "tcgen05.cta_group": 1,
                "tcgen05.cluster_shape_mn": (2, 1),
                "tcgen05.fallback_cluster_shape_mn": (1, 1),
            },
        )


def test_adv_v1_grouped_online_tma_and_alias_lock_regressions():
    import hashlib
    import json

    import catalog

    from sleek.dsl._core.plan.core import FIELD_ALIASES

    # 1. online_tma_desc=True rejected with tile_schedule='clc' and cta_group=2.
    gg = catalog.program("grouped_bf16_gemm")
    gg.target = "sm_100f"
    with pytest.raises((ValueError, EmitError), match="clc"):
        make_plan(gg, overrides={"grouped_gemm.online_tma_desc": True, "grouped_gemm.tile_schedule": "clc"})
    with pytest.raises((ValueError, EmitError), match="cta_group=2"):
        make_plan(gg, overrides={"grouped_gemm.online_tma_desc": True, "grouped_gemm.cta_group": 2})

    # 2. FIELD_ALIASES conflicts fail loud in make_plan; untampered alias-hashed numeric lock passes.
    attn = catalog.program("attn_prefill_tc_gqa_b128_d128")
    attn.target = "sm_100f"
    alias_k = next(iter(FIELD_ALIASES))
    canon_k = FIELD_ALIASES[alias_k]
    with pytest.raises(EmitError, match="conflicting overrides"):
        make_plan(attn, overrides={alias_k: False, canon_k: True})

    pl = make_plan(attn)
    n_lock = pl.numeric_plan().lock_dict()
    if canon_k in n_lock["fields"]:
        aliased_fields = {
            (alias_k if k == canon_k else k): v
            for k, v in n_lock["fields"].items()
        }
        n_lock["fields"] = aliased_fields
        n_lock["hash"] = hashlib.sha256(json.dumps(aliased_fields, sort_keys=True).encode("utf-8")).hexdigest()[:16]
        pl.check_numeric_lock(n_lock)
    else:
        pl.check_numeric_lock(n_lock)
    # Schedule lock with legacy alias field name and conflicting pair fails loud.
    s_lock = pl.schedule_lock_dict()
    if canon_k in s_lock["fields"]:
        s_lock["fields"][alias_k] = not s_lock["fields"][canon_k]
        with pytest.raises(EmitError, match="conflicting alias"):
            pl.check_schedule_lock(s_lock)
