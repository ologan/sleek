# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Verification tests: 2-CTA tcgen05 var_m_nn (dgrad) plan, uncapped Peled POR BFS, manifest & AOT preflight."""
import json

import pytest


def test_2cta_dgrad_plan_por_and_manifest_cpu():
    from sleek.dsl._core.plan.core import make_plan
    from sleek.dsl._core.ws.tcgen05_grouped import build_tcgen05_grouped_spec
    from sleek.dsl._device.manifest import describe
    from sleek.remote.aot_cache import resolve_program

    for tgt in ("sm_100f", "sm_103f"):
        prog, _ = resolve_program("grouped_bf16_dgrad", target=tgt)
        prog.target = tgt
        # Default stays cta_group=1 (zero lock churn)
        p1 = make_plan(prog)
        assert int(p1["grouped_gemm.cta_group"]) == 1
        assert tuple(p1["grouped_gemm.tile_mnk"]) == (128, 256, 64)

        # Pin cta_group=2 -> 256x256x64 2-CTA cluster=(2,1,1), Peled POR verified!
        prog.pin({"grouped_gemm.cta_group": 2}, "test 2cta dgrad")
        p2 = make_plan(prog)
        assert int(p2["grouped_gemm.cta_group"]) == 2
        assert tuple(p2["grouped_gemm.tile_mnk"]) == (256, 256, 64)
        assert int(p2["grouped_gemm.acc_stages"]) == 1

        spec = build_tcgen05_grouped_spec(prog, p2)
        assert spec.cta_group == 2 and spec.cluster_shape == (2, 1, 1)
        res = spec.verify(stage_cap=None)
        assert res["ok"] and not res["bfs"]["truncated"]

        man = describe(
            prog,
            {
                "plan": p2,
                "target": tgt,
                "mac": "launch",
                "obj": "o",
                "header": "h",
                "prefix": "p",
            },
        )
        mac = next(x for x in man["launch_arguments"] if x["name"] == "max_active_clusters")
        assert mac["cluster_shape"] == [2, 1]


@pytest.mark.compile
def test_2cta_dgrad_cpu_aot_0b_stack_fence_lint_and_sass():
    from sleek.remote.aot_cache import compile_program_aot

    art = compile_program_aot(
        "grouped_bf16_dgrad",
        target="sm_100f",
        pins={"grouped_gemm.cta_group": 2},
        with_sass=True,
    )
    assert art.so_path.is_file()
    assert int(art.stack_bytes or 0) == 0, f"expected 0 B stack, got {art.stack_bytes}"
    assert art.lint and art.lint.get("lint") == "pass", f"fence_lint failed: {art.lint}"
    assert art.lint.get("control_lint") == "fail", f"expected control_lint=fail, got {art.lint}"
    assert art.insn_counts and int(art.insn_counts.get("UTCHMMA", 0)) > 0
    man = json.loads(art.manifest_path.read_text(encoding="utf-8"))
    mac = next(x for x in man["launch_arguments"] if x["name"] == "max_active_clusters")
    assert mac["cluster_shape"] == [2, 1]
