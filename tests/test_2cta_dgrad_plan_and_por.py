# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""CPU tests for 2-CTA tcgen05 var_m_nn (dgrad) MoE grouped GEMM plan, Peled POR BFS, and manifest."""


def test_2cta_dgrad_plan_por_and_manifest():
    from sleek.dsl._core.plan.core import make_plan
    from sleek.dsl._core.ws.tcgen05_grouped import build_tcgen05_grouped_spec
    from sleek.dsl._device.manifest import describe
    from sleek.remote.aot_cache import resolve_program

    for tgt in ("sm_100f", "sm_103f"):
        prog, _ = resolve_program("grouped_bf16_dgrad", target=tgt)
        prog.target = tgt
        p1 = make_plan(prog)
        assert int(p1["grouped_gemm.cta_group"]) == 1
        assert tuple(p1["grouped_gemm.tile_mnk"]) == (128, 256, 64)

        prog.pin({"grouped_gemm.cta_group": 2}, "opt-in 2-CTA dgrad")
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
