# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Tests: hardware GPC-aware max_active_clusters query, manifest cluster_shape, and launch wiring."""
import pytest
from _helpers import has_cuda

import sleek
from sleek.dsl import BF16, MX8, dims, kernel, make_plan
from sleek.dsl._device import manifest as dsl_manifest


def test_manifest_records_cluster_shape_only_for_clustered_tcgen05():
    M, N, K = dims(M=2048, N=2048, K=1024)

    @kernel(name="r54_sm120_gemm", target="sm_120a")
    def sm120_gemm(a: BF16[M, K], b: BF16[N, K]):
        return {"c": BF16(a @ b.T)}

    @kernel(name="r54_sm100_2x1", target="sm_100a")
    def sm100_2x1(a: MX8[M, K], b: MX8[N, K]):
        return {"c": BF16(a @ b.T)}

    @kernel(name="r54_sm100_2x2", target="sm_100a")
    def sm100_2x2(a: MX8[M, K], b: MX8[N, K]):
        return {"c": BF16(a @ b.T)}

    sm100_2x2.pin({"tcgen05.cluster_shape_mn": (2, 2)}, "test 2x2")

    @kernel(name="r54_sm100_2x4", target="sm_100a")
    def sm100_2x4(a: MX8[M, K], b: MX8[N, K]):
        return {"c": BF16(a @ b.T)}

    sm100_2x4.pin({"tcgen05.cluster_shape_mn": (2, 4)}, "test 2x4")

    meta = {"obj": "k.o", "header": "k.h", "prefix": "k", "mac": "launch"}

    m120 = dsl_manifest.describe(sm120_gemm, meta)
    mac120 = next(a for a in m120["launch_arguments"] if a["name"] == "max_active_clusters")
    assert "cluster_shape" not in mac120

    m21 = dsl_manifest.describe(sm100_2x1, meta)
    p21 = make_plan(sm100_2x1)
    mac21 = next(a for a in m21["launch_arguments"] if a["name"] == "max_active_clusters")
    c21 = tuple(int(x) for x in p21["tcgen05.cluster_shape_mn"])
    if c21[0] * c21[1] > 1:
        assert mac21["cluster_shape"] == list(c21)
    else:
        assert "cluster_shape" not in mac21

    m22 = dsl_manifest.describe(sm100_2x2, meta)
    mac22 = next(a for a in m22["launch_arguments"] if a["name"] == "max_active_clusters")
    assert mac22["cluster_shape"] == [2, 2]

    m24 = dsl_manifest.describe(sm100_2x4, meta)
    mac24 = next(a for a in m24["launch_arguments"] if a["name"] == "max_active_clusters")
    assert mac24["cluster_shape"] == [2, 4]


def test_launch_mac_scales_by_cluster_ctas_and_falls_back(monkeypatch):
    from sleek import _hosted_launch as hl

    calls = []

    def fake_mac(cm, cn, threads, smem):
        calls.append((cm, cn, threads, smem))
        return {(2, 1): 72, (2, 2): 32, (2, 4): 16}[(cm, cn)]

    monkeypatch.setattr(hl._native, "max_active_clusters", fake_mac)
    monkeypatch.setattr(hl, "_sm_count", lambda: 148)

    # No cluster_shape -> raw SM count
    assert hl._launch_mac({"threads": 192, "launch_arguments": [{"name": "max_active_clusters"}]}) == 148
    assert calls == []

    # (2, 2) -> 32 clusters * 4 CTAs = 128 (so kernel's 128 // 4 == 32 resident Wave-1 clusters)
    man22 = {"threads": 192, "launch_arguments": [{"name": "max_active_clusters", "cluster_shape": [2, 2]}]}
    assert hl._launch_mac(man22) == 128
    assert calls[-1] == (2, 2, 192, None)

    # (2, 4) -> 16 clusters * 8 CTAs = 128 (so kernel's 128 // 8 == 16 resident Wave-1 clusters)
    man24 = {"threads": 192, "launch_arguments": [{"name": "max_active_clusters", "cluster_shape": [2, 4]}]}
    assert hl._launch_mac(man24) == 128
    assert calls[-1] == (2, 4, 192, None)

    # Graceful fallback if driver query fails (e.g. pre-Hopper GPU or capture)
    def boom(*_args):
        raise RuntimeError("unsupported")

    monkeypatch.setattr(hl._native, "max_active_clusters", boom)
    assert hl._launch_mac(man22) == 148


@pytest.mark.gpu
@pytest.mark.skipif(not has_cuda(), reason="requires CUDA GPU")
def test_live_gpu_max_active_clusters_and_runner_parity():
    from sleek.remote.runner import _CudaDriver

    props = sleek.cuda.get_device_properties()
    sms = int(props.multi_processor_count)

    # 1x1 at 1 CTA/SM equals SM count
    assert sleek.cuda.max_active_clusters(1, 1) == sms
    # Repeated call hits Rust cache cleanly
    assert sleek.cuda.max_active_clusters(1, 1) == sms

    if props.major >= 9:
        c21 = sleek.cuda.max_active_clusters(2, 1)
        c22 = sleek.cuda.max_active_clusters(2, 2)
        c24 = sleek.cuda.max_active_clusters(2, 4)
        assert 1 <= c21 <= sms // 2
        assert 1 <= c22 <= sms // 4
        assert 1 <= c24 <= sms // 8
        # Monotonicity: larger clusters never fit more active clusters than smaller ones
        assert c24 <= c22 <= c21 <= sms

        # Pure-ctypes runner._CudaDriver must match Rust _native 100%
        drv = _CudaDriver()
        assert drv.max_active_clusters(1, 1) == sms
        assert drv.max_active_clusters(2, 1) == c21
        assert drv.max_active_clusters(2, 2) == c22
        assert drv.max_active_clusters(2, 4) == c24

    # Invalid arguments rejected cleanly
    with pytest.raises(sleek.CudaError):
        sleek.cuda.max_active_clusters(0, 2)
    with pytest.raises(sleek.CudaError):
        sleek.cuda.max_active_clusters(4, 8)
    with pytest.raises(sleek.CudaError):
        sleek.cuda.max_active_clusters(2, 2, threads=0)
