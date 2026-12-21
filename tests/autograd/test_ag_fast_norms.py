# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Fast Blackwell norms, vectorized cross-entropy backward, and single-pass cta_rows autograd tests."""
from __future__ import annotations

import numpy as np
import pytest
from _helpers import bf16_round_f32 as _to_bf16_roundtrip, has_cuda, has_torch

import sleek
import sleek.autograd as ag
from sleek.autograd._fast_norms import (
    FAST_NORM_MAX_CTAS,
    compile_gqa_fold_dkv_cubin,
    compile_partial_dw_reduce_cubin,
    compile_rmsnorm_bwd_fused_cubin,
    compile_xent_bwd_vec4_cubin,
    get_fast_rmsnorm_bwd_kernels,
    get_fast_xent_bwd_vec4_kernel,
    norm_bwd_v4_chunks,
)

TARGETS = ("sm_120a", "sm_100f", "sm_103f")


def _rel_l2(a: np.ndarray, b: np.ndarray) -> float:
    a64 = np.asarray(a, dtype=np.float64)
    b64 = np.asarray(b, dtype=np.float64)
    return float(np.linalg.norm(a64 - b64) / max(np.linalg.norm(b64), 1e-12))


@pytest.mark.compile
@pytest.mark.parametrize("target", TARGETS)
def test_r84_fast_norms_zero_spill_all_targets(target: str):
    for with_dh_in in (False, True):
        for dt_w in ("bfloat16", "float32"):
            for two_dx in (False, True):
                for nc in (1, 2, 4):
                    kn, cubin, stats, _ = compile_rmsnorm_bwd_fused_cubin(
                        target, with_dh_in, dt_w, two_dx, nc, allow_spill=False
                    )
                    assert len(cubin) > 0, kn
                    assert stats["stack_bytes"] == 0, (target, kn, stats)
                    assert stats["spill_loads"] == 0 and stats["spill_stores"] == 0, (target, kn, stats)
    for dt_out in ("bfloat16", "float32"):
        kn, cubin, stats, _ = compile_partial_dw_reduce_cubin(target, dt_out, allow_spill=False)
        assert len(cubin) > 0 and stats["stack_bytes"] == 0, (target, kn, stats)
    for dt_t in ("int32", "int64"):
        kn, cubin, stats, _ = compile_xent_bwd_vec4_cubin(target, dt_t, allow_spill=False)
        assert len(cubin) > 0 and stats["stack_bytes"] == 0, (target, kn, stats)
    kn, cubin, stats, _ = compile_gqa_fold_dkv_cubin(target, allow_spill=False)
    assert len(cubin) > 0 and stats["stack_bytes"] == 0, (target, kn, stats)


@pytest.mark.compile
def test_r84_cta_rows_rmean_and_col_in_compile_zero_spill():
    from sleek.autograd._gpu_kernels import _KernelCache, _make_add_rmsnorm_fwd, _make_rmsnorm_fwd, _make_xent_fwd

    kc = _KernelCache(target="sm_120a", allow_spill=False)
    for fn, args, kw in (
        (_make_rmsnorm_fwd, (kc, "bfloat16", "bfloat16", "bfloat16", 1024, 2048, 1e-5), {"save_rstd": True}),
        (_make_add_rmsnorm_fwd, (kc, "bfloat16", "bfloat16", "float32", "bfloat16", 1024, 1024, 1e-5), {"save_rstd": True}),
        (_make_xent_fwd, (kc, "bfloat16", "int64", 512, 8192), {"save_lse": True}),
    ):
        ck = fn(*args, **kw)
        rep = ck.inspect()
        assert rep.preflight_ok and rep.stack_bytes == 0 and rep.fence_lint != "fail", (ck.name, rep)


@pytest.mark.gpu
@pytest.mark.skipif(not has_cuda(), reason="CUDA required")
@pytest.mark.parametrize("d", [512, 1024, 2048, 4096])
@pytest.mark.parametrize("dt_w", ["bfloat16", "float32"])
@pytest.mark.parametrize("with_dh_in,two_dx", [(False, False), (True, False), (False, True), (True, True)])
def test_r84_fast_rmsnorm_bwd_gpu_parity_and_determinism(d: int, dt_w: str, with_dh_in: bool, two_dx: bool):
    rng = np.random.default_rng(8400 + d + (1 if with_dh_in else 0) + (2 if two_dx else 0))
    m = 137
    h_np = _to_bf16_roundtrip(rng.standard_normal((m, d)).astype(np.float32) * 0.5)
    dy_np = _to_bf16_roundtrip(rng.standard_normal((m, d)).astype(np.float32) * 0.5)
    dh_np = _to_bf16_roundtrip(rng.standard_normal((m, d)).astype(np.float32) * 0.3)
    w_raw = (1.0 + 0.2 * rng.standard_normal((d,))).astype(np.float32)
    w_np = _to_bf16_roundtrip(w_raw) if dt_w == "bfloat16" else w_raw
    eps = 1e-5

    # Exact float64 oracle
    h64 = h_np.astype(np.float64)
    dy64 = dy_np.astype(np.float64)
    w64 = w_np.astype(np.float64)
    rstd64 = 1.0 / np.sqrt(np.mean(h64 * h64, axis=-1, keepdims=True) + eps)
    xh64 = h64 * rstd64
    dyw64 = dy64 * w64[None, :]
    dot64 = np.mean(dyw64 * xh64, axis=-1, keepdims=True)
    dx_ref = (dyw64 - xh64 * dot64) * rstd64 + (dh_np.astype(np.float64) if with_dh_in else 0.0)
    dw_ref = np.sum(dy64 * xh64, axis=0)

    h_g = sleek.from_numpy(h_np).to(sleek.bfloat16).to("cuda")
    dy_g = sleek.from_numpy(dy_np).to(sleek.bfloat16).to("cuda")
    dh_g = sleek.from_numpy(dh_np).to(sleek.bfloat16).to("cuda")
    w_g = sleek.from_numpy(w_np).to(sleek.bfloat16 if dt_w == "bfloat16" else sleek.float32).to("cuda")
    rstd_g = sleek.from_numpy(rstd64.reshape(-1).astype(np.float32)).to("cuda")

    gx = min(m, FAST_NORM_MAX_CTAS)
    nk_bwd, nk_red = get_fast_rmsnorm_bwd_kernels(None, with_dh_in, dt_w, two_dx, norm_bwd_v4_chunks(d), False)

    def _run():
        dx_g = sleek.empty((m, d), dtype=sleek.bfloat16, device="cuda")
        dr_g = sleek.empty((m, d), dtype=sleek.bfloat16, device="cuda") if two_dx else None
        dwp_g = sleek.empty((gx, d), dtype=sleek.float32, device="cuda")
        dw_g = sleek.empty((d,), dtype=sleek.bfloat16 if dt_w == "bfloat16" else sleek.float32, device="cuda")
        args = [("u64", int(h_g.data_ptr())), ("u64", int(w_g.data_ptr())), ("u64", int(dy_g.data_ptr()))]
        if with_dh_in:
            args.append(("u64", int(dh_g.data_ptr())))
        args.extend([("u64", int(rstd_g.data_ptr())), ("u64", int(dx_g.data_ptr()))])
        if two_dx:
            args.append(("u64", int(dr_g.data_ptr())))
        args.extend([("u64", int(dwp_g.data_ptr())), ("u32", m), ("u32", d), ("u32", gx), ("f32", 1.0 / float(d))])
        nk_bwd.launch((gx, 1, 1), (256, 1, 1), args)
        nk_red.launch(
            ((d + 255) // 256, 1, 1),
            (256, 1, 1),
            [("u64", int(dwp_g.data_ptr())), ("u64", int(dw_g.data_ptr())), ("u32", gx), ("u32", d)],
        )
        sleek.cuda.synchronize()
        return dx_g, dr_g, dw_g

    dx1, dr1, dw1 = _run()
    dx2, dr2, dw2 = _run()

    dx_np = dx1.cpu().to(sleek.float32).numpy()
    dw_np = dw1.cpu().to(sleek.float32).numpy()
    assert _rel_l2(dx_np, dx_ref) < 8e-3
    assert _rel_l2(dw_np, dw_ref) < 8e-3
    # Bit-exact determinism
    assert np.array_equal(dx1.view(sleek.uint16).cpu().numpy(), dx2.view(sleek.uint16).cpu().numpy())
    if dt_w == "bfloat16":
        assert np.array_equal(dw1.view(sleek.uint16).cpu().numpy(), dw2.view(sleek.uint16).cpu().numpy())
    else:
        assert np.array_equal(dw1.view(sleek.uint32).cpu().numpy(), dw2.view(sleek.uint32).cpu().numpy())
    if two_dx:
        assert np.array_equal(dx1.view(sleek.uint16).cpu().numpy(), dr1.view(sleek.uint16).cpu().numpy())
        assert np.array_equal(dr1.view(sleek.uint16).cpu().numpy(), dr2.view(sleek.uint16).cpu().numpy())


@pytest.mark.gpu
@pytest.mark.skipif(not has_cuda(), reason="CUDA required")
@pytest.mark.parametrize("dt_t", ["int32", "int64"])
def test_r84_fast_xent_bwd_vec4_gpu_parity(dt_t: str):
    rng = np.random.default_rng(8410 if dt_t == "int32" else 8411)
    m, v = 128, 4096
    lg_np = _to_bf16_roundtrip(rng.standard_normal((m, v)).astype(np.float32) * 1.2)
    tg_np = rng.integers(0, v, size=(m,), dtype=np.int32 if dt_t == "int32" else np.int64)
    dl_np = np.array([1.75], dtype=np.float32)

    lg64 = lg_np.astype(np.float64)
    mx = np.max(lg64, axis=-1, keepdims=True)
    lse64 = mx[:, 0] + np.log(np.sum(np.exp(lg64 - mx), axis=-1))
    probs = np.exp(lg64 - lse64[:, None])
    probs[np.arange(m), tg_np] -= 1.0
    dx_ref = probs * (float(dl_np[0]) / float(m))

    lg_g = sleek.from_numpy(lg_np).to(sleek.bfloat16).to("cuda")
    tg_g = sleek.from_numpy(tg_np).to("cuda")
    lse_g = sleek.from_numpy(lse64.astype(np.float32)).to("cuda")
    dl_g = sleek.from_numpy(dl_np).to("cuda")
    dx_g = sleek.empty((m, v), dtype=sleek.bfloat16, device="cuda")

    nk = get_fast_xent_bwd_vec4_kernel(None, dt_t, False)
    nk.launch(
        (m, 1, 1),
        (256, 1, 1),
        [
            ("u64", int(lg_g.data_ptr())),
            ("u64", int(tg_g.data_ptr())),
            ("u64", int(lse_g.data_ptr())),
            ("u64", int(dl_g.data_ptr())),
            ("u64", int(dx_g.data_ptr())),
            ("u32", m),
            ("u32", v),
            ("f32", 1.0 / float(m)),
        ],
    )
    sleek.cuda.synchronize()
    assert _rel_l2(dx_g.cpu().to(sleek.float32).numpy(), dx_ref) < 8e-3


@pytest.mark.gpu
@pytest.mark.skipif(not has_cuda(), reason="CUDA required")
def test_r84_autograd_cta_rows_graph_parity():
    def step(x, r, w):
        y, _h = ag.add_rms_norm(x, r, w, eps=1e-5)
        return ag.sum_all(y)

    rng = np.random.default_rng(8440)
    x_np = rng.standard_normal((64, 1024)).astype(np.float32) * 0.2
    r_np = rng.standard_normal((64, 1024)).astype(np.float32) * 0.2
    w_np = np.ones((1024,), dtype=np.float32)
    tr = ag.Trainer(
        step,
        batch_specs={"x": ((64, 1024), "bfloat16"), "r": ((64, 1024), "bfloat16")},
        params={"w": sleek.from_numpy(w_np).to(sleek.bfloat16).to("cuda")},
        optimizer="adamw",
        lr=1e-3,
    )
    rep = tr.verify_graph_parity({"x": x_np, "r": r_np}, strict=True)
    assert rep.passed and rep.loss_bit_exact, rep


@pytest.mark.gpu
@pytest.mark.skipif(not (has_torch() and has_cuda()), reason="PyTorch CUDA required")
def test_r84_torch_add_rms_and_xent_parity():
    import torch
    import torch.nn.functional as F

    import sleek.torch as st

    torch.manual_seed(8450)
    dev = "cuda"
    for dt_w in (torch.bfloat16, torch.float32):
        for use_h in (False, True):
            x = torch.randn((512, 1024), device=dev, dtype=torch.bfloat16, requires_grad=True)
            r = torch.randn((512, 1024), device=dev, dtype=torch.bfloat16, requires_grad=True)
            w = torch.randn((1024,), device=dev, dtype=dt_w, requires_grad=True)
            dy = torch.randn((512, 1024), device=dev, dtype=torch.bfloat16)
            dh = torch.randn((512, 1024), device=dev, dtype=torch.bfloat16)

            xr, rr, wr = x.detach().clone().requires_grad_(True), r.detach().clone().requires_grad_(True), w.detach().clone().requires_grad_(True)
            h_ref = xr + rr
            y_ref = F.rms_norm(h_ref, (1024,), wr.to(torch.bfloat16), eps=1e-5)
            loss_ref = (y_ref * dy).sum() + ((h_ref * dh).sum() if use_h else 0.0)
            loss_ref.backward()

            y_sl, h_sl = st.add_rms_norm(x, r, w, eps=1e-5)
            loss_sl = (y_sl * dy).sum() + ((h_sl * dh).sum() if use_h else 0.0)
            loss_sl.backward()

            assert _rel_l2(y_sl.float().detach().cpu().numpy(), y_ref.float().detach().cpu().numpy()) < 5e-3
            assert _rel_l2(x.grad.float().cpu().numpy(), xr.grad.float().cpu().numpy()) < 8e-3
            assert _rel_l2(r.grad.float().cpu().numpy(), rr.grad.float().cpu().numpy()) < 8e-3
            assert _rel_l2(w.grad.float().cpu().numpy(), wr.grad.float().cpu().numpy()) < 8e-3
