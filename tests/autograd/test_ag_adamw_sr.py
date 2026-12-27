# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Tests for generic Blackwell ``sleek.quant`` primitives, ``StaticArenaOptimizer``, and Masterless BF16-SR ``AdamW``."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest
from _helpers import (
    bf16_cuda_to_f32 as _bf16_to_f32,
    bf16_u16_to_f32,
    f32_to_bf16_u16,
    has_cuda,
    to_gpu_bf16 as _to_bf16_gpu,
)

import sleek
import sleek.autograd as ag
import sleek.quant as sq
from sleek.autograd._sr_ptx import (
    compile_adamw_bf16_sr_cubin,
    compile_tick_u32_cubin,
)


def _build_quant_probe_ptx(target: str) -> str:
    """Minimal pure-PTX kernel exercising every generic ``sleek.quant`` PTX emitter."""
    hw_rs = sq.supports_hw_bf16_sr(target)
    lines: list[str] = [
        ".version 8.8",
        f".target {target}",
        ".address_size 64",
        "",
        ".visible .entry sleek_quant_probe(",
        "    .param .u64 p_in,",
        "    .param .u64 p_out,",
        "    .param .u32 p_n,",
        "    .param .u32 p_seed",
        ") {",
        "    .reg .pred %p_ok, %p_cb, %p_b0, %p_b1, %p_b2, %p_b3, %p_fin;",
        "    .reg .b16 %tmp_h0, %sr_u16, %rn_u16;",
        "    .reg .u32 %r_tid, %r_cta, %r_ntid, %idx, %n, %seed, %step, %pid, %q_idx, %rng_u0, %tmp_u<4>;",
        "    .reg .b32 %rs_d, %rs_r;",
        "    .reg .u64 %rd_in, %rd_out, %tmp_rd0;",
        "    .reg .f32 %val, %q_lo, %q_hi, %q_mid, %dec, %tmp_f<4>, %cb_l0_<8>, %cb_l1_<4>, %cb_l2_<2>;",
        "    mov.u32 %r_tid, %tid.x;",
        "    mov.u32 %r_cta, %ctaid.x;",
        "    mov.u32 %r_ntid, %ntid.x;",
        "    mad.lo.u32 %idx, %r_cta, %r_ntid, %r_tid;",
        "    ld.param.u32 %n, [p_n];",
        "    setp.lt.u32 %p_ok, %idx, %n;",
        "    @!%p_ok bra EXIT;",
        "    ld.param.u64 %rd_in, [p_in];",
        "    ld.param.u64 %rd_out, [p_out];",
        "    ld.param.u32 %seed, [p_seed];",
        "    mov.u32 %step, 1;",
        "    mov.u32 %pid, 1;",
    ]
    sq.emit_ptx_load_elem(lines, "bfloat16", "%rd_in", "%idx", "%val", "%p_ok")
    sq.emit_ptx_bracket16(lines, sq.NF4_CODEBOOK, "%val", "%q_idx", "%q_lo", "%q_hi")
    sq.emit_ptx_decode16(lines, sq.NF4_CODEBOOK, "%q_idx", "%dec", "cb")
    lines.append("    add.f32 %q_mid, %q_lo, %q_hi;")
    lines.append("    mul.f32 %q_mid, %q_mid, 0f3F000000;")
    lines.append("    add.f32 %q_mid, %q_mid, %dec;")
    sq.emit_ptx_lowbias32(lines, "%rng_u0", "%seed", "%step", "%pid", "%idx", "0x00000000")
    sq.emit_ptx_store_param(
        lines,
        "bfloat16",
        "%rd_out",
        "%idx",
        "%q_mid",
        "%rng_u0",
        "%p_ok",
        stochastic_rounding=True,
        use_hw_cvt_rs=hw_rs,
    )
    lines.extend(["EXIT:", "    ret;", "}", ""])
    return "\n".join(lines)


def test_cpu_quant_codebook_caps_prng_and_bf16_sr():
    """Verify sleek.quant NF4 codebook, hardware SR caps, lowbias32 PRNG, and IEEE-safe BF16 SR."""
    assert len(sq.NF4_CODEBOOK) == 16
    assert sq.NF4_CODEBOOK[0] == -1.0 and sq.NF4_CODEBOOK[7] == 0.0 and sq.NF4_CODEBOOK[15] == 1.0
    assert list(sq.NF4_CODEBOOK) == sorted(sq.NF4_CODEBOOK)

    assert sq.supports_hw_bf16_sr("sm_100a") is True
    assert sq.supports_hw_bf16_sr("sm_103a") is True
    for tgt in ("sm_100f", "sm_103f", "sm_120a", "sm_121a"):
        assert sq.supports_hw_bf16_sr(tgt) is False

    # Determinism & distinctness across step / param_id / salt
    idx = np.arange(65536, dtype=np.uint32)
    r0 = sq.lowbias32_np(42, 1, 1, idx, salt=0)
    r0_dup = sq.lowbias32_np(42, 1, 1, idx, salt=0)
    r1 = sq.lowbias32_np(42, 2, 1, idx, salt=0)
    r2 = sq.lowbias32_np(42, 1, 2, idx, salt=0)
    r3 = sq.lowbias32_np(42, 1, 1, idx, salt=0x9E3779B9)
    np.testing.assert_array_equal(r0, r0_dup)
    assert not np.array_equal(r0, r1)
    assert not np.array_equal(r0, r2)
    assert not np.array_equal(r0, r3)
    assert len(np.unique(r0)) == len(idx)

    # Software BF16 stochastic rounding is unbiased for +/- sub-ULP values and preserves NaN/Inf/0
    for val in (1.0 + 1e-4, -1.0 - 1e-4, 0.3712345, -0.0023456, 0.0, 1.5):
        arr = np.full(len(idx), val, dtype=np.float32)
        out = bf16_u16_to_f32(sq.sr_f32_to_bf16_u16_np(arr, r0))
        if val in (0.0, 1.5):
            assert np.all(out == val)
        else:
            ulp = abs(val) * (2.0**-7)
            se = ulp / math.sqrt(len(idx))
            assert abs(float(np.mean(out)) - val) < 4.0 * se

    specials = np.array([0.0, -0.0, np.inf, -np.inf, np.nan], dtype=np.float32)
    out_sp = bf16_u16_to_f32(sq.sr_f32_to_bf16_u16_np(specials, np.full(5, 0xFFFF, dtype=np.uint32)))
    assert out_sp[0] == 0.0 and out_sp[1] == 0.0
    assert np.isposinf(out_sp[2]) and np.isneginf(out_sp[3]) and np.isnan(out_sp[4])

    # Generic error message check (no algorithm-specific leakage)
    with pytest.raises(TypeError, match="Unsupported dtype for PTX load/store"):
        sq.emit_ptx_load_elem([], "int8", "%rd", "%i", "%f", "%p")
    with pytest.raises(TypeError, match="Unsupported dtype for PTX load/store"):
        sq.emit_ptx_store_param([], "int8", "%rd", "%i", "%f", "%r", "%p", stochastic_rounding=True, use_hw_cvt_rs=False)


@pytest.mark.compile
def test_cpu_cross_target_zero_spill_quant_and_adamw_sr():
    """All 5 Blackwell targets compile quant primitives, AdamW-SR, and tick_u32 with 0 B spills; sm_100a/103a emit cvt.rs."""
    for tgt in ("sm_120a", "sm_100f", "sm_103f", "sm_100a", "sm_103a"):
        expect_hw = tgt in ("sm_100a", "sm_103a")

        ptx_probe = _build_quant_probe_ptx(tgt)
        cubin_p, stats_p = sleek.compile_ptx_to_cubin(ptx_probe, target=tgt, allow_spill=False)
        assert len(cubin_p) > 0
        assert stats_p["stack_bytes"] == 0, f"{tgt} quant_probe: {stats_p}"
        assert stats_p["spill_stores"] == 0 and stats_p["spill_loads"] == 0
        assert ("cvt.rs.bf16x2" in ptx_probe) is expect_hw

        _, cubin_sr, stats_sr, ptx_sr = compile_adamw_bf16_sr_cubin(tgt, "bfloat16")
        assert len(cubin_sr) > 0
        assert stats_sr["stack_bytes"] == 0
        assert stats_sr["spill_stores"] == 0 and stats_sr["spill_loads"] == 0
        assert ("cvt.rs.bf16x2" in ptx_sr) is expect_hw

        for with_clip in (False, True):
            kname_tk, cubin_tk, stats_tk, _ = compile_tick_u32_cubin(tgt, with_clip)
            assert "sleek_opt_tick" in kname_tk and "cutlass" not in kname_tk.lower()
            assert len(cubin_tk) > 0
            assert stats_tk["stack_bytes"] == 0

    # Pure-CPU AdamW.precompile_kernels for masterless BF16-SR
    p_specs = {"w": ((128, 128), "bfloat16")}
    cache = ag.AdamW.precompile_kernels(
        p_specs,
        target="sm_100a",
        master_weights=False,
        stochastic_rounding=True,
        max_grad_norm=1.0,
    )
    assert ("tick_u32", "sm_100a", True) in cache
    assert ("adamw_bf16_sr", "sm_100a", "bfloat16", None) in cache


class _MinimalCustomSGD(ag.StaticArenaOptimizer):
    """Minimal custom StaticArenaOptimizer subclass verifying Trainer custom optimizer hooks (CPU & GPU)."""

    def __init__(self, params: dict[str, Any], *, lr: float = 1e-2, max_grad_norm: float | None = None) -> None:
        self._init_base(
            params,
            name="MinimalCustomSGD",
            lr=lr,
            max_grad_norm=max_grad_norm,
        )
        self.state_bytes = self.estimate_state_bytes(
            {k: (tuple(int(d) for d in v.shape), str(v.dtype.name)) for k, v in self.params.items()},
            max_grad_norm=max_grad_norm,
        )
        if not self.is_numpy:
            self._init_gpu_scalars(alloc_step_u32=True)

    @staticmethod
    def estimate_state_bytes(
        param_specs: dict[str, tuple[tuple[int, ...], str]],
        *,
        max_grad_norm: float | None = None,
    ) -> int:
        return ag.StaticArenaOptimizer.estimate_scalar_and_clip_bytes(
            param_specs, max_grad_norm=max_grad_norm, has_step_u32=True
        )

    def prepare(self, grads: dict[str, Any]) -> None:
        return

    def step(self, grads: dict[str, Any], *, lr: float | None = None) -> None:
        if lr is not None and float(lr) != self.lr:
            self.set_lr(float(lr))
        self.step_count += 1
        if self.is_numpy:
            cs = self._compute_np_clip_scale(grads, dtype=np.float64)
            for nm in self.param_names:
                self.params[nm][...] = (
                    self.params[nm].astype(np.float64) - self.lr * cs * np.asarray(grads[nm], dtype=np.float64)
                ).astype(self.params[nm].dtype)

    def state_dict(self) -> dict[str, np.ndarray]:
        return {
            "step_count": np.array([self.step_count], dtype=np.int64),
            "lr": np.array([self.lr], dtype=np.float32),
        }

    def load_state_dict(self, state: dict[str, np.ndarray]) -> None:
        self.step_count = int(np.asarray(state["step_count"]).reshape(-1)[0])
        self.lr = float(np.asarray(state["lr"]).reshape(-1)[0])


def test_cpu_adamw_sr_and_custom_static_arena_optimizer_trainer(tmp_path):
    """Verify CPU AdamW-SR, StaticArenaOptimizer subclass factory/instance, plan_memory, and checkpoint resume."""
    assert "StaticArenaOptimizer" in ag.__all__
    assert "quant" in sleek.__all__

    rng = np.random.default_rng(123)
    w0 = rng.standard_normal((16, 64)).astype(np.float32) * 0.1
    x = rng.standard_normal((8, 64)).astype(np.float32)
    y = rng.standard_normal((8, 16)).astype(np.float32)

    def loss_fn(x, y, w):
        return ag.mse_loss(ag.linear(x, w), y)

    # 1. Built-in optimizer="adamw_sr" on CPU + bit-exact checkpoint resume
    tr_sr = ag.Trainer(
        loss_fn,
        params={"w": w0.copy()},
        batch_specs={"x": ((8, 64), "float32"), "y": ((8, 16), "float32")},
        lr=1e-2,
        optimizer="adamw_sr",
    )
    assert isinstance(tr_sr.optimizer, ag.AdamW)
    assert tr_sr.optimizer.master_weights is False and tr_sr.optimizer.stochastic_rounding is True
    for _ in range(3):
        tr_sr.step({"x": x, "y": y})
    ckpt = tmp_path / "adamw_sr_cpu.npz"
    tr_sr.save(ckpt)
    loss_a = tr_sr.step({"x": x, "y": y})
    w_a = tr_sr.params["w"].copy()
    tr_sr.load(ckpt)
    loss_b = tr_sr.step({"x": x, "y": y})
    w_b = tr_sr.params["w"].copy()
    assert loss_a == loss_b
    np.testing.assert_array_equal(w_a, w_b)

    # 2. Custom StaticArenaOptimizer passed as factory callable(params) -> opt AND as instance
    tr_fac = ag.Trainer(
        loss_fn,
        params={"w": w0.copy()},
        batch_specs={"x": ((8, 64), "float32"), "y": ((8, 16), "float32")},
        optimizer=lambda p: _MinimalCustomSGD(p, lr=5e-2, max_grad_norm=1.0),
    )
    assert isinstance(tr_fac.optimizer, _MinimalCustomSGD)
    assert "MinimalCustomSGD" in tr_fac.optimizer.explain()
    l0 = tr_fac.step({"x": x, "y": y})
    for _ in range(10):
        l1 = tr_fac.step({"x": x, "y": y})
    assert l1 < l0

    p_inst = {"w": w0.copy()}
    opt_inst = _MinimalCustomSGD(p_inst, lr=5e-2)
    tr_inst = ag.Trainer(
        loss_fn,
        params=p_inst,
        batch_specs={"x": ((8, 64), "float32"), "y": ((8, 16), "float32")},
        optimizer=opt_inst,
    )
    assert tr_inst.optimizer is opt_inst
    assert tr_inst.step({"x": x, "y": y}) == l0

    # 3. Trainer.plan_memory with built-in "adamw_sr", custom optimizer class, and optimizer_state_bytes_per_param
    p_specs = {"w": ((1024, 1024), "bfloat16")}
    b_specs = {"x": ((32, 1024), "bfloat16"), "y": ((32, 1024), "bfloat16")}
    mem_fp32 = ag.Trainer.plan_memory(loss_fn, param_specs=p_specs, batch_specs=b_specs, optimizer="adamw", device="rtx5090")
    mem_sr = ag.Trainer.plan_memory(loss_fn, param_specs=p_specs, batch_specs=b_specs, optimizer="adamw_sr", device="rtx5090")
    mem_cls = ag.Trainer.plan_memory(loss_fn, param_specs=p_specs, batch_specs=b_specs, optimizer=_MinimalCustomSGD, device="rtx5090")
    mem_bpp = ag.Trainer.plan_memory(
        loss_fn,
        param_specs=p_specs,
        batch_specs=b_specs,
        optimizer_state_bytes_per_param=1.0625,
        device="rtx5090",
    )
    assert mem_fp32["optimizer_state_bytes"] > mem_sr["optimizer_state_bytes"] > mem_bpp["optimizer_state_bytes"]
    assert mem_fp32["optimizer_state_bytes"] / mem_bpp["optimizer_state_bytes"] > 10.5
    assert mem_cls["optimizer_state_bytes"] < 4096
    assert mem_sr["warnings"] == [] and mem_cls["warnings"] == [] and mem_bpp["warnings"] == []

    # 4. Unknown optimizer preset fails loudly
    with pytest.raises(ValueError, match="unknown optimizer"):
        ag.Trainer(loss_fn, params={"w": w0.copy()}, batch_specs={"x": ((8, 64), "float32"), "y": ((8, 16), "float32")}, optimizer="bogus")


class _KwargInspectOptimizer(_MinimalCustomSGD):
    """Custom optimizer class accepting standard Trainer kwargs plus custom options."""

    def __init__(
        self,
        params,
        *,
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        param_lr_scales=None,
        param_wd_scales=None,
        max_grad_norm: float | None = None,
        custom_flag: bool = False,
        custom_tag: str = "default",
    ):
        super().__init__(params, lr=lr, max_grad_norm=max_grad_norm)
        self.betas = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self.param_lr_scales = dict(param_lr_scales or {})
        self.param_wd_scales = dict(param_wd_scales or {})
        self.custom_flag = bool(custom_flag)
        self.custom_tag = str(custom_tag)


def test_trainer_custom_optimizer_class_and_kwargs_forwarding_cpu():
    """Trainer forwards Trainer hyperparameters + optimizer_kwargs to custom classes/factories and rejects silent drops."""
    rng = np.random.default_rng(7)
    w0 = rng.standard_normal((16, 64), dtype=np.float32) * 0.1
    b_specs = {"x": ((8, 64), "float32"), "y": ((8, 16), "float32")}

    def loss_fn(w, x, y):
        return ag.mse_loss(ag.linear(x, w), y)

    # 1. Custom optimizer class receives Trainer-level kwargs + optimizer_kwargs (with optimizer_kwargs precedence)
    tr_cls = ag.Trainer(
        loss_fn,
        params={"w": w0.copy()},
        batch_specs=b_specs,
        lr=3e-4,
        betas=(0.9, 0.95),
        eps=1e-6,
        weight_decay=0.1,
        param_lr_scales={"w": 2.0},
        max_grad_norm=1.5,
        optimizer=_KwargInspectOptimizer,
        optimizer_kwargs={"custom_flag": True, "custom_tag": "kahan", "param_wd_scales": {"w": 0.5}},
    )
    opt = tr_cls.optimizer
    assert isinstance(opt, _KwargInspectOptimizer)
    assert opt.lr == pytest.approx(3e-4)
    assert opt.betas == (0.9, 0.95)
    assert opt.eps == pytest.approx(1e-6)
    assert opt.weight_decay == pytest.approx(0.1)
    assert opt.max_grad_norm == pytest.approx(1.5)
    assert opt.param_lr_scales == {"w": 2.0}
    assert opt.param_wd_scales == {"w": 0.5}
    assert opt.custom_flag is True
    assert opt.custom_tag == "kahan"

    # 2. Custom class accepting only a subset of kwargs does not fail on unaccepted Trainer kwargs (e.g. betas/eps)
    tr_sub = ag.Trainer(
        loss_fn,
        params={"w": w0.copy()},
        batch_specs=b_specs,
        lr=2e-2,
        betas=(0.9, 0.95),
        max_grad_norm=0.75,
        optimizer=_MinimalCustomSGD,
    )
    assert isinstance(tr_sub.optimizer, _MinimalCustomSGD)
    assert tr_sub.optimizer.lr == pytest.approx(2e-2)
    assert tr_sub.optimizer.max_grad_norm == pytest.approx(0.75)

    # 3. Callable factory receives optimizer_kwargs instead of silently dropping them
    seen: dict[str, object] = {}

    def make_opt(params, *, custom_tag: str = "unset"):
        seen["custom_tag"] = custom_tag
        return _KwargInspectOptimizer(params, lr=1e-2, custom_tag=custom_tag)

    tr_fac = ag.Trainer(
        loss_fn,
        params={"w": w0.copy()},
        batch_specs=b_specs,
        optimizer=make_opt,
        optimizer_kwargs={"custom_tag": "from_factory"},
    )
    assert seen["custom_tag"] == "from_factory"
    assert tr_fac.optimizer.custom_tag == "from_factory"

    # 4. Passing optimizer_kwargs alongside a pre-instantiated optimizer fails loudly (no silent drop)
    p_inst = {"w": w0.copy()}
    inst = _KwargInspectOptimizer(p_inst, lr=1e-2)
    with pytest.raises(ValueError, match="optimizer_kwargs cannot be passed alongside an already-instantiated"):
        ag.Trainer(
            loss_fn,
            params=p_inst,
            batch_specs=b_specs,
            optimizer=inst,
            optimizer_kwargs={"custom_flag": True},
        )

    # 5. Duplicate param_lr_scales in both Trainer arg and optimizer_kwargs fails loudly
    with pytest.raises(ValueError, match="specify param_lr_scales either directly or in optimizer_kwargs"):
        ag.Trainer(
            loss_fn,
            params={"w": w0.copy()},
            batch_specs=b_specs,
            param_lr_scales={"w": 2.0},
            optimizer=_KwargInspectOptimizer,
            optimizer_kwargs={"param_lr_scales": {"w": 3.0}},
        )


@pytest.mark.gpu
@pytest.mark.skipif(not has_cuda(), reason="requires CUDA GPU")
def test_gpu_bf16_stagnation_eliminated_by_adamw_sr():
    """Sub-ULP BF16 updates stagnate under RTN (delta==0) but accumulate unbiasedly under masterless AdamW-SR."""
    n = 16384
    steps = 400
    lr = 2.5e-4  # BF16 ULP at 1.0 is 7.8125e-3 (31x larger than step!)
    w0_u16 = f32_to_bf16_u16(np.ones(n, dtype=np.float32))
    g_u16 = f32_to_bf16_u16(np.ones(n, dtype=np.float32))
    g_gpu = sleek.from_numpy(g_u16).to("cuda").view(sleek.bfloat16)

    p_rtn = sleek.from_numpy(w0_u16.copy()).to("cuda").view(sleek.bfloat16)
    p_sr = sleek.from_numpy(w0_u16.copy()).to("cuda").view(sleek.bfloat16)

    opt_rtn = ag.AdamW({"w": p_rtn}, lr=lr, weight_decay=0.0, master_weights=False, stochastic_rounding=False)
    opt_sr = ag.AdamW({"w": p_sr}, lr=lr, weight_decay=0.0, master_weights=False, stochastic_rounding=True, seed=11)

    for _ in range(steps):
        opt_rtn.step({"w": g_gpu})
        opt_sr.step({"w": g_gpu})
    sleek.cuda.synchronize()

    m_rtn = float(np.mean(bf16_u16_to_f32(p_rtn.cpu().numpy())))
    m_sr = float(np.mean(bf16_u16_to_f32(p_sr.cpu().numpy())))
    expected = 1.0 - steps * lr  # 0.9000

    assert m_rtn == 1.0, f"expected BF16-RTN stagnation at 1.0, got {m_rtn}"
    assert abs(m_sr - expected) < 0.004, f"BF16-SR mean {m_sr:.5f} vs expected {expected:.5f}"


@pytest.mark.gpu
@pytest.mark.skipif(not has_cuda(), reason="requires CUDA GPU")
def test_gpu_adamw_sr_cudagraph_checkpoint_and_convergence(tmp_path):
    """Single-CUDAGraph Trainer with AdamW-SR: zero allocs, bit-exact ckpt resume, matches FP32-master."""
    rng = np.random.default_rng(2026)
    B, D, H = 64, 256, 256
    x_np = rng.standard_normal((B, D)).astype(np.float32) * 0.5
    w_true1 = rng.standard_normal((H, D)).astype(np.float32) * (1.0 / math.sqrt(D))
    w_true2 = rng.standard_normal((D, H)).astype(np.float32) * (1.0 / math.sqrt(H))
    y_np = (np.maximum(0.0, x_np @ w_true1.T) @ w_true2.T).astype(np.float32)

    w1_0 = f32_to_bf16_u16(rng.standard_normal((H, D)).astype(np.float32) * 0.05)
    w2_0 = f32_to_bf16_u16(rng.standard_normal((D, H)).astype(np.float32) * 0.05)
    x_u16 = f32_to_bf16_u16(x_np)
    y_u16 = f32_to_bf16_u16(y_np)

    def loss_fn(x, y, w1, w2):
        h = ag.silu(ag.linear(x, w1))
        pred = ag.linear(h, w2)
        return ag.mse_loss(pred, y)

    losses: dict[str, list[float]] = {}
    state_bytes: dict[str, int] = {}
    for opt_name in ("adamw", "adamw_sr"):
        params = {
            "w1": sleek.from_numpy(w1_0.copy()).to("cuda").view(sleek.bfloat16).view(H, D),
            "w2": sleek.from_numpy(w2_0.copy()).to("cuda").view(sleek.bfloat16).view(D, H),
        }
        x_g = sleek.from_numpy(x_u16.copy()).to("cuda").view(sleek.bfloat16).view(B, D)
        y_g = sleek.from_numpy(y_u16.copy()).to("cuda").view(sleek.bfloat16).view(B, D)
        tr = ag.Trainer(
            loss_fn,
            params=params,
            batch_specs={"x": ((B, D), "bfloat16"), "y": ((B, D), "bfloat16")},
            lr=3e-3,
            max_grad_norm=1.0,
            optimizer=opt_name,
        )
        state_bytes[opt_name] = tr.optimizer.state_bytes
        curve = []
        for s in range(40):
            curve.append(tr.step({"x": x_g, "y": y_g}))
            if opt_name == "adamw_sr" and s == 19:
                ckpt = tmp_path / "adamw_sr_gpu.npz"
                tr.save(ckpt)
                l_next_1 = tr.step({"x": x_g, "y": y_g})
                w1_after_1 = tr.params["w1"].cpu().numpy().copy()
                tr.load(ckpt)
                l_next_2 = tr.step({"x": x_g, "y": y_g})
                w1_after_2 = tr.params["w1"].cpu().numpy().copy()
                assert l_next_1 == l_next_2
                np.testing.assert_array_equal(w1_after_1, w1_after_2)
                curve.append(l_next_2)
        losses[opt_name] = curve

    assert state_bytes["adamw"] > state_bytes["adamw_sr"]
    for name, curve in losses.items():
        assert curve[-1] < curve[0] * 0.25, f"{name} failed to converge: {curve[0]:.4f} -> {curve[-1]:.4f}"
    assert losses["adamw_sr"][-1] < losses["adamw"][-1] * 1.25 + 1e-3


@pytest.mark.gpu
@pytest.mark.skipif(not has_cuda(), reason="requires CUDA GPU")
def test_gpu_torch_adamw_sr_cudagraph_and_convergence():
    """Drop-in sleek.torch.AdamW (masterless BF16-SR) captures cleanly in torch.cuda.CUDAGraph and converges."""
    torch = pytest.importorskip("torch")
    import sleek.torch as st

    torch.manual_seed(0)
    layer = torch.nn.Linear(256, 256, bias=False, device="cuda", dtype=torch.bfloat16)
    x = torch.randn(32, 256, device="cuda", dtype=torch.bfloat16)
    target = torch.randn(32, 256, device="cuda", dtype=torch.bfloat16)

    opt = st.AdamW(layer.parameters(), lr=5e-3, weight_decay=0.01, master_weights=False, stochastic_rounding=True)
    opt.prepare()

    # Warmup 2 eager steps on the capture side stream before graph capture
    loss_buf = torch.zeros((), device="cuda", dtype=torch.float32)
    cap_stream = torch.cuda.Stream()
    cap_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(cap_stream):
        for _ in range(2):
            opt.zero_grad(set_to_none=False)
            loss = torch.nn.functional.mse_loss(layer(x), target)
            loss.backward()
            opt.step()
    torch.cuda.current_stream().wait_stream(cap_stream)
    torch.cuda.synchronize()
    init_loss = float(loss.item())
    del loss

    # Capture fwd + bwd + sleek.torch.AdamW.step() inside torch.cuda.CUDAGraph
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=cap_stream):
        opt.zero_grad(set_to_none=False)
        out = layer(x)
        loss_g = torch.nn.functional.mse_loss(out, target)
        loss_g.backward()
        opt.step()
        loss_buf.copy_(loss_g.float())

    for _ in range(30):
        g.replay()
    torch.cuda.synchronize()
    last_loss = float(loss_buf.item())

    assert last_loss < init_loss * 0.3, f"sleek.torch.AdamW failed to converge: {init_loss} -> {last_loss}"
    assert opt.step_count == 32
    assert "sleek.torch.AdamW" in opt.explain()


@pytest.mark.gpu
@pytest.mark.skipif(not has_cuda(), reason="requires CUDA GPU")
def test_gpu_adamw_parity_and_multistep_lm_training():
    """Verify static-slab Blackwell AdamW matches NumPy reference and trains a zero-PyTorch LM block with 0 allocs/step."""
    rng = np.random.default_rng(553)

    w_init = (rng.standard_normal((128, 128)) * 0.2).astype(np.float32)
    g_init = (1.0 + 0.1 * rng.standard_normal((128,))).astype(np.float32)
    np_params = {"w": w_init.copy(), "gamma": g_init.copy()}
    opt_np = ag.AdamW(np_params, lr=1e-2, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)

    gpu_params = {"w": _to_bf16_gpu(w_init), "gamma": sleek.from_numpy(g_init).to("cuda")}
    opt_gpu = ag.AdamW(gpu_params, lr=1e-2, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01, master_weights=True)
    opt_np._np_master["w"] = _bf16_to_f32(gpu_params["w"]).astype(np.float64)

    for _ in range(5):
        gw = (rng.standard_normal((128, 128)) * 0.1).astype(np.float32)
        gg = (rng.standard_normal((128,)) * 0.1).astype(np.float32)
        opt_np.step({"w": gw, "gamma": gg})
        opt_gpu.step({"w": sleek.from_numpy(gw).to("cuda"), "gamma": sleek.from_numpy(gg).to("cuda")})
    sleek.cuda.synchronize()
    assert float(np.max(np.abs(gpu_params["gamma"].cpu().numpy() - np_params["gamma"]))) < 1e-5
    assert float(np.max(np.abs(_bf16_to_f32(gpu_params["w"]) - np_params["w"]))) < 2e-3

    M, D, F, V = 128, 128, 256, 256

    def lm_block(x, gamma, w_gate, w_up, w_down, w_head, b_head, targets):
        h = ag.rms_norm(x, gamma, eps=1e-5)
        mlp = ag.linear(ag.swiglu(ag.linear(h, w_gate), ag.linear(h, w_up)), w_down)
        y = x + mlp
        logits = ag.linear(y, w_head, b_head)
        return ag.cross_entropy(logits, targets)

    step = ag.value_and_grad(
        lm_block,
        specs={
            "x": ((M, D), "bfloat16"),
            "gamma": ((D,), "float32"),
            "w_gate": ((F, D), "bfloat16"),
            "w_up": ((F, D), "bfloat16"),
            "w_down": ((D, F), "bfloat16"),
            "w_head": ((V, D), "bfloat16"),
            "b_head": ((V,), "float32"),
            "targets": ((M,), "int32"),
        },
        argnums=(1, 2, 3, 4, 5, 6),
        name="r55_lm_train_step",
    )
    sd, sf = 1.0 / np.sqrt(D), 1.0 / np.sqrt(F)
    pers = {
        "x": _to_bf16_gpu((rng.standard_normal((M, D)) * 0.5).astype(np.float32)),
        "gamma": sleek.from_numpy((1.0 + 0.05 * rng.standard_normal((D,))).astype(np.float32)).to("cuda"),
        "w_gate": _to_bf16_gpu((rng.standard_normal((F, D)) * sd).astype(np.float32)),
        "w_up": _to_bf16_gpu((rng.standard_normal((F, D)) * sd).astype(np.float32)),
        "w_down": _to_bf16_gpu((rng.standard_normal((D, F)) * sf).astype(np.float32)),
        "w_head": _to_bf16_gpu((rng.standard_normal((V, D)) * sd).astype(np.float32)),
        "b_head": sleek.zeros(V, dtype=sleek.float32, device="cuda"),
        "targets": sleek.from_numpy(rng.integers(0, V, size=(M,), dtype=np.int32)).to("cuda"),
    }
    runner = step.compile_gpu(pers, device="cuda", strict_ctx=True, poison_freed=False)
    runner.capture(warmup=1)
    trainable = {k: pers[k] for k in ("gamma", "w_gate", "w_up", "w_down", "w_head", "b_head")}
    opt = ag.AdamW(trainable, lr=3e-2, weight_decay=0.01, master_weights=True)
    runner.replay()
    opt.step(runner.grads())
    sleek.cuda.synchronize()
    allocs_before = sleek.cuda.memory_stats()["allocations"]

    losses = []
    for _ in range(15):
        runner.replay()
        opt.step(runner.grads())
        losses.append(runner.loss())
    allocs_after = sleek.cuda.memory_stats()["allocations"]

    assert allocs_after == allocs_before, f"expected 0 device allocations in training loop, got {allocs_after - allocs_before}"
    assert losses[-1] < losses[0] * 0.25, f"expected sharp LM loss drop, got {losses[0]:.4f} -> {losses[-1]:.4f}"


@pytest.mark.gpu
@pytest.mark.skipif(not has_cuda(), reason="requires CUDA GPU")
def test_gpu_graphed_adamw_exact_bias_correction_and_dynamic_lr():
    """Verify GPU ag_adamw_tick + single-CUDAGraph replay_n(N) matches NumPy AdamW & supports set_lr() without recapture."""
    rng = np.random.default_rng(561)
    w0 = (rng.standard_normal((64, 64)) * 0.25).astype(np.float32)
    b0 = (rng.standard_normal((64,)) * 0.15).astype(np.float32)
    gw = (rng.standard_normal((64, 64)) * 0.1).astype(np.float32)
    gb = (rng.standard_normal((64,)) * 0.1).astype(np.float32)

    np_p = {"w": w0.copy(), "b": b0.copy()}
    opt_np = ag.AdamW(np_p, lr=2e-2, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)

    gpu_p = {"w": _to_bf16_gpu(w0), "b": sleek.from_numpy(b0).to("cuda")}
    gpu_g = {"w": sleek.from_numpy(gw).to("cuda"), "b": sleek.from_numpy(gb).to("cuda")}
    opt_gpu = ag.AdamW(gpu_p, lr=2e-2, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01, master_weights=True)
    opt_np._np_master["w"] = _bf16_to_f32(gpu_p["w"]).astype(np.float64)

    opt_gpu.prepare(gpu_g)
    g = sleek.cuda.CUDAGraph()
    with sleek.cuda.graph(g):
        opt_gpu.step(gpu_g)
    g.upload()
    sleek.cuda.synchronize()
    allocs0 = sleek.cuda.memory_stats()["allocations"]

    g.replay_n(6)
    for _ in range(6):
        opt_np.step({"w": gw, "b": gb})

    opt_gpu.set_lr(5e-3)
    opt_np.set_lr(5e-3)
    g.replay_n(4)
    for _ in range(4):
        opt_np.step({"w": gw, "b": gb})

    sleek.cuda.synchronize()
    allocs1 = sleek.cuda.memory_stats()["allocations"]
    assert allocs1 == allocs0, f"expected 0 allocations during graphed AdamW + set_lr, got {allocs1 - allocs0}"
    assert float(np.max(np.abs(gpu_p["b"].cpu().numpy() - np_p["b"]))) < 2e-5
    assert float(np.max(np.abs(_bf16_to_f32(gpu_p["w"]) - np_p["w"]))) < 2e-3


@pytest.mark.gpu
@pytest.mark.skipif(not has_cuda(), reason="requires CUDA GPU")
def test_gpu_graphed_adamw_global_max_grad_norm_parity():
    """Verify 100% graphed GPU global max_grad_norm clipping matches NumPy in both clipped & unclipped regimes."""
    rng = np.random.default_rng(572)
    w0 = (rng.standard_normal((64, 64)) * 0.25).astype(np.float32)
    b0 = (rng.standard_normal((64,)) * 0.15).astype(np.float32)
    gw_big = (rng.standard_normal((64, 64)) * 0.5).astype(np.float32)
    gb_big = (rng.standard_normal((64,)) * 0.5).astype(np.float32)

    np_p = {"w": w0.copy(), "b": b0.copy()}
    opt_np = ag.AdamW(np_p, lr=2e-2, max_grad_norm=0.5, weight_decay=0.01)

    gpu_p = {"w": _to_bf16_gpu(w0), "b": sleek.from_numpy(b0).to("cuda")}
    gpu_g = {"w": sleek.from_numpy(gw_big).to("cuda"), "b": sleek.from_numpy(gb_big).to("cuda")}
    opt_gpu = ag.AdamW(gpu_p, lr=2e-2, max_grad_norm=0.5, weight_decay=0.01, master_weights=True)
    opt_np._np_master["w"] = _bf16_to_f32(gpu_p["w"]).astype(np.float64)

    opt_gpu.prepare(gpu_g)
    g = sleek.cuda.CUDAGraph()
    with sleek.cuda.graph(g):
        opt_gpu.step(gpu_g)
    g.upload()
    sleek.cuda.synchronize()
    allocs0 = sleek.cuda.memory_stats()["allocations"]

    g.replay_n(4)
    for _ in range(4):
        opt_np.step({"w": gw_big, "b": gb_big})
    sleek.cuda.synchronize()
    assert abs(opt_gpu.grad_norm() - opt_np.grad_norm()) / max(opt_np.grad_norm(), 1e-6) < 1e-4
    assert opt_gpu.grad_norm() > 10.0

    gw_small = gw_big * 1e-3
    gb_small = gb_big * 1e-3
    gpu_g["w"].copy_(sleek.from_numpy(gw_small).to("cuda"))
    gpu_g["b"].copy_(sleek.from_numpy(gb_small).to("cuda"))
    allocs_mid = sleek.cuda.memory_stats()["allocations"]
    g.replay_n(4)
    for _ in range(4):
        opt_np.step({"w": gw_small, "b": gb_small})
    sleek.cuda.synchronize()
    allocs1 = sleek.cuda.memory_stats()["allocations"]
    assert allocs1 == allocs_mid, f"expected 0 allocs during replay_n, got {allocs1 - allocs_mid}"
    assert opt_gpu.grad_norm() < 0.5
    assert abs(opt_gpu.grad_norm() - opt_np.grad_norm()) < 1e-4
    assert float(np.max(np.abs(gpu_p["b"].cpu().numpy() - np_p["b"]))) < 2e-5
    assert float(np.max(np.abs(opt_gpu.arena.view("master", "w").cpu().numpy() - np_p["w"]))) < 2e-5
    assert float(np.max(np.abs(_bf16_to_f32(gpu_p["w"]) - np_p["w"]))) < 5e-3
    assert allocs0 >= 0
