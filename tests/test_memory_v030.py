# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Unit and purity tests for v0.3.0 L1 ``sleek.memory``, WP3 renames, and grouped ``Trainer`` API."""
from __future__ import annotations

import argparse
import ast
from pathlib import Path

import numpy as np
import pytest

import sleek
import sleek.arena as arena
import sleek.autograd as ag
import sleek.memory as mem
import sleek.memory_plan as mp
from sleek._cli.memory import cmd_mem, register_memory_parser

REPO = Path(__file__).resolve().parents[1]


def test_memory_package_is_strictly_l1_only() -> None:
    forbidden_roots = {
        "autograd",
        "dsl",
        "graph",
        "models",
        "remote",
        "ssm",
        "splitk",
        "blockwise_fp8",
        "mla",
        "paged_kv",
        "tma_reduce",
        "algorithms",
        "ops",
        "ptx",
        "target",
        "torch",
        "quant",
        "dist",
    }
    mem_dir = REPO / "python" / "sleek" / "memory"
    bad: list[str] = []
    for p in sorted(mem_dir.glob("*.py")):
        tree = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.level >= 2 and node.module:
                top = node.module.split(".")[0]
                if top in forbidden_roots:
                    bad.append(f"{p.name}:{node.lineno}: from ..{node.module}")
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module and node.module.startswith("sleek."):
                top = node.module.split(".")[1]
                if top in forbidden_roots:
                    bad.append(f"{p.name}:{node.lineno}: from {node.module}")
    assert not bad, f"L1 purity violations in sleek.memory: {bad}"


def test_arena_and_memory_plan_alias_identity() -> None:
    assert arena is mem._arena
    assert mp is mem._plan
    assert arena.Arena is mem.Arena
    assert arena.Layout is mem.Layout
    assert mp.device_preset is mem.device_preset


def test_workspace_protocol_plan_presets_show_and_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    class _DummyWs:
        @classmethod
        def spec(cls, **shape) -> mem.Layout:
            return mem.Layout([("buf", [("x", (1024,))])])

        def bind(self, region: mem.Region) -> None:
            self.region = region

    assert isinstance(_DummyWs(), mem.Workspace)
    p5090 = mem.preset("rtx5090")
    pb200 = mem.preset("b200")
    assert pb200["total_memory"] > p5090["total_memory"]

    mplan = mem.plan(
        _DummyWs,
        ("kv_cache", 2 * 1024 * 1024),
        device="rtx5070ti",
        metadata={"tag": "unit"},
    )
    assert mplan.fits is True
    assert len(mplan.placements) == 2
    assert mplan.placements[0].offset_bytes == 0
    assert mplan.placements[1].offset_bytes >= mplan.placements[0].size_bytes

    txt = mplan.show(format="text")
    assert "MemoryPlan:" in txt and "kv_cache" in txt and "FITS" in txt
    svg = mplan.show(format="svg")
    assert "<svg" in svg and "kv_cache" in svg

    jpath = mplan.save_json(tmp_path / "plan.json")
    loaded = mem.MemoryPlan.load_json(jpath)
    assert loaded.total_bytes == mplan.total_bytes

    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    register_memory_parser(sub)
    ns = ap.parse_args(["mem", "show", str(jpath), "--format", "text"])
    assert cmd_mem(ns) == 0
    assert "kv_cache" in capsys.readouterr().out

    svg_out = tmp_path / "plan.svg"
    ns_svg = ap.parse_args(["mem", "show", str(jpath), "--format", "svg", "--out", str(svg_out)])
    assert cmd_mem(ns_svg) == 0
    assert "<svg" in svg_out.read_text(encoding="utf-8")


def test_wp3_renamed_modules_and_alias_identity() -> None:
    import sleek.autograd._kernels as ag_kernels
    import sleek.autograd._mt_desc as mt_desc
    import sleek.autograd._optim_mt as optim_mt
    import sleek.autograd._sr_cute as sr_cute
    import sleek.dsl._device.fp8_cute as fp8_cute
    import sleek.ssm._conv1d_aot as conv1d_aot
    import sleek.ssm._gdn_cute_common as gdn_cute

    assert hasattr(sr_cute, "compile_adamw_bf16_sr_cubin")
    assert hasattr(optim_mt, "compile_mt_adamw_cubin")
    assert hasattr(fp8_cute, "tcgen05_blockwise_fp8_ptx")
    assert hasattr(ag_kernels, "load_named_cubin_kernel") or hasattr(ag_kernels._common, "load_named_cubin_kernel")
    assert hasattr(mt_desc, "MT_FLAG_ALIGNED")
    assert hasattr(conv1d_aot, "_validate_conv_dtype")
    assert hasattr(gdn_cute, "_select_state_rec_bv_tile")


def test_collapsed_trainer_grouped_api_and_workspace_protocol() -> None:
    rng = np.random.default_rng(7)
    w = (rng.standard_normal((8, 16)) * 0.1).astype(np.float32)
    x = rng.standard_normal((4, 16)).astype(np.float32)
    y = rng.standard_normal((4, 8)).astype(np.float32)

    def loss_fn(x, y, w):
        return ag.mse_loss(ag.linear(x, w), y)

    tr = ag.Trainer(
        loss_fn,
        params={"w": w},
        batch={"x": ag.spec((4, 16), sleek.float32), "y": ag.spec((4, 8), sleek.float32)},
        optimizer=ag.optim.AdamW(lr=1e-2, weight_decay=0.0, master_weights=True),
        schedule=ag.schedule.wsd(lr=1e-2, warmup=2, total=10, decay=4, min_lr=1e-4),
        micro_steps=1,
        runtime=ag.Runtime(pdl=True, poison_freed=False, act_grad_dtype=sleek.float32),
    )
    assert isinstance(tr, mem.Workspace)
    loss0 = tr.step({"x": x, "y": y})
    loss1 = tr.step({"x": x, "y": y})
    assert np.isfinite(loss0) and np.isfinite(loss1)

    m = ag.Trainer.plan_memory(
        loss_fn,
        param_specs={"w": ag.spec((8, 16), sleek.float32)},
        batch={"x": ag.spec((4, 16), sleek.float32), "y": ag.spec((4, 8), sleek.float32)},
        optimizer=ag.optim.AdamW(lr=1e-2, master_weights=True),
        device=mem.preset("b200"),
    )
    assert m["total_accounted_bytes"] > 0
    assert m["fits"] is True

    # Trainer.spec() returns a valid L1 Layout (empty, int sizes, or shape tuples) and works with sleek.memory.plan().
    empty_lay = ag.Trainer.spec()
    assert isinstance(empty_lay, mem.Layout) and empty_lay.total == 0
    sized_lay = ag.Trainer.spec(params=1024, weights=(8, 16))
    assert isinstance(sized_lay, mem.Layout)
    assert sized_lay.region("params").shape == (1024,)
    assert sized_lay.region("weights").shape == (8, 16)
    assert sized_lay.total >= 1024 + 8 * 16

    with pytest.raises(ValueError, match="expected a positive int or shape tuple"):
        ag.Trainer.spec(bad=True)
    with pytest.raises(ValueError, match="positive ints"):
        ag.Trainer.spec(bad=0)

    mp_inst = mem.plan(tr, device=mem.preset("b200"))
    assert mp_inst.fits is True and len(mp_inst.placements) == 1
    mp_cls = mem.plan(ag.Trainer, ("trainer_state", sized_lay), device="b200")
    assert mp_cls.fits is True and mp_cls.total_bytes >= sized_lay.total * 4


def test_adv_v1_arena_plan_pickle_capability_and_trainer_config() -> None:
    import pickle

    import sleek.cuda as sc

    # 1. sleek.memory.plan(arena) returns exact storage byte total (not 0 B)
    lay = mem.Layout([("blk", [("w", (16, 8)), ("b", (8,))])], align=16, aliases={"w_alias": "w"})
    ar = mem.Arena(lay, {"p": sleek.bfloat16, "m": sleek.float32}, device="cpu")
    expected_bytes = lay.total * (2 + 4)
    ap = mem.plan(ar)
    assert ap.total_bytes == expected_bytes and ap.total_bytes > 0

    # 2. Layout round-trips through pickle despite immutable MappingProxyType fields
    lay2 = pickle.loads(pickle.dumps(lay))
    assert lay2.total == lay.total
    assert dict(lay2.aliases) == dict(lay.aliases)
    assert lay2.region("w_alias").shape == (16, 8)
    assert lay2.span("blk") == lay.span("blk")

    # 3. cuda.get_device_capability() never poisons its cache with memory_plan presets
    with mem.planning(mem.preset("b200")):
        assert sc.get_device_capability() == (10, 0)
    with mem.planning(mem.preset("rtx5090")):
        assert sc.get_device_capability() == (12, 0)

    # 4. schedule.constant(lr=...) updates Trainer.base_lr; mixing flat + grouped raises ValueError
    rng = np.random.default_rng(1)
    w = (rng.standard_normal((4, 8)) * 0.1).astype(np.float32)

    def loss_fn(x, y, w):
        return ag.mse_loss(ag.linear(x, w), y)

    tr_c = ag.Trainer(
        loss_fn,
        params={"w": w},
        batch={"x": ag.spec((2, 8), sleek.float32), "y": ag.spec((2, 4), sleek.float32)},
        optimizer=ag.optim.AdamW(lr=5e-4, weight_decay=0.0, master_weights=True),
        schedule=ag.schedule.constant(lr=5e-4, warmup=2),
    )
    assert tr_c.base_lr == pytest.approx(5e-4)

    with pytest.raises(ValueError, match="cannot combine grouped schedule="):
        ag.Trainer(
            loss_fn,
            params={"w": w},
            batch={"x": ag.spec((2, 8), sleek.float32), "y": ag.spec((2, 4), sleek.float32)},
            schedule=ag.schedule.constant(lr=5e-4),
            lr=1e-4,
        )
    with pytest.raises(ValueError, match="conflicting lr between optimizer="):
        ag.Trainer(
            loss_fn,
            params={"w": w},
            batch={"x": ag.spec((2, 8), sleek.float32), "y": ag.spec((2, 4), sleek.float32)},
            optimizer=ag.optim.AdamW(lr=1e-3),
            schedule=ag.schedule.constant(lr=5e-4),
        )

    with pytest.raises(ValueError, match="cannot combine grouped optimizer="):
        ag.Trainer(
            loss_fn,
            params={"w": w},
            batch={"x": ag.spec((2, 8), sleek.float32), "y": ag.spec((2, 4), sleek.float32)},
            optimizer=ag.optim.AdamW(lr=1e-2),
            lr=1e-3,
        )
    with pytest.raises(ValueError, match="cannot combine grouped schedule="):
        ag.Trainer(
            loss_fn,
            params={"w": w},
            batch={"x": ag.spec((2, 8), sleek.float32), "y": ag.spec((2, 4), sleek.float32)},
            schedule=ag.schedule.constant(lr=5e-4),
            warmup_steps=5,
        )
    with pytest.raises(ValueError, match="cannot combine grouped runtime="):
        ag.Trainer(
            loss_fn,
            params={"w": w},
            batch={"x": ag.spec((2, 8), sleek.float32), "y": ag.spec((2, 4), sleek.float32)},
            runtime=ag.Runtime(pdl=True),
            enable_pdl=False,
        )
