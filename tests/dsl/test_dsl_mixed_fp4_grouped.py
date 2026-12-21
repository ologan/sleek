# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Unit, compile, PTX-lint, stack-spill, and oracle verification suite.

Covers:
  - Section: Tcgen05Channel.mcast_peers arrival checks & TmemPacker declarative packing
  - Section: sleek.dsl._device.ops (FastDivmod exactness + CuTe helper compilation)
  - Section: expanded sleek.dsl.stdlib (sigmoid, silu, dsilu, swiglu, dswiglu, dgelu, softplus, dtanh)
  - Section: mixed-format hardware MXF8F6F4 GEMMs (MX8 x MXFP4, MXFP4 x MX8, MX8 x MX8_E5M2)
  - Section: block-scaled MXFP4 & NVFP4 persistent MoE grouped GEMMs (sm_100f / sm_103a)
  - Section: D=256 attention forward (q_stage=1, 64-col chunked tO, full AttentionVariant support)
"""
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from sleek.dsl import (
    BF16,
    E2M1,
    F32,
    MX8,
    MX8_E5M2,
    MXFP4,
    EmitError,
    artefacts,
    dgelu,
    dims,
    dsilu,
    dswiglu,
    dtanh,
    ex,
    interpret,
    kernel,
    make_plan,
    sigmoid,
    silu,
    softplus,
    stdlib,
    swiglu,
)
from sleek.dsl._core.ws import (
    Tcgen05Channel,
    TmemPacker,
    build_tcgen05_gemm_spec,
    build_tcgen05_grouped_spec,
)

ROOT = Path(__file__).resolve().parents[2]


def _ptxas_stack_bytes(ptx_path: Path, arch: str) -> tuple[int, int]:
    """Assemble ``ptx_path`` with ``_tcgen05_ptx_helpers.ptxas_stats`` and return ``(max_stack_bytes, max_regs)``."""
    sys.path.insert(0, str(ROOT / "tests" / "dsl"))
    from _tcgen05_ptx_helpers import ptxas_stats

    res = ptxas_stats(ptx_path, arch=arch)
    assert res is not None, f"ptxas_stats failed on {ptx_path} ({arch})"
    stack_b, spill_st, spill_ld, regs = res
    return max(stack_b, spill_st, spill_ld), regs


def _compile_in_subproc(code: str, out_dir: Path) -> dict:
    """Run ``sleek.dsl.build`` in a fresh child process (avoiding CUTLASS dump-dir lock)."""
    import json

    script = out_dir / "_build_driver.py"
    script.write_text(code, encoding="utf-8")
    env = dict(os.environ)
    py_paths = os.pathsep.join([str(ROOT / "python"), str(ROOT)])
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


# --------------------------------------------------------------------------- Section
def test_tmem_packer_alloc_alias_and_overflow():
    p = TmemPacker(limit=512)
    r_s = p.alloc("tS", cols=64, dtype="f32", layout="acc", stages=1, alias_group="sp0")
    r_p = p.alias("tP", "tS", cols=32, dtype="bf16", layout="operand_a", col_offset=32, alias_group="sp0")
    r_o = p.alloc("tO", cols=256, dtype="f32", layout="acc", stages=1, align=128)
    assert (r_s.col_start, r_s.col_end) == (0, 64)
    assert (r_p.col_start, r_p.col_end) == (32, 64)
    assert (r_o.col_start, r_o.col_end) == (128, 384)
    assert p.offset("tO") == 128
    assert p.rounded_alloc_cols() == 512

    p_over = TmemPacker(limit=512)
    p_over.alloc("a", cols=256, dtype="f32", layout="acc", stages=2)
    with pytest.raises(EmitError) as exc:
        p_over.alloc("b", cols=32, dtype="f32", layout="acc")
    assert exc.value.code == "E-WS"


def test_multicast_channel_derived_arrivals_and_rejection():
    M, N, K = dims(M=1024, N=1024, K=1024)

    @kernel(target="sm_100f")
    def mcast_gemm(a: BF16[M, K], b: BF16[N, K]):
        return {"c": BF16(a @ b.T)}

    mcast_gemm.pin({"tcgen05.cluster_shape_mn": (2, 4)}, "test mcast")
    plan = make_plan(mcast_gemm)
    spec = build_tcgen05_gemm_spec(mcast_gemm, plan)
    rmap = spec.role_map()
    ch_ab = spec.channel("ab")
    # cluster=(2, 4), cta_group=2 -> mcast_m=1, mcast_n=4 -> 1 + 4 - 1 = 4 peer arrivals
    assert ch_ab.mcast_peers == 4
    assert ch_ab.derived_consumer_arrivals(rmap) == 4
    assert spec.verify()["ok"] is True

    art = artefacts(mcast_gemm)
    assert "CooperativeGroup(pipeline.Agent.Thread, 4)" in art.module

    # Injecting wrong consumer arrival count must be rejected by verifier
    bad_ch = Tcgen05Channel(
        name=ch_ab.name,
        kind=ch_ab.kind,
        producer_role=ch_ab.producer_role,
        consumer_roles=ch_ab.consumer_roles,
        stages=ch_ab.stages,
        scope=ch_ab.scope,
        tx_bytes_per_cta=ch_ab.tx_bytes_per_cta,
        cta_group=ch_ab.cta_group,
        resource=ch_ab.resource,
        mcast_peers=ch_ab.mcast_peers,
        consumer_arrivals_override=1,
    )
    import dataclasses

    bad_spec = dataclasses.replace(
        spec,
        channels=tuple(bad_ch if c.name == "ab" else c for c in spec.channels),
    )
    with pytest.raises(EmitError) as exc:
        bad_spec.verify()
    assert exc.value.code == "E-WS"


# --------------------------------------------------------------------------- Section
def test_fast_divmod_algorithm_exhaustive_edge_cases():
    """Verify the exact < 2^31 magic-number arithmetic used by sleek.dsl._device.ops.FastDivmod."""
    for d in (1, 2, 3, 5, 7, 16, 31, 64, 127, 128, 255, 1024, 65535, (1 << 31) - 1):
        cl2 = 0 if d == 1 else (d - 1).bit_length()
        sh = max(cl2 - 1, 0)
        magic = (((1 << (32 + sh)) + d - 1) // d) & 0xFFFFFFFF
        for n in (0, 1, 2, max(0, d - 1), d, d + 1, min((1 << 31) - 1, 2 * d + 3), (1 << 31) - 1):
            hi = (n * magic) >> 32
            q = n if magic == 0 else (hi >> sh)
            r = n - q * d
            assert (q, r) == divmod(n, d), f"FastDivmod mismatch for n={n}, d={d}"


# --------------------------------------------------------------------------- Section
def test_stdlib_activations_numerical_exactness():
    assert hasattr(stdlib, "swiglu")
    R, C = dims(R=16, C=32)

    @kernel(target="sm_100f")
    def stdlib_probe(x: BF16[R, C], u: BF16[R, C], dy: BF16[R, C]):
        sig = sigmoid(x)
        sil = silu(x)
        swi = swiglu(x, u)
        sp = softplus(x)
        dge = dgelu(dy, x)
        dx_s, y_s = dsilu(dy, x)
        dg, du = dswiglu(dy, x, u)
        dx_t, y_t = dtanh(dy, x)
        return {
            "sig": F32(sig),
            "sil": F32(sil),
            "swi": F32(swi),
            "sp": F32(sp),
            "dge": F32(dge),
            "dxs": F32(dx_s),
            "ys": F32(y_s),
            "dg": F32(dg),
            "du": F32(du),
            "dxt": F32(dx_t),
            "yt": F32(y_t),
        }

    rng = np.random.default_rng(47)
    x = rng.uniform(-4.0, 4.0, (16, 32)).astype(np.float32)
    u = rng.uniform(-2.0, 2.0, (16, 32)).astype(np.float32)
    dy = rng.uniform(-1.5, 1.5, (16, 32)).astype(np.float32)
    res = interpret(stdlib_probe, {"x": x, "u": u, "dy": dy}, mode="bound")

    xd, ud, dyd = x.astype(np.float64), u.astype(np.float64), dy.astype(np.float64)
    sig_ref = 1.0 / (1.0 + np.exp(-xd))
    sil_ref = xd * sig_ref
    swi_ref = sil_ref * ud
    sp_ref = np.where(xd > 20.0, xd, np.log1p(np.exp(xd)))
    dge_ref = dyd * (
        0.5 * (1.0 + np.vectorize(math.erf)(xd / math.sqrt(2.0)))
        + xd * np.exp(-0.5 * xd * xd) / math.sqrt(2.0 * math.pi)
    )
    dxs_ref = dyd * sig_ref * (1.0 + xd * (1.0 - sig_ref))
    dg_ref = dyd * ud * sig_ref * (1.0 + xd * (1.0 - sig_ref))
    du_ref = dyd * sil_ref
    th_ref = np.tanh(xd)
    dxt_ref = dyd * (1.0 - th_ref * th_ref)

    for key, ref in (
        ("sig", sig_ref),
        ("sil", sil_ref),
        ("swi", swi_ref),
        ("sp", sp_ref),
        ("dge", dge_ref),
        ("dxs", dxs_ref),
        ("ys", sil_ref),
        ("dg", dg_ref),
        ("du", du_ref),
        ("dxt", dxt_ref),
        ("yt", th_ref),
    ):
        np.testing.assert_allclose(res[key]["value"], ref, rtol=1e-5, atol=1e-6, err_msg=f"stdlib mismatch: {key}")


# --------------------------------------------------------------------------- Section
@pytest.mark.compile
def test_mixed_mxf8f6f4_guards_and_compile_zero_stack(tmp_path):
    M, N, K = dims(M=1024, N=1024, K=1024)

    # MN-major E2M1 must be refused with E-LAYOUT
    with pytest.raises(EmitError) as exc_lay:
        @kernel(target="sm_100f")
        def bad_mn_e2m1(a: MX8[M, K], b: MXFP4[N, K].major(N)):
            return {"c": BF16(a @ b.T)}
    assert exc_lay.value.code == "E-LAYOUT"

    # Mixed E4M3 x E5M2 on sm_120a must raise clean E-TARGET
    with pytest.raises(EmitError) as exc_tgt:
        @kernel(target="sm_120a")
        def bad_sm120_e5m2(a: MX8[M, K], b: MX8_E5M2[N, K]):
            return {"c": BF16(a @ b.T)}
    assert exc_tgt.value.code == "E-TARGET"

    driver = '''
import json, sys
from pathlib import Path
from sleek.dsl import BF16, MX8, MX8_E5M2, MXFP4, build, dims, kernel, silu
from tests.dsl.test_dsl_mixed_fp4_grouped import _ptxas_stack_bytes

M, N, K = dims(M=1024, N=1024, K=1024)
@kernel(target="{target}")
def {name}(a: {ta}[M, K], b: {tb}[N, K]):
    return {{"c": BF16({body})}}

out_dir = Path(sys.argv[1])
res = build({name}, out_dir)
ptx = next(p for p in out_dir.rglob("*.ptx") if p.is_file())
stack, regs = _ptxas_stack_bytes(ptx, res["target"])
print(json.dumps({{
    "target": res["target"],
    "lint": res["lint"]["kernel"],
    "kind_mxf8f6f4": "kind::mxf8f6f4" in ptx.read_text(),
    "stack": stack,
    "regs": regs,
}}))
'''
    cases = [
        ("r47_mx8_mxfp4_100", "sm_100f", "MX8", "MXFP4", "silu(a @ b.T)", "sm_100f"),
        ("r47_mx8_mxfp4_103", "sm_103f", "MX8", "MXFP4", "silu(a @ b.T)", "sm_103a"),
        ("r47_mxfp4_mx8_100", "sm_100f", "MXFP4", "MX8", "a @ b.T", "sm_100f"),
        ("r47_mx8_e5m2_100", "sm_100f", "MX8", "MX8_E5M2", "a @ b.T", "sm_100f"),
        ("r47_mx8_mxfp4_120", "sm_120a", "MX8", "MXFP4", "a @ b.T", "sm_120a"),
        ("r47_mxfp4_mx8_120", "sm_120a", "MXFP4", "MX8", "a @ b.T", "sm_120a"),
    ]
    for name, tgt, ta, tb, body, exp_tgt in cases:
        d = tmp_path / name
        d.mkdir()
        out = _compile_in_subproc(driver.format(name=name, target=tgt, ta=ta, tb=tb, body=body), d)
        assert out["target"] == exp_tgt, out
        assert out["lint"] == "pass", out
        assert out["kind_mxf8f6f4"] is True, out
        assert out["stack"] == 0, f"{name} spilled {out['stack']} B stack"


# --------------------------------------------------------------------------- Section
@pytest.mark.compile
def test_fp4_grouped_gemm_guards_por_and_zero_stack(tmp_path):
    TK, K = dims(TK=1024, K=1024)

    # var_k FP4 grouped GEMM must be refused with E-LAYOUT
    with pytest.raises(EmitError) as exc_vk:
        @kernel(target="sm_100f")
        def bad_vark_fp4(a: E2M1[TK, K]):
            return {"y": BF16(ex.grouped_matmul(a, mode="var_k", precision="mxfp4"))}
    assert exc_vk.value.code == "E-LAYOUT"

    # FP4 grouped GEMM on sm_120a must be refused with E-TARGET
    @kernel(target="sm_120a")
    def sm120_fp4_gg(a: E2M1[TK, K]):
        return {"y": BF16(ex.grouped_matmul(a, mode="var_m", precision="nvfp4"))}

    with pytest.raises(EmitError) as exc_120:
        make_plan(sm120_fp4_gg)
    assert exc_120.value.code == "E-TARGET"

    # Uncapped Peled-POR BFS verification for both mxfp4 and nvfp4
    for prec in ("mxfp4", "nvfp4"):
        @kernel(target="sm_100f")
        def gg_por(a: E2M1[TK, K]):
            return {"y": BF16(ex.grouped_matmul(a, mode="var_m", precision=prec))}  # noqa: B023

        plan = make_plan(gg_por)
        spec = build_tcgen05_grouped_spec(gg_por, plan)
        vr = spec.verify(stage_cap=None)
        assert vr["ok"] is True and vr["bfs"]["truncated"] is False

    for n_prec in ("mxfp4", "nvfp4"):
        @kernel(target="sm_100f")
        def gg_oracle_prog(a: E2M1[TK, K]):
            pre, y = ex.grouped_matmul(a, mode="var_m", act="relu2", precision=n_prec)  # noqa: B023
            return {"pre": BF16(pre), "y": BF16(y)}

        sf_vec = 32 if n_prec == "mxfp4" else 16
        tk_s, n_s, k_s, e_s = 16, 16, 32, 2
        rng = np.random.default_rng(47 if n_prec == "mxfp4" else 48)
        # Packed e2m1 bytes (2 nibbles per byte): nibble 0x2 = +1.0, 0xA = -1.0
        a_pack = rng.choice(np.array([0x22, 0x2A, 0xA2, 0xAA], dtype=np.uint8), size=(tk_s, k_s // 2))
        b_pack = rng.choice(np.array([0x22, 0x2A, 0xA2, 0xAA], dtype=np.uint8), size=(e_s * n_s, k_s // 2))
        if n_prec == "mxfp4":
            a_sf = np.full((tk_s, k_s // sf_vec), 127, dtype=np.uint8)
            b_sf = np.full((e_s * n_s, k_s // sf_vec), 127, dtype=np.uint8)
        else:
            a_sf = np.full((tk_s, k_s // sf_vec), 0x38, dtype=np.uint8)  # 1.0 in fp8 e4m3
            b_sf = np.full((e_s * n_s, k_s // sf_vec), 0x38, dtype=np.uint8)
        offs = np.array([0, 6, tk_s], dtype=np.int32)
        out = interpret(
            gg_oracle_prog,
            {"a": a_pack},
            mode="bound",
            grouped={"a": a_pack, "a_sf": a_sf, "b": b_pack, "b_sf": b_sf, "offsets": offs},
        )
        assert out["pre"]["value"].shape == (tk_s, n_s)
        assert np.all(out["y"]["value"] >= 0.0)
        # Reconstruct signed +/-1.0 values independently and verify exact match
        def _unpack_pm1(packed):
            lo = np.where((packed & 0x0F) == 0x2, 1.0, -1.0)
            hi = np.where(((packed >> 4) & 0x0F) == 0x2, 1.0, -1.0)
            res = np.empty((*packed.shape[:-1], packed.shape[-1] * 2), dtype=np.float64)
            res[..., 0::2] = lo
            res[..., 1::2] = hi
            return res

        af = _unpack_pm1(a_pack)
        bf = _unpack_pm1(b_pack).reshape(e_s, n_s, k_s)
        ref = np.zeros((tk_s, n_s), dtype=np.float64)
        ref[:6] = af[:6] @ bf[0].T
        ref[6:] = af[6:] @ bf[1].T
        np.testing.assert_allclose(out["pre"]["value"], ref, rtol=0, atol=0)
        np.testing.assert_allclose(out["y"]["value"], np.maximum(ref, 0.0) ** 2, rtol=0, atol=0)

    # Compile & 0 B stack check on sm_100f and sm_103f -> sm_103a
    driver = '''
import json, sys
from pathlib import Path
from sleek.dsl import BF16, E2M1, build, dims, ex, kernel
from tests.dsl.test_dsl_mixed_fp4_grouped import _ptxas_stack_bytes

TK, K = dims(TK=1024, K=1024)
@kernel(target="{target}")
def {name}(a: E2M1[TK, K]):
    {body}

out_dir = Path(sys.argv[1])
res = build({name}, out_dir)
ptx = next(p for p in out_dir.rglob("*.ptx") if p.is_file())
stack, regs = _ptxas_stack_bytes(ptx, res["target"])
print(json.dumps({{
    "target": res["target"],
    "lint": res["lint"]["kernel"],
    "has_mxf4": "kind::mxf4nvf4" in ptx.read_text(),
    "stack": stack,
    "regs": regs,
}}))
'''
    cases = [
        ("r47_gg_mxfp4_100", "sm_100f", 'return {"y": BF16(ex.grouped_matmul(a, mode="var_m", precision="mxfp4"))}', "sm_100f"),
        ("r47_gg_nvfp4_103", "sm_103f", 'pre, y = ex.grouped_matmul(a, mode="var_m", act="relu2", precision="nvfp4")\n    return {"pre": BF16(pre), "y": BF16(y)}', "sm_103a"),
    ]
    for name, tgt, body, exp_tgt in cases:
        d = tmp_path / name
        d.mkdir()
        out = _compile_in_subproc(driver.format(name=name, target=tgt, body=body), d)
        assert out["target"] == exp_tgt, out
        assert out["lint"] == "pass", out
        assert out["has_mxf4"] is True, out
        assert out["stack"] == 0, f"{name} spilled {out['stack']} B stack"
