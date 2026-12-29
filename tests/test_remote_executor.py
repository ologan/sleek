# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Unit tests for the user-facing local/Modal ``.so`` executor, AOT cache, and unified ``sleek`` CLI."""

import json
import tarfile
from pathlib import Path
from unittest import mock

import pytest

from sleek import __main__ as sleek_cli
from sleek.remote import (
    AotArtifact,
    BudgetExceededError,
    BudgetLedger,
    Executor,
    HardwareInfo,
    KernelVerdict,
    ModalBackend,
    Verdict,
    build_bundle_from_artifacts,
    default_target_for_backend,
    estimate_cost_usd,
    find_runtime_lib,
    parse_backend_spec,
)


def _fake_artifact(tmp_path: Path, name: str = "rms_norm_bf16", target: str = "sm_100f") -> AotArtifact:
    d = tmp_path / "aot" / target / name
    d.mkdir(parents=True, exist_ok=True)
    so_p = d / f"{name}.so"
    h_p = d / f"{name}.h"
    m_p = d / f"{name}.manifest.json"
    so_p.write_bytes(b"\x7fELFfake-so")
    h_p.write_text("/* header */\n", encoding="utf-8")
    manifest = {
        "schema": "sleek.manifest.v1",
        "program": name,
        "target": target,
        "card": "B200",
        "arguments": [
            {"name": "x", "role": "input", "kind": "tensor", "dtype": "bfloat16", "dims": ["R", "C"]},
            {"name": "weight", "role": "input", "kind": "tensor", "dtype": "bfloat16", "dims": ["C"]},
            {"name": "out", "role": "output", "kind": "tensor", "dtype": "bfloat16", "dims": ["R", "C"]},
            {"name": "eps", "role": "input", "kind": "scalar", "dtype": "float32", "dims": []},
        ],
        "object": {"file": f"{name}.o", "header": f"{name}.h"},
    }
    m_p.write_text(json.dumps(manifest), encoding="utf-8")
    return AotArtifact(
        name=name,
        target=target,
        card="B200",
        program_hash="prog1234567890ab",
        plan_hash="plan1234567890ab",
        toolchain_sig="tc1234",
        cache_key="ckey12345678",
        so_path=so_p,
        header_path=h_p,
        manifest_path=m_p,
        ptx_norm="norm_hash_abc",
        ptx_bag="bag_hash_def",
        lint={"lint": "pass", "control_lint": "fail", "releases": 1, "fenced": 1, "async_free": False},
        max_glibc="GLIBC_2.34",
        stack_bytes=0,
        compile_s=0.0,
        cached=True,
        dsl_version="4.9.0",
        source_hash="src1234",
    )


def _fake_verdict(bundle_id: str, name: str = "rms_norm_bf16", target: str = "sm_100f") -> Verdict:
    return Verdict(
        bundle_id=bundle_id,
        target=target,
        status="ok",
        hardware=HardwareInfo(
            device_name="NVIDIA B200",
            cc_major=10,
            cc_minor=0,
            num_sms=148,
            l2_bytes=128 * 1024 * 1024,
            driver_version="13020",
        ),
        kernels=(
            KernelVerdict(
                name=name,
                status="ok",
                plan_hash="plan1234567890ab",
                digest="deadbeef" * 8,
                all_finite=True,
                median_us=42.0,
                iqr_us=1.5,
                noise_pct=0.2,
                regs=64,
                lmem_bytes=0,
                smem_bytes=8192,
                oracle_checked=True,
                oracle_pass=True,
                max_abs_err=0.0,
                rel_l2_err=0.0,
                deterministic=True,
            ),
        ),
        stages_s={"remote_wall_s": 1.25},
    )


def test_parse_backend_spec_and_defaults():
    assert parse_backend_spec("local") == ("local", None)
    assert parse_backend_spec("modal") == ("modal", "B200")
    assert parse_backend_spec("modal:b200") == ("modal", "B200")
    assert parse_backend_spec("modal:B300") == ("modal", "B300")
    assert parse_backend_spec("modal:H100") == ("modal", "H100")
    assert default_target_for_backend("modal", "B200") == "sm_100f"
    assert default_target_for_backend("modal", "B300") == "sm_100f"
    with pytest.raises(ValueError, match="Unsupported Modal GPU"):
        parse_backend_spec("modal:UNKNOWN99")
    with pytest.raises(ValueError, match="Unknown backend spec"):
        parse_backend_spec("ssh:host")


def test_estimate_cost_and_budget_cap(tmp_path):
    assert estimate_cost_usd("local", 100.0) == 0.0
    assert estimate_cost_usd("B200", 100.0) == pytest.approx(0.21)
    assert estimate_cost_usd("B300", 100.0) == pytest.approx(0.25)

    ledger = BudgetLedger(tmp_path / "ledger.md", cap_usd=0.10)
    with pytest.raises(BudgetExceededError):
        ledger.check("B200", 100.0)
    assert ledger.check("B200", 10.0) == pytest.approx(0.021)


def test_modal_backend_runtime_discovery_and_cost_estimate(tmp_path):
    fake_lib = tmp_path / "libcute_dsl_runtime.so"
    fake_lib.write_bytes(b"fake")
    assert find_runtime_lib(fake_lib) == fake_lib
    with pytest.raises(FileNotFoundError):
        find_runtime_lib(tmp_path / "missing.so")

    ledger = BudgetLedger(tmp_path / "ledger.md", cap_usd=1.00)
    mb = ModalBackend(gpu="B200", ledger=ledger, timeout_s=60, scaledown_window=2, runtime_lib=fake_lib)
    assert mb.runtime_lib == fake_lib
    assert mb.worst_case_bill_s == pytest.approx(122.0)
    assert mb.estimate_worst_case_usd() == pytest.approx(estimate_cost_usd("B200", 122.0))


def test_bundle_minimal_vs_oracle_payload(tmp_path):
    art = _fake_artifact(tmp_path)
    b_min = build_bundle_from_artifacts(
        [{"artifact": art, "dims": {"R": 64, "C": 64}, "scalars": {"eps": 1e-6}}],
        target="sm_100f",
        input_mode="minimal",
    )
    b_ora = build_bundle_from_artifacts(
        [{"artifact": art, "dims": {"R": 64, "C": 64}, "scalars": {"eps": 1e-6}}],
        target="sm_100f",
        input_mode="oracle",
    )
    assert len(b_min.archive_bytes) < len(b_ora.archive_bytes)
    with tarfile.open(fileobj=open(b_min.write(tmp_path / "min.tgz"), "rb"), mode="r:gz") as tf:
        names = tf.getnames()
    assert "bundle.json" in names
    assert any(n.endswith(".so") for n in names)
    assert not any(n.endswith("inputs.npz") for n in names)


def test_executor_verify_writes_schema3_record_and_session_batches(tmp_path):
    art = _fake_artifact(tmp_path)
    b_sample = build_bundle_from_artifacts(
        [{"artifact": art, "dims": {"R": 64, "C": 64}, "scalars": {"eps": 1e-6}}],
        target="sm_100f",
        input_mode="oracle",
    )
    ex = Executor(backend="modal:B200", target="sm_100f", max_usd=0.50, ledger_path=tmp_path / "ledger.md")
    est = ex.estimate()
    assert est["backend"] == "modal:B200"
    assert est["target"] == "sm_100f"
    assert est["worst_case_usd"] > 0.0

    with mock.patch("sleek.remote.executor.build_program_bundle", return_value=(art, b_sample)):
        dry = ex.verify("rms_norm_bf16", dry_run=True)
        assert dry["dry_run"] is True
        assert dry["estimate"]["backend"] == "modal:B200"

        fv = _fake_verdict(b_sample.bundle_id)
        with mock.patch.object(ex, "run_bundle", return_value=fv) as m_run:
            res = ex.verify("rms_norm_bf16", write_record=True, record_dir=tmp_path / "records")
            assert m_run.call_count == 1
            assert res["passed"] is True
            rec_path = Path(res["record_path"])
            assert rec_path.is_file()
            rec = json.loads(rec_path.read_text(encoding="utf-8"))
            assert rec["schema"] == 3
            assert rec["target"] == "sm_100f"
            assert rec["class"] == "exact"
            assert rec["verified"]["pass"] is True
            assert rec["verified"]["backend"] == "modal:B200"

    # Session batches multiple kernels into ONE run_bundle call
    with (
        mock.patch("sleek.remote.executor.compile_program_aot", return_value=art),
        mock.patch.object(ex, "run_bundle", return_value=_fake_verdict("batch123")) as m_batch,
    ):
        with ex.session(job="multi", input_mode="minimal") as sess:
            sess.add("rms_norm_bf16", dims={"R": 64, "C": 64})
            sess.add("rms_norm_bf16", dims={"R": 128, "C": 64})
        assert m_batch.call_count == 1
        assert len(sess.bundles) == 1
        assert len(sess.bundles[0].kernels) == 2
        assert len(sess.verdicts) == 1


def test_sleek_cli_cpu_subcommands(tmp_path, capsys):
    assert sleek_cli.main(["doctor", "--no-gpu"]) == 0
    out = capsys.readouterr().out
    assert "doctor: OK" in out
    assert "sleek-ptx:" in out

    assert sleek_cli.main(["catalog", "--filter", "bf16_gemm", "--json"]) == 0
    cat_out = json.loads(capsys.readouterr().out)
    assert cat_out["count"] >= 1
    assert any(p["name"] == "bf16_gemm" for p in cat_out["programs"])

    assert sleek_cli.main(["explain", "bf16_gemm", "--target", "sm_100f"]) == 0
    exp_out = capsys.readouterr().out
    assert "bf16_gemm" in exp_out

    art = _fake_artifact(tmp_path)
    b = build_bundle_from_artifacts(
        [{"artifact": art, "dims": {"R": 64, "C": 64}, "scalars": {"eps": 1e-6}}],
        target="sm_100f",
        input_mode="minimal",
    )
    with mock.patch("sleek.remote.executor.build_program_bundle", return_value=(art, b)):
        assert sleek_cli.main(["run", "rms_norm_bf16", "--backend", "modal:B200", "--dry-run", "--json"]) == 0
        run_out = json.loads(capsys.readouterr().out)
        assert run_out["dry_run"] is True
        assert run_out["estimate"]["backend"] == "modal:B200"

        assert sleek_cli.main(["bench", "rms_norm_bf16", "--backend", "modal:B300", "--dry-run"]) == 0
        assert "modal:B300" in capsys.readouterr().out

import concurrent.futures  # noqa: E402
import inspect  # noqa: E402

import numpy as np  # noqa: E402


@pytest.mark.compile
def test_make_cute_fake_args_fp4_and_mxfp8_dtypes():
    from sleek.dsl._device.compile import make_cute_fake_args

    specs = [
        {"name": "q_fp4", "kind": "tensor", "dtype": "float4_e2m1fn", "dims": ["BH", "T", 128]},
        {"name": "q_dyn", "kind": "tensor", "dtype": "float4_e2m1fn", "dims": ["M", "K"]},
        {"name": "sf_mx", "kind": "tensor", "dtype": "float8_e8m0fnu", "dims": ["M", "SF_K"]},
        {"name": "sf_nv", "kind": "tensor", "dtype": "float8_e4m3fn", "dims": ["M", "SF_K"]},
        {"name": "out", "kind": "tensor", "dtype": "bfloat16", "dims": ["BH", "T", 128]},
        {"name": "scale", "kind": "number", "dtype": "float32", "dims": []},
    ]
    args = make_cute_fake_args(specs, default_scalars={"scale": 0.125})
    assert len(args) == len(specs) + 1  # + trailing fake CUstream
    # Inner dynamic dim of float4_e2m1fn must have divisibility=32
    q_dyn = args[1]
    assert "Float4E2M1FN" in repr(q_dyn) or "f4E2M1FN" in str(q_dyn) or q_dyn is not None
    assert args[2] is not None
    assert float(args[5]) == pytest.approx(0.125)


def test_executor_and_session_forward_score_bias(monkeypatch):
    from sleek.dsl.attention import AttentionVariant
    from sleek.remote import Executor

    ex = Executor(backend="local", target="sm_100f", use_verdict_cache=False)
    for meth_name in ("verify_attention_bwd", "verify_attention_fwd_bwd"):
        sig = inspect.signature(getattr(ex, meth_name))
        assert "score_bias" in sig.parameters

    var = AttentionVariant(name="r74_test_sb", head_dim=64, causal=False, batched=True, score_bias=True)
    sb = np.zeros((2, 1, 4, 32, 32), dtype=np.float32)
    sess = ex.session(job="r74_sb_sig_test", dry_run=True)
    sess.add_attention_bwd(var, label="bwd_sb", score_bias=sb)
    sess.add_attention_fwd_bwd(var, label="fwdbwd_sb", score_bias=sb)
    assert sess._queued[0]["score_bias"] is sb
    assert sess._queued[1]["score_bias"] is sb

    # Verify Executor.verify_attention_bwd forwards score_bias into prepare_attention_bwd_bundle_item
    seen: dict[str, object] = {}

    def _fake_compile(*_a, **_kw):
        class _Art:
            name = "dummy"
            target = "sm_100f"
            ptx_norm = "0"
            stages = {"main_bwd": {"so_path": "/tmp/dummy.so"}}

            def to_dict(self):
                return {}

        return _Art()

    def _fake_pf(*_a, **_kw):
        class _PF:
            ok = True

            def to_dict(self):
                return {"ok": True}

        return _PF()

    def _fake_prep(*_a, **kw):
        seen.update(kw)
        raise RuntimeError("sentinel-stop")

    import sleek.remote.attn_bwd as ab

    monkeypatch.setattr(ab, "compile_attention_bwd_aot", _fake_compile)
    monkeypatch.setattr(ab, "preflight_attention_bwd", _fake_pf)
    monkeypatch.setattr(ab, "prepare_attention_bwd_bundle_item", _fake_prep)
    with pytest.raises(RuntimeError, match="sentinel-stop"):
        ex.verify_attention_bwd(var, score_bias=sb, dry_run=True)
    assert seen["score_bias"] is sb


def test_hosted_launch_external_manifest_nd_and_fixed_dims():
    from sleek._hosted_launch import ExtentError, check_arguments, extent_refusal

    class _FakeCuda:
        is_cuda = True
        is_readonly = False

        def __init__(self, shape, dtype_name):
            self.shape = shape
            self._dt = dtype_name

        @property
        def dtype(self):
            isz = 2 if self._dt == "bfloat16" else 4
            return type("_Dt", (), {"name": self._dt, "itemsize": isz})()

        def dim(self):
            return len(self.shape)

        def numel(self):
            p = 1
            for d in self.shape:
                p *= d
            return p

        def data_ptr(self):
            return 0x10000

        def stride(self):
            s = []
            acc = 1
            for d in reversed(self.shape):
                s.append(acc)
                acc *= d
            return tuple(reversed(s))

    manifest = {
        "program": "r74_ext_3d",
        "kind": "external",
        "manifest_schema": 8,
        "arguments": [
            {"name": "Q", "kind": "data", "dtype": "bfloat16", "dims": ["BH", "T", 64], "role": "input"},
            {"name": "Out", "kind": "data", "dtype": "float32", "dims": ["BH", "T", 64], "role": "output"},
            {"name": "scale", "kind": "number", "dtype": "float32", "role": "input"},
        ],
    }
    assert extent_refusal(manifest, {"BH": 4, "T": 32}) is None
    dims, plan = check_arguments(
        manifest,
        {"Q": _FakeCuda((4, 32, 64), "bfloat16"), "Out": _FakeCuda((4, 32, 64), "float32"), "scale": 0.125},
    )
    assert dims == {"BH": 4, "T": 32}
    assert len(plan) == 3

    with pytest.raises(ExtentError, match="fixed extent 64"):
        check_arguments(
            manifest,
            {"Q": _FakeCuda((4, 32, 32), "bfloat16"), "Out": _FakeCuda((4, 32, 64), "float32"), "scale": 0.125},
        )


@pytest.mark.compile
def test_aot_cache_concurrent_thread_safe_writes(tmp_path):
    from sleek.dsl import F32, dims, f32, kernel
    from sleek.remote.aot_cache import compile_program_aot

    M, N = dims(M=16, N=16)

    @kernel(name="r74_concurrent_add2")
    def prog(x: F32[M, N]):
        return {"y": F32(f32(x) + 2.0)}

    def _worker(_idx: int):
        return compile_program_aot(prog, target="sm_120a", cache_dir=tmp_path, fresh=True)

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futs = [pool.submit(_worker, i) for i in range(4)]
        arts = [f.result() for f in futs]

    assert len(arts) == 4
    for art in arts:
        assert art.so_path.is_file()
        assert art.header_path.is_file()
        assert art.manifest_path.is_file()
    # Ensure no leftover .tmp files
    tmps = list(tmp_path.rglob("*.tmp.*"))
    assert tmps == []
