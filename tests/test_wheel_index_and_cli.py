# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Unit tests for PEP 503 wheel index generation, dev-version stamping, user-file kernels, and CLI cache/spend."""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"


def _load_script(name: str):
    path = SCRIPTS / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_test_{name}", str(path))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_build_wheel_index_from_dir_and_audit(tmp_path: Path):
    bwi = _load_script("build_wheel_index")

    dist = tmp_path / "dist"
    dist.mkdir()
    # Build synthetic valid ologan-sleek + sleek-ptx wheels
    sleek_whl = dist / "ologan_sleek-0.1.0-cp311-abi3-manylinux_2_28_x86_64.whl"
    with zipfile.ZipFile(sleek_whl, "w") as zf:
        zf.writestr("sleek/__init__.py", "__version__ = '0.1.0'\n")
        zf.writestr("sleek/__main__.py", "def main(): return 0\n")
        zf.writestr("sleek/_native.abi3.so", b"\x7fELF")
        zf.writestr("sleek/_dsl_data/catalog.py", "PROGRAMS = {}\n")
        for sk in (
            "sleek-quickstart",
            "sleek-ptx",
            "sleek-kernels",
            "sleek-autograd-runtime",
            "sleek-perf-profiling",
            "sleek-modal-preflight",
            "sleek-adversarial-review",
        ):
            zf.writestr(f"sleek/_dsl_data/skills/{sk}/SKILL.md", f"---\nname: {sk}\n---\n")
        for i in range(105):
            zf.writestr(f"sleek/_dsl_data/baselines/sm_100f/p{i}.json", "{}\n")

    ptx_whl = dist / "sleek_ptx-0.1.0-py3-none-any.whl"
    with zipfile.ZipFile(ptx_whl, "w") as zf:
        zf.writestr("sleek_ptx/__init__.py", "")
        zf.writestr("sleek_ptx/__main__.py", "def main(): return 0\n")

    assert bwi.audit_dist_dir(dist) == []

    # Plant a forbidden dev entry and verify audit rejects it
    bad_whl = tmp_path / "bad" / "ologan_sleek-0.1.0-cp311-abi3-manylinux_2_28_x86_64.whl"
    bad_whl.parent.mkdir()
    with zipfile.ZipFile(bad_whl, "w") as zf:
        zf.writestr("sleek/remote/_dev/modal_harness.py", "# forbidden\n")
    errs = bwi.audit_wheel(bad_whl)
    assert any("remote/_dev/" in e for e in errs)
    assert any("catalog.py" in e for e in errs)
    assert any("sleek-kernels/SKILL.md" in e for e in errs)

    # Generate PEP 503 index + SHA256SUMS.txt
    out = tmp_path / "simple"
    sums_path = tmp_path / "SHA256SUMS.txt"
    rc = bwi.main(
        [
            "--from-dir",
            str(dist),
            "--base-url",
            "https://example.invalid/files",
            "--out",
            str(out),
            "--write-sha256sums",
            str(sums_path),
        ]
    )
    assert rc == 0
    root_html = (out / "index.html").read_text(encoding="utf-8")
    assert 'href="ologan-sleek/"' in root_html
    assert 'href="sleek-ptx/"' in root_html
    sleek_html = (out / "ologan-sleek" / "index.html").read_text(encoding="utf-8")
    expected_sha = bwi.sha256_file(sleek_whl)
    assert f"{sleek_whl.name}#sha256={expected_sha}" in sleek_html
    assert 'data-requires-python="&gt;=3.11"' in sleek_html
    parsed_sums = bwi.parse_sha256sums(sums_path.read_text(encoding="utf-8"))
    assert parsed_sums[sleek_whl.name] == expected_sha
    assert parsed_sums[ptx_whl.name] == bwi.sha256_file(ptx_whl)


def test_build_wheel_index_from_releases_json(tmp_path: Path):
    bwi = _load_script("build_wheel_index")
    sha_a = "a" * 64
    sha_b = "b" * 64
    releases = [
        {
            "tag_name": "v0.1.0",
            "draft": False,
            "prerelease": False,
            "assets": [
                {
                    "name": "ologan_sleek-0.1.0-cp311-abi3-manylinux_2_28_x86_64.whl",
                    "browser_download_url": "https://github.com/ologan/sleek/releases/download/v0.1.0/ologan_sleek-0.1.0-cp311-abi3-manylinux_2_28_x86_64.whl",
                    "digest": f"sha256:{sha_a}",
                },
                {
                    "name": "sleek_ptx-0.1.0-py3-none-any.whl",
                    "browser_download_url": "https://github.com/ologan/sleek/releases/download/v0.1.0/sleek_ptx-0.1.0-py3-none-any.whl",
                },
            ],
        },
        {
            "tag_name": "draft-ignored",
            "draft": True,
            "assets": [
                {
                    "name": "ologan_sleek-9.9.9-cp311-abi3-manylinux_2_28_x86_64.whl",
                    "browser_download_url": "https://example.invalid/draft.whl",
                }
            ],
        },
    ]
    rel_json = tmp_path / "releases.json"
    rel_json.write_text(json.dumps(releases), encoding="utf-8")
    sums = tmp_path / "SHA256SUMS.txt"
    sums.write_text(f"{sha_b}  sleek_ptx-0.1.0-py3-none-any.whl\n", encoding="utf-8")

    out = tmp_path / "simple"
    rc = bwi.main(
        [
            "--from-releases-json",
            str(rel_json),
            "--checksums",
            str(sums),
            "--out",
            str(out),
        ]
    )
    assert rc == 0
    sleek_html = (out / "ologan-sleek" / "index.html").read_text(encoding="utf-8")
    assert f"#sha256={sha_a}" in sleek_html
    assert "9.9.9" not in sleek_html
    ptx_html = (out / "sleek-ptx" / "index.html").read_text(encoding="utf-8")
    assert f"#sha256={sha_b}" in ptx_html


def test_stamp_dev_version(tmp_path: Path):
    sdv = _load_script("stamp_dev_version")
    (tmp_path / "packages" / "sleek-ptx" / "src" / "sleek_ptx").mkdir(parents=True)
    (tmp_path / "crates" / "sleek-native").mkdir(parents=True)
    (tmp_path / "python" / "sleek").mkdir(parents=True)
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "ologan-sleek"\nversion = "0.1.1"\ndependencies = ["numpy>=1.26", "sleek-ptx>=0.1.1"]\n',
        encoding="utf-8",
    )
    (tmp_path / "packages" / "sleek-ptx" / "pyproject.toml").write_text(
        '[project]\nname = "sleek-ptx"\nversion = "0.1.1"\n', encoding="utf-8"
    )
    (tmp_path / "Cargo.toml").write_text(
        '[workspace]\nmembers = ["crates/sleek-native"]\n\n[workspace.package]\nversion = "0.1.1"\n',
        encoding="utf-8",
    )
    (tmp_path / "crates" / "sleek-native" / "Cargo.toml").write_text(
        '[package]\nname = "sleek-native"\nversion.workspace = true\n', encoding="utf-8"
    )
    (tmp_path / "python" / "sleek" / "__init__.py").write_text('__version__ = "0.1.1"\n', encoding="utf-8")
    (tmp_path / "packages" / "sleek-ptx" / "src" / "sleek_ptx" / "__init__.py").write_text(
        '__version__ = "0.1.1"\n', encoding="utf-8"
    )

    pep, sem = sdv.stamp_workspace(tmp_path, stamp="202612162300")
    assert pep == "0.1.1.dev202612162300"
    assert sem == "0.1.1-dev.202612162300"
    assert 'version = "0.1.1.dev202612162300"' in (tmp_path / "pyproject.toml").read_text(encoding="utf-8")
    assert '"sleek-ptx>=0.1.1.dev202612162300"' in (tmp_path / "pyproject.toml").read_text(encoding="utf-8")
    assert 'version = "0.1.1.dev202612162300"' in (
        tmp_path / "packages" / "sleek-ptx" / "pyproject.toml"
    ).read_text(encoding="utf-8")
    assert 'version = "0.1.1-dev.202612162300"' in (tmp_path / "Cargo.toml").read_text(encoding="utf-8")
    assert '__version__ = "0.1.1.dev202612162300"' in (
        tmp_path / "python" / "sleek" / "__init__.py"
    ).read_text(encoding="utf-8")
    assert '__version__ = "0.1.1.dev202612162300"' in (
        tmp_path / "packages" / "sleek-ptx" / "src" / "sleek_ptx" / "__init__.py"
    ).read_text(encoding="utf-8")

    pep2, sem2 = sdv.stamp_workspace(tmp_path, stamp="202612170001", bump_patch=True)
    assert pep2 == "0.1.2.dev202612170001"
    assert sem2 == "0.1.2-dev.202612170001"
    assert '"sleek-ptx>=0.1.2.dev202612170001"' in (tmp_path / "pyproject.toml").read_text(encoding="utf-8")


def test_resolve_user_file_program_and_cli_explain(tmp_path: Path):
    from sleek.remote.aot_cache import parse_program_spec, resolve_program

    kfile = tmp_path / "affine_bf16.py"
    kfile.write_text(
        "from sleek.dsl import BF16, F32, dims, f32, kernel\n"
        "R, C = dims(R=1, C=1)\n"
        "@kernel(target='sm_120a')\n"
        "def affine_bf16(x: BF16[R, C], scale: F32[C], bias: F32[C]):\n"
        "    return {'y': BF16(f32(x) * scale + bias)}\n"
        "def make_custom():\n"
        "    return affine_bf16\n",
        encoding="utf-8",
    )

    assert parse_program_spec("rms_norm_bf16") is None
    assert parse_program_spec(str(kfile)) == (kfile.resolve(), None)
    assert parse_program_spec(f"{kfile}:affine_bf16") == (kfile.resolve(), "affine_bf16")

    p_auto, cat1 = resolve_program(str(kfile))
    assert cat1 is None and p_auto.name == "affine_bf16"
    p_sym, _ = resolve_program(f"{kfile}:affine_bf16")
    assert p_sym.name == "affine_bf16"
    p_fac, _ = resolve_program(f"{kfile}:make_custom")
    assert p_fac.name == "affine_bf16"

    # Ambiguous multi-program file should list candidates clearly
    multi = tmp_path / "two.py"
    multi.write_text(
        "from sleek.dsl import BF16, dims, f32, kernel\n"
        "R, C = dims(R=1, C=1)\n"
        "@kernel(target='sm_120a')\n"
        "def k1(x: BF16[R, C]):\n"
        "    return {'y': BF16(f32(x))}\n"
        "@kernel(target='sm_120a')\n"
        "def k2(x: BF16[R, C]):\n"
        "    return {'y': BF16(f32(x) + 1.0)}\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Multiple Sleek Programs"):
        resolve_program(str(multi))
    p2, _ = resolve_program(f"{multi}:k2")
    assert p2.name == "k2"

    # Verify generic pure-NumPy oracle fallback works for custom user program
    from sleek.remote.bundle import build_inputs_and_oracle

    fake_manifest = {
        "arguments": [
            {"name": "x", "kind": "tensor", "role": "input", "dtype": "bfloat16", "dims": ["R", "C"]},
            {"name": "scale", "kind": "tensor", "role": "input", "dtype": "float32", "dims": ["C"]},
            {"name": "bias", "kind": "tensor", "role": "input", "dtype": "float32", "dims": ["C"]},
            {"name": "y", "kind": "tensor", "role": "output", "dtype": "bfloat16", "dims": ["R", "C"]},
        ]
    }
    ins, exp, checks, det = build_inputs_and_oracle(
        "affine_bf16", fake_manifest, {"R": 16, "C": 32}, None, 42, program=p_auto
    )
    assert det is True
    assert "x" in ins and "y" in exp and "y" in checks
    assert exp["y"].shape == (16, 32)

    # CLI `sleek explain <file.py> --target sm_100f`
    proc = subprocess.run(
        [sys.executable, "-m", "sleek", "explain", str(kfile), "--target", "sm_100f"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "affine_bf16" in proc.stdout


def test_cli_cache_and_spend(tmp_path: Path):
    from sleek.remote.budget import BudgetLedger

    # Create synthetic AOT cache entry
    cdir = tmp_path / "aot"
    entry = cdir / "sm_100f" / "demo_0123456789abcdef"
    entry.mkdir(parents=True)
    (entry / "demo.so").write_bytes(b"ELF" * 100)
    (entry / "aot_meta.json").write_text(
        json.dumps(
            {
                "name": "demo",
                "target": "sm_100f",
                "cache_key": "0123456789abcdef",
                "max_glibc": "2.2.5",
                "ptx_norm": "deadbeef12345678",
            }
        ),
        encoding="utf-8",
    )

    p_list = subprocess.run(
        [sys.executable, "-m", "sleek", "cache", "list", "--cache-dir", str(cdir), "--json"],
        capture_output=True,
        text=True,
        check=True,
    )
    j_list = json.loads(p_list.stdout)
    assert j_list["count"] == 1 and j_list["entries"][0]["name"] == "demo"

    p_prune = subprocess.run(
        [sys.executable, "-m", "sleek", "cache", "prune", "--cache-dir", str(cdir), "--all", "--json"],
        capture_output=True,
        text=True,
        check=True,
    )
    j_prune = json.loads(p_prune.stdout)
    assert j_prune["removed"] == 1 and j_prune["remaining"] == 0

    # Create synthetic spend ledger
    ledger_path = tmp_path / "modal_ledger.md"
    led = BudgetLedger(ledger_path, cap_usd=1.00)
    led.record("test-b200", "B200", "abc123def456", 10.0, "ok")
    led.record("test-b300", "B300", "fed456cba321", 8.0, "ok")

    env = dict(os.environ)
    p_spend = subprocess.run(
        [sys.executable, "-m", "sleek", "spend", "--ledger", str(ledger_path), "--max-usd", "1.00", "--json"],
        capture_output=True,
        text=True,
        check=True,
        env=env,
    )
    j_spend = json.loads(p_spend.stdout)
    assert j_spend["runs"] == 2
    assert j_spend["by_gpu"]["B200"]["runs"] == 1
    assert j_spend["by_gpu"]["B300"]["runs"] == 1
    assert abs(j_spend["spent_usd"] - 0.041) < 1e-6


def test_cli_version_doctor_json_explain_error_and_init_autograd(tmp_path: Path):
    import sleek

    env = dict(os.environ)
    env["SLEEK_DSL_BLOCK"] = "torch"

    p_ver = subprocess.run(
        [sys.executable, "-m", "sleek", "--version"],
        capture_output=True,
        text=True,
        check=True,
        env=env,
    )
    assert sleek.__version__ in p_ver.stdout

    p_doc = subprocess.run(
        [sys.executable, "-m", "sleek", "doctor", "--no-gpu", "--json"],
        capture_output=True,
        text=True,
        check=True,
        env=env,
    )
    j_doc = json.loads(p_doc.stdout)
    assert j_doc["ok"] is True
    assert j_doc["target"] is None
    assert "sleek-quickstart" in j_doc["skills"]
    assert "sleek-ptx" in j_doc["skills"]
    assert "sleek-kernels" in j_doc["skills"]
    assert "sleek-autograd-runtime" in j_doc["skills"]
    assert "sleek-perf-profiling" in j_doc["skills"]
    assert "sleek-modal-preflight" in j_doc["skills"]
    assert "sleek-adversarial-review" in j_doc["skills"]

    p_bad = subprocess.run(
        [sys.executable, "-m", "sleek", "explain", "definitely_not_a_real_program_xyz"],
        capture_output=True,
        text=True,
        env=env,
    )
    assert p_bad.returncode == 2
    assert "Traceback" not in p_bad.stderr
    assert "sleek catalog" in p_bad.stderr

    ag_script = tmp_path / "my_train.py"
    p_init = subprocess.run(
        [sys.executable, "-m", "sleek", "init", "autograd", str(ag_script)],
        capture_output=True,
        text=True,
        check=True,
        env=env,
    )
    assert "created autograd starter" in p_init.stdout
    assert ag_script.is_file()

    # The scaffolded autograd starter must run end-to-end on CPU with zero PyTorch.
    p_run = subprocess.run(
        [sys.executable, str(ag_script), "--steps", "2"],
        capture_output=True,
        text=True,
        check=True,
        env=env,
    )
    assert "[gradcheck] PASS" in p_run.stdout
    assert "step 2/2:" in p_run.stdout

import builtins  # noqa: E402
from types import SimpleNamespace  # noqa: E402

import numpy as np  # noqa: E402


def test_sleek_dsl_lazy_exports_stay_pure_stdlib():
    """Importing ``sleek.dsl`` and resolving its lazy front-door classes loads zero third-party deps."""
    code = (
        "import sys\n"
        "import sleek.dsl as dsl\n"
        "from sleek.dsl import (\n"
        "    AttentionVariant, BlockMask, create_block_mask, causal_block_mask,\n"
        "    sliding_window_block_mask, prefix_lm_block_mask, document_block_mask,\n"
        "    strided_block_mask, emit_schedule_skeleton,\n"
        ")\n"
        "banned = ('numpy', 'torch', 'cutlass', 'modal')\n"
        "loaded = [m for m in banned if m in sys.modules]\n"
        "assert not loaded, f'Unexpected third-party imports on sleek.dsl import: {loaded}'\n"
        "assert AttentionVariant.__name__ == 'AttentionVariant'\n"
        "assert BlockMask.__name__ == 'BlockMask'\n"
        "assert callable(causal_block_mask) and callable(emit_schedule_skeleton)\n"
    )
    env = dict(os.environ)
    env["SLEEK_DSL_BLOCK"] = "torch"
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


def test_io_save_atomic_cleanup_on_failure(tmp_path: Path):
    """``sleek.io.save`` leaves no stray temporary files if tensor serialization fails mid-write."""
    import sleek.io as sio

    class _ExplodingTensor:
        def __init__(self) -> None:
            self.shape = (4,)
            self.dtype = SimpleNamespace(name="float32", itemsize=4)
            self.is_cuda = False

        def is_contiguous(self) -> bool:
            return True

        def numel(self) -> int:
            return 4

        def numpy(self):
            raise RuntimeError("boom mid-save")

    dst = tmp_path / "weights.safetensors"
    with pytest.raises(RuntimeError, match="boom mid-save"):
        sio.save(dst, {"w": _ExplodingTensor()})
    assert not dst.exists()
    assert list(tmp_path.iterdir()) == [], f"leaked temp files: {list(tmp_path.iterdir())}"


def test_io_save_roundtrip_host_arrays(tmp_path: Path):
    """``sleek.io.save`` + ``sleek.io.read_header`` writes a valid 4096-aligned safetensors file."""
    import sleek.io as sio

    arr = np.arange(16, dtype=np.float32)

    class _HostTensor:
        def __init__(self, a: np.ndarray) -> None:
            self._a = a
            self.shape = a.shape
            self.dtype = SimpleNamespace(name="float32", itemsize=4)
            self.is_cuda = False

        def is_contiguous(self) -> bool:
            return True

        def numel(self) -> int:
            return int(self._a.size)

        def numpy(self) -> np.ndarray:
            return self._a

    dst = tmp_path / "ok.safetensors"
    nbytes = sio.save(dst, {"w": _HostTensor(arr)}, metadata={"source": "r49"})
    assert nbytes == dst.stat().st_size
    assert nbytes >= 4096 + arr.nbytes
    hdr, meta, data_start = sio.read_header(dst)
    assert "w" in hdr and hdr["w"]["shape"] == [16] and hdr["w"]["dtype"] == "F32"
    assert meta == {"source": "r49"} and data_start == 4096
    assert [p.name for p in tmp_path.iterdir()] == ["ok.safetensors"]


def test_missing_optional_dep_error_messages(monkeypatch: pytest.MonkeyPatch):
    """Missing ``cutlass`` or ``modal`` produces actionable ``pip install`` extra hints."""
    from sleek.dsl._device import compile as dcomp
    from sleek.remote import modal_backend as mb

    real_import = builtins.__import__

    def _block(blocked: str):
        def _imp(name, *args, **kwargs):
            if name == blocked or name.startswith(f"{blocked}."):
                raise ImportError(f"simulated missing {blocked}")
            return real_import(name, *args, **kwargs)

        return _imp

    monkeypatch.setattr(builtins, "__import__", _block("cutlass"))
    with pytest.raises(ImportError, match=r"ologan-sleek\[compile\]"):
        dcomp._import_cutlass()

    monkeypatch.setattr(builtins, "__import__", _block("modal"))
    with pytest.raises(ImportError, match=r"ologan-sleek\[remote\]"):
        mb._import_modal()


def test_r77_all_init_templates_resolve_and_explain(tmp_path: Path, capsys):
    from sleek.__main__ import main as cli_main
    from sleek.remote.aot_cache import resolve_program
    from sleek.remote.templates import scaffold_kernel_file

    for kind, expected_marker in (
        ("gemm", "== core"),
        ("fused", "== core"),
        ("attention", "Attention:"),
        ("external", "ExternalKernel:"),
    ):
        p = tmp_path / f"starter_{kind}.py"
        scaffold_kernel_file(kind, p)
        obj, _ = resolve_program(str(p))
        assert obj is not None
        rc = cli_main(["explain", str(p)])
        out = capsys.readouterr().out
        assert rc == 0, f"sleek explain failed for {kind}: {out}"
        assert expected_marker in out
        if kind == "attention":
            # Both AttentionVariant algebra AND lowered Program plan are printed
            assert "d(f)/d(score)" in out and "plan hash" in out

    p_ag = tmp_path / "starter_autograd.py"
    scaffold_kernel_file("autograd", p_ag)
    compile(p_ag.read_text(encoding="utf-8"), str(p_ag), "exec")
