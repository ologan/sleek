# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Tests for Sleek's bundled Agent Skills and `sleek skills` CLI."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from sleek.__main__ import main as sleek_main
from sleek._skills import EXPECTED_SKILLS, list_skills, resolve_target_dirs, skills_dir

ROOT = Path(__file__).resolve().parents[1]


def test_list_bundled_skills_metadata():
    root = skills_dir()
    items = list_skills(root)
    names = [s.name for s in items]
    for exp in EXPECTED_SKILLS:
        assert exp in names
    by_name = {s.name: s for s in items}
    assert "SKILL.md" in by_name["sleek-quickstart"].files
    assert "SKILL.md" in by_name["sleek-ptx"].files
    assert "SKILL.md" in by_name["sleek-kernels"].files
    assert "references/attention-and-targets.md" in by_name["sleek-kernels"].files
    assert "references/specialized-modules.md" in by_name["sleek-kernels"].files
    assert "Blackwell" in by_name["sleek-kernels"].description
    assert "SKILL.md" in by_name["sleek-autograd-runtime"].files
    assert "references/api-catalog.md" in by_name["sleek-autograd-runtime"].files
    assert "autograd" in by_name["sleek-autograd-runtime"].description
    assert "SKILL.md" in by_name["sleek-perf-profiling"].files
    assert "references/blackwell-checklist.md" in by_name["sleek-perf-profiling"].files
    assert "SKILL.md" in by_name["sleek-modal-preflight"].files
    assert "references/modal-patterns.md" in by_name["sleek-modal-preflight"].files
    assert "SKILL.md" in by_name["sleek-adversarial-review"].files
    assert "scripts/lint_gpu_hygiene.py" in by_name["sleek-adversarial-review"].files
    assert "references/catalog-kernels-ptx.md" in by_name["sleek-adversarial-review"].files
    assert "references/catalog-graphs-streams.md" in by_name["sleek-adversarial-review"].files
    assert "references/catalog-aot-packaging.md" in by_name["sleek-adversarial-review"].files


def test_bundled_skills_contain_no_private_host_paths_or_broken_links():
    import re

    root = skills_dir()
    private_path_re = re.compile(
        r"/(?:home|Users)/[A-Za-z0-9_.-]+\b"
        r"|/data/(?:agent|alecco|sleek)\b"
        r"|\b(?:LEDGER_SM100|LEDGER_VASTAI|sleek-studies|internal-[a-z0-9-]+)\b"
    )
    md_link_re = re.compile(r"\]\(([^)\s]+)\)")
    for info in list_skills(root):
        sdir_resolved = info.path.resolve()
        for rel in info.files:
            fpath = info.path / rel
            text = fpath.read_text(encoding="utf-8")
            assert not private_path_re.search(text), f"{info.name}/{rel} contains a private host path or internal reference"
            if fpath.suffix == ".md":
                for match in md_link_re.finditer(text):
                    raw_url = match.group(1)
                    if raw_url.startswith(("http://", "https://", "mailto:", "file://", "#")):
                        continue
                    url_no_frag = raw_url.split("#", 1)[0]
                    if not url_no_frag:
                        continue
                    if rel == "SKILL.md" and url_no_frag.startswith(("references/", "scripts/")):
                        raise AssertionError(f"{info.name}/SKILL.md companion link {raw_url!r} must start with './'")
                    if rel != "SKILL.md" and url_no_frag.endswith("SKILL.md"):
                        raise AssertionError(f"{info.name}/{rel} must not link back to SKILL.md ({raw_url!r})")
                    target = (fpath.parent / url_no_frag).resolve()
                    target.relative_to(sdir_resolved)
                    assert target.is_file(), f"{info.name}/{rel} references missing companion {raw_url!r}"


def test_cli_skills_list_and_path(capsys):
    assert sleek_main(["skills", "path"]) == 0
    out_path = capsys.readouterr().out.strip()
    assert Path(out_path).is_dir()
    assert Path(out_path) == skills_dir()

    assert sleek_main(["skills", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert {s["name"] for s in payload["skills"]} >= set(EXPECTED_SKILLS)

    assert sleek_main(["skills", "--json", "list"]) == 0
    payload2 = json.loads(capsys.readouterr().out)
    assert {s["name"] for s in payload2["skills"]} >= set(EXPECTED_SKILLS)

    assert sleek_main(["skills", "list", "--json"]) == 0
    payload3 = json.loads(capsys.readouterr().out)
    assert {s["name"] for s in payload3["skills"]} >= set(EXPECTED_SKILLS)

    assert sleek_main(["skills", "list"]) == 0
    text = capsys.readouterr().out
    assert "sleek-kernels" in text
    assert "sleek-autograd-runtime" in text


def test_skills_dir_prefers_bundled_wheel_data(tmp_path: Path, monkeypatch):
    import sleek._skills as sk_mod

    fake_pkg = tmp_path / "site-packages" / "sleek"
    bundled = fake_pkg / "_dsl_data" / "skills"
    (bundled / "sleek-kernels").mkdir(parents=True)
    (bundled / "sleek-kernels" / "SKILL.md").write_text(
        "---\nname: sleek-kernels\ndescription: Wheel bundled\n---\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(sk_mod, "__file__", str(fake_pkg / "_skills.py"))
    assert sk_mod.skills_dir() == bundled
    items = sk_mod.list_skills()
    assert [s.name for s in items] == ["sleek-kernels"]
    assert items[0].description == "Wheel bundled"


def test_cli_skills_install_default_claude_all_and_global(tmp_path: Path, monkeypatch, capsys):
    project = tmp_path / "my-project"
    project.mkdir()
    fake_home = tmp_path / "fake-home"
    fake_home.mkdir()
    monkeypatch.chdir(project)
    monkeypatch.setenv("HOME", str(fake_home))

    # Default installs into <cwd>/.agents/skills/
    assert sleek_main(["skills", "install"]) == 0
    _ = capsys.readouterr()
    src = skills_dir()
    for name in EXPECTED_SKILLS:
        dst_md = project / ".agents" / "skills" / name / "SKILL.md"
        assert dst_md.is_file()
        assert dst_md.read_bytes() == (src / name / "SKILL.md").read_bytes()
    ref_dst = project / ".agents" / "skills" / "sleek-kernels" / "references" / "attention-and-targets.md"
    assert ref_dst.is_file()
    assert ref_dst.read_bytes() == (src / "sleek-kernels" / "references" / "attention-and-targets.md").read_bytes()

    # Re-running without --force fails loudly without overwriting
    assert sleek_main(["skills", "install"]) == 1
    err = capsys.readouterr().err
    assert "--force" in err

    # --force overwrites cleanly
    assert sleek_main(["skills", "install", "--force", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert len(data["installed"]) == len(EXPECTED_SKILLS)
    assert all(it["action"] == "overwrite" for it in data["installed"])

    # --claude installs into <cwd>/.claude/skills/
    assert sleek_main(["skills", "install", "--claude", "--skill", "sleek-kernels"]) == 0
    _ = capsys.readouterr()
    assert (project / ".claude" / "skills" / "sleek-kernels" / "SKILL.md").is_file()
    assert not (project / ".claude" / "skills" / "sleek-autograd-runtime").exists()

    # --global --all installs into both ~/.agents/skills/ and ~/.claude/skills/
    assert sleek_main(["skills", "install", "--global", "--all"]) == 0
    _ = capsys.readouterr()
    for base in (fake_home / ".agents" / "skills", fake_home / ".claude" / "skills"):
        for name in EXPECTED_SKILLS:
            assert (base / name / "SKILL.md").is_file()


def test_cli_skills_install_dry_run_dest_and_errors(tmp_path: Path, capsys):
    custom = tmp_path / "custom-skills"
    assert sleek_main(["skills", "install", "--dest", str(custom), "--dry-run", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["dry_run"] is True
    assert not custom.exists()
    assert len(data["installed"]) == len(EXPECTED_SKILLS)

    # Incompatible flag combination fails cleanly with exit code 2
    assert sleek_main(["skills", "install", "--dest", str(custom), "--global"]) == 2
    assert "--dest" in capsys.readouterr().err

    # Unknown skill fails cleanly with exit code 2
    assert sleek_main(["skills", "install", "--dest", str(custom), "--skill", "nonexistent"]) == 2
    assert "Unknown skill" in capsys.readouterr().err


def test_cli_skills_install_same_path_guard(monkeypatch, capsys):
    src = skills_dir()
    # Running with --dest pointing straight at the source skills dir must skip, not wipe!
    assert sleek_main(["skills", "install", "--dest", str(src), "--force", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["installed"] == []
    assert len(data["skipped"]) == len(EXPECTED_SKILLS)
    assert all(it["reason"] == "same_path" for it in data["skipped"])
    assert (src / "sleek-kernels" / "SKILL.md").is_file()


def test_resolve_target_dirs_matrix(tmp_path: Path):
    proj = tmp_path / "p"
    home = tmp_path / "h"
    assert resolve_target_dirs(project_root=proj, home_dir=home) == [proj / ".agents" / "skills"]
    assert resolve_target_dirs(claude=True, project_root=proj, home_dir=home) == [proj / ".claude" / "skills"]
    assert resolve_target_dirs(all_targets=True, project_root=proj, home_dir=home) == [
        proj / ".agents" / "skills",
        proj / ".claude" / "skills",
    ]
    assert resolve_target_dirs(global_install=True, all_targets=True, project_root=proj, home_dir=home) == [
        home / ".agents" / "skills",
        home / ".claude" / "skills",
    ]
    with pytest.raises(ValueError, match="--dest"):
        resolve_target_dirs(dest=tmp_path / "x", claude=True)


def test_stage_dsl_data_includes_skills(tmp_path: Path):
    script = ROOT / "scripts" / "stage_dsl_data.py"
    if not script.is_file() or not (ROOT / ".agents" / "skills").is_dir():
        pytest.skip("source-tree staging script not present in installed-wheel test mode")

    # Mirror minimal repo structure in tmp_path so we don't mutate the live working tree
    for rel in (
        "examples/dsl/__init__.py",
        "examples/dsl/sites.py",
        "tests/dsl/__init__.py",
        "tests/dsl/programs.py",
        "tests/dsl/programs_t3.py",
        "tests/dsl/programs_t4.py",
    ):
        src = ROOT / rel
        dst = tmp_path / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(src.read_bytes())
    (tmp_path / "tests" / "dsl" / "catalog.py").write_text("PROGRAMS = {}\n", encoding="utf-8")
    (tmp_path / "python").mkdir()
    shutil.copytree(ROOT / ".agents" / "skills", tmp_path / ".agents" / "skills")

    subprocess.run([sys.executable, str(script), "stage", "--root", str(tmp_path)], check=True)
    staged = tmp_path / "python" / "sleek" / "_dsl_data"
    for name in EXPECTED_SKILLS:
        assert (staged / "skills" / name / "SKILL.md").is_file()
    assert (staged / "skills" / "sleek-kernels" / "references" / "attention-and-targets.md").is_file()

    subprocess.run([sys.executable, str(script), "clean", "--root", str(tmp_path)], check=True)
    assert not staged.exists()
