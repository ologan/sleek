# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Discover and install Sleek's bundled Agent Skills."""
from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

EXPECTED_SKILLS: tuple[str, ...] = (
    "sleek-quickstart",
    "sleek-ptx",
    "sleek-kernels",
    "sleek-autograd-runtime",
    "sleek-perf-profiling",
    "sleek-modal-preflight",
    "sleek-adversarial-review",
)
_IGNORED_NAMES: frozenset[str] = frozenset({"__pycache__", ".DS_Store", ".pytest_cache"})


@dataclass(frozen=True)
class SkillInfo:
    """Metadata for a single bundled skill directory."""

    name: str
    description: str
    path: Path
    files: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "path": str(self.path),
            "files": list(self.files),
        }


def skills_dir() -> Path:
    """Locate Sleek's bundled skills directory (wheel ``_dsl_data/skills`` or source ``.agents/skills``)."""
    pkg_dir = Path(__file__).resolve().parent
    bundled = pkg_dir / "_dsl_data" / "skills"
    if bundled.is_dir():
        return bundled
    repo_skills = pkg_dir.parents[1] / ".agents" / "skills"
    if repo_skills.is_dir():
        return repo_skills
    raise FileNotFoundError(
        f"Sleek bundled skills not found (checked {bundled} and {repo_skills}). "
        "Reinstall ologan-sleek from a release wheel or run from a Sleek source checkout."
    )


def _parse_frontmatter(skill_md: Path) -> dict[str, str]:
    """Parse minimal YAML frontmatter (single-line and block scalars) using stdlib only."""
    text = skill_md.read_text(encoding="utf-8")
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}
    end_idx = None
    for i in range(1, len(lines)):
        if lines[i].strip() == "---":
            end_idx = i
            break
    if end_idx is None:
        return {}

    meta: dict[str, str] = {}
    i = 1
    while i < end_idx:
        line = lines[i]
        if not line.strip() or line.lstrip().startswith("#"):
            i += 1
            continue
        if ":" not in line or line[0].isspace():
            i += 1
            continue
        key, raw_val = line.split(":", 1)
        key = key.strip()
        val = raw_val.strip()
        if val in (">", ">-", "|", "|-"):
            folded = val.startswith(">")
            block: list[str] = []
            i += 1
            while i < end_idx and (lines[i].startswith((" ", "\t")) or not lines[i].strip()):
                block.append(lines[i].strip())
                i += 1
            if folded:
                meta[key] = " ".join(part for part in block if part)
            else:
                meta[key] = "\n".join(block).strip()
            continue
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        meta[key] = val
        i += 1
    return meta


def _relative_skill_files(skill_root: Path) -> tuple[str, ...]:
    rels: list[str] = []
    for p in sorted(skill_root.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(skill_root)
        if any(part in _IGNORED_NAMES for part in rel.parts):
            continue
        rels.append(rel.as_posix())
    return tuple(rels)


def list_skills(source_dir: Path | None = None) -> list[SkillInfo]:
    """Return sorted metadata for all bundled skills."""
    root = Path(source_dir) if source_dir is not None else skills_dir()
    if not root.is_dir():
        raise FileNotFoundError(f"Skills directory does not exist: {root}")
    out: list[SkillInfo] = []
    for entry in sorted(root.iterdir()):
        if not entry.is_dir() or entry.name.startswith("."):
            continue
        skill_md = entry / "SKILL.md"
        if not skill_md.is_file():
            continue
        meta = _parse_frontmatter(skill_md)
        out.append(
            SkillInfo(
                name=meta.get("name") or entry.name,
                description=meta.get("description", ""),
                path=entry,
                files=_relative_skill_files(entry),
            )
        )
    return out


def resolve_target_dirs(
    *,
    claude: bool = False,
    all_targets: bool = False,
    global_install: bool = False,
    dest: str | Path | None = None,
    project_root: Path | None = None,
    home_dir: Path | None = None,
) -> list[Path]:
    """Compute target skill installation directories from CLI flags."""
    if dest is not None:
        if claude or all_targets or global_install:
            raise ValueError("--dest cannot be combined with --claude, --all, or --global")
        return [Path(dest).expanduser()]

    base = (Path(home_dir) if home_dir is not None else Path.home()) if global_install else (
        Path(project_root) if project_root is not None else Path.cwd()
    )
    if all_targets:
        return [base / ".agents" / "skills", base / ".claude" / "skills"]
    if claude:
        return [base / ".claude" / "skills"]
    return [base / ".agents" / "skills"]


def _copy_skill_tree(src: Path, dst: Path) -> list[str]:
    if dst.is_symlink() or dst.is_file():
        dst.unlink()
    elif dst.is_dir():
        shutil.rmtree(dst)
    dst.mkdir(parents=True, exist_ok=True)
    copied: list[str] = []
    for rel in _relative_skill_files(src):
        src_file = src / rel
        dst_file = dst / rel
        dst_file.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_file, dst_file)
        copied.append(rel)
    return copied


def install_skills(
    *,
    target_dirs: list[Path],
    names: list[str] | None = None,
    force: bool = False,
    dry_run: bool = False,
    source_dir: Path | None = None,
) -> dict[str, Any]:
    """Install bundled Sleek skills into one or more agent skill directories."""
    root = Path(source_dir) if source_dir is not None else skills_dir()
    available = {s.name: s for s in list_skills(root)}
    if not available:
        raise FileNotFoundError(f"No skills found under {root}")

    if names:
        unknown = [n for n in names if n not in available]
        if unknown:
            opts = ", ".join(sorted(available))
            raise ValueError(f"Unknown skill(s): {', '.join(unknown)} (available: {opts})")
        selected = [available[n] for n in dict.fromkeys(names)]
    else:
        selected = [available[k] for k in sorted(available)]

    # Pre-validate all destinations before writing anything
    plan: list[tuple[SkillInfo, Path, str]] = []
    conflicts: list[Path] = []
    for tdir in target_dirs:
        for sk in selected:
            dst = tdir / sk.name
            if dst.exists() and dst.resolve() == sk.path.resolve():
                plan.append((sk, dst, "same_path"))
                continue
            exists = dst.exists() or dst.is_symlink()
            if exists and not force:
                conflicts.append(dst)
                continue
            plan.append((sk, dst, "overwrite" if exists else "install"))

    if conflicts:
        joined = ", ".join(str(p) for p in conflicts)
        raise FileExistsError(f"Destination already exists: {joined} (pass --force to overwrite)")

    installed: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    for sk, dst, action in plan:
        if action == "same_path":
            skipped.append({"name": sk.name, "dest": str(dst), "reason": "same_path"})
            continue
        if dry_run:
            files = list(sk.files)
        else:
            files = _copy_skill_tree(sk.path, dst)
        installed.append({"name": sk.name, "dest": str(dst), "action": action, "files": files})

    return {
        "source_dir": str(root),
        "dry_run": bool(dry_run),
        "targets": [str(t) for t in target_dirs],
        "installed": installed,
        "skipped": skipped,
    }


__all__ = [
    "EXPECTED_SKILLS",
    "SkillInfo",
    "install_skills",
    "list_skills",
    "resolve_target_dirs",
    "skills_dir",
]
