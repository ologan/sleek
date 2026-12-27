# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""The examples in docs/ run and print what the pages say.

In a ```console block, a line starting with ``$ `` is a command and the lines after it, up to the next command, are its
output; runs of white space compare equal. A ```python block must run without an error. The blocks of a page run in
order, in one empty folder that holds copies of the files EXAMPLE_FILES lists for the page, with CUDA hidden. Blocks
titled "Needs a GPU" (```python title="Needs a GPU") run in a test of their own, marked `gpu`.
"""
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
EXAMPLE_FILES = {
    "ptx/index.md": ["packages/sleek-ptx/tests/data/bulk_ring.ptx", "packages/sleek-ptx/tests/data/bulk_two_phase.ptx"],
}
BLOCK = re.compile(r'^```(console|python)( title="Needs a GPU")?\n(.*?)^```', re.M | re.S)


def pages(gpu=False):
    """The pages with examples (with gpu=True: with examples that need a GPU)."""
    return sorted(str(p.relative_to(DOCS)) for p in DOCS.rglob("*.md")
                  if any(bool(m.group(2)) or not gpu for m in BLOCK.finditer(p.read_text())))


def squash(text):
    return [" ".join(line.split()) for line in text.strip().splitlines()]


def commands(block):
    out, cur = [], None
    for line in block.splitlines():
        if line.startswith("$ "):
            cur = [line[2:], []]
            out.append(cur)
        elif cur is not None:
            cur[1].append(line)
    return [(cmd, "\n".join(lines)) for cmd, lines in out]


def run_blocks(page, tmp_path, gpu):
    text = (DOCS / page).read_text()
    for rel in EXAMPLE_FILES.get(page, []):
        shutil.copy(ROOT / rel, tmp_path)
    env = {"PATH": f"{Path(sys.executable).parent}:/usr/bin:/bin", "LC_ALL": "C.UTF-8", "HOME": str(tmp_path),
           "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", "0") if gpu else ""}
    for k in ("OPENBLAS_CORETYPE", "OPENBLAS_NUM_THREADS"):
        if k in os.environ:
            env[k] = os.environ[k]
    ran = 0
    for kind, needs_gpu, block in BLOCK.findall(text):
        if bool(needs_gpu) != gpu:
            continue
        if kind == "python":
            r = subprocess.run([sys.executable, "-c", block], cwd=tmp_path, capture_output=True, text=True, env=env)
            assert r.returncode == 0, (page, block, r.stderr)
            ran += 1
            continue
        for cmd, expected in commands(block):
            r = subprocess.run(["bash", "-c", cmd], cwd=tmp_path, capture_output=True, text=True, env=env)
            assert "Traceback" not in r.stderr, (page, cmd, r.stderr)
            assert squash(r.stdout) == squash(expected), (page, cmd, r.stdout)
            ran += 1
    return ran


@pytest.mark.parametrize("page", pages())
def test_the_examples_of_a_page_run(page, tmp_path):
    run_blocks(page, tmp_path, gpu=False)


@pytest.mark.gpu
@pytest.mark.parametrize("page", pages(gpu=True))
def test_the_gpu_examples_of_a_page_run(page, tmp_path):
    assert run_blocks(page, tmp_path, gpu=True)


def test_every_page_with_examples_is_found():
    assert {"ptx/index.md", "runtime/index.md", "guides/autograd.md"} <= set(pages())
    assert pages(gpu=True) == ["guides/autograd.md", "guides/numa.md", "guides/parameterized-graphs.md", "runtime/index.md"]
