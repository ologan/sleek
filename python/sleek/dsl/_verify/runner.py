# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""The runner hook: every process that uses the GPU is started here.

By default the command runs directly, with a timeout.  To put GPU work behind a scheduler, set
``SLEEK_DSL_GPU_RUNNER`` to a command prefix; its words may use the placeholders

  {cls}      "light" (correctness checks: short, moderate power) or "heavy" (the stress gate:
             sustained load)
  {mem_gib}  the device memory the run may need, in GiB
  {label}    a one-line description of the run

and the GPU command is appended after them.  Example, for a gate script taking
``CLASS MEM_GIB MESSAGE CMD...``:

  SLEEK_DSL_GPU_RUNNER='/path/to/gate.sh {cls} {mem_gib} {label}' python -m sleek.dsl verify

Each placeholder fills one word (a label with spaces stays one argument).  The command's environment
is the caller's plus ``PYTHONDONTWRITEBYTECODE=1``.  CPU-only work (compiles, the interpreter) never
goes through the runner.
"""
import os
import shlex
import subprocess
import sys


def command(cmd, cls="light", mem_gib=10, label=""):
    """The full command line for GPU command ``cmd`` (a list)."""
    tpl = os.environ.get("SLEEK_DSL_GPU_RUNNER", "").strip()
    if not tpl:
        return list(cmd)
    return [w.format(cls=cls, mem_gib=mem_gib, label=label) for w in shlex.split(tpl)] + list(cmd)


def run_gpu(cmd, *, cls="light", mem_gib=10, label="", timeout=3600, log=None, cwd=None):
    """Run GPU command ``cmd`` through the hook; returns its exit code (124 on timeout).  Output goes to
    ``log`` (a path) if given, else to this process's stdout."""
    full = command(cmd, cls, mem_gib, label)
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    out = open(log, "w") if log else None
    try:
        r = subprocess.run(full, timeout=timeout, env=env, cwd=cwd, stdout=out or sys.stdout,
                           stderr=subprocess.STDOUT)
        return r.returncode
    except subprocess.TimeoutExpired:
        print(f"[runner] timed out after {timeout} s: {' '.join(full)}", flush=True)
        return 124
    finally:
        if out:
            out.close()
