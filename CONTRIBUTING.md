# Contributing to Sleek

Thank you for your interest. This page says how the repository is organised, how to build and test it, and what a
change needs before it is merged.

## Layout

| path | what it is |
|---|---|
| `packages/sleek-ptx/` | the PTX checks: a pure-Python package with no dependency |
| `crates/sleek-native/` | the native module `sleek._native` (Rust, PyO3, one abi3 build for all CPython versions from 3.11) |
| `python/sleek/` | the `sleek` package |
| `tests/` | the tests of `sleek`; markers: `compile` (CuTe DSL on the CPU), `gpu` (needs a GPU) |
| `examples/` | small programs that show one thing each; some tests run them |
| `docs/` | the documentation site (MkDocs) |
| `scripts/` | wheel builds in the manylinux container |

## Build and test

```
make sync        # uv sync --all-packages --group dev
make test        # CPU tests, no compiler and no GPU: runs on a laptop
make check       # compiles kernels with CuTe DSL on the CPU (installs the 'compile' extra)
make test-gpu    # needs an NVIDIA GPU (installs the 'compile' extra)
make lint        # ruff, cargo fmt, clippy
make docs        # the documentation site, warnings as errors
make wheels      # release wheels in the manylinux_2_28 container
```

The conformance tests compare Sleek with real torch (the reference for everything Sleek spells as torch does) and skip
where torch is not installed; `uv pip install torch` adds it to the development environment.

## What a change needs

- **Tests with the change.** A new behaviour comes with a test that fails without it. A test, threshold or reference is
  never weakened to make a change pass; if a check looks wrong, say so in the pull request.
- **Fail loudly.** No silent fallbacks: no quiet change of dtype, shape, kernel or device. An error names what is wrong
  and, where it can, what to do.
- **Bit-equality first.** When code replaces other code, compare the outputs bit for bit at real shapes. Use a tolerance
  only where bits cannot match, and say why.
- **Licence header.** Every source file starts with the two SPDX lines of the project:

  ```
  # SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
  # SPDX-License-Identifier: BSD-3-Clause
  ```

- **Your own code.** Do not copy code from other projects, whatever their licence. Describe the method, write it
  yourself and cite the paper or document it comes from.
