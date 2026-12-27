# Install

Sleek is distributed as two Python packages:

- **`ologan-sleek`** (import `sleek`, CLI `sleek`): the Rust/PyO3 CUDA runtime, typed Blackwell kernel generator (`sleek.dsl`), Schema-3 verification
  records, libraries (`algorithms`, `models`, `fuse`, `graph`, `autotune`, `remote`), and the `sleek` CLI. One
  `manylinux_2_28` `abi3` wheel per architecture serves every CPython from 3.11 onward.
- **`sleek-ptx`** (import `sleek_ptx`, CLI `sleek-ptx`): standalone, zero-dependency PTX fence lint, structural fingerprinting, and SASS statistics
  (`sleek-ptx` CLI).

## Requirements

| To... | You need |
|---|---|
| install and use CPU parts (`sleek-ptx`, plans, `sleek explain`, host tensors, flat tensor I/O, memory plans) | Linux (`x86_64` or `aarch64`, glibc >= 2.28), CPython >= 3.11 |
| place tensors on a local GPU and launch verified kernels | an NVIDIA GPU and its driver (`libcuda.so.1`); no CUDA toolkit |
| compile kernels on CPU (`sleek build`, `.so` bundles) | included by default (`nvidia-cutlass-dsl[cu13]==4.9.0`, `apache-tvm-ffi>=0.1.16,<0.2`) |
| run pre-compiled `.so` bundles on Modal (`B200` / `B300` / `H100`) | the `remote` extra (`modal>=1.0,<2`) and `modal setup` |

Sleek targets NVIDIA Blackwell: workstation cards (`sm_120a`), B200 (`sm_100f` / `sm_100a`), and B300 (`sm_100f`
portable or native `sm_103f`). `sleek-ptx` reads PTX from any NVIDIA architecture.

## From PyPI (Recommended — No Rust Required)

Prebuilt `manylinux_2_28` `cp311-abi3` wheels (`x86_64` and `aarch64`) are published as `ologan-sleek` (which pulls in
`sleek-ptx` automatically):

```bash
pip install ologan-sleek              # runtime + CuTe DSL 4.9.0 + sleek-ptx + CLI (zero PyTorch)
pip install "ologan-sleek[remote]"    # + Modal SDK for B200/B300 verification
pip install "ologan-sleek[all]"       # full install (+ Modal SDK)
```

## From GitHub Releases

Tagged releases and rolling `dev` wheels from `main` are also published as GitHub Release assets:

```bash
# Tagged release:
pip install --find-links https://github.com/ologan/sleek/releases/expanded_assets/v0.2.3 ologan-sleek

# Rolling dev wheels from main:
pip install --pre --find-links https://github.com/ologan/sleek/releases/expanded_assets/dev ologan-sleek
```

## From Local Wheels

Build them once (see [Building wheels](../guides/building-wheels.md)); they land in `dist/`. Then:

```bash
pip install --find-links dist ologan-sleek sleek-ptx
pip install --find-links dist "ologan-sleek[remote]"     # adds Modal SDK
pip install --find-links dist "ologan-sleek[all]"        # full install (+ Modal SDK)
```

## Check the Installation

This runs anywhere, with or without a GPU:

```python
import sleek
import sleek_ptx  # noqa: F401  (the PTX checks; CLI is `sleek-ptx`)

print("sleek", sleek.__version__)
print("GPU available:", sleek.cuda.is_available())
```

Or run the CLI health check:

```bash
sleek --version
sleek doctor --no-gpu
```

## Agent Skills

`ologan-sleek` bundles seven Agent Skills (`sleek-quickstart`, `sleek-ptx`, `sleek-kernels`, `sleek-autograd-runtime`, `sleek-perf-profiling`, `sleek-modal-preflight`, and `sleek-adversarial-review`) matching the installed wheel version:

```bash
sleek skills install             # installs into .agents/skills/ (default)
sleek skills install --claude    # installs into .claude/skills/
sleek skills install --all       # installs into both .agents/skills/ and .claude/skills/
sleek skills install --global    # installs into user home (~/.agents/skills/ or ~/.claude/skills/)
```

You can also install them directly from GitHub via `npx skills add ologan/sleek`.

## Building from Source

```bash
git clone https://github.com/ologan/sleek.git && cd sleek
make sync     # uv builds both packages editable with dev tools
make test     # CPU tests (no compiler, no GPU)
```

See `CONTRIBUTING.md` for repository layout and development guidelines.
