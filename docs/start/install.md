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
| compile kernels on CPU (`sleek build`, `.so` bundles) | the `compile` extra (`nvidia-cutlass-dsl[cu13]==4.9.0`, `apache-tvm-ffi==0.1.14.post1`) |
| run pre-compiled `.so` bundles on Modal (`B200` / `B300` / `H100`) | the `remote` extra (`modal>=1.0,<2`) and `modal setup` |

Sleek targets NVIDIA Blackwell: workstation cards (`sm_120a`), B200 (`sm_100f` / `sm_100a`), and B300 (`sm_100f`
portable or native `sm_103f`). `sleek-ptx` reads PTX from any NVIDIA architecture.

## From PyPI (Recommended — No Rust Required)

Prebuilt `manylinux_2_28` `cp311-abi3` wheels (`x86_64` and `aarch64`) are published as `ologan-sleek` (which pulls in
`sleek-ptx` automatically):

```bash
pip install ologan-sleek              # base runtime + sleek-ptx + CLI (zero PyTorch)
pip install "ologan-sleek[compile]"   # + CuTe DSL compiler (CPU AOT compilation)
pip install "ologan-sleek[all]"       # + CuTe DSL + Modal SDK
```

## From the GitHub Wheel Index (Rolling `dev` Wheels)

Tagged releases and rolling `dev` wheels from `main` are also published via GitHub Releases and indexed on a PEP 503
Simple Repository at `https://ologan.github.io/sleek/simple/`:

```bash
# Latest tagged release (or add --pre for rolling dev wheels from main):
pip install --extra-index-url https://ologan.github.io/sleek/simple/ ologan-sleek
pip install --pre --extra-index-url https://ologan.github.io/sleek/simple/ ologan-sleek          # rolling dev wheels
pip install --pre --extra-index-url https://ologan.github.io/sleek/simple/ "ologan-sleek[all]"   # + CuTe DSL + Modal SDK

# Equivalent with uv:
uv pip install --prerelease=allow --extra-index-url https://ologan.github.io/sleek/simple/ "ologan-sleek[all]"
```

You can also install directly from any GitHub Release asset page without using the index:

```bash
pip install --find-links https://github.com/ologan/sleek/releases/expanded_assets/v0.1.0 ologan-sleek
```

## From Local Wheels

Build them once (see [Building wheels](../guides/building-wheels.md)); they land in `dist/`. Then:

```bash
pip install --no-index --find-links dist ologan-sleek sleek-ptx
pip install --find-links dist "ologan-sleek[compile]"    # adds CuTe DSL compiler
pip install --find-links dist "ologan-sleek[all]"        # adds CuTe DSL compiler + Modal SDK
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
sleek doctor --no-gpu
```

## Building from Source

```bash
git clone https://github.com/ologan/sleek.git && cd sleek
make sync     # uv builds both packages editable with dev tools
make test     # CPU tests (no compiler, no GPU)
```

See `CONTRIBUTING.md` for repository layout and development guidelines.
