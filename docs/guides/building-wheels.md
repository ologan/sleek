# Building wheels

The release wheels are built inside the `manylinux_2_28` container of the Python Packaging Authority, so that they
install on any Linux with glibc 2.28 or later. One build gives three files:

| file | what it is |
|---|---|
| `ologan_sleek-VERSION-cp311-abi3-manylinux_2_28_ARCH.whl` | the runtime and its native module, for every CPython from 3.11 (the stable ABI) |
| `ologan_sleek-VERSION.tar.gz` | the source distribution |
| `sleek_ptx-VERSION-py3-none-any.whl` | the PTX checks, pure Python |

The native module is Rust (PyO3, built with maturin). It loads the NVIDIA driver when it first needs it, so the
build needs neither a GPU nor a CUDA toolkit.

## On your machine

You need docker or podman. Then:

```
make wheels                      # x86_64, into dist/
ARCH=aarch64 make wheels         # 64-bit Arm, into dist/ as well
make test-wheels                 # install them in clean environments and run the CPU tests
```

`make wheels` runs `scripts/build-wheels.sh`. Inside the container it installs the Rust toolchain that
`rust-toolchain.toml` names and maturin, builds the abi3 wheel against CPython 3.11, the source distribution and the
pure-Python wheel, and lists `dist/`.

`make test-wheels` runs `scripts/test-wheels.sh`. For each of CPython 3.11, 3.12, 3.13 and 3.14 it makes an empty
environment in the same container, installs the two wheels from `dist/` (and nothing else from the tree), and runs
the CPU tests against the installed packages. Each Python prints one line of pytest's summary.

### Settings

Both scripts read these environment variables:

| variable | default | meaning |
|---|---|---|
| `ARCH` | `x86_64` | `x86_64` or `aarch64` |
| `OUT` | `dist` | where the wheels go (and where the tests look for them) |
| `CONTAINER` | the first of `docker`, `podman` found | the container tool |
| `CONTAINER_OPTS` | empty | extra global options of that tool, for example another storage location |
| `PYTHONS` | `cp311-cp311 cp312-cp312 cp313-cp313 cp314-cp314` | the interpreters `test-wheels.sh` tries |

Three more, for `build-wheels.sh` only, save downloads on repeated builds:

| variable | meaning |
|---|---|
| `RUST_TOOLCHAIN` | a host toolchain directory (one with `bin/cargo`) to mount instead of installing one; it must run inside the container, so it must be for the container's architecture |
| `MATURIN_BIN` | a static maturin executable to mount instead of installing maturin (same condition) |
| `CARGO_CACHE` | a host directory kept between builds for downloaded crates (default `target/cargo-home-$ARCH`) |

## Arm wheels on an x86_64 machine

`ARCH=aarch64` runs the Arm container. On an x86_64 host that needs user-mode emulation: QEMU registered with the
kernel's `binfmt_misc` (on most distributions, the `qemu-user-static` package). Check with

```
ls /proc/sys/fs/binfmt_misc/ | grep aarch64
```

Everything then works as on an Arm machine, only slower: the Rust compiler runs emulated. Build the two
architectures into separate folders if you want to test them separately
(`ARCH=aarch64 OUT=dist/aarch64 make wheels`, then `ARCH=aarch64 OUT=dist/aarch64 make test-wheels`), and leave
`RUST_TOOLCHAIN` and `MATURIN_BIN` unset unless they are Arm binaries.

The emulated tests check the wheel, its imports and the host code. They cannot check a GPU: run the GPU tests
(`make test-gpu`) on an Arm machine with an NVIDIA GPU.

## In continuous integration

`.github/workflows/wheels.yml` runs on version tags (`v*`), pushes to `main` (rolling `dev` pre-release wheels stamped
via `scripts/stamp_dev_version.py`), and manual `workflow_dispatch`. It stages bundled `_dsl_data/` via
`scripts/stage_dsl_data.py stage`, builds the `abi3` wheel for each architecture on a native runner (`ubuntu-latest` and
`ubuntu-24.04-arm`), builds the `sdist` and `sleek-ptx` pure wheel, audits and installs them through a local PEP 503
index on CPython 3.11 and 3.14 (`verify-wheels`), and publishes all verified assets plus `SHA256SUMS.txt` to GitHub
Releases.

`.github/workflows/pages.yml` then regenerates the PEP 503 Simple Repository index at `/simple/` (via
`scripts/build_wheel_index.py`) alongside the MkDocs site at `/` and deploys both to GitHub Pages.
