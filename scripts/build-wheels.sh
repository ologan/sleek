#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
#
# Build the release wheels inside the manylinux_2_28 container, so that they run on any Linux with glibc 2.28 or later:
#   ologan-sleek  one abi3 wheel (CPython 3.11 and later) for the architecture (bundling _dsl_data), and a source distribution
#   sleek-ptx  one pure-Python wheel and a source distribution
#
#   scripts/build-wheels.sh                 x86_64, into dist/
#   ARCH=aarch64 scripts/build-wheels.sh    the same for 64-bit Arm (emulated unless the host is Arm)
set -euo pipefail
cd "$(dirname "$0")/.."
ARCH=${ARCH:-x86_64}
OUT=${OUT:-dist}
PULL_POLICY=${PULL_POLICY:-missing}
CONTAINER=${CONTAINER:-$(command -v docker || command -v podman || true)}
[ -n "$CONTAINER" ] || { echo "build-wheels.sh: neither docker nor podman found" >&2; exit 2; }
IMAGE=quay.io/pypa/manylinux_2_28_$ARCH
CARGO_CACHE=${CARGO_CACHE:-target/cargo-home-$ARCH}
mkdir -p "$OUT" "$CARGO_CACHE"

# Stage clean bundled _dsl_data (catalog + locks + Schema-3 baselines) before container build
PY_HOST=${PY_HOST:-$(command -v python3)}
"$PY_HOST" scripts/stage_dsl_data.py stage --root "$PWD"
trap '"$PY_HOST" scripts/stage_dsl_data.py clean --root "$PWD"' EXIT

mounts=(-v "$PWD:/io:z" -v "$(realpath "$CARGO_CACHE"):/cargo:z")
[ -n "${RUST_TOOLCHAIN:-}" ] && mounts+=(-v "$(realpath "$RUST_TOOLCHAIN"):/opt/rust:ro")
[ -n "${MATURIN_BIN:-}" ] && mounts+=(-v "$(realpath "$MATURIN_BIN"):/opt/maturin:ro")
# shellcheck disable=SC2086
"$CONTAINER" ${CONTAINER_OPTS:-} run --rm --pull="$PULL_POLICY" --platform "linux/$ARCH" "${mounts[@]}" -e OUT="$OUT" -e CARGO_HOME=/cargo \
    "$IMAGE" bash -euo pipefail -c '
cd /io
if [ -x /opt/rust/bin/cargo ]; then
    export PATH=/opt/rust/bin:$PATH
else
    channel=$(sed -n "s/^channel = \"\(.*\)\"/\1/p" rust-toolchain.toml)
    curl -sSf https://sh.rustup.rs | sh -s -- -y -q --profile minimal --default-toolchain "$channel"
    export PATH=$CARGO_HOME/bin:$PATH
fi
if [ -x /opt/maturin ]; then MATURIN=/opt/maturin; else
    /opt/python/cp312-cp312/bin/python -m pip install -q "maturin>=1.16,<2"; MATURIN=/opt/python/cp312-cp312/bin/maturin; fi
export CARGO_TARGET_DIR=/io/target/manylinux-$(uname -m)
$MATURIN build --release --compatibility manylinux_2_28 --interpreter /opt/python/cp311-cp311/bin/python --out "$OUT"
$MATURIN sdist --out "$OUT"
/opt/python/cp312-cp312/bin/python -m pip install -q build
/opt/python/cp312-cp312/bin/python -m build --sdist --wheel --outdir "$OUT" packages/sleek-ptx
ls -l "$OUT"
'
