#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
#
# Install the wheels of dist/ into clean environments of CPython 3.11 to 3.14 inside the manylinux_2_28 container
# (glibc 2.28) and run the CPU tests + CLI checks against the installed packages, not the source tree.
#
#   scripts/test-wheels.sh        Settings as in build-wheels.sh: CONTAINER, CONTAINER_OPTS, ARCH, OUT, PYTHONS.
set -euo pipefail
cd "$(dirname "$0")/.."
ARCH=${ARCH:-x86_64}
OUT=${OUT:-dist}
PYTHONS=${PYTHONS:-"cp311-cp311 cp312-cp312 cp313-cp313 cp314-cp314"}
TEST_JOBS=${TEST_JOBS:-8}
PULL_POLICY=${PULL_POLICY:-missing}
CONTAINER=${CONTAINER:-$(command -v docker || command -v podman || true)}
[ -n "$CONTAINER" ] || { echo "test-wheels.sh: neither docker nor podman found" >&2; exit 2; }
PY_HOST=${PY_HOST:-$(command -v python3)}
"$PY_HOST" scripts/build_wheel_index.py --audit-dist "$OUT"
EXTRA_ENV=()
if [ "$ARCH" = "aarch64" ] && [ "$(uname -m)" != "aarch64" ]; then
    # Avoid QEMU user-mode SVE bugs in OpenBLAS inside emulated aarch64 containers.
    EXTRA_ENV+=(-e OPENBLAS_CORETYPE=ARMV8 -e OPENBLAS_NUM_THREADS=1)
fi
# shellcheck disable=SC2086
"$CONTAINER" ${CONTAINER_OPTS:-} run --rm --pull="$PULL_POLICY" --platform "linux/$ARCH" -v "$PWD:/io:ro,z" \
    -e PYTHONDONTWRITEBYTECODE=1 -e OUT="$OUT" -e PYTHONS="$PYTHONS" -e TEST_JOBS="$TEST_JOBS" "${EXTRA_ENV[@]}" \
    "quay.io/pypa/manylinux_2_28_$ARCH" bash -euo pipefail -c '
for py in $PYTHONS; do
    /opt/python/$py/bin/python -m venv /tmp/$py
    /tmp/$py/bin/python -m pip install -q pytest pytest-xdist numpy
    /tmp/$py/bin/python -m pip install -q --no-index --find-links "/io/$OUT" ologan-sleek sleek-ptx
    export SLEEK_DSL_BLOCK=torch
    /tmp/$py/bin/sleek --version >/dev/null
    /tmp/$py/bin/sleek doctor --no-gpu >/dev/null
    /tmp/$py/bin/sleek explain bf16_gemm --target sm_100f >/dev/null
    /tmp/$py/bin/sleek skills list >/dev/null
    /tmp/$py/bin/sleek skills install --dest "/tmp/skills-$py" >/dev/null
    test -f "/tmp/skills-$py/sleek-kernels/SKILL.md"
    test -f "/tmp/skills-$py/sleek-autograd-runtime/SKILL.md"
    /tmp/$py/bin/sleek-ptx --version >/dev/null
    /tmp/$py/bin/sleek-ptx --help >/dev/null
    cd /tmp && /tmp/$py/bin/python -m pytest -q -n "$TEST_JOBS" -p no:cacheprovider -m "not gpu and not compile" \
        /io/tests /io/packages/sleek-ptx/tests | tail -1 | sed "s/^/$py: /"
done
'
