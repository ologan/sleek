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
PARALLEL_PYTHONS=${PARALLEL_PYTHONS:-1}
WHEEL_CACHE_DIR=${WHEEL_CACHE_DIR:-}
PULL_POLICY=${PULL_POLICY:-missing}
CONTAINER=${CONTAINER:-$(command -v docker || command -v podman || true)}
[ -n "$CONTAINER" ] || { echo "test-wheels.sh: neither docker nor podman found" >&2; exit 2; }
PY_HOST=${PY_HOST:-$(command -v python3)}
"$PY_HOST" scripts/build_wheel_index.py --audit-dist "$OUT"
if [ "${SKIP_PYPI_YANK_CHECK:-0}" != "1" ] && command -v uv >/dev/null 2>&1; then
    _uv_tmp="$(mktemp -d)"
    _sleek_whl=""
    for _w in "$OUT"/ologan_sleek-*"_${ARCH}.whl" "$OUT"/ologan_sleek-*.whl; do
        [ -f "$_w" ] && { _sleek_whl="$_w"; break; }
    done
    _ptx_whl=""
    for _w in "$OUT"/sleek_ptx-*.whl; do
        [ -f "$_w" ] && { _ptx_whl="$_w"; break; }
    done
    if [ -n "$_sleek_whl" ] && [ -n "$_ptx_whl" ]; then
        _uv_plat=()
        if [ "$ARCH" != "$(uname -m)" ]; then
            _uv_plat=(--python-platform "${ARCH}-unknown-linux-gnu")
        fi
        uv venv -q --python 3.12 "$_uv_tmp/v" \
            && uv pip install --python "$_uv_tmp/v/bin/python" ${_uv_plat[@]+"${_uv_plat[@]}"} --dry-run --no-progress "$_sleek_whl" "$_ptx_whl" >/dev/null \
            || { rm -rf "$_uv_tmp"; echo "test-wheels.sh: uv PyPI dependency resolution / yank check FAILED for $_sleek_whl" >&2; exit 1; }
        echo "test-wheels.sh: uv PyPI dependency resolution & yank check PASS (arch=$ARCH)"
    fi
    rm -rf "$_uv_tmp"
fi
EXTRA_ENV=(-e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=1)
if [ "$ARCH" = "aarch64" ] && [ "$(uname -m)" != "aarch64" ]; then
    # Avoid QEMU user-mode SVE bugs in OpenBLAS inside emulated aarch64 containers.
    EXTRA_ENV+=(-e OPENBLAS_CORETYPE=ARMV8 -e OPENBLAS_NUM_THREADS=1)
fi
CACHE_MOUNT=()
if [ -n "$WHEEL_CACHE_DIR" ]; then
    mkdir -p "$WHEEL_CACHE_DIR"
    CACHE_MOUNT+=(-v "$WHEEL_CACHE_DIR:/tmp/pip-cache:z")
fi
# shellcheck disable=SC2086
"$CONTAINER" ${CONTAINER_OPTS:-} run --rm --pull="$PULL_POLICY" --platform "linux/$ARCH" \
    -v "$PWD:/io:ro,z" "${CACHE_MOUNT[@]}" \
    -e PYTHONDONTWRITEBYTECODE=1 -e OUT="$OUT" -e PYTHONS="$PYTHONS" \
    -e TEST_JOBS="$TEST_JOBS" -e PARALLEL_PYTHONS="$PARALLEL_PYTHONS" "${EXTRA_ENV[@]}" \
    "quay.io/pypa/manylinux_2_28_$ARCH" bash -euo pipefail -c '
export PIP_CACHE_DIR=/tmp/pip-cache
mkdir -p "$PIP_CACHE_DIR"

run_one_python() {
    local py="$1"
    local jobs="$2"
    local log="/tmp/test-$py.log"
    {
        /opt/python/$py/bin/python -m venv "/tmp/$py"
        "/tmp/$py/bin/python" -m pip install -q --cache-dir "$PIP_CACHE_DIR" pytest pytest-xdist numpy "nvidia-cutlass-dsl[cu13]==4.9.0" "apache-tvm-ffi>=0.1.16,<0.2"
        "/tmp/$py/bin/python" -m pip install -q --no-index --find-links "/io/$OUT" ologan-sleek sleek-ptx
        export SLEEK_DSL_BLOCK=torch
        "/tmp/$py/bin/sleek" --version >/dev/null
        "/tmp/$py/bin/sleek" doctor --no-gpu >/dev/null
        "/tmp/$py/bin/sleek" explain bf16_gemm --target sm_100f >/dev/null
        "/tmp/$py/bin/sleek" skills list >/dev/null
        "/tmp/$py/bin/sleek" skills install --dest "/tmp/skills-$py" >/dev/null
        for sk in sleek-quickstart sleek-ptx sleek-kernels sleek-autograd-runtime sleek-perf-profiling sleek-modal-preflight sleek-adversarial-review; do
            test -f "/tmp/skills-$py/$sk/SKILL.md"
        done
        "/tmp/$py/bin/sleek-ptx" --version >/dev/null
        "/tmp/$py/bin/sleek-ptx" --help >/dev/null
        if [ "$jobs" -gt 1 ]; then
            cd /tmp && "/tmp/$py/bin/python" -m pytest -q -n "$jobs" -p no:cacheprovider -m "not gpu and not compile" \
                /io/tests /io/packages/sleek-ptx/tests | tail -1 | sed "s/^/$py: /"
        else
            cd /tmp && "/tmp/$py/bin/python" -m pytest -q -p no:cacheprovider -m "not gpu and not compile" \
                /io/tests /io/packages/sleek-ptx/tests | tail -1 | sed "s/^/$py: /"
        fi
    } >"$log" 2>&1
}

read -r -a PY_ARR <<< "$PYTHONS"
N_PY=${#PY_ARR[@]}
if [ "$PARALLEL_PYTHONS" = "1" ] && [ "$N_PY" -gt 1 ] && [ "$TEST_JOBS" -gt 1 ]; then
    MAX_PAR=$(( N_PY < TEST_JOBS ? N_PY : TEST_JOBS ))
    BASE_JOBS=$(( TEST_JOBS / MAX_PAR ))
    REM_JOBS=$(( TEST_JOBS % MAX_PAR ))
    BATCH_PIDS=()
    IDX=0
    FAIL=0
    for py in "${PY_ARR[@]}"; do
        J=$BASE_JOBS
        if [ $(( IDX % MAX_PAR )) -lt "$REM_JOBS" ]; then
            J=$(( J + 1 ))
        fi
        run_one_python "$py" "$J" &
        BATCH_PIDS+=("$py:$!")
        IDX=$(( IDX + 1 ))
        if [ "${#BATCH_PIDS[@]}" -ge "$MAX_PAR" ]; then
            for entry in "${BATCH_PIDS[@]}"; do
                epy="${entry%%:*}"
                epid="${entry##*:}"
                wait "$epid" || FAIL=1
                cat "/tmp/test-$epy.log"
            done
            BATCH_PIDS=()
        fi
    done
    for entry in "${BATCH_PIDS[@]}"; do
        epy="${entry%%:*}"
        epid="${entry##*:}"
        wait "$epid" || FAIL=1
        cat "/tmp/test-$epy.log"
    done
    exit "$FAIL"
else
    FAIL=0
    for py in "${PY_ARR[@]}"; do
        run_one_python "$py" "$TEST_JOBS" || FAIL=1
        cat "/tmp/test-$py.log"
    done
    exit "$FAIL"
fi
'
