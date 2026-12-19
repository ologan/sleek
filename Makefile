# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
# Common tasks. Everything runs through uv; the native module needs a Rust toolchain (rust-toolchain.toml).
UV ?= uv
PYTEST ?= $(UV) run --no-sync pytest -q

.PHONY: sync sync-compile test check test-gpu lint fmt docs wheels test-wheels

sync:            ## the development environment: both packages, editable, with the dev tools
	$(UV) sync --all-packages --group dev

sync-compile:    ## the same, with the CuTe DSL (the 'compile' extra) for tests that compile kernels
	$(UV) sync --all-packages --group dev --extra compile

test: sync       ## CPU tests: no compiler, no GPU
	$(PYTEST) -n auto -m "not gpu and not compile"

check: sync-compile  ## compile kernels with CuTe DSL on the CPU and compare fingerprints with the records
	$(PYTEST) -n auto -m "compile and not gpu"

test-gpu: sync-compile  ## tests that need an NVIDIA GPU (some compile small kernels with the CuTe DSL)
	$(PYTEST) -m gpu

lint: sync
	$(UV) run --no-sync ruff check .
	cargo fmt --all --check
	cargo clippy --workspace --all-targets -- -D warnings

fmt: sync
	$(UV) run --no-sync ruff check --fix .
	cargo fmt --all

docs:            ## the documentation site, warnings as errors
	$(UV) run --all-packages --group docs mkdocs build --strict

wheels:          ## manylinux wheels in a container (docker or podman): see scripts/build-wheels.sh
	scripts/build-wheels.sh

test-wheels:     ## install the wheels in clean environments for Python 3.11 to 3.14 and run the CPU tests
	scripts/test-wheels.sh
