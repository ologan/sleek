# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Torch-free external-kernel cross-card port equivalence auditor (``sleek verify-port``).

Compares a reference kernel (``--ref``) and a ported kernel (``--port``) across:
  1. Static CPU PTX / device-ELF comparison: ``sleek-ptx`` fence_lint, pdl_lint, PTX
     fingerprints ``(norm, bag)``, normalized instruction ``bag_diff``, and optional
     ``cuobjdump`` register/stack spill verification.
  2. Live adversarial equivalence execution (CPU NumPy callables or local GPU via
     ``sleek.ptx.NativeKernel`` + ``sleek.Tensor``): deterministic seeded probes spanning
     standard normal, signed zeros (``+0.0`` / ``-0.0``), subnormals / tiny magnitudes
     (``1e-37``, ``1e-20``), wide dynamic range (``1e-4..1e3``), and optional non-finite
     edges (``NaN``, ``+inf``, ``-inf``).
  3. NaN-safe byte-exact SHA-256 output digests, element-wise ``max_abs`` / ``max_rel`` /
     ``max_ulp`` / ``diff_bytes`` / ``mismatch_count`` / worst-diff coordinates, Markdown
     reports, and Schema-3 compatible external port records (``same_bytes_as_ref`` or
     ``within_bound_of_ref``).
"""
from __future__ import annotations

from ._probes import (
    _SUPPORTED_PROBE_DTYPES as _SUPPORTED_PROBE_DTYPES,
    InputSpec,
    OutputDiff,
    _canonical_dtype_name as _canonical_dtype_name,
    _extract_host_array_and_dtype as _extract_host_array_and_dtype,
    _float_bits_to_ordered_int as _float_bits_to_ordered_int,
    _make_probe_array as _make_probe_array,
    _normalize_input_specs as _normalize_input_specs,
    _raw_element_view as _raw_element_view,
    _repeat_pattern as _repeat_pattern,
    _sha256_named_arrays as _sha256_named_arrays,
    _shape_or_dtype_mismatch_diff as _shape_or_dtype_mismatch_diff,
    _to_f64_values as _to_f64_values,
    _ulp_distances as _ulp_distances,
    _validate_tolerances as _validate_tolerances,
    build_adversarial_probes,
    compare_outputs,
)
from ._report import (
    PortVerificationReport,
    _fallback_digest as _fallback_digest,
    _json_sanitize as _json_sanitize,
)
from ._runner import (
    _ARTIFACT_SUFFIXES as _ARTIFACT_SUFFIXES,
    _OUT_PARAM_NAMES as _OUT_PARAM_NAMES,
    _PTX_ENTRY_RE as _PTX_ENTRY_RE,
    _PTX_PARAM_RE as _PTX_PARAM_RE,
    _build_native_kernel_callable as _build_native_kernel_callable,
    _inspect_static_side as _inspect_static_side,
    _invoke_kernel_callable as _invoke_kernel_callable,
    _load_python_callable as _load_python_callable,
    _parse_dim3 as _parse_dim3,
    _parse_ptx_entry_signature as _parse_ptx_entry_signature,
    _parse_python_spec as _parse_python_spec,
    _parse_shape_specs as _parse_shape_specs,
    add_verify_port_subparser,
    build_backend_kernel_callable,
    build_cross_card_execution_plan,
    cmd_verify_port,
    compare_static_artifacts,
    verify_port_cross_card,
    verify_port_kernels,
)
from ._spec import KernelArgSpec, PortKernelSpec, load_kernel_spec, parse_kernel_spec_dict

__all__ = [
    "InputSpec",
    "KernelArgSpec",
    "OutputDiff",
    "PortKernelSpec",
    "PortVerificationReport",
    "add_verify_port_subparser",
    "build_adversarial_probes",
    "build_backend_kernel_callable",
    "build_cross_card_execution_plan",
    "cmd_verify_port",
    "compare_outputs",
    "compare_static_artifacts",
    "load_kernel_spec",
    "parse_kernel_spec_dict",
    "verify_port_cross_card",
    "verify_port_kernels",
]
