# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Kernel compilation/execution runners, static PTX diffing, and CLI dispatch for ``sleek verify-port``."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import inspect
import json
import math
import re
import subprocess
import sys
import tempfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from ..._dtype import by_name as _dtype_by_name
from ._probes import (
    InputSpec,
    _canonical_dtype_name,
    _extract_host_array_and_dtype,
    _normalize_input_specs,
    _shape_or_dtype_mismatch_diff,
    _validate_tolerances,
    build_adversarial_probes,
    compare_outputs,
)
from ._report import PortVerificationReport, _json_sanitize
from ._spec import PortKernelSpec, load_kernel_spec

_ARTIFACT_SUFFIXES = frozenset({".ptx", ".cubin", ".o", ".so", ".fatbin"})
_OUT_PARAM_NAMES = frozenset({
    "out", "dst", "y", "o", "c", "res", "result", "out_ptr", "dst_ptr", "y_ptr", "o_ptr",
})
_PTX_ENTRY_RE = re.compile(
    r"\.entry\s+([A-Za-z_$][\w$]*)\s*\(([^)]*)\)",
    flags=re.S,
)
_PTX_PARAM_RE = re.compile(
    r"\.param"
    r"(?:\s+\.align\s+\d+)*"
    r"\s+\.(u8|u16|u32|u64|s8|s16|s32|s64|b8|b16|b32|b64|b128|f16|bf16|f32|f64|pred)"
    r"(?:\s+(?:\.ptr|\.global|\.shared|\.const|\.local|\.align\s+\d+))*"
    r"\s+([A-Za-z_$][\w$]*)"
)


def _invoke_kernel_callable(fn: Callable[..., Any], inputs: dict[str, np.ndarray], ordered_names: list[str]) -> Any:
    """Invoke a user callable flexibly via kwargs, positional args, or a single inputs dict."""
    sig = inspect.signature(fn)
    params = list(sig.parameters.values())
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params)
    if has_var_kw:
        return fn(**inputs)
    kw_names = {
        p.name for p in params if p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    }
    if set(ordered_names).issubset(kw_names):
        return fn(**inputs)
    pos_args = [inputs[n] for n in ordered_names]
    if len(params) == 1 and len(pos_args) > 1 and params[0].kind != inspect.Parameter.VAR_POSITIONAL:
        return fn(dict(inputs))
    return fn(*pos_args)


def verify_port_kernels(
    ref_fn: Callable[..., Any],
    port_fn: Callable[..., Any],
    *,
    input_specs: Sequence[InputSpec | Mapping[str, Any] | tuple[Any, ...]] | Mapping[str, Any],
    probe_suite: str = "adversarial",
    seed: int = 0,
    include_nonfinite: bool = False,
    atol: float = 0.0,
    rtol: float = 0.0,
    max_ulp: int | None = None,
    label_ref: str = "ref",
    label_port: str = "port",
    metadata: dict[str, Any] | None = None,
    static_diff: dict[str, Any] | None = None,
    output_dtypes: Mapping[str, str] | None = None,
) -> PortVerificationReport:
    """Audit equivalence between ``ref_fn`` and ``port_fn`` over deterministic adversarial probes.

    Returns a ``PortVerificationReport`` with byte-exact SHA-256 digests, NaN-safe mismatch detection,
    element-wise ``max_abs`` / ``max_rel`` / ``max_ulp`` / ``diff_bytes`` / worst-diff coordinates,
    Markdown rendering, and Schema-3 compatible external port record generation.
    """
    atol, rtol, max_ulp = _validate_tolerances(atol, rtol, max_ulp)
    norm_specs = _normalize_input_specs(input_specs)
    ordered_names = [s.name for s in norm_specs]
    single_in_dtype = norm_specs[0].dtype if len({s.dtype for s in norm_specs}) == 1 and norm_specs else None

    probes = build_adversarial_probes(
        norm_specs,
        seed=seed,
        probe_suite=probe_suite,
        include_nonfinite=include_nonfinite,
    )

    probe_results: list[dict[str, Any]] = []
    overall_passed = True
    overall_bytes_equal = True
    overall_max_abs = 0.0
    overall_max_rel = 0.0
    overall_max_ulp = 0
    overall_diff_bytes = 0
    overall_mismatches = 0
    overall_nan_mismatches = 0
    worst_coord: tuple[int, ...] | None = None
    worst_probe: str | None = None
    worst_output: str | None = None
    worst_rank: tuple[int, float, int] = (-1, -1.0, -1)
    matched_nonfinite_by_output: dict[str, int] = {}

    out_dt_map = dict(output_dtypes or {})

    def _hint(out_key: str, val: Any) -> str | None:
        if out_key in out_dt_map:
            return _canonical_dtype_name(out_dt_map[out_key])
        if single_in_dtype == "bfloat16" and isinstance(val, np.ndarray) and val.dtype == np.uint16:
            return "bfloat16"
        return None

    for probe in probes:
        # Copy inputs per side so in-place mutations in ref_fn cannot corrupt port_fn
        ref_in = {k: v.copy() for k, v in probe["inputs"].items()}
        port_in = {k: v.copy() for k, v in probe["inputs"].items()}

        ref_raw = _invoke_kernel_callable(ref_fn, ref_in, ordered_names)
        port_raw = _invoke_kernel_callable(port_fn, port_in, ordered_names)

        if isinstance(ref_raw, Mapping):
            ref_outs = {str(k): _extract_host_array_and_dtype(v, hint_dtype=_hint(str(k), v)) for k, v in ref_raw.items()}
        elif isinstance(ref_raw, (tuple, list)):
            ref_outs = {f"out{i}": _extract_host_array_and_dtype(v, hint_dtype=_hint(f"out{i}", v)) for i, v in enumerate(ref_raw)}
        else:
            ref_outs = {"out": _extract_host_array_and_dtype(ref_raw, hint_dtype=_hint("out", ref_raw))}

        if isinstance(port_raw, Mapping):
            port_outs = {str(k): _extract_host_array_and_dtype(v, hint_dtype=_hint(str(k), v)) for k, v in port_raw.items()}
        elif isinstance(port_raw, (tuple, list)):
            port_outs = {f"out{i}": _extract_host_array_and_dtype(v, hint_dtype=_hint(f"out{i}", v)) for i, v in enumerate(port_raw)}
        else:
            port_outs = {"out": _extract_host_array_and_dtype(port_raw, hint_dtype=_hint("out", port_raw))}

        if set(ref_outs.keys()) != set(port_outs.keys()):
            raise ValueError(
                f"output key mismatch on probe {probe['name']!r}: "
                f"ref returned {sorted(ref_outs)}, port returned {sorted(port_outs)}"
            )

        out_diffs: dict[str, dict[str, Any]] = {}
        probe_passed = True
        probe_bytes_equal = True
        probe_max_abs = 0.0
        probe_max_rel = 0.0
        probe_max_ulp = 0

        for out_name in sorted(ref_outs):
            r_arr, r_dt = ref_outs[out_name]
            p_arr, p_dt = port_outs[out_name]
            if r_dt != p_dt:
                od = _shape_or_dtype_mismatch_diff(
                    name=out_name,
                    ref_arr=r_arr,
                    ref_dt=r_dt,
                    port_arr=p_arr,
                )
            else:
                od = compare_outputs(
                    r_arr,
                    p_arr,
                    name=out_name,
                    dtype=r_dt,
                    atol=atol,
                    rtol=rtol,
                    max_ulp=max_ulp,
                )
            out_diffs[out_name] = od.to_dict()
            probe_passed &= od.passed
            probe_bytes_equal &= od.bytes_equal
            probe_max_abs = max(probe_max_abs, od.max_abs)
            probe_max_rel = max(probe_max_rel, od.max_rel)
            probe_max_ulp = max(probe_max_ulp, od.max_ulp)
            overall_diff_bytes += od.diff_bytes
            overall_mismatches += od.mismatch_count
            overall_nan_mismatches += od.nan_mismatch_count
            matched_nonfinite_by_output[out_name] = matched_nonfinite_by_output.get(out_name, 0) + od.matched_nonfinite

            if od.worst_coord is not None:
                rank = (
                    1 if (od.nan_mismatch_count > 0 or od.inf_mismatch_count > 0) else 0,
                    od.max_abs if not math.isnan(od.max_abs) else float("inf"),
                    od.diff_bytes,
                )
                if rank > worst_rank:
                    worst_rank = rank
                    worst_coord = od.worst_coord
                    worst_probe = probe["name"]
                    worst_output = out_name

        overall_passed &= probe_passed
        overall_bytes_equal &= probe_bytes_equal
        overall_max_abs = max(overall_max_abs, probe_max_abs)
        overall_max_rel = max(overall_max_rel, probe_max_rel)
        overall_max_ulp = max(overall_max_ulp, probe_max_ulp)

        probe_results.append({
            "name": probe["name"],
            "seed": probe["seed"],
            "shapes": probe["shapes"],
            "dtypes": probe["dtypes"],
            "input_digest": probe["input_digest"],
            "passed": probe_passed,
            "bytes_equal": probe_bytes_equal,
            "max_abs": probe_max_abs,
            "max_rel": probe_max_rel,
            "max_ulp": probe_max_ulp,
            "outputs": out_diffs,
        })

    if overall_passed and overall_bytes_equal:
        classification = "bit_exact"
    elif overall_passed:
        classification = "within_bound"
    else:
        classification = "mismatch"

    return PortVerificationReport(
        passed=overall_passed,
        classification=classification,
        label_ref=str(label_ref),
        label_port=str(label_port),
        mode="live",
        probe_suite=str(probe_suite),
        atol=float(atol),
        rtol=float(rtol),
        max_ulp_bound=max_ulp,
        max_abs=overall_max_abs,
        max_rel=overall_max_rel,
        max_ulp=overall_max_ulp,
        diff_bytes=overall_diff_bytes,
        mismatch_count=overall_mismatches,
        nan_mismatch_count=overall_nan_mismatches,
        worst_coord=worst_coord,
        worst_probe=worst_probe,
        worst_output=worst_output,
        matched_nonfinite_by_output=matched_nonfinite_by_output,
        probes=probe_results,
        static_diff=static_diff,
        metadata=dict(metadata or {}),
    )


# --------------------------------------------------------------------------- Static PTX / Binary Inspection


def _inspect_static_side(
    path: Path,
    *,
    max_stack: int = 0,
    pdl_entry_wait: bool = False,
    pdl_expected: bool = False,
    anti_hack: bool = False,
    strict: bool = False,
    severity_mode: str = "ci",
) -> tuple[dict[str, Any], str]:
    from sleek_ptx import (
        diagnostics as ptx_diagnostics,
        extract_ptx,
        fingerprint_text,
        is_binary_object,
        lint_text,
        pdl_lint_text,
        verdict as ptx_verdict,
    )
    from sleek_ptx.sass_stats import inspect_object

    is_bin = is_binary_object(path)
    ptx_text = ""
    max_reg: int | None = None
    max_stk: int | None = None
    errors: list[dict[str, Any]] = []

    if is_bin:
        sass_rep = inspect_object(path, with_sass=False)
        max_reg = int(sass_rep["max_reg"])
        max_stk = int(sass_rep["max_stack"])
        if max_stack >= 0 and max_stk > max_stack:
            errors.append({
                "rule_id": "SLK-SPILL-001",
                "severity": "error",
                "message": f"STACK={max_stk} B > max_stack={max_stack} B",
            })
        ptx_text = extract_ptx(path)
    else:
        ptx_text = path.read_text(encoding="utf-8", errors="replace")

    ptx_target = ""
    m_tgt = re.search(r"^\s*\.target\s+(sm_[0-9]+[a-z]?)", ptx_text, flags=re.MULTILINE)
    if m_tgt:
        ptx_target = m_tgt.group(1)

    fence_v = "not_checked"
    pdl_v = "inactive"
    norm: str | None = None
    bag: str | None = None
    diags: list[dict[str, Any]] = []

    if ptx_text.strip():
        reps = lint_text(ptx_text)
        diags = ptx_diagnostics(
            reps,
            require_pdl_entry_wait=pdl_entry_wait,
            strict=strict,
            source_file=str(path),
            include_pdl_active=True,
            severity_mode=severity_mode,
            pdl_expected=pdl_expected,
            anti_hack=anti_hack,
        )
        fence_v = ptx_verdict(
            reps,
            require_pdl_entry_wait=pdl_entry_wait,
            strict=strict,
            include_pdl_active=True,
            severity_mode=severity_mode,
            pdl_expected=pdl_expected,
            anti_hack=anti_hack,
        )
        pdl_rep = pdl_lint_text(ptx_text)
        pdl_v = str(pdl_rep["verdict"])
        if pdl_v == "fail":
            fence_v = "fail"
        if pdl_entry_wait and not reps:
            err_d = {
                "rule_id": "SLK-PDL-001",
                "severity": "error",
                "message": "no PTX functions found to verify --pdl-entry-wait contract",
            }
            diags.append(err_d)
            fence_v = "fail"
            pdl_v = "fail"
        if pdl_expected and not reps:
            err_d = {
                "rule_id": "SLK-ISA-001",
                "severity": "error",
                "message": "no PTX functions found to verify --pdl-expected contract",
            }
            diags.append(err_d)
            fence_v = "fail"
        _, norm, bag = fingerprint_text(ptx_text)
        errors.extend(d for d in diags if d["severity"] == "error")
    elif pdl_entry_wait:
        err_d = {
            "rule_id": "SLK-PDL-001",
            "severity": "error",
            "message": "no embedded PTX found to verify --pdl-entry-wait contract",
        }
        diags.append(err_d)
        errors.append(err_d)
        fence_v = "fail"
        pdl_v = "fail"
    elif pdl_expected:
        err_d = {
            "rule_id": "SLK-ISA-001",
            "severity": "error",
            "message": "no embedded PTX found to verify --pdl-expected contract",
        }
        diags.append(err_d)
        errors.append(err_d)
        fence_v = "fail"

    advice_count = sum(1 for d in diags if d.get("severity") != "error")
    side = {
        "path": str(path),
        "kind": "binary" if is_bin else "ptx",
        "target": ptx_target,
        "ptx_extracted": bool(ptx_text.strip()),
        "fence_lint": fence_v,
        "pdl_lint": pdl_v,
        "max_reg": max_reg,
        "max_stack": max_stk,
        "norm": norm,
        "bag": bag,
        "diagnostics": diags,
        "error_count": len(errors),
        "advice_count": advice_count,
        "ok": len(errors) == 0,
    }
    return side, ptx_text


def compare_static_artifacts(
    ref_path: str | Path,
    port_path: str | Path,
    *,
    max_stack: int = 0,
    pdl_entry_wait: bool = False,
    pdl_expected: bool = False,
    anti_hack: bool = False,
    strict: bool = False,
    severity_mode: str = "ci",
    label_ref: str | None = None,
    label_port: str | None = None,
) -> PortVerificationReport:
    """Pure-CPU static PTX diff, lint, fingerprint, and spill comparison for two artifacts."""
    from sleek_ptx.ptx_fingerprint import bag_diff

    rp = Path(ref_path)
    pp = Path(port_path)
    ref_side, ref_ptx = _inspect_static_side(
        rp,
        max_stack=max_stack,
        pdl_entry_wait=pdl_entry_wait,
        pdl_expected=pdl_expected,
        anti_hack=anti_hack,
        strict=strict,
        severity_mode=severity_mode,
    )
    port_side, port_ptx = _inspect_static_side(
        pp,
        max_stack=max_stack,
        pdl_entry_wait=pdl_entry_wait,
        pdl_expected=pdl_expected,
        anti_hack=anti_hack,
        strict=strict,
        severity_mode=severity_mode,
    )

    only_ref_top: list[list[Any]] = []
    only_port_top: list[list[Any]] = []
    only_ref_cnt = 0
    only_port_cnt = 0

    if ref_ptx.strip() and port_ptx.strip():
        with tempfile.TemporaryDirectory(prefix="sleek_vport_") as td:
            rf = Path(td) / "ref.ptx"
            pf = Path(td) / "port.ptx"
            rf.write_text(ref_ptx, encoding="utf-8")
            pf.write_text(port_ptx, encoding="utf-8")
            oa, ob = bag_diff(str(rf), str(pf), return_counts=True)
            only_ref_cnt = int(sum(oa.values()))
            only_port_cnt = int(sum(ob.values()))
            only_ref_top = [[line, int(c)] for line, c in oa.most_common(25)]
            only_port_top = [[line, int(c)] for line, c in ob.most_common(25)]

    same_norm = bool(ref_side["norm"] and port_side["norm"] and ref_side["norm"] == port_side["norm"])
    same_bag = bool(ref_side["bag"] and port_side["bag"] and ref_side["bag"] == port_side["bag"])
    static_ok = bool(ref_side["ok"] and port_side["ok"])

    static_diff = {
        "ref": ref_side,
        "port": port_side,
        "same_norm": same_norm,
        "same_bag": same_bag,
        "only_in_ref_count": only_ref_cnt,
        "only_in_port_count": only_port_cnt,
        "only_in_ref": only_ref_top,
        "only_in_port": only_port_top,
    }

    if not static_ok:
        classification = "mismatch"
    elif same_norm and same_bag:
        classification = "bit_exact"
    else:
        classification = "within_bound"

    total_errors = int(ref_side["error_count"]) + int(port_side["error_count"])
    return PortVerificationReport(
        passed=static_ok,
        classification=classification,
        label_ref=label_ref or rp.name,
        label_port=label_port or pp.name,
        mode="static",
        probe_suite="static",
        mismatch_count=total_errors,
        static_diff=static_diff,
        metadata={
            "program": pp.stem,
            "target": port_side["target"] or "static",
            "norm": port_side["norm"] or "",
            "bag": port_side["bag"] or "",
            "device": "cpu-static",
        },
    )


# --------------------------------------------------------------------------- CLI Loading & NativeKernel Bridge


def _parse_python_spec(spec: str) -> tuple[Path, str] | None:
    if ":" not in spec:
        return None
    file_part, sym = spec.rsplit(":", 1)
    p = Path(file_part)
    if p.suffix.lower() == ".py":
        return p, sym.strip()
    return None


def _load_python_callable(path: Path, symbol: str) -> Callable[..., Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Python kernel file not found: {path}")
    if not symbol:
        raise ValueError(f"missing ':symbol' callable name for {path}")
    mod_name = f"_sleek_vport_{hashlib.sha256(str(path.resolve()).encode()).hexdigest()[:12]}"
    spec = importlib.util.spec_from_file_location(mod_name, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import module from {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    fn = getattr(mod, symbol, None)
    if fn is None or not callable(fn):
        raise AttributeError(f"{path} has no callable attribute {symbol!r}")
    return fn


def _parse_ptx_entry_signature(ptx_text: str, entry_name: str | None = None) -> tuple[str, list[tuple[str, str]]]:
    matches = list(_PTX_ENTRY_RE.finditer(ptx_text))
    if not matches:
        raise ValueError("no .entry kernel found in PTX")
    chosen = None
    if entry_name:
        for m in matches:
            if m.group(1) == entry_name:
                chosen = m
                break
        if chosen is None:
            raise ValueError(f"entry {entry_name!r} not found in PTX (found {[m.group(1) for m in matches]})")
    else:
        chosen = matches[0]
    params = [(pm.group(1), pm.group(2)) for pm in _PTX_PARAM_RE.finditer(chosen.group(2))]
    return chosen.group(1), params


def _extract_ptx_target(ptx_text: str) -> str | None:
    m = re.search(r"^\s*\.target\s+(sm_[0-9]+[a-z]?)", ptx_text, flags=re.MULTILINE)
    return m.group(1) if m else None


def _resolve_artifact_metadata_cpu(
    artifact_path: Path,
    *,
    target: str | None = None,
    entry_name: str | None = None,
    backend_spec: str = "local",
) -> tuple[str, list[tuple[str, str]], str]:
    """Pure-CPU metadata inspection of a ``.ptx``/``.cubin`` artifact without invoking ``ptxas`` or GPU."""
    from sleek.remote import default_target_for_backend, parse_backend_spec
    from sleek_ptx import extract_ptx as _extract_ptx_via_cuobjdump

    kind, gpu = parse_backend_spec(backend_spec)
    suf = artifact_path.suffix.lower()
    if suf == ".ptx":
        ptx_text = artifact_path.read_text(encoding="utf-8", errors="replace")
        eff_target = target or _extract_ptx_target(ptx_text) or default_target_for_backend(kind, gpu)
        ename, params = _parse_ptx_entry_signature(ptx_text, entry_name=entry_name)
        return ename, params, str(eff_target)
    if suf == ".cubin":
        eff_target = target or default_target_for_backend(kind, gpu)
        ename = entry_name or ""
        params: list[tuple[str, str]] = []
        try:
            ptx_text = _extract_ptx_via_cuobjdump(artifact_path)
            if ptx_text.strip():
                ename, params = _parse_ptx_entry_signature(ptx_text, entry_name=entry_name)
                if not target:
                    eff_target = _extract_ptx_target(ptx_text) or eff_target
        except Exception:
            pass
        if not ename:
            from sleek_ptx.sass_stats import inspect_symbols

            syms = inspect_symbols(artifact_path)
            entries = syms.get("entry_kernels") or []
            if not entries:
                raise ValueError(f"cannot determine entry symbol for {artifact_path}; pass --entry")
            ename = entries[0]
        return ename, params, str(eff_target)
    raise ValueError(f"live execution supports .ptx and .cubin (got {artifact_path.name})")


def _compile_or_load_cubin_cpu(
    artifact_path: Path,
    *,
    target: str | None = None,
    entry_name: str | None = None,
    allow_spill: bool = False,
    backend_spec: str = "local",
) -> tuple[bytes, str, list[tuple[str, str]], str]:
    """Compile ``.ptx`` on CPU (via ``ptxas``) or load ``.cubin`` bytes cleanly without initializing CUDA."""
    from sleek.ptx import compile_ptx_to_cubin

    ename, params, eff_target = _resolve_artifact_metadata_cpu(
        artifact_path,
        target=target,
        entry_name=entry_name,
        backend_spec=backend_spec,
    )
    if artifact_path.suffix.lower() == ".ptx":
        ptx_text = artifact_path.read_text(encoding="utf-8", errors="replace")
        cubin, _ = compile_ptx_to_cubin(ptx_text, eff_target, allow_spill=allow_spill)
    else:
        cubin = artifact_path.read_bytes()
    return cubin, ename, params, eff_target


def _build_native_kernel_callable(
    artifact_path: Path,
    *,
    target: str | None = None,
    entry_name: str | None = None,
    block: tuple[int, int, int] = (256, 1, 1),
    grid: tuple[int, int, int] | None = None,
    input_specs: list[InputSpec],
    allow_spill: bool = False,
    kernel_spec: PortKernelSpec | None = None,
) -> tuple[Callable[..., Any], str, str]:
    """Load a ``.ptx`` or ``.cubin`` via ``sleek.ptx.NativeKernel`` into a host callable."""
    eff_input_specs = kernel_spec.input_specs if kernel_spec is not None else input_specs
    if not eff_input_specs:
        raise ValueError("input_specs must not be empty")
    import sleek
    from sleek import cuda as sleek_cuda
    from sleek.ptx import NativeKernel

    cubin, ename, params, eff_target = _compile_or_load_cubin_cpu(
        artifact_path,
        target=target,
        entry_name=entry_name,
        allow_spill=allow_spill,
        backend_spec="local",
    )
    nk = NativeKernel(cubin, ename)

    if kernel_spec is not None:
        eff_block = block if block else (kernel_spec.block or (256, 1, 1))
        eff_grid = grid if grid is not None else kernel_spec.resolve_grid(eff_block)
        smem = int(kernel_spec.shared_mem_bytes)
        cluster = kernel_spec.cluster_dim

        def _run_spec(**host_inputs: np.ndarray) -> dict[str, Any]:
            launch_args: list[Any] = []
            gpu_outputs: dict[str, Any] = {}
            pinned: list[Any] = []
            for arg in kernel_spec.args:
                if arg.role in ("input", "inout"):
                    c_arr = np.ascontiguousarray(host_inputs[arg.name])
                    t = sleek.from_numpy(c_arr)
                    if arg.dtype == "bfloat16":
                        t = t.view(sleek.bfloat16)
                    gt = t.to("cuda")
                    pinned.append(gt)
                    launch_args.append(gt)
                    if arg.role == "inout":
                        gpu_outputs[arg.name] = gt
                elif arg.role == "output":
                    gt = sleek.zeros(arg.shape, dtype=_dtype_by_name(arg.dtype), device="cuda")
                    pinned.append(gt)
                    launch_args.append(gt)
                    gpu_outputs[arg.name] = gt
                elif arg.role == "workspace":
                    gt = sleek.zeros(arg.shape, dtype=_dtype_by_name(arg.dtype), device="cuda")
                    pinned.append(gt)
                    launch_args.append(gt)
                elif arg.role == "scalar":
                    launch_args.append((arg.ctype, arg.value))
            nk.launch(eff_grid, eff_block, launch_args, smem=smem, cluster=cluster)
            sleek_cuda.synchronize()
            return {k: v.to("cpu") for k, v in gpu_outputs.items()}

        return _run_spec, ename, str(eff_target)

    # Heuristic fallback for simple 1-D kernels without --spec
    ptr_indices = [idx for idx, (pt, _) in enumerate(params) if pt in ("u64", "b64", "s64")]
    out_idx: int | None = None
    for idx in ptr_indices:
        pnm = params[idx][1].lower()
        if pnm in _OUT_PARAM_NAMES or pnm.startswith(("out_", "dst_")):
            out_idx = idx
            break
    if out_idx is None and ptr_indices:
        out_idx = ptr_indices[-1]

    in_ptr_indices = [idx for idx in ptr_indices if idx != out_idx]
    out_spec = eff_input_specs[0]
    out_sleek_dt = _dtype_by_name(out_spec.dtype)

    def _run(**host_inputs: np.ndarray) -> Any:
        ordered = [host_inputs[s.name] for s in eff_input_specs]
        gpu_ins = []
        for arr, sp in zip(ordered, eff_input_specs, strict=True):
            c_arr = np.ascontiguousarray(arr)
            t = sleek.from_numpy(c_arr)
            if sp.dtype == "bfloat16":
                t = t.view(sleek.bfloat16)
            gpu_ins.append(t.to("cuda"))
        numel = int(math.prod(out_spec.shape))

        if params:
            if len(ptr_indices) == 1 and out_idx == ptr_indices[0]:
                gpu_out = gpu_ins[0]
            else:
                gpu_out = sleek.empty(out_spec.shape, dtype=out_sleek_dt, device="cuda")
            launch_args: list[Any] = []
            in_cursor = 0
            for idx, (pt, _) in enumerate(params):
                if idx == out_idx:
                    launch_args.append(gpu_out)
                elif idx in in_ptr_indices:
                    launch_args.append(gpu_ins[min(in_cursor, len(gpu_ins) - 1)])
                    in_cursor += 1
                elif pt in ("u32", "s32", "b32"):
                    launch_args.append(("u32" if pt == "u32" else "i32", numel))
                elif pt == "f32":
                    launch_args.append(("f32", 1.0))
                else:
                    launch_args.append(0)
        else:
            gpu_out = sleek.empty(out_spec.shape, dtype=out_sleek_dt, device="cuda")
            launch_args = [*gpu_ins, gpu_out, ("u32", numel)]

        eff_grid = grid if grid is not None else ((max(numel, 1) + block[0] - 1) // block[0], 1, 1)
        nk.launch(eff_grid, block, launch_args)
        sleek_cuda.synchronize()
        return gpu_out.to("cpu")

    return _run, ename, str(eff_target)


def _execute_cubin_on_modal_live(
    *,
    gpu: str,
    cubin: bytes,
    entry_name: str,
    params: list[tuple[str, str]],
    grid: tuple[int, int, int],
    block: tuple[int, int, int],
    shared_mem_bytes: int,
    kernel_spec: PortKernelSpec | None,
    input_specs: list[InputSpec],
    host_inputs: dict[str, np.ndarray],
    ledger: Any,
    timeout_s: int = 120,
) -> dict[str, np.ndarray]:
    """Execute one pre-compiled ``.cubin`` on a Modal cloud GPU under ``BudgetLedger`` guard (zero PyTorch)."""
    import time as _time

    from sleek.remote.modal_backend import (
        DEFAULT_BASE_IMAGE,
        DEFAULT_IMAGE_NUMPY,
        ModalBackend,
        _default_python_version,
        _import_modal,
    )

    mb = ModalBackend(gpu=gpu, ledger=ledger, timeout_s=timeout_s)
    ledger.check(gpu, mb.worst_case_bill_s)
    modal = _import_modal()
    image = modal.Image.from_registry(DEFAULT_BASE_IMAGE, add_python=_default_python_version()).pip_install(
        DEFAULT_IMAGE_NUMPY
    )
    app = modal.App(f"sleek-verify-port-{gpu.lower()}")

    spec_dict = kernel_spec.to_dict() if kernel_spec is not None else None
    serialized_inputs = {k: (np.ascontiguousarray(v).tobytes(), list(v.shape), str(v.dtype)) for k, v in host_inputs.items()}
    in_meta = [(s.name, list(s.shape), s.dtype) for s in input_specs]

    @app.function(
        image=image,
        gpu=gpu,
        timeout=timeout_s,
        scaledown_window=2,
        max_containers=1,
        serialized=True,
    )
    def _run_remote(
        cubin_bytes: bytes,
        ename: str,
        p_sig: list[tuple[str, str]],
        g_dim: tuple[int, int, int],
        b_dim: tuple[int, int, int],
        smem: int,
        sp_dict: dict[str, Any] | None,
        inputs_wire: dict[str, tuple[bytes, list[int], str]],
        in_spec_meta: list[tuple[str, list[int], str]],
    ) -> dict[str, tuple[bytes, list[int], str]]:
        import ctypes
        import math as _m

        import numpy as _np

        lib = ctypes.CDLL("libcuda.so.1")
        if lib.cuInit(0) != 0:
            raise RuntimeError("cuInit failed in Modal container")
        dev = ctypes.c_int(0)
        ctx = ctypes.c_void_p()
        if lib.cuDeviceGet(ctypes.byref(dev), 0) != 0:
            raise RuntimeError("cuDeviceGet failed")
        if lib.cuDevicePrimaryCtxRetain(ctypes.byref(ctx), dev) != 0:
            raise RuntimeError("cuDevicePrimaryCtxRetain failed")
        if lib.cuCtxSetCurrent(ctx) != 0:
            raise RuntimeError("cuCtxSetCurrent failed")

        mod = ctypes.c_void_p()
        if lib.cuModuleLoadData(ctypes.byref(mod), ctypes.c_char_p(cubin_bytes)) != 0:
            raise RuntimeError("cuModuleLoadData failed for cubin")
        func = ctypes.c_void_p()
        if lib.cuModuleGetFunction(ctypes.byref(func), mod, ename.encode("utf-8")) != 0:
            raise RuntimeError(f"cuModuleGetFunction failed for {ename!r}")

        dt_map = {
            "float32": _np.float32,
            "float64": _np.float64,
            "float16": _np.float16,
            "bfloat16": _np.uint16,
            "int32": _np.int32,
            "uint32": _np.uint32,
            "int64": _np.int64,
            "uint64": _np.uint64,
            "int16": _np.int16,
            "uint16": _np.uint16,
            "int8": _np.int8,
            "uint8": _np.uint8,
        }
        scalar_ct = {
            "u8": ctypes.c_uint8,
            "u16": ctypes.c_uint16,
            "u32": ctypes.c_uint32,
            "u64": ctypes.c_uint64,
            "i8": ctypes.c_int8,
            "i16": ctypes.c_int16,
            "i32": ctypes.c_int32,
            "i64": ctypes.c_int64,
            "s32": ctypes.c_int32,
            "s64": ctypes.c_int64,
            "f32": ctypes.c_float,
            "f64": ctypes.c_double,
        }

        host_in = {
            k: _np.frombuffer(raw, dtype=_np.dtype(dt_s)).reshape(sh).copy()
            for k, (raw, sh, dt_s) in inputs_wire.items()
        }
        allocs: list[ctypes.c_uint64] = []
        c_vals: list[Any] = []
        out_records: list[tuple[str, ctypes.c_uint64, list[int], str]] = []

        def _alloc_upload(arr: _np.ndarray) -> ctypes.c_uint64:
            c_arr = _np.ascontiguousarray(arr)
            ptr = ctypes.c_uint64(0)
            nbytes = max(int(c_arr.nbytes), 1)
            if lib.cuMemAlloc_v2(ctypes.byref(ptr), ctypes.c_size_t(nbytes)) != 0:
                raise RuntimeError("cuMemAlloc_v2 failed")
            allocs.append(ptr)
            if c_arr.nbytes > 0 and lib.cuMemcpyHtoD_v2(ptr, c_arr.ctypes.data, ctypes.c_size_t(c_arr.nbytes)) != 0:
                raise RuntimeError("cuMemcpyHtoD_v2 failed")
            return ptr

        def _alloc_zero(shape: list[int], dt_name: str) -> ctypes.c_uint64:
            arr = _np.zeros(tuple(shape), dtype=dt_map[dt_name])
            return _alloc_upload(arr)

        try:
            if sp_dict is not None:
                for a in sp_dict["args"]:
                    role = a["role"]
                    if role in ("input", "inout"):
                        dptr = _alloc_upload(host_in[a["name"]])
                        c_vals.append(dptr)
                        if role == "inout":
                            out_records.append((a["name"], dptr, a["shape"], a["dtype"]))
                    elif role == "output":
                        dptr = _alloc_zero(a["shape"], a["dtype"])
                        c_vals.append(dptr)
                        out_records.append((a["name"], dptr, a["shape"], a["dtype"]))
                    elif role == "workspace":
                        c_vals.append(_alloc_zero(a["shape"], a["dtype"]))
                    elif role == "scalar":
                        c_vals.append(scalar_ct[a["ctype"]](a["value"]))
            else:
                out_sh, out_dt = in_spec_meta[0][1], in_spec_meta[0][2]
                numel = int(_m.prod(out_sh))
                in_ptrs = [_alloc_upload(host_in[nm]) for nm, _, _ in in_spec_meta]
                out_ptr = _alloc_zero(out_sh, out_dt)
                out_records.append(("out", out_ptr, out_sh, out_dt))
                ptr_indices = [idx for idx, (pt, _) in enumerate(p_sig) if pt in ("u64", "b64", "s64")]
                out_idx = ptr_indices[-1] if ptr_indices else None
                in_cur = 0
                if p_sig:
                    for idx, (pt, _) in enumerate(p_sig):
                        if idx == out_idx:
                            c_vals.append(out_ptr)
                        elif idx in ptr_indices:
                            c_vals.append(in_ptrs[min(in_cur, len(in_ptrs) - 1)])
                            in_cur += 1
                        elif pt in ("u32", "s32", "b32"):
                            c_vals.append(ctypes.c_uint32(numel))
                        elif pt == "f32":
                            c_vals.append(ctypes.c_float(1.0))
                        else:
                            c_vals.append(ctypes.c_uint64(0))
                else:
                    c_vals.extend(in_ptrs)
                    c_vals.append(out_ptr)
                    c_vals.append(ctypes.c_uint32(numel))

            kparams = (ctypes.c_void_p * len(c_vals))(*[ctypes.cast(ctypes.byref(v), ctypes.c_void_p) for v in c_vals])
            rc_l = lib.cuLaunchKernel(
                func,
                ctypes.c_uint(g_dim[0]),
                ctypes.c_uint(g_dim[1]),
                ctypes.c_uint(g_dim[2]),
                ctypes.c_uint(b_dim[0]),
                ctypes.c_uint(b_dim[1]),
                ctypes.c_uint(b_dim[2]),
                ctypes.c_uint(smem),
                ctypes.c_void_p(0),
                kparams,
                ctypes.c_void_p(0),
            )
            if rc_l != 0:
                raise RuntimeError(f"cuLaunchKernel failed with CUresult={rc_l}")
            if lib.cuCtxSynchronize() != 0:
                raise RuntimeError("cuCtxSynchronize failed")

            res: dict[str, tuple[bytes, list[int], str]] = {}
            for nm, dptr, sh, dt_name in out_records:
                host_out = _np.empty(tuple(sh), dtype=dt_map[dt_name])
                if host_out.nbytes > 0 and lib.cuMemcpyDtoH_v2(
                    host_out.ctypes.data, dptr, ctypes.c_size_t(host_out.nbytes)
                ) != 0:
                    raise RuntimeError("cuMemcpyDtoH_v2 failed")
                res[nm] = (host_out.tobytes(), sh, str(host_out.dtype))
            return res
        finally:
            for dptr in allocs:
                lib.cuMemFree_v2(dptr)

    t0 = _time.perf_counter()
    with app.run():
        wire_out = _run_remote.remote(
            cubin,
            entry_name,
            params,
            grid,
            block,
            shared_mem_bytes,
            spec_dict,
            serialized_inputs,
            in_meta,
        )
    wall_s = _time.perf_counter() - t0
    ledger.record(f"verify-port:{entry_name}", gpu, hashlib.sha256(cubin).hexdigest()[:12], wall_s, "ok")
    return {
        k: np.frombuffer(raw, dtype=np.dtype(dt_s)).reshape(sh).copy()
        for k, (raw, sh, dt_s) in wire_out.items()
    }


def build_backend_kernel_callable(
    artifact_path: Path,
    *,
    backend: str = "local",
    target: str | None = None,
    entry_name: str | None = None,
    block: tuple[int, int, int] = (256, 1, 1),
    grid: tuple[int, int, int] | None = None,
    input_specs: list[InputSpec],
    allow_spill: bool = False,
    kernel_spec: PortKernelSpec | None = None,
    modal_max_usd: float = 0.50,
    ledger_path: Path | None = None,
    remote_executor: Callable[[dict[str, Any], dict[str, np.ndarray]], Any] | None = None,
    local_executor: Callable[[dict[str, Any], dict[str, np.ndarray]], Any] | None = None,
) -> tuple[Callable[..., Any], str, str, dict[str, Any]]:
    """Build a host callable for executing ``artifact_path`` on ``local`` or ``modal:<GPU>`` via ``sleek.remote``.

    Supports clean dependency injection (``remote_executor`` / ``local_executor``) so CPU unit tests
    exercise the full cross-card backend, target resolution, ``BudgetLedger`` enforcement, and
    ``PortKernelSpec`` argument packing without invoking Modal or local CUDA hardware.
    """
    from sleek.remote import BudgetLedger, ModalBackend, default_ledger_path, parse_backend_spec

    kind, gpu = parse_backend_spec(backend)
    eff_input_specs = kernel_spec.input_specs if kernel_spec is not None else input_specs
    if not eff_input_specs:
        raise ValueError("input_specs must not be empty")

    eff_block = block if block else ((kernel_spec.block if kernel_spec and kernel_spec.block else (256, 1, 1)))
    eff_grid = (
        grid
        if grid is not None
        else (
            kernel_spec.resolve_grid(eff_block)
            if kernel_spec is not None
            else ((max(int(math.prod(eff_input_specs[0].shape)), 1) + eff_block[0] - 1) // eff_block[0], 1, 1)
        )
    )
    smem = int(kernel_spec.shared_mem_bytes) if kernel_spec is not None else 0

    if kind == "local":
        if local_executor is not None:
            ename, params, eff_target = _resolve_artifact_metadata_cpu(
                artifact_path, target=target, entry_name=entry_name, backend_spec=backend
            )
            payload = {
                "backend": "local",
                "gpu": None,
                "target": eff_target,
                "artifact_path": str(artifact_path),
                "entry_name": ename,
                "params": params,
                "grid": eff_grid,
                "block": eff_block,
                "shared_mem_bytes": smem,
                "spec": kernel_spec.to_dict() if kernel_spec is not None else None,
            }
            return (lambda **kw: local_executor(payload, kw)), ename, eff_target, payload

        fn, ename, eff_target = _build_native_kernel_callable(
            artifact_path,
            target=target,
            entry_name=entry_name,
            block=eff_block,
            grid=eff_grid,
            input_specs=eff_input_specs,
            allow_spill=allow_spill,
            kernel_spec=kernel_spec,
        )
        info = {
            "backend": "local",
            "gpu": None,
            "target": eff_target,
            "entry_name": ename,
            "grid": eff_grid,
            "block": eff_block,
            "shared_mem_bytes": smem,
        }
        return fn, ename, eff_target, info

    # Modal cloud GPU backend via sleek.remote
    assert gpu is not None
    ledger = BudgetLedger(ledger_path or default_ledger_path(), cap_usd=float(modal_max_usd))
    mb = ModalBackend(gpu=gpu, ledger=ledger)
    worst_case_usd = round(mb.estimate_worst_case_usd(), 6)
    # Enforce BudgetLedger spend cap BEFORE any remote dispatch
    ledger.check(gpu, mb.worst_case_bill_s)

    if remote_executor is not None:
        ename, params, eff_target = _resolve_artifact_metadata_cpu(
            artifact_path, target=target, entry_name=entry_name, backend_spec=backend
        )
        payload = {
            "backend": f"modal:{gpu}",
            "gpu": gpu,
            "target": eff_target,
            "artifact_path": str(artifact_path),
            "entry_name": ename,
            "params": params,
            "grid": eff_grid,
            "block": eff_block,
            "shared_mem_bytes": smem,
            "spec": kernel_spec.to_dict() if kernel_spec is not None else None,
            "worst_case_usd": worst_case_usd,
            "modal_max_usd": float(modal_max_usd),
        }
        return (lambda **kw: remote_executor(payload, kw)), ename, eff_target, payload

    cubin, ename, params, eff_target = _compile_or_load_cubin_cpu(
        artifact_path,
        target=target,
        entry_name=entry_name,
        allow_spill=allow_spill,
        backend_spec=backend,
    )
    info = {
        "backend": f"modal:{gpu}",
        "gpu": gpu,
        "target": eff_target,
        "entry_name": ename,
        "grid": eff_grid,
        "block": eff_block,
        "shared_mem_bytes": smem,
        "cubin_bytes": len(cubin),
        "worst_case_usd": worst_case_usd,
    }

    def _run_modal(**host_inputs: np.ndarray) -> dict[str, np.ndarray]:
        return _execute_cubin_on_modal_live(
            gpu=gpu,
            cubin=cubin,
            entry_name=ename,
            params=params,
            grid=eff_grid,
            block=eff_block,
            shared_mem_bytes=smem,
            kernel_spec=kernel_spec,
            input_specs=eff_input_specs,
            host_inputs=host_inputs,
            ledger=ledger,
        )

    return _run_modal, ename, eff_target, info


def build_cross_card_execution_plan(
    ref_path: str | Path,
    port_path: str | Path,
    *,
    ref_backend: str = "local",
    port_backend: str = "local",
    ref_target: str | None = None,
    port_target: str | None = None,
    ref_entry: str | None = None,
    port_entry: str | None = None,
    kernel_spec: PortKernelSpec | None = None,
    input_specs: list[InputSpec] | None = None,
    block: tuple[int, int, int] = (256, 1, 1),
    grid: tuple[int, int, int] | None = None,
    max_stack: int = 0,
    pdl_entry_wait: bool = False,
    pdl_expected: bool = False,
    anti_hack: bool = False,
    strict: bool = False,
    modal_max_usd: float = 0.50,
    ledger_path: Path | None = None,
) -> dict[str, Any]:
    """Build a zero-GPU, zero-Modal dry-run cross-card execution & budget plan via ``sleek.remote``."""
    from sleek.remote import BudgetLedger, ModalBackend, default_ledger_path, parse_backend_spec

    rp = Path(ref_path)
    pp = Path(port_path)
    ref_kind, ref_gpu = parse_backend_spec(ref_backend)
    port_kind, port_gpu = parse_backend_spec(port_backend)

    eff_ref_entry = ref_entry or (kernel_spec.ref_entry or kernel_spec.entry if kernel_spec else None)
    eff_port_entry = port_entry or (kernel_spec.port_entry or kernel_spec.entry if kernel_spec else None)
    r_ename, r_params, r_tgt = _resolve_artifact_metadata_cpu(
        rp, target=ref_target, entry_name=eff_ref_entry, backend_spec=ref_backend
    )
    p_ename, p_params, p_tgt = _resolve_artifact_metadata_cpu(
        pp, target=port_target, entry_name=eff_port_entry, backend_spec=port_backend
    )

    eff_specs = kernel_spec.input_specs if kernel_spec is not None else (input_specs or [InputSpec("x", (256,), "float32")])
    eff_block = block if block else (kernel_spec.block or (256, 1, 1) if kernel_spec else (256, 1, 1))
    eff_grid = (
        grid
        if grid is not None
        else (
            kernel_spec.resolve_grid(eff_block)
            if kernel_spec is not None
            else ((max(int(math.prod(eff_specs[0].shape)), 1) + eff_block[0] - 1) // eff_block[0], 1, 1)
        )
    )

    static_rep = compare_static_artifacts(
        rp,
        pp,
        max_stack=max_stack,
        pdl_entry_wait=pdl_entry_wait,
        pdl_expected=pdl_expected,
        anti_hack=anti_hack,
        strict=strict,
    )

    ledger = BudgetLedger(ledger_path or default_ledger_path(), cap_usd=float(modal_max_usd))
    modal_estimates: dict[str, float] = {}
    for side_label, kind, gpu in (("ref", ref_kind, ref_gpu), ("port", port_kind, port_gpu)):
        if kind == "modal" and gpu is not None:
            mb = ModalBackend(gpu=gpu, ledger=ledger)
            modal_estimates[side_label] = round(mb.estimate_worst_case_usd(), 6)

    return {
        "schema": "sleek.verify_port.plan.v1",
        "dry_run": True,
        "static_passed": static_rep.passed,
        "static_classification": static_rep.classification,
        "ref": {
            "path": str(rp),
            "backend": ref_backend,
            "backend_kind": ref_kind,
            "gpu": ref_gpu,
            "target": r_tgt,
            "entry": r_ename,
            "param_count": len(r_params),
            "estimated_worst_case_usd": modal_estimates.get("ref", 0.0),
        },
        "port": {
            "path": str(pp),
            "backend": port_backend,
            "backend_kind": port_kind,
            "gpu": port_gpu,
            "target": p_tgt,
            "entry": p_ename,
            "param_count": len(p_params),
            "estimated_worst_case_usd": modal_estimates.get("port", 0.0),
        },
        "launch": {
            "grid": list(eff_grid),
            "block": list(eff_block),
            "shared_mem_bytes": int(kernel_spec.shared_mem_bytes) if kernel_spec else 0,
            "cluster_dim": list(kernel_spec.cluster_dim) if (kernel_spec and kernel_spec.cluster_dim) else None,
        },
        "budget": {
            "max_usd": float(modal_max_usd),
            "spent_usd": round(ledger.spent_usd(), 6),
            "remaining_usd": round(ledger.remaining_usd(), 6),
            "estimated_total_worst_case_usd": round(sum(modal_estimates.values()), 6),
        },
        "spec": kernel_spec.to_dict() if kernel_spec is not None else None,
        "static_diff": static_rep.static_diff,
    }


def verify_port_cross_card(
    ref_path: str | Path,
    port_path: str | Path,
    *,
    ref_backend: str = "local",
    port_backend: str = "local",
    ref_target: str | None = None,
    port_target: str | None = None,
    ref_entry: str | None = None,
    port_entry: str | None = None,
    kernel_spec: PortKernelSpec | None = None,
    input_specs: list[InputSpec] | None = None,
    block: tuple[int, int, int] = (256, 1, 1),
    grid: tuple[int, int, int] | None = None,
    probe_suite: str = "adversarial",
    seed: int = 0,
    include_nonfinite: bool = False,
    atol: float = 0.0,
    rtol: float = 0.0,
    max_ulp: int | None = None,
    max_stack: int = 0,
    pdl_entry_wait: bool = False,
    pdl_expected: bool = False,
    anti_hack: bool = False,
    strict: bool = False,
    modal_max_usd: float = 0.50,
    ledger_path: Path | None = None,
    remote_executor: Callable[[dict[str, Any], dict[str, np.ndarray]], Any] | None = None,
    local_executor: Callable[[dict[str, Any], dict[str, np.ndarray]], Any] | None = None,
) -> PortVerificationReport:
    """Run static + live cross-card port verification across ``ref_backend`` and ``port_backend``."""
    rp = Path(ref_path)
    pp = Path(port_path)
    static_rep = compare_static_artifacts(
        rp,
        pp,
        max_stack=max_stack,
        pdl_entry_wait=pdl_entry_wait,
        pdl_expected=pdl_expected,
        anti_hack=anti_hack,
        strict=strict,
        label_ref=rp.name,
        label_port=pp.name,
    )

    eff_specs = kernel_spec.input_specs if kernel_spec is not None else (input_specs or [InputSpec("x", (256,), "float32")])
    eff_block = block if block else ((kernel_spec.block if kernel_spec and kernel_spec.block else (256, 1, 1)))
    eff_grid = grid if grid is not None else (kernel_spec.grid if kernel_spec else None)
    eff_ref_entry = ref_entry or (kernel_spec.ref_entry or kernel_spec.entry if kernel_spec else None)
    eff_port_entry = port_entry or (kernel_spec.port_entry or kernel_spec.entry if kernel_spec else None)

    ref_fn, ref_ename, ref_tgt, ref_info = build_backend_kernel_callable(
        rp,
        backend=ref_backend,
        target=ref_target,
        entry_name=eff_ref_entry,
        block=eff_block,
        grid=eff_grid,
        input_specs=eff_specs,
        allow_spill=(max_stack != 0),
        kernel_spec=kernel_spec,
        modal_max_usd=modal_max_usd,
        ledger_path=ledger_path,
        remote_executor=remote_executor,
        local_executor=local_executor,
    )
    port_fn, port_ename, port_tgt, port_info = build_backend_kernel_callable(
        pp,
        backend=port_backend,
        target=port_target,
        entry_name=eff_port_entry,
        block=eff_block,
        grid=eff_grid,
        input_specs=eff_specs,
        allow_spill=(max_stack != 0),
        kernel_spec=kernel_spec,
        modal_max_usd=modal_max_usd,
        ledger_path=ledger_path,
        remote_executor=remote_executor,
        local_executor=local_executor,
    )

    report = verify_port_kernels(
        ref_fn,
        port_fn,
        input_specs=eff_specs,
        probe_suite=probe_suite,
        seed=seed,
        include_nonfinite=include_nonfinite,
        atol=atol,
        rtol=rtol,
        max_ulp=max_ulp,
        label_ref=f"{rp.name}:{ref_ename}@{ref_backend}",
        label_port=f"{pp.name}:{port_ename}@{port_backend}",
        static_diff=static_rep.static_diff,
        output_dtypes=kernel_spec.output_dtypes if kernel_spec is not None else None,
        metadata={
            "program": port_ename,
            "target": port_tgt,
            "ref_target": ref_tgt,
            "ref_backend": ref_backend,
            "port_backend": port_backend,
            "ref_info": ref_info,
            "port_info": port_info,
            "norm": (static_rep.static_diff or {}).get("port", {}).get("norm") or "",
            "bag": (static_rep.static_diff or {}).get("port", {}).get("bag") or "",
            "device": f"{port_backend}({port_tgt})",
        },
    )
    if not static_rep.passed:
        report.passed = False
        report.classification = "mismatch"
    return report


def _parse_shape_specs(raw_shapes: list[str] | str | None, raw_dtypes: str) -> list[InputSpec]:
    if raw_shapes is None:
        shape_items = ["256"]
    elif isinstance(raw_shapes, str):
        shape_items = [raw_shapes]
    else:
        shape_items = list(raw_shapes) if raw_shapes else ["256"]

    dtypes = [_canonical_dtype_name(tok.strip()) for tok in str(raw_dtypes).split(",") if tok.strip()]
    if not dtypes:
        dtypes = ["float32"]

    specs: list[InputSpec] = []
    seen_names: set[str] = set()
    for idx, item in enumerate(shape_items):
        s = item.strip()
        if "=" in s:
            name, dims_s = s.split("=", 1)
            name = name.strip()
            if not name:
                raise ValueError(f"empty input name in --shape {item!r}")
        else:
            name = "x" if len(shape_items) == 1 else f"in{idx}"
            dims_s = s
        if name in seen_names:
            raise ValueError(f"duplicate input name {name!r} in --shape")
        seen_names.add(name)
        dims = tuple(int(p) for p in re.split(r"[,xX]", dims_s.strip()) if p.strip())
        if not dims or any(d < 0 for d in dims):
            raise ValueError(f"invalid --shape {item!r}")
        dt = dtypes[idx] if idx < len(dtypes) else dtypes[-1]
        specs.append(InputSpec(name=name, shape=dims, dtype=dt))
    return specs


def _parse_dim3(raw: str | None, default: tuple[int, int, int] | None) -> tuple[int, int, int] | None:
    if not raw:
        return default
    parts = [int(x.strip()) for x in re.split(r"[,xX]", raw.strip()) if x.strip()]
    if not parts or len(parts) > 3 or any(x <= 0 for x in parts):
        raise ValueError(f"invalid dim3 specification: {raw!r}")
    while len(parts) < 3:
        parts.append(1)
    return (parts[0], parts[1], parts[2])


def add_verify_port_subparser(sub: argparse._SubParsersAction) -> argparse.ArgumentParser:
    """Register the ``sleek verify-port`` subcommand on an argparse subparser group."""
    vp = sub.add_parser(
        "verify-port",
        help="Audit cross-card equivalence between a reference and ported kernel (.ptx/.cubin/.so/file.py:fn)",
    )
    vp.add_argument("--ref", required=True, help="Reference kernel (.ptx, .cubin, .so, or path/to/file.py:fn)")
    vp.add_argument("--port", required=True, help="Ported kernel (.ptx, .cubin, .so, or path/to/file.py:fn)")
    vp.add_argument(
        "--ref-backend",
        default="local",
        help="Execution backend for --ref in --live mode (local, modal:B200, modal:B300, ...; default: local)",
    )
    vp.add_argument(
        "--port-backend",
        default="local",
        help="Execution backend for --port in --live mode (local, modal:B200, modal:B300, ...; default: local)",
    )
    vp.add_argument(
        "--spec",
        default=None,
        metavar="PATH",
        help="JSON kernel-argument specification file (dims M/N/K, explicit input/output/scalar args, grid/block)",
    )
    vp.add_argument(
        "--shape",
        action="append",
        default=None,
        help="Input shape (e.g. 256 or 64,64 or x=64,64; repeatable for multiple inputs; default: 256)",
    )
    vp.add_argument(
        "--dtype",
        default="float32",
        help="Input dtype(s), comma-separated (float32, bfloat16, float16, int32; default: float32)",
    )
    vp.add_argument(
        "--probe-suite",
        choices=("adversarial", "standard", "full"),
        default="adversarial",
        help="Adversarial probe suite (default: adversarial)",
    )
    vp.add_argument("--seed", type=int, default=0, help="Deterministic RNG seed (default: 0)")
    vp.add_argument("--include-nonfinite", action="store_true", help="Include NaN/+inf/-inf edge probe")
    vp.add_argument("--atol", type=float, default=0.0, help="Absolute tolerance (default: 0.0 for byte-exact)")
    vp.add_argument("--rtol", type=float, default=0.0, help="Relative tolerance (default: 0.0 for byte-exact)")
    vp.add_argument("--max-ulp", type=int, default=None, help="Optional maximum ULP distance bound")
    vp.add_argument("--static-only", action="store_true", help="CPU-only static PTX diff + lint + fingerprint audit")
    vp.add_argument("--live", action="store_true", help="Run live GPU probes for .ptx/.cubin inputs")
    vp.add_argument("--dry-run-plan", action="store_true", help="Print cross-card execution & budget plan without GPU/Modal")
    vp.add_argument("--target", default=None, help="Shared target SM arch override for compiling .ptx")
    vp.add_argument("--ref-target", default=None, help="Reference target SM arch override")
    vp.add_argument("--port-target", default=None, help="Ported target SM arch override")
    vp.add_argument("--modal-max-usd", type=float, default=0.50, help="Hard Modal BudgetLedger cap in USD (default: 0.50)")
    vp.add_argument("--entry", default=None, help="Shared CUDA .entry name override for --live mode")
    vp.add_argument("--ref-entry", default=None, help="Reference CUDA .entry name override")
    vp.add_argument("--port-entry", default=None, help="Ported CUDA .entry name override")
    vp.add_argument("--block", default=None, help="CUDA block dimensions override for --live .ptx/.cubin (default: 256,1,1)")
    vp.add_argument("--grid", default=None, help="CUDA grid dimensions override for --live .ptx/.cubin")
    vp.add_argument("--max-stack", type=int, default=0, help="Stack spill byte limit for static check (default: 0)")
    vp.add_argument("--pdl-entry-wait", action="store_true", help="Enforce PDL entry wait in static check")
    vp.add_argument("--pdl-expected", action="store_true", help="Fail SLK-ISA-001 if griddepcontrol.wait is absent")
    vp.add_argument("--anti-hack", action="store_true", help="Enable SLK-AGENT-001/002 PTX integrity checks")
    vp.add_argument("--strict", action="store_true", help="Escalate advice diagnostics to errors in static check")
    vp.add_argument("--markdown-out", default=None, help="Write Markdown audit report to path")
    vp.add_argument("--json-out", default=None, help="Write JSON audit report to path")
    vp.add_argument("--record-out", default=None, help="Write Schema-3 compatible port record JSON on PASS")
    vp.add_argument("--json", action="store_true", help="Print JSON report to stdout")
    return vp


def cmd_verify_port(args: argparse.Namespace) -> int:
    """CLI handler for ``sleek verify-port``."""
    ref_spec = str(args.ref)
    port_spec = str(args.port)
    static_only = bool(getattr(args, "static_only", False))
    live_flag = bool(getattr(args, "live", False))
    dry_run_plan = bool(getattr(args, "dry_run_plan", False))
    ref_backend = str(getattr(args, "ref_backend", "local") or "local")
    port_backend = str(getattr(args, "port_backend", "local") or "local")
    spec_path = getattr(args, "spec", None)
    max_stack = int(getattr(args, "max_stack", 0))
    pdl_wait = bool(getattr(args, "pdl_entry_wait", False))
    pdl_expected = bool(getattr(args, "pdl_expected", False))
    anti_hack = bool(getattr(args, "anti_hack", False))
    strict = bool(getattr(args, "strict", False))
    modal_max_usd = float(getattr(args, "modal_max_usd", 0.50))

    ref_py = _parse_python_spec(ref_spec)
    port_py = _parse_python_spec(port_spec)

    try:
        kernel_spec = load_kernel_spec(spec_path) if spec_path else None

        if ref_py is not None or port_py is not None:
            if static_only:
                raise ValueError("--static-only applies to compiled .ptx/.cubin/.o/.so artifacts, not file.py:fn")
            if ref_py is None or port_py is None:
                raise ValueError("both --ref and --port must be file.py:fn callables when mixing Python specs")
            ref_fn = _load_python_callable(*ref_py)
            port_fn = _load_python_callable(*port_py)
            specs = (
                kernel_spec.input_specs
                if kernel_spec is not None
                else _parse_shape_specs(getattr(args, "shape", None), getattr(args, "dtype", "float32"))
            )
            report = verify_port_kernels(
                ref_fn,
                port_fn,
                input_specs=specs,
                probe_suite=getattr(args, "probe_suite", "adversarial"),
                seed=int(getattr(args, "seed", 0)),
                include_nonfinite=bool(getattr(args, "include_nonfinite", False)),
                atol=float(getattr(args, "atol", 0.0)),
                rtol=float(getattr(args, "rtol", 0.0)),
                max_ulp=getattr(args, "max_ulp", None),
                label_ref=ref_spec,
                label_port=port_spec,
                output_dtypes=kernel_spec.output_dtypes if kernel_spec is not None else None,
                metadata={"device": "python-callable"},
            )
        else:
            ref_path = Path(ref_spec)
            port_path = Path(port_spec)
            for p in (ref_path, port_path):
                if not p.is_file():
                    raise FileNotFoundError(f"artifact not found: {p}")

            raw_block = getattr(args, "block", None)
            block = _parse_dim3(raw_block, kernel_spec.block if (kernel_spec and kernel_spec.block) else (256, 1, 1))
            assert block is not None
            grid = _parse_dim3(getattr(args, "grid", None), kernel_spec.grid if kernel_spec else None)
            ref_entry = getattr(args, "ref_entry", None) or getattr(args, "entry", None)
            port_entry = getattr(args, "port_entry", None) or getattr(args, "entry", None)
            ref_target = getattr(args, "ref_target", None) or getattr(args, "target", None)
            port_target = getattr(args, "port_target", None) or getattr(args, "target", None)

            if dry_run_plan:
                specs = (
                    kernel_spec.input_specs
                    if kernel_spec is not None
                    else _parse_shape_specs(getattr(args, "shape", None), getattr(args, "dtype", "float32"))
                )
                plan = build_cross_card_execution_plan(
                    ref_path,
                    port_path,
                    ref_backend=ref_backend,
                    port_backend=port_backend,
                    ref_target=ref_target,
                    port_target=port_target,
                    ref_entry=ref_entry,
                    port_entry=port_entry,
                    kernel_spec=kernel_spec,
                    input_specs=specs,
                    block=block,
                    grid=grid,
                    max_stack=max_stack,
                    pdl_entry_wait=pdl_wait,
                    pdl_expected=pdl_expected,
                    anti_hack=anti_hack,
                    strict=strict,
                    modal_max_usd=modal_max_usd,
                )
                print(json.dumps(_json_sanitize(plan), indent=2))
                return 0 if plan["static_passed"] else 1

            want_live = (
                live_flag
                and not static_only
                and ref_path.suffix.lower() in (".ptx", ".cubin")
                and port_path.suffix.lower() in (".ptx", ".cubin")
            )
            if not want_live:
                report = compare_static_artifacts(
                    ref_path,
                    port_path,
                    max_stack=max_stack,
                    pdl_entry_wait=pdl_wait,
                    pdl_expected=pdl_expected,
                    anti_hack=anti_hack,
                    strict=strict,
                    label_ref=ref_path.name,
                    label_port=port_path.name,
                )
            else:
                specs = (
                    kernel_spec.input_specs
                    if kernel_spec is not None
                    else _parse_shape_specs(getattr(args, "shape", None), getattr(args, "dtype", "float32"))
                )
                report = verify_port_cross_card(
                    ref_path,
                    port_path,
                    ref_backend=ref_backend,
                    port_backend=port_backend,
                    ref_target=ref_target,
                    port_target=port_target,
                    ref_entry=ref_entry,
                    port_entry=port_entry,
                    kernel_spec=kernel_spec,
                    input_specs=specs,
                    block=block,
                    grid=grid,
                    probe_suite=getattr(args, "probe_suite", "adversarial"),
                    seed=int(getattr(args, "seed", 0)),
                    include_nonfinite=bool(getattr(args, "include_nonfinite", False)),
                    atol=float(getattr(args, "atol", 0.0)),
                    rtol=float(getattr(args, "rtol", 0.0)),
                    max_ulp=getattr(args, "max_ulp", None),
                    max_stack=max_stack,
                    pdl_entry_wait=pdl_wait,
                    pdl_expected=pdl_expected,
                    anti_hack=anti_hack,
                    strict=strict,
                    modal_max_usd=modal_max_usd,
                )
    except (
        ValueError,
        FileNotFoundError,
        AttributeError,
        TypeError,
        RuntimeError,
        SyntaxError,
        ImportError,
        OverflowError,
        OSError,
        subprocess.CalledProcessError,
    ) as exc:
        print(f"[verify-port] error: {exc}", file=sys.stderr)
        return 2

    md_out = getattr(args, "markdown_out", None)
    if md_out:
        mp = Path(md_out)
        mp.parent.mkdir(parents=True, exist_ok=True)
        mp.write_text(report.to_markdown(), encoding="utf-8")

    json_out = getattr(args, "json_out", None)
    if json_out:
        jp = Path(json_out)
        jp.parent.mkdir(parents=True, exist_ok=True)
        jp.write_text(json.dumps(_json_sanitize(report.to_dict()), indent=2) + "\n", encoding="utf-8")

    rec_out = getattr(args, "record_out", None)
    if rec_out and report.passed:
        rp_out = Path(rec_out)
        rp_out.parent.mkdir(parents=True, exist_ok=True)
        rp_out.write_text(json.dumps(_json_sanitize(report.to_record()), indent=2, sort_keys=True) + "\n", encoding="utf-8")

    if getattr(args, "json", False):
        print(json.dumps(_json_sanitize(report.to_dict()), indent=2))
    else:
        status = "PASS" if report.passed else "FAIL"
        print(
            f"[verify-port] {report.label_port} vs {report.label_ref}: {status} "
            f"(mode={report.mode}, class={report.classification}, record_class={report.record_class or 'none'})"
        )
        if report.mode == "live":
            print(
                f"  probes={len(report.probes)} max_abs={report.max_abs:.3e} max_rel={report.max_rel:.3e} "
                f"max_ulp={report.max_ulp} diff_bytes={report.diff_bytes} mismatches={report.mismatch_count} "
                f"nan_mismatches={report.nan_mismatch_count}"
            )
            if report.worst_coord is not None:
                print(
                    f"  worst: probe={report.worst_probe} output={report.worst_output} "
                    f"coord={list(report.worst_coord)}"
                )
        if report.static_diff:
            sd = report.static_diff
            print(
                f"  static: ref_lint={sd['ref']['fence_lint']} port_lint={sd['port']['fence_lint']} "
                f"same_norm={sd['same_norm']} diff_insns=(-{sd['only_in_ref_count']}/+{sd['only_in_port_count']})"
            )
    return 0 if report.passed else 1
