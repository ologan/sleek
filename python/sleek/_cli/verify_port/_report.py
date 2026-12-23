# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Structured JSON, Markdown, and Schema-3 external port record formatters for ``sleek verify-port``."""
from __future__ import annotations

import datetime
import hashlib
import json
import math
import sys
from dataclasses import dataclass, field
from typing import Any

import numpy as np


def _json_sanitize(obj: Any) -> Any:
    if isinstance(obj, float):
        if math.isnan(obj):
            return "NaN"
        if math.isinf(obj):
            return "Infinity" if obj > 0 else "-Infinity"
        return obj
    if isinstance(obj, dict):
        return {k: _json_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_sanitize(x) for x in obj]
    return obj


def _fallback_digest(label: str, tag: str) -> str:
    return hashlib.sha256(f"{tag}:{label}".encode("utf-8")).hexdigest()[:16]


@dataclass
class PortVerificationReport:
    """Structured result of an external kernel cross-card port equivalence audit."""

    passed: bool
    classification: str  # "bit_exact" | "within_bound" | "mismatch"
    label_ref: str
    label_port: str
    mode: str = "live"  # "live" | "static"
    probe_suite: str = "adversarial"
    atol: float = 0.0
    rtol: float = 0.0
    max_ulp_bound: int | None = None
    max_abs: float = 0.0
    max_rel: float = 0.0
    max_ulp: int = 0
    diff_bytes: int = 0
    mismatch_count: int = 0
    nan_mismatch_count: int = 0
    worst_coord: tuple[int, ...] | None = None
    worst_probe: str | None = None
    worst_output: str | None = None
    matched_nonfinite_by_output: dict[str, int] = field(default_factory=dict)
    probes: list[dict[str, Any]] = field(default_factory=list)
    static_diff: dict[str, Any] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def record_class(self) -> str | None:
        if not self.passed:
            return None
        return "same_bytes_as_ref" if self.classification == "bit_exact" else "within_bound_of_ref"

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "classification": self.classification,
            "record_class": self.record_class,
            "mode": self.mode,
            "label_ref": self.label_ref,
            "label_port": self.label_port,
            "probe_suite": self.probe_suite,
            "bounds": {
                "atol": self.atol,
                "rtol": self.rtol,
                "max_ulp": self.max_ulp_bound,
            },
            "summary": {
                "max_abs": self.max_abs,
                "max_rel": self.max_rel,
                "max_ulp": self.max_ulp,
                "diff_bytes": self.diff_bytes,
                "mismatch_count": self.mismatch_count,
                "nan_mismatch_count": self.nan_mismatch_count,
                "worst_coord": list(self.worst_coord) if self.worst_coord is not None else None,
                "worst_probe": self.worst_probe,
                "worst_output": self.worst_output,
                "matched_nonfinite_by_output": dict(self.matched_nonfinite_by_output),
            },
            "probes": list(self.probes),
            "static_diff": self.static_diff,
            "metadata": dict(self.metadata),
        }

    def to_markdown(self) -> str:
        verdict_str = "PASS" if self.passed else "FAIL"
        rec_cls = self.record_class or "none (failed)"
        lines = [
            f"# Port Equivalence Audit: `{self.label_port}` vs `{self.label_ref}`",
            "",
            f"- **Verdict**: `{verdict_str}`",
            f"- **Classification**: `{self.classification}` (record class: `{rec_cls}`)",
            f"- **Mode**: `{self.mode}` | **Probe Suite**: `{self.probe_suite}`",
            f"- **Tolerance**: `atol={self.atol}`, `rtol={self.rtol}`, `max_ulp={self.max_ulp_bound}`",
            f"- **Worst Metrics**: `max_abs={self.max_abs:.6g}`, `max_rel={self.max_rel:.6g}`, "
            f"`max_ulp={self.max_ulp}`, `diff_bytes={self.diff_bytes}`, "
            f"`mismatches={self.mismatch_count}`, `nan_mismatches={self.nan_mismatch_count}`",
        ]
        if self.worst_coord is not None:
            lines.append(
                f"- **Worst Location**: probe=`{self.worst_probe}`, output=`{self.worst_output}`, "
                f"coord=`{list(self.worst_coord)}`"
            )

        if self.probes:
            lines.extend([
                "",
                "## Probe Matrix",
                "",
                "| Probe | Output | Shape | Dtype | Bytes Equal | Max Abs | Max Rel | Max ULP | Diff Bytes | Mismatches | Worst Coord | Ref SHA-256 | Port SHA-256 |",
                "| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |",
            ])
            for p in self.probes:
                for od in p["outputs"].values():
                    coord_s = str(od["worst_coord"]) if od["worst_coord"] is not None else "-"
                    lines.append(
                        f"| `{p['name']}` | `{od['name']}` | `{od['shape']}` | `{od['dtype']}` | "
                        f"`{od['bytes_equal']}` | `{od['max_abs']:.3e}` | `{od['max_rel']:.3e}` | "
                        f"`{od['max_ulp']}` | `{od['diff_bytes']}` | `{od['mismatch_count']}` | "
                        f"`{coord_s}` | `{od['ref_digest'][:16]}` | `{od['port_digest'][:16]}` |"
                    )

        if self.static_diff:
            sd = self.static_diff
            ref_s = sd.get("ref", {})
            port_s = sd.get("port", {})
            lines.extend([
                "",
                "## Static PTX & Device Code Audit",
                "",
                "| Side | Path | Fence Lint | PDL Lint | Stack (B) | PTX Norm | PTX Bag |",
                "| --- | --- | --- | --- | --- | --- | --- |",
                f"| ref | `{ref_s.get('path', '')}` | `{ref_s.get('fence_lint', 'n/a')}` | "
                f"`{ref_s.get('pdl_lint', 'n/a')}` | `{ref_s.get('max_stack', 'n/a')}` | "
                f"`{ref_s.get('norm') or 'n/a'}` | `{ref_s.get('bag') or 'n/a'}` |",
                f"| port | `{port_s.get('path', '')}` | `{port_s.get('fence_lint', 'n/a')}` | "
                f"`{port_s.get('pdl_lint', 'n/a')}` | `{port_s.get('max_stack', 'n/a')}` | "
                f"`{port_s.get('norm') or 'n/a'}` | `{port_s.get('bag') or 'n/a'}` |",
                "",
                f"- **Normalized PTX Identical**: `{sd.get('same_norm', False)}` "
                f"(only in ref: `{sd.get('only_in_ref_count', 0)}` insns, "
                f"only in port: `{sd.get('only_in_port_count', 0)}` insns)",
            ])
        return "\n".join(lines) + "\n"

    def to_record(
        self,
        *,
        program: str | None = None,
        target: str | None = None,
        norm: str | None = None,
        bag: str | None = None,
        device: str | None = None,
        lint: dict[str, Any] | None = None,
        toolchain: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Build a Schema-3 compatible external port verification record.

        Record ``class`` is ``"same_bytes_as_ref"`` for ``bit_exact`` ports or
        ``"within_bound_of_ref"`` for bounded ports. Raises ``ValueError`` if verification failed.
        """
        if not self.passed:
            raise ValueError(
                f"refusing to build Schema-3 port record for failing audit "
                f"({self.label_port!r} vs {self.label_ref!r}: classification={self.classification!r}, "
                f"mismatches={self.mismatch_count}, nan_mismatches={self.nan_mismatch_count})"
            )

        rec_class = "same_bytes_as_ref" if self.classification == "bit_exact" else "within_bound_of_ref"
        sd_port = (self.static_diff or {}).get("port", {})
        meta = self.metadata

        eff_program = str(program or meta.get("program") or self.label_port)
        eff_target = str(target or meta.get("target") or sd_port.get("target") or "external")
        eff_norm = str(norm or meta.get("norm") or sd_port.get("norm") or _fallback_digest(self.label_port, "norm"))
        eff_bag = str(bag or meta.get("bag") or sd_port.get("bag") or _fallback_digest(self.label_port, "bag"))
        eff_device = str(device or meta.get("device") or ("cpu-static" if self.mode == "static" else "local"))

        if toolchain is not None:
            tc = dict(toolchain)
        else:
            try:
                from ...dsl._verify.records import collect_toolchain

                tc = collect_toolchain()
            except Exception:
                tc = {
                    "python": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
                    "numpy": np.__version__,
                }

        eff_lint = dict(lint) if lint is not None else {
            "kernel": sd_port.get("fence_lint", "not_checked"),
            "pdl_lint": sd_port.get("pdl_lint", "inactive"),
            "max_stack": sd_port.get("max_stack"),
        }

        probe_records: list[dict[str, Any]] = []
        for p in self.probes:
            out_digests = {k: v["port_digest"] for k, v in p["outputs"].items()}
            ref_digests = {k: v["ref_digest"] for k, v in p["outputs"].items()}
            combined_port = hashlib.sha256(json.dumps(out_digests, sort_keys=True).encode("utf-8")).hexdigest()[:24]
            combined_ref = hashlib.sha256(json.dumps(ref_digests, sort_keys=True).encode("utf-8")).hexdigest()[:24]
            probe_records.append({
                "name": p["name"],
                "seed": p["seed"],
                "shapes": p["shapes"],
                "input_digest": p["input_digest"][:24],
                "ref_output_digest": combined_ref,
                "output_digest": combined_port,
                "bytes_equal": p["bytes_equal"],
                "max_abs": p["max_abs"],
                "max_rel": p["max_rel"],
                "max_ulp": p["max_ulp"],
            })

        now_utc = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        oracle_str = (
            f"verify-port ({rec_class}): {self.label_port} vs {self.label_ref} "
            f"[suite={self.probe_suite}, diff_bytes={self.diff_bytes}, max_abs={self.max_abs:.3e}, max_ulp={self.max_ulp}]"
        )
        detail = _json_sanitize({
            "mode": self.mode,
            "classification": self.classification,
            "probe_suite": self.probe_suite,
            "label_ref": self.label_ref,
            "label_port": self.label_port,
            "atol": self.atol,
            "rtol": self.rtol,
            "max_ulp_bound": self.max_ulp_bound,
            "max_abs": self.max_abs,
            "max_rel": self.max_rel,
            "max_ulp": self.max_ulp,
            "diff_bytes": self.diff_bytes,
            "mismatch_count": self.mismatch_count,
            "nan_mismatch_count": self.nan_mismatch_count,
            "static_diff": self.static_diff,
        })

        return {
            "schema": 3,
            "class": rec_class,
            "program": eff_program,
            "target": eff_target,
            "plan": f"port:{self.label_ref}->{self.label_port}",
            "numeric_hash": str(meta.get("numeric_hash", "")),
            "norm": eff_norm,
            "bag": eff_bag,
            "deterministic": self.classification == "bit_exact",
            "probes": probe_records,
            "same_digest_as": [self.label_ref] if self.classification == "bit_exact" else [],
            "lint": eff_lint,
            "toolchain": tc,
            "verified": {
                "oracle": oracle_str,
                "check": f"verify-port:{self.label_ref}->{self.label_port}",
                "device": eff_device,
                "date": now_utc,
                "pass": True,
                "toolchain": tc,
                "matched_nonfinite_by_output": dict(self.matched_nonfinite_by_output),
                "detail": detail,
            },
            "why": f"external kernel cross-card port equivalence audit ({rec_class})",
            "history": [],
        }
