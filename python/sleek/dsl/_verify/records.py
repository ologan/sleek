# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Unified multi-target verification record schema (Schema 3) and content-only lookup.

Every verification record (committed in ``baselines/<target>/<name>.json``, cached locally in
``<store>/local_verified/``, or produced from a ``sleek.remote`` B200/B300 verdict) shares one
JSON schema (``RECORD_SCHEMA = 3``).

Key invariants:
  - Lookup is strictly by content ``(norm, bag, target)`` — NEVER by filename or program name.
    Renaming a committed record file still verifies the same PTX; placing a record with the right
    filename but a different fingerprint or target is refused.
  - Every record names its ``class`` (``exact`` | ``exact-on-product`` | ``bound`` | ``attested``;
    never ``compiled``), ``target``, unified ``toolchain``, plan-derived ``deterministic`` flag,
    ``probes`` list, ``same_digest_as`` targets, and ``verified`` oracle details, while preserving
    ``history``.
  - ``target_matches_device(target, device_arch)`` enforces hardware compatibility before launch
    (exact match for ``a``-suffixed targets; family match for ``f``-suffixed targets like ``sm_100f``).
"""
from __future__ import annotations

import datetime
import json
import os
import re
import shutil
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

RECORD_SCHEMA = 3

VALID_RECORD_CLASSES = frozenset({"contract", "exact", "exact-on-product", "bound", "attested"})

# Conservative class strength order: lower rank = weaker class (wins on fingerprint collision).
CLASS_STRENGTH_RANK: dict[str, int] = {
    "contract": -1,
    "attested": 0,
    "bound": 1,
    "exact-on-product": 2,
    "exact": 3,
}


_NOT_COUNTED_SENTINELS = frozenset({"not_counted", "not counted"})


def is_matched_nonfinite_not_counted(rec: dict[str, Any] | None) -> bool:
    """True when an older verification record marks matched non-finite counts as not yet counted."""
    if not isinstance(rec, dict):
        return False
    ver = rec.get("verified")
    if not isinstance(ver, dict):
        return False
    val = ver.get("matched_nonfinite_by_output")
    return isinstance(val, str) and val.strip().lower() in _NOT_COUNTED_SENTINELS


def count_not_counted_records(base_dir: str | Path, *, target: str = "sm_120a") -> int:
    """Count committed records under ``<base_dir>/<target>`` whose matched non-finite counts are not_counted."""
    tdir = Path(base_dir) / target
    if not tdir.is_dir():
        return 0
    cnt = 0
    for fp in sorted(tdir.glob("*.json")):
        try:
            rec = json.loads(fp.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if is_matched_nonfinite_not_counted(rec):
            cnt += 1
    return cnt


def _validate_matched_nonfinite_for_write(val: Any, program: str = "") -> dict[str, int]:
    """Validate per-output matched non-finite counts for a newly written record (refuses 'not_counted')."""
    if isinstance(val, str) and val.strip().lower() in _NOT_COUNTED_SENTINELS:
        raise ValueError(
            f"refusing to write 'not_counted' matched_nonfinite_by_output into new record {program!r}"
        )
    if val is None:
        return {}
    if not isinstance(val, dict):
        raise ValueError(
            f"matched_nonfinite_by_output for {program!r} must be a dict[str, int], got {type(val).__name__}"
        )
    out: dict[str, int] = {}
    for k, v in sorted(val.items()):
        iv = int(v)
        if iv < 0:
            raise ValueError(f"negative matched_nonfinite count {iv} for {program!r}.{k}")
        out[str(k)] = iv
    return out


def weaker_class(a: str, b: str) -> str:
    """Return the weaker of two Schema-3 verification classes (attested < bound < exact-on-product < exact)."""
    ra = CLASS_STRENGTH_RANK.get(str(a), 0)
    rb = CLASS_STRENGTH_RANK.get(str(b), 0)
    return str(a) if ra <= rb else str(b)


def result_passed(entry: dict[str, Any] | None) -> bool:
    """Canonical pass predicate for verify result entries (Step 5c small item 1).

    ``not_run_on_card`` entries carry ``"pass": None`` (JSON ``null``) and count as non-failing for
    overall catalog exit status; all other entries require ``entry.get("pass") is True``.
    """
    if not isinstance(entry, dict):
        return False
    if entry.get("status") == "not_run_on_card":
        return True
    return entry.get("pass") is True


def result_ran_and_passed(entry: dict[str, Any] | None) -> bool:
    """True iff ``entry`` actually ran on the active card and passed (excludes ``not_run_on_card``)."""
    if not isinstance(entry, dict):
        return False
    if entry.get("status") == "not_run_on_card":
        return False
    return entry.get("pass") is True

_CACHE_LOCK = threading.Lock()
_DirSig = tuple[int, tuple[tuple[str, int, int, int, int], ...]]
# Maps (dir_path_str, target) -> (sig, {(norm, bag, target, contracts, numeric_hash): (path_str, record_dict)})
_DIR_INDEX_CACHE: dict[
    tuple[str, str],
    tuple[
        _DirSig,
        dict[tuple[str, str, str, frozenset[str], str | None], tuple[str, dict[str, Any]]],
    ],
] = {}
# Maps (dir_path_str, target) -> (sig, {program_name: [(path_str, record_dict), ...]})
_DIR_BY_PROGRAM_CACHE: dict[
    tuple[str, str],
    tuple[_DirSig, dict[str, list[tuple[str, dict[str, Any]]]]],
] = {}
_COMPILER_TOOLCHAIN_CACHE: dict[str, str] | None = None
_DET_BY_NAME_CACHE: dict[str, bool] = {}


def is_deterministic_program(prog: Any, plan: Any = None) -> bool:
    """Derive execution determinism strictly from a program's ProgramGraph and plan (zero hardcoded name lists,
    zero legacy lang.Program view reads).

    Non-deterministic programs (whose output bit pattern varies with CTA arrival order or SM count):
      1. Decoupled look-back ``scan`` / ``rbk`` / ``sbk`` with floating-point ``add`` reduction.
      2. Streamed CUB floating-point sum reductions (``family == "reduction"``, ``row.stream == True``,
         ``reduce.contract == "dsl"`` with non-min/max float output).
    """
    if prog is None:
        return True
    from .._core.graph.nodes import MapOp
    from .._core.graph.program import ProgramGraph
    gr = prog if isinstance(prog, ProgramGraph) else prog.graph
    fam = gr.family
    bodies = [b for op in gr.ops if isinstance(op, MapOp) for b in op.bodies.values()]
    if fam in ("scan", "rbk", "sbk"):
        has_add = False
        for node in bodies:
            op = getattr(node, "op", None)
            attr = getattr(node, "attr", None)
            if op in ("scan", "rbk", "sbk"):
                op_kind = attr[0] if isinstance(attr, tuple) else attr
                if op_kind == "add":
                    has_add = True
                    break
        if has_add:
            for td in gr.decls:
                if td.role == "output" and td.kind == "data" and td.dtype.is_float and td.name in ("y", "aggs"):
                    return False
        return True
    if fam == "reduction":
        if plan is None:
            from .._core.plan.core import make_plan
            plan = make_plan(prog)
        if plan.get("row.stream") and plan.get("reduce.contract") == "dsl":
            # Min/max reductions are associative and bit-deterministic; float sums are SM/CTA-order dependent.
            is_minmax = any(
                getattr(node, "op", None) in ("min", "max", "rmin", "rmax", "row_min", "row_max")
                or (getattr(node, "op", None) == "reduce"
                    and getattr(node, "attr", None) in ("min", "max"))
                for node in bodies
            )
            has_float_out = any(
                td.role == "output" and td.kind == "data" and td.dtype.is_float
                for td in gr.decls
            )
            if has_float_out and not is_minmax:
                return False
    return True


def default_deterministic(program: str, *, prog: Any = None, plan: Any = None) -> bool:
    """Return plan-derived determinism flag for ``program`` (no hardcoded program-name list)."""
    if prog is not None:
        return is_deterministic_program(prog, plan)
    key = str(program)
    cached = _DET_BY_NAME_CACHE.get(key)
    if cached is not None:
        return cached
    det = True
    try:
        from .._core.catalog import load_catalog
        cat = load_catalog(None)
        if key in set(cat.names()):
            p = cat.program(key)
            det = is_deterministic_program(p, plan)
    except Exception:
        det = True
    _DET_BY_NAME_CACHE[key] = det
    return det


def infer_record_class(
    oracle: str,
    *,
    explicit: str | None = None,
    detail: Any = None,
) -> str:
    """Infer Schema-3 verification class: ``exact`` | ``exact-on-product`` | ``bound`` | ``attested``."""
    if explicit is not None:
        c = str(explicit).strip()
        if c not in VALID_RECORD_CLASSES:
            raise ValueError(f"invalid verification record class: {c!r} (expected one of {sorted(VALID_RECORD_CLASSES)})")
        return c
    s = str(oracle or "").lower()
    if "attested" in s or "external-attested" in s or "user-attested" in s:
        return "attested"
    if "sibling's accumulator" in s or "exact-on-product" in s or "on the product" in s:
        return "exact-on-product"
    if "exact mode not applicable" in s:
        return "bound"
    if (
        "exact mode in the plan's reduction order" in s
        or "exact oracle pass" in s
        or "exact: bitwise" in s
        or "bitwise" in s
        or (isinstance(detail, dict) and detail.get("max_abs_err") == 0.0 and detail.get("oracle_mode") == "exact")
    ):
        return "exact"
    return "bound"


def collect_toolchain(extra: dict[str, Any] | None = None) -> dict[str, str]:
    """Unified Schema-3 toolchain dictionary: cutlass_dsl, cuda_version, nvidia_driver, numpy, python (+ ptxas)."""
    import importlib.metadata
    info: dict[str, str] = {
        "cutlass_dsl": "",
        "cuda_version": "",
        "nvidia_driver": "",
        "numpy": "",
        "python": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
    }
    for pkg in ("nvidia-cutlass-dsl", "nvidia_cutlass_dsl", "cutlass"):
        try:
            info["cutlass_dsl"] = importlib.metadata.version(pkg)
            break
        except importlib.metadata.PackageNotFoundError:
            continue
    try:
        info["numpy"] = importlib.metadata.version("numpy")
    except importlib.metadata.PackageNotFoundError:
        pass
    from ...ptx import parse_ptxas_version

    pv = parse_ptxas_version()
    if pv["found"]:
        if pv["release"]:
            info["cuda_version"] = pv["release"]
        if pv["short"] and pv["short"] != "unknown":
            info["ptxas"] = pv["short"]
    smi = shutil.which("nvidia-smi")
    if smi:
        try:
            out = subprocess.check_output(
                [smi, "--query-gpu=driver_version", "--format=csv,noheader"],
                text=True, stderr=subprocess.DEVNULL, timeout=5,
            ).strip()
            if out:
                drv = out.splitlines()[0].strip()
                info["nvidia_driver"] = drv
                info["cuda_driver"] = drv
        except (OSError, subprocess.SubprocessError):
            pass
    if extra:
        for k, v in extra.items():
            if v is not None and str(v) != "":
                info[str(k)] = str(v)
        if info.get("cuda_driver") and not info.get("nvidia_driver"):
            info["nvidia_driver"] = info["cuda_driver"]
    return info


def active_compiler_toolchain(*, refresh: bool = False) -> dict[str, str]:
    """Return cached active compiler versions (``ptxas`` and ``cutlass_dsl``) without invoking ``nvidia-smi``."""
    global _COMPILER_TOOLCHAIN_CACHE
    with _CACHE_LOCK:
        if not refresh and _COMPILER_TOOLCHAIN_CACHE is not None:
            return dict(_COMPILER_TOOLCHAIN_CACHE)
    import importlib.metadata

    info: dict[str, str] = {}
    for pkg in ("nvidia-cutlass-dsl", "nvidia_cutlass_dsl", "cutlass"):
        try:
            ver = importlib.metadata.version(pkg)
            if ver:
                info["cutlass_dsl"] = str(ver)
            break
        except importlib.metadata.PackageNotFoundError:
            continue
    try:
        from ...ptx import parse_ptxas_version

        pv = parse_ptxas_version()
        if pv.get("found") and pv.get("short") and pv["short"] != "unknown":
            info["ptxas"] = str(pv["short"])
    except Exception:
        pass
    with _CACHE_LOCK:
        _COMPILER_TOOLCHAIN_CACHE = dict(info)
    return dict(info)


def extract_compiler_toolchain(rec: dict[str, Any]) -> dict[str, str]:
    """Extract normalized ``ptxas`` and ``cutlass_dsl`` strings from a verification record."""
    tc = rec.get("toolchain")
    if not isinstance(tc, dict) or not tc:
        ver = rec.get("verified")
        tc = ver.get("toolchain") if isinstance(ver, dict) else None
    if not isinstance(tc, dict):
        return {}
    out: dict[str, str] = {}
    for key in ("ptxas", "cutlass_dsl"):
        val = tc.get(key)
        if isinstance(val, str) and val.strip():
            out[key] = val.strip()
    return out


_extract_compiler_toolchain = extract_compiler_toolchain


def parse_arch_cc(arch: str) -> tuple[int, int, str]:
    """Parse ``sm_120a`` / ``sm_100f`` / ``sm_103a`` into ``(major, minor, suffix)``."""
    m = re.fullmatch(r"sm_(\d+)(\d)([af]?)", str(arch or "").strip())
    if not m:
        raise ValueError(f"invalid CUDA target architecture: {arch!r}")
    return int(m.group(1)), int(m.group(2)), m.group(3)


def target_matches_device(record_target: str, device_arch: str) -> bool:
    """Return True if a kernel built for ``record_target`` may run on ``device_arch``.

    Exact match is required for ``a``-suffixed architecture-specific builds (``sm_120a``, ``sm_100a``,
    ``sm_103a``). Family builds ending in ``f`` (e.g. ``sm_100f``) accept any device in the same
    major architecture family with minor >= target minor (e.g. 10.0 B200 and 10.3 B300).
    """
    if not record_target or not device_arch:
        return False
    try:
        rmaj, rmin, rsuf = parse_arch_cc(record_target)
        dmaj, dmin, _ = parse_arch_cc(device_arch)
    except ValueError:
        return False
    if rsuf == "f":
        return dmaj == rmaj and dmin >= rmin
    return dmaj == rmaj and dmin == rmin


def card_for_device_arch(device_arch: str | None) -> str | None:
    """Map an active CUDA device architecture (e.g. ``sm_100a``, ``sm_103a``, ``sm_120a``) to its ``CARDS`` key."""
    if not device_arch:
        return None
    from .._core.base import CARDS
    arch = str(device_arch).strip()
    for key, card in CARDS.items():
        if card.arch == arch:
            return key
    try:
        maj, min_, _ = parse_arch_cc(arch)
        exact = f"sm_{maj}{min_}a"
        for key, card in CARDS.items():
            if card.arch == exact:
                return key
    except ValueError:
        pass
    return None


def active_device_arch() -> str | None:
    """Return active CUDA device arch string like ``sm_120a``, or None if no CUDA device is active."""
    import sys
    if os.environ.get("CUDA_VISIBLE_DEVICES") == "":
        return None
    native = sys.modules.get("sleek._native")
    if native is not None:
        try:
            if native.device_count() <= 0:
                return None
            maj = int(native.device_attribute(75))  # CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR
            min_ = int(native.device_attribute(76))  # CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR
            return f"sm_{maj}{min_}a"
        except Exception:
            return None
    # Fallback via CUDA driver shared library (zero upward import into sleek)
    try:
        import ctypes
        lib = ctypes.CDLL("libcuda.so.1")
        if lib.cuInit(0) != 0:
            return None
        cnt = ctypes.c_int(0)
        if lib.cuDeviceGetCount(ctypes.byref(cnt)) != 0 or cnt.value <= 0:
            return None
        dev = ctypes.c_int(0)
        if lib.cuDeviceGet(ctypes.byref(dev), 0) != 0:
            return None
        maj, min_ = ctypes.c_int(0), ctypes.c_int(0)
        if lib.cuDeviceGetAttribute(ctypes.byref(maj), 75, dev) != 0:
            return None
        if lib.cuDeviceGetAttribute(ctypes.byref(min_), 76, dev) != 0:
            return None
        return f"sm_{maj.value}{min_.value}a"
    except Exception:
        return None


def is_valid_record(
    rec: Any,
    *,
    norm: str | None = None,
    bag: str | None = None,
    target: str | None = None,
    numeric_hash: str | None = None,
) -> bool:
    """Check whether ``rec`` is a valid oracle-backed C5 verification record."""
    if not isinstance(rec, dict):
        return False
    r_norm = rec.get("norm")
    r_bag = rec.get("bag")
    r_target = rec.get("target")
    if not (isinstance(r_norm, str) and r_norm and isinstance(r_bag, str) and r_bag and isinstance(r_target, str) and r_target):
        return False
    if norm is not None and r_norm != norm:
        return False
    if bag is not None and r_bag != bag:
        return False
    if target is not None and r_target != target:
        return False
    if numeric_hash is not None and rec.get("numeric_hash") != numeric_hash:
        return False
    # Reject malformed or empty explicit verified_on lists (fail-closed card guard)
    if "verified_on" in rec and rec["verified_on"] is not None:
        v_on = rec["verified_on"]
        if not (isinstance(v_on, list) and len(v_on) > 0 and all(isinstance(c, str) and c.strip() for c in v_on)):
            return False
    # Reject non-launchable classes (e.g. CPU-only fingerprint pins in pins/<target>/)
    rec_class = rec.get("class")
    if rec_class is not None and (not isinstance(rec_class, str) or rec_class not in VALID_RECORD_CLASSES):
        return False
    # strict validation for "contract" records (non-empty contracts, domain, both statements, all 3 probe classes)
    if rec_class == "contract":
        contracts = rec.get("contracts")
        domain = rec.get("domain")
        stmts = rec.get("verified_statements")
        pclasses = rec.get("probe_classes")
        if not (isinstance(contracts, list) and contracts and all(isinstance(c, str) and c for c in contracts)):
            return False
        if not (isinstance(domain, dict) and domain):
            return False
        if not (isinstance(stmts, dict) and isinstance(stmts.get("vs_contract_oracle"), dict)
                and stmts["vs_contract_oracle"].get("pass") is True
                and isinstance(stmts.get("vs_uncontracted_f64"), dict)
                and stmts["vs_uncontracted_f64"].get("pass") is True):
            return False
        if not (isinstance(pclasses, dict)
                and isinstance(pclasses.get("in_domain_random"), dict) and pclasses["in_domain_random"].get("pass") is True
                and isinstance(pclasses.get("in_domain_adversarial"), dict) and pclasses["in_domain_adversarial"].get("pass") is True
                and pclasses["in_domain_adversarial"].get("non_exact_witness") is True
                and isinstance(pclasses.get("out_of_domain_discrimination"), dict) and pclasses["out_of_domain_discrimination"].get("pass") is True):
            return False
    # Must carry an oracle-backed verification summary with explicit pass == True
    ver = rec.get("verified")
    if isinstance(ver, dict):
        oracle_ok = bool(str(ver.get("oracle") or ver.get("check") or "").strip())
        passed = ver.get("pass") is True
        return oracle_ok and passed
    # Local schema-1 backward check (oracle field at top level)
    return bool(str(rec.get("oracle", "")).strip())


def _materialize_alternate_view(
    parent: dict[str, Any],
    alt: Any,
    *,
    target: str | None = None,
) -> dict[str, Any] | None:
    """Validate and materialize one ``alternates`` entry into a standalone Schema-3 record view.

    Every alternate must carry its own ``(norm, bag)`` fingerprint and its own passing oracle
    ``verified`` block (never inherited from ``parent``), stay on the same ``(program, target,
    plan, numeric_hash, deterministic, contracts, domain)``, enforce non-empty ``verified_on``
    when present, and never use a non-launchable class.
    """
    if not isinstance(parent, dict) or not isinstance(alt, dict):
        return None
    parent_target = parent.get("target")
    if not (isinstance(parent_target, str) and parent_target):
        return None
    alt_target = alt.get("target")
    if alt_target is not None and str(alt_target) != parent_target:
        return None
    if target is not None and parent_target != target:
        return None
    alt_norm = alt.get("norm")
    alt_bag = alt.get("bag")
    if not (isinstance(alt_norm, str) and alt_norm and isinstance(alt_bag, str) and alt_bag):
        return None
    alt_ver = alt.get("verified")
    if not isinstance(alt_ver, dict):
        return None
    if alt_ver.get("pass") is not True or not str(alt_ver.get("oracle") or alt_ver.get("check") or "").strip():
        return None

    parent_prog = str(parent.get("program") or "")
    alt_prog = alt.get("program")
    if alt_prog is not None and str(alt_prog) != parent_prog:
        return None

    parent_plan = str(parent.get("plan") or "")
    alt_plan = alt.get("plan")
    if alt_plan is not None and str(alt_plan) != parent_plan:
        return None

    parent_nh = str(parent.get("numeric_hash") or "")
    alt_nh = alt.get("numeric_hash")
    if alt_nh is not None and str(alt_nh) != parent_nh:
        return None

    parent_det = bool(parent.get("deterministic", True))
    if "deterministic" in alt:
        if not isinstance(alt["deterministic"], bool) or alt["deterministic"] != parent_det:
            return None

    parent_is_contract = parent.get("class") == "contract"
    alt_cls = alt.get("class")
    if alt_cls is not None and (not isinstance(alt_cls, str) or alt_cls not in VALID_RECORD_CLASSES):
        return None
    eff_contracts: list[str] = []
    parent_dom: dict[str, Any] = {}
    if parent_is_contract:
        if alt_cls != "contract":
            return None
        raw_parent_c = parent.get("contracts")
        if not (isinstance(raw_parent_c, list) and raw_parent_c and all(isinstance(c, str) and c for c in raw_parent_c)):
            return None
        raw_parent_dom = parent.get("domain")
        if not (isinstance(raw_parent_dom, dict) and raw_parent_dom):
            return None
        parent_dom = dict(raw_parent_dom)
        parent_contracts = frozenset(raw_parent_c)
        if "contracts" in alt and alt["contracts"] is not None:
            raw_c = alt["contracts"]
            if not (isinstance(raw_c, list) and raw_c and all(isinstance(c, str) and c for c in raw_c)):
                return None
            eff_contracts = list(raw_c)
        else:
            eff_contracts = list(raw_parent_c)
        if frozenset(eff_contracts) != parent_contracts:
            return None
        if "domain" in alt and alt["domain"] is not None:
            if not isinstance(alt["domain"], dict) or alt["domain"] != parent_dom:
                return None
    else:
        if (
            alt_cls == "contract"
            or ("contracts" in alt and alt["contracts"] is not None)
            or ("domain" in alt and alt["domain"] is not None)
        ):
            return None

    raw_probes = alt.get("probes")
    if raw_probes is not None and not isinstance(raw_probes, list):
        return None
    raw_same = alt.get("same_digest_as")
    if raw_same is not None and not isinstance(raw_same, list):
        return None
    raw_lint = alt.get("lint")
    if raw_lint is not None and not isinstance(raw_lint, dict):
        return None
    raw_tc = alt.get("toolchain")
    if raw_tc is not None and not isinstance(raw_tc, dict):
        return None
    alt_tc = raw_tc if isinstance(raw_tc, dict) else (
        alt_ver.get("toolchain") if isinstance(alt_ver.get("toolchain"), dict) else {}
    )

    view: dict[str, Any] = {
        "schema": parent.get("schema", RECORD_SCHEMA),
        "program": parent_prog,
        "target": parent_target,
        "norm": alt_norm,
        "bag": alt_bag,
        "plan": parent_plan,
        "numeric_hash": parent_nh,
        "class": (
            str(alt_cls)
            if alt_cls is not None
            else infer_record_class(alt_ver.get("oracle") or alt_ver.get("check") or "", detail=alt_ver.get("detail"))
        ),
        "deterministic": parent_det,
        "probes": list(raw_probes) if raw_probes is not None else [],
        "same_digest_as": list(raw_same) if raw_same is not None else [],
        "lint": dict(raw_lint) if raw_lint is not None else {},
        "toolchain": dict(alt_tc),
        "verified": dict(alt_ver),
    }
    if alt.get("why"):
        view["why"] = str(alt["why"])
    if parent_is_contract:
        view["contracts"] = eff_contracts
        view["domain"] = parent_dom
        view["verified_statements"] = alt.get("verified_statements")
        view["probe_classes"] = alt.get("probe_classes")
    parent_has_von = "verified_on" in parent and parent["verified_on"] is not None
    if parent_has_von:
        p_von = parent["verified_on"]
        if not (isinstance(p_von, list) and len(p_von) > 0 and all(isinstance(c, str) and c.strip() for c in p_von)):
            return None
    if "verified_on" in alt and alt["verified_on"] is not None:
        alt_v_on = alt["verified_on"]
        if not (
            isinstance(alt_v_on, list)
            and len(alt_v_on) > 0
            and all(isinstance(c, str) and c.strip() for c in alt_v_on)
        ):
            return None
        view["verified_on"] = [c.strip() for c in alt_v_on]
    elif parent_has_von:
        view["verified_on"] = [c.strip() for c in parent["verified_on"]]

    if not is_valid_record(view, target=parent_target):
        return None
    return view


def iter_valid_record_views(rec: Any, *, target: str | None = None) -> list[dict[str, Any]]:
    """Return ``[rec, *valid_alternates]`` for a valid Schema-3 record, or ``[]`` if ``rec`` is invalid."""
    if not is_valid_record(rec, target=target):
        return []
    views = [rec]
    alts = rec.get("alternates")
    if isinstance(alts, list):
        for alt in alts:
            view = _materialize_alternate_view(rec, alt, target=target)
            if view is not None:
                views.append(view)
    return views


def add_verified_alternate(primary: dict[str, Any], alternate: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of ``primary`` preserving ``alternate`` (and its valid alternates) under ``alternates``.

    Enforces identical ``(program, target, plan, numeric_hash, contracts)`` and full oracle validity on
    every alternate entry; skips entries whose ``(norm, bag)`` already equals ``primary`` or an existing
    alternate. Never mutates ``primary`` or ``alternate`` in place.
    """
    if not is_valid_record(primary):
        raise ValueError(f"primary record for {primary.get('program')!r} is not a valid verification record")
    if not is_valid_record(alternate):
        raise ValueError(f"alternate record for {alternate.get('program')!r} is not a valid verification record")
    for field in ("program", "target", "plan", "numeric_hash"):
        pv = str(primary.get(field) or "")
        av = str(alternate.get(field) or "")
        if pv != av:
            raise ValueError(
                f"cannot attach alternate for {primary.get('program')!r}: {field} mismatch ({av!r} != {pv!r})"
            )
    if bool(primary.get("deterministic", True)) != bool(alternate.get("deterministic", True)):
        raise ValueError(
            f"cannot attach alternate for {primary.get('program')!r}: deterministic mismatch "
            f"({alternate.get('deterministic')!r} != {primary.get('deterministic')!r})"
        )
    p_is_c = primary.get("class") == "contract"
    a_is_c = alternate.get("class") == "contract"
    p_c = frozenset(primary.get("contracts") or ()) if p_is_c else frozenset()
    a_c = frozenset(alternate.get("contracts") or ()) if a_is_c else frozenset()
    if p_is_c != a_is_c or p_c != a_c:
        raise ValueError(
            f"cannot attach alternate for {primary.get('program')!r}: contract metadata mismatch"
        )
    if p_is_c and primary.get("domain") != alternate.get("domain"):
        raise ValueError(
            f"cannot attach alternate for {primary.get('program')!r}: contract domain mismatch"
        )

    out = dict(primary)
    seen: set[tuple[str, str]] = {(str(primary["norm"]), str(primary["bag"]))}
    merged: list[dict[str, Any]] = []

    def _strip_alt(entry: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in entry.items() if k not in ("alternates", "history")}

    candidates: list[dict[str, Any]] = []
    if isinstance(primary.get("alternates"), list):
        candidates.extend(a for a in primary["alternates"] if isinstance(a, dict))
    candidates.append(alternate)
    if isinstance(alternate.get("alternates"), list):
        candidates.extend(a for a in alternate["alternates"] if isinstance(a, dict))

    for cand in candidates:
        view = _materialize_alternate_view(primary, cand, target=str(primary["target"]))
        if view is None:
            continue
        fp = (str(view["norm"]), str(view["bag"]))
        if fp in seen:
            continue
        seen.add(fp)
        merged.append(_strip_alt(view))

    if merged:
        out["alternates"] = merged
    else:
        out.pop("alternates", None)
    return out


def record_path(base_dir: str | Path, name: str, target: str) -> Path:
    """Canonical committed record path: ``<base_dir>/<target>/<name>.json``."""
    t = re.sub(r"[^a-zA-Z0-9_.-]+", "_", str(target))
    return Path(base_dir) / t / f"{name}.json"


def _scan_dir_indices(
    base_dir: Path,
    target: str,
) -> tuple[
    dict[tuple[str, str, str, frozenset[str], str | None], tuple[str, dict[str, Any]]],
    dict[str, list[tuple[str, dict[str, Any]]]],
]:
    """Build or fetch mtime-validated content index and program index for ``(base_dir, target)``."""
    t_clean = re.sub(r"[^a-zA-Z0-9_.-]+", "_", str(target))
    tdir = base_dir / t_clean
    scan_dir = tdir if tdir.is_dir() else (base_dir if base_dir.is_dir() else None)
    if scan_dir is None:
        return {}, {}
    try:
        st = scan_dir.stat()
        scanned: list[tuple[os.DirEntry[str], tuple[str, int, int, int, int]]] = []
        with os.scandir(scan_dir) as it:
            for e in it:
                if not e.name.endswith(".json"):
                    continue
                try:
                    if not e.is_file():
                        continue
                    s = e.stat()
                except OSError:
                    continue
                scanned.append((e, (e.name, s.st_mtime_ns, s.st_ctime_ns, s.st_size, s.st_ino)))
    except OSError:
        return {}, {}
    scanned.sort(key=lambda item: item[1][0])
    entries = [item[0] for item in scanned]
    entry_sig = tuple(item[1] for item in scanned)
    sig = (st.st_mtime_ns, entry_sig)
    cache_key = (str(scan_dir), target)
    with _CACHE_LOCK:
        cached_idx = _DIR_INDEX_CACHE.get(cache_key)
        cached_prog = _DIR_BY_PROGRAM_CACHE.get(cache_key)
        if cached_idx is not None and cached_prog is not None and cached_idx[0] == sig and cached_prog[0] == sig:
            return cached_idx[1], cached_prog[1]

    idx: dict[tuple[str, str, str, frozenset[str], str | None], tuple[str, dict[str, Any]]] = {}
    by_prog: dict[str, list[tuple[str, dict[str, Any]]]] = {}
    for ent in entries:
        try:
            with open(ent.path, encoding="utf-8") as fh:
                rec = json.load(fh)
            views = iter_valid_record_views(rec, target=target)
        except (OSError, ValueError, TypeError):
            continue
        if not views:
            continue
        prog_name = rec.get("program")
        if isinstance(prog_name, str) and prog_name:
            by_prog.setdefault(prog_name, []).append((ent.path, rec))
        for view in views:
            rec_contracts = frozenset(view.get("contracts") or ()) if view.get("class") == "contract" else frozenset()
            rec_nh = view.get("numeric_hash")
            rec_nh_key = str(rec_nh) if isinstance(rec_nh, str) and rec_nh else None
            keys_to_index = [(view["norm"], view["bag"], view["target"], rec_contracts, None)]
            if rec_nh_key is not None:
                keys_to_index.append((view["norm"], view["bag"], view["target"], rec_contracts, rec_nh_key))
            cur_rank = CLASS_STRENGTH_RANK.get(str(view.get("class", "bound")), 0)
            for k in keys_to_index:
                prev = idx.get(k)
                if prev is None or cur_rank < CLASS_STRENGTH_RANK.get(str(prev[1].get("class", "bound")), 0):
                    idx[k] = (ent.path, view)

    with _CACHE_LOCK:
        _DIR_INDEX_CACHE[cache_key] = (sig, idx)
        _DIR_BY_PROGRAM_CACHE[cache_key] = (sig, by_prog)
    return idx, by_prog


def _scan_dir_for_target(
    base_dir: Path, target: str
) -> dict[tuple[str, str, str, frozenset[str], str | None], tuple[str, dict[str, Any]]]:
    """Build or fetch mtime-validated content index ``(norm, bag, target, contracts, numeric_hash) -> (path, record)``."""
    return _scan_dir_indices(base_dir, target)[0]


def _scan_dir_by_program(base_dir: Path, target: str) -> dict[str, list[tuple[str, dict[str, Any]]]]:
    """Build or fetch mtime-validated program index ``program -> [(path, record), ...]`` for diagnostics only."""
    return _scan_dir_indices(base_dir, target)[1]


def invalidate_cache() -> None:
    """Clear the in-memory content index and compiler-toolchain caches (for tests or after writing records)."""
    global _COMPILER_TOOLCHAIN_CACHE
    with _CACHE_LOCK:
        _DIR_INDEX_CACHE.clear()
        _DIR_BY_PROGRAM_CACHE.clear()
        _COMPILER_TOOLCHAIN_CACHE = None


def find_verified(
    norm: str,
    bag: str,
    target: str,
    search_dirs: list[str | Path] | tuple[str | Path, ...],
    *,
    required_contracts: tuple[str, ...] | list[str] | frozenset[str] = (),
    numeric_hash: str | None = None,
) -> tuple[str, dict[str, Any]] | None:
    """Strictly content-keyed lookup by ``(norm, bag, target, required_contracts[, numeric_hash])``.

    Guaranteed lookup isolation:
      - Matches exact primary records or validated oracle-backed ``alternates`` entries only.
      - Contract-free lookups (``required_contracts=()``) NEVER return a ``class='contract'`` record.
      - Contract lookups ONLY match a ``class='contract'`` record with the exact same contract set.
      - When ``numeric_hash`` is provided, only records matching that exact ``numeric_hash`` are returned
        (disambiguating distinct programs that compile to identical PTX on a target).
    """
    if not norm or not bag or not target:
        return None
    req = frozenset(str(c) for c in required_contracts if c)
    nh_key = str(numeric_hash) if numeric_hash is not None else None
    key = (str(norm), str(bag), str(target), req, nh_key)
    for d in search_dirs:
        if not d:
            continue
        p = Path(d)
        idx = _scan_dir_for_target(p, str(target))
        hit = idx.get(key)
        if hit is not None:
            return hit
    return None


def diagnose_toolchain_drift(
    program: str,
    target: str,
    search_dirs: list[str | Path] | tuple[str | Path, ...],
    *,
    norm: str,
    bag: str,
    plan_hash: str | None = None,
    numeric_hash: str | None = None,
    required_contracts: tuple[str, ...] | list[str] | frozenset[str] = (),
    active_toolchain: dict[str, str] | None = None,
) -> tuple[str, dict[str, Any]] | None:
    """Diagnose fail-closed PTX mismatch caused by a ``ptxas`` or ``cutlass_dsl`` toolchain upgrade.

    Diagnostic-only: NEVER authorizes a launch. Called only after strict content-keyed
    ``find_verified()`` returns ``None``. Returns ``(message, record)`` when a valid committed record
    for ``(program, target)`` matches the manifest's contracts/plan/numeric hash yet was verified on a
    different compiler toolchain (and no primary or alternate view covers the active toolchain).
    """
    if not program or not target:
        return None
    cur_tc = dict(active_toolchain) if active_toolchain is not None else active_compiler_toolchain()
    cur_ptxas = str(cur_tc.get("ptxas") or "").strip()
    cur_cutlass = str(cur_tc.get("cutlass_dsl") or "").strip()
    if not cur_ptxas and not cur_cutlass:
        return None
    req = frozenset(str(c) for c in required_contracts if c)
    want_plan = str(plan_hash) if plan_hash else None
    want_nh = str(numeric_hash) if numeric_hash else None

    for d in search_dirs:
        if not d:
            continue
        by_prog = _scan_dir_by_program(Path(d), str(target))
        for _path, rec in by_prog.get(str(program), ()):
            rec_contracts = frozenset(rec.get("contracts") or ()) if rec.get("class") == "contract" else frozenset()
            if rec_contracts != req:
                continue
            if want_nh and str(rec.get("numeric_hash") or "") != want_nh:
                continue
            if want_plan and str(rec.get("plan") or "") != want_plan:
                continue
            views = iter_valid_record_views(rec, target=str(target))
            if not views:
                continue
            if any(v["norm"] == norm and v["bag"] == bag for v in views):
                continue

            ptxas_seen: list[str] = []
            cutlass_seen: list[str] = []
            active_covered = False
            for view in views:
                vtc = extract_compiler_toolchain(view)
                vp = vtc.get("ptxas", "")
                vc = vtc.get("cutlass_dsl", "")
                if vp and vp not in ptxas_seen:
                    ptxas_seen.append(vp)
                if vc and vc not in cutlass_seen:
                    cutlass_seen.append(vc)
                has_any_tc = bool(vp or vc)
                ptxas_ok = (not cur_ptxas) or (not vp) or (vp == cur_ptxas)
                cutlass_ok = (not cur_cutlass) or (not vc) or (vc == cur_cutlass)
                if has_any_tc and ptxas_ok and cutlass_ok:
                    active_covered = True
            if active_covered:
                continue

            ptxas_drifted = bool(cur_ptxas and ptxas_seen and cur_ptxas not in ptxas_seen)
            cutlass_drifted = bool(cur_cutlass and cutlass_seen and cur_cutlass not in cutlass_seen)
            if ptxas_drifted:
                rec_p = ", ".join(ptxas_seen)
                extra_c = f" (cutlass_dsl {', '.join(cutlass_seen)} -> {cur_cutlass})" if cutlass_drifted else ""
                msg = (
                    f"ptxas toolchain drift: committed baseline was verified on ptxas {rec_p}, "
                    f"current is {cur_ptxas}{extra_c} "
                    f"(got norm={norm} bag={bag}, baseline norm={rec['norm']} bag={rec['bag']}); "
                    "run verify_local_kernel() or refresh baselines"
                )
                return msg, rec
            if cutlass_drifted:
                rec_c = ", ".join(cutlass_seen)
                msg = (
                    f"cutlass_dsl toolchain drift: committed baseline was verified on cutlass_dsl {rec_c}, "
                    f"current is {cur_cutlass} "
                    f"(got norm={norm} bag={bag}, baseline norm={rec['norm']} bag={rec['bag']}); "
                    "run verify_local_kernel() or refresh baselines"
                )
                return msg, rec
    return None


def make_contract_record(
    *,
    program: str,
    target: str,
    norm: str,
    bag: str,
    plan: str,
    contracts: list[str] | tuple[str, ...],
    domain: dict[str, Any],
    verified_statements: dict[str, Any],
    probe_classes: dict[str, Any],
    lint: dict[str, Any],
    device: str,
    toolchain: dict[str, Any],
    why: str,
    source: str = "",
    date: str | None = None,
    log: str = "",
    check: str | None = None,
    detail: Any = None,
    history: list[str] | None = None,
    probes: list[dict[str, Any]] | None = None,
    numeric_hash: str = "",
) -> dict[str, Any]:
    """Build a Schema-3 ``class='contract'`` verification record."""
    v_dict: dict[str, Any] = {
        "oracle": f"contract({','.join(sorted(set(contracts)))})",
        "check": str(check) if check else f"contract-verify:{program}",
        "device": str(device),
        "date": str(date) if date else datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d"),
        "pass": True,
        "why": str(why),
    }
    if source:
        v_dict["source"] = str(source)
    if log:
        v_dict["log"] = str(log)
    if detail is not None:
        v_dict["detail"] = detail
    v_dict["matched_nonfinite_by_output"] = _validate_matched_nonfinite_for_write(
        v_dict.get("matched_nonfinite_by_output"), program
    )
    rec = {
        "schema": RECORD_SCHEMA,
        "program": str(program),
        "target": str(target),
        "norm": str(norm),
        "bag": str(bag),
        "plan": str(plan),
        "numeric_hash": str(numeric_hash),
        "class": "contract",
        "contracts": sorted(set(str(c) for c in contracts)),
        "domain": dict(domain),
        "verified_statements": dict(verified_statements),
        "probe_classes": dict(probe_classes),
        "lint": dict(lint),
        "deterministic": True,
        "same_digest_as": [],
        "probes": list(probes or []),
        "toolchain": dict(toolchain),
        "source": str(source),
        "verified": v_dict,
        "history": list(history or []),
    }
    if not is_valid_record(rec, target=target):
        raise ValueError(f"make_contract_record({program!r}): record failed BR contract schema validation")
    return rec


def make_record(
    *,
    program: str,
    target: str,
    norm: str,
    bag: str,
    plan: str,
    lint: dict[str, Any],
    oracle: str,
    device: str,
    toolchain: dict[str, Any],
    why: str,
    detail: Any = None,
    shapes: Any = None,
    seeds: Any = None,
    log: str = "",
    source: str = "",
    date: str | None = None,
    deterministic: bool | None = None,
    history: list[str] | None = None,
    record_class: str | None = None,
    probes: list[dict[str, Any]] | None = None,
    same_digest_as: list[str] | None = None,
    verified_on: list[str] | None = None,
    prog: Any = None,
    plan_obj: Any = None,
    matched_nonfinite_by_output: Any = None,
    numeric_hash: str = "",
) -> dict[str, Any]:
    """Construct a canonical Schema-3 verification record."""
    if not target or not str(target).strip():
        raise ValueError("verification record requires an explicit target")
    if not oracle or not str(oracle).strip():
        raise ValueError("verification record requires a non-empty oracle description")
    if date is None:
        date = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    if not numeric_hash and plan_obj is not None and hasattr(plan_obj, "numeric_hash"):
        numeric_hash = str(plan_obj.numeric_hash())
    det = default_deterministic(program, prog=prog, plan=plan_obj) if deterministic is None else bool(deterministic)
    cls = infer_record_class(oracle, explicit=record_class, detail=detail)
    tc = dict(toolchain or {})
    if "cuda_driver" in tc and not tc.get("nvidia_driver"):
        tc["nvidia_driver"] = tc["cuda_driver"]
    mnf_clean = _validate_matched_nonfinite_for_write(matched_nonfinite_by_output, program)
    ver: dict[str, Any] = {
        "check": str(oracle),
        "oracle": str(oracle),
        "device": str(device),
        "date": str(date),
        "pass": True,
        "toolchain": dict(tc),
        "matched_nonfinite_by_output": mnf_clean,
    }
    if detail is not None:
        ver["detail"] = detail
    if shapes is not None:
        ver["shapes"] = shapes
    if seeds is not None:
        ver["seeds"] = seeds
    if log:
        ver["log"] = str(log)
    if source:
        ver["source"] = str(source)
    rec = {
        "schema": RECORD_SCHEMA,
        "class": cls,
        "program": str(program),
        "target": str(target),
        "plan": str(plan),
        "numeric_hash": str(numeric_hash),
        "bag": str(bag),
        "norm": str(norm),
        "deterministic": det,
        "probes": list(probes or []),
        "same_digest_as": list(same_digest_as or []),
        "lint": dict(lint or {}),
        "toolchain": tc,
        "verified": ver,
        "why": str(why),
        "history": list(history or []),
    }
    if verified_on is not None:
        rec["verified_on"] = [str(c) for c in verified_on]
    return rec


def write_record(path: str | Path, rec: dict[str, Any]) -> Path:
    """Atomically write a Schema-3 verification record and invalidate the directory index cache."""
    if not is_valid_record(rec):
        raise ValueError(f"refusing to write invalid verification record for {rec.get('program')!r}")
    ver = rec.get("verified")
    if isinstance(ver, dict) and "matched_nonfinite_by_output" in ver:
        _validate_matched_nonfinite_for_write(ver["matched_nonfinite_by_output"], str(rec.get("program", "")))
    if "alternates" in rec:
        alts = rec["alternates"]
        if not isinstance(alts, list):
            raise ValueError(f"refusing to write record with non-list alternates for {rec.get('program')!r}")
        for idx_alt, alt in enumerate(alts):
            view = _materialize_alternate_view(rec, alt, target=str(rec.get("target") or ""))
            if view is None:
                raise ValueError(
                    f"refusing to write record with invalid alternate[{idx_alt}] for {rec.get('program')!r}"
                )
            aver = view.get("verified")
            if isinstance(aver, dict) and "matched_nonfinite_by_output" in aver:
                _validate_matched_nonfinite_for_write(
                    aver["matched_nonfinite_by_output"], f"{rec.get('program', '')}.alternates[{idx_alt}]"
                )
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f"{p.name}.tmp.{os.getpid()}.{threading.get_ident()}")
    tmp.write_text(json.dumps(rec, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, p)
    invalidate_cache()
    return p


def write_production_record(
    base_dir: str | Path,
    *,
    program: str,
    target: str,
    norm: str,
    bag: str,
    plan: str,
    lint: dict[str, Any],
    oracle: str,
    device: str,
    why: str,
    probes: list[dict[str, Any]],
    same_digest_as: list[str],
    remote_class: str,
    desk_target: str = "sm_120a",
    remote_drivers: dict[str, str] | None = None,
    detail: Any = None,
    shapes: Any = None,
    seeds: Any = None,
    source: str = "",
    deterministic: bool = True,
    toolchain: dict[str, Any] | None = None,
    verified_on: list[str] | None = None,
    history: list[str] | None = None,
    allow_no_desk: bool = False,
    numeric_hash: str = "",
) -> Path:
    """Canonical harness writer for production (e.g. ``sm_100f``) Schema-3 records.

    Invariant: a remote digest-equality check transfers the desk record's verification class and
    NEVER raises it. If the desk record for ``program`` at ``desk_target`` is ``exact-on-product``
    or ``bound``, the production record inherits ``weaker_class(desk_class, remote_class)``.
    ``allow_no_desk=True`` is permitted strictly for target-only programs that refuse ``desk_target``.
    """
    desk_path = record_path(base_dir, program, desk_target)
    if not desk_path.is_file():
        if not allow_no_desk:
            raise FileNotFoundError(
                f"write_production_record({program!r}): missing desk record {desk_path} to inherit class from"
            )
        inherited_cls = remote_class
    else:
        desk_rec = json.loads(desk_path.read_text(encoding="utf-8"))
        if not is_valid_record(desk_rec, target=desk_target):
            raise ValueError(f"write_production_record({program!r}): invalid desk record {desk_path}")
        desk_cls = str(desk_rec.get("class", "bound"))
        inherited_cls = weaker_class(desk_cls, remote_class)
        if not numeric_hash:
            numeric_hash = str(desk_rec.get("numeric_hash") or "")

    tc = dict(toolchain if toolchain is not None else collect_toolchain())
    if remote_drivers:
        for k, v in remote_drivers.items():
            if v:
                tc[str(k)] = str(v)

    rec = make_record(
        program=program,
        target=target,
        norm=norm,
        bag=bag,
        plan=plan,
        lint=lint,
        oracle=oracle,
        device=device,
        toolchain=tc,
        why=why,
        detail=detail,
        shapes=shapes,
        seeds=seeds,
        source=source,
        deterministic=deterministic,
        record_class=inherited_cls,
        probes=probes,
        same_digest_as=same_digest_as,
        verified_on=verified_on,
        history=history,
        numeric_hash=numeric_hash,
    )
    return write_record(record_path(base_dir, program, target), rec)


def stamp_desk_probes_from_ledger(
    ledger_entries: dict[str, dict[str, Any]],
    base_dir: str | Path,
    *,
    target: str = "sm_120a",
) -> tuple[int, int]:
    """Populate ``probes`` on committed desk records from a poison-checked digest ledger.

    Only updates records whose committed ``(norm, bag)`` exactly matches the ledger's ``(ptx_norm, ptx_bag)``
    and whose ledger status is ``"ok"``. Returns ``(updated_count, skipped_count)``.
    """
    updated = skipped = 0
    for name, ent in sorted(ledger_entries.items()):
        if ent.get("status") != "ok":
            skipped += 1
            continue
        p = record_path(base_dir, name, target)
        if not p.is_file():
            skipped += 1
            continue
        rec = json.loads(p.read_text(encoding="utf-8"))
        if rec.get("norm") != ent.get("ptx_norm") or rec.get("bag") != ent.get("ptx_bag"):
            skipped += 1
            continue
        probe_entry = {
            "seed": ent["seed"],
            "shapes": ent["dims"],
            "input_digest": ent["input_digest"],
            "output_digest": ent["output_digest"],
        }
        rec["probes"] = [probe_entry]
        write_record(p, rec)
        updated += 1
    return updated, skipped


def record_from_remote_verdict(
    *,
    program: str,
    target: str,
    norm: str,
    bag: str,
    plan_hash: str,
    lint: dict[str, Any],
    kernel_verdict: dict[str, Any],
    hardware: dict[str, Any],
    toolchain: dict[str, Any],
    why: str = "remote Modal oracle verification",
    shapes: Any = None,
    seeds: Any = None,
    history: list[str] | None = None,
    record_class: str | None = None,
    same_digest_as: list[str] | None = None,
    numeric_hash: str = "",
) -> dict[str, Any]:
    """Convert a passing ``sleek.remote`` kernel verdict into a Schema-3 record accepted by ``hosted``."""
    if kernel_verdict.get("status") != "ok" or not kernel_verdict.get("oracle_pass", False):
        raise ValueError(
            f"cannot convert failing remote verdict for {program} on {target}: "
            f"status={kernel_verdict.get('status')!r}, oracle_pass={kernel_verdict.get('oracle_pass')!r}"
        )
    device = str(hardware.get("device_name") or hardware.get("gpu_name") or hardware.get("card") or target)
    err = kernel_verdict.get("max_abs_err")
    digest = str(kernel_verdict.get("digest", ""))
    in_digest = str(kernel_verdict.get("input_digest", ""))
    oracle_str = (
        f"sleek.remote oracle PASS on {device} (digest={digest}, max_abs_err={err}, "
        f"input_digest={in_digest})"
    )
    det = kernel_verdict.get("deterministic")
    probe_entry = {
        "seed": kernel_verdict.get("seed", seeds[0] if isinstance(seeds, (list, tuple)) and seeds else 0),
        "shapes": kernel_verdict.get("dims") or shapes or {},
        "input_digest": in_digest,
        "output_digest": digest,
    }
    inferred_cls = record_class
    if inferred_cls is None:
        if same_digest_as or (err == 0.0 and kernel_verdict.get("oracle_mode") == "exact"):
            inferred_cls = "exact"
        else:
            inferred_cls = "bound"
    return make_record(
        program=program,
        target=target,
        norm=norm,
        bag=bag,
        plan=plan_hash,
        lint=lint,
        oracle=oracle_str,
        device=device,
        toolchain=toolchain,
        why=why,
        detail={
            "remote_digest": digest,
            "input_digest": in_digest,
            "max_abs_err": err,
            "rel_l2_err": kernel_verdict.get("rel_l2_err"),
            "median_us": kernel_verdict.get("median_us"),
            "hardware": dict(hardware or {}),
        },
        shapes=shapes,
        seeds=seeds,
        deterministic=det if isinstance(det, bool) else default_deterministic(program),
        history=history,
        record_class=inferred_cls,
        probes=[probe_entry],
        same_digest_as=list(same_digest_as or []),
        numeric_hash=numeric_hash,
    )


def upgrade_legacy_record(rec: dict[str, Any], *, target: str, default_toolchain: dict[str, Any]) -> dict[str, Any]:
    """Upgrade a pre- schema-1/2 baseline JSON dict into Schema 3 without altering PTX fingerprints or history."""
    out = dict(rec)
    out["schema"] = RECORD_SCHEMA
    out["target"] = str(out.get("target") or target)
    prog = str(out.get("program") or "")
    out["deterministic"] = default_deterministic(prog)
    ver = dict(out.get("verified") or {})
    tc = dict(default_toolchain or {})
    tc.update(out.get("toolchain") or ver.get("toolchain") or {})
    if tc.get("cuda_driver") and not tc.get("nvidia_driver"):
        tc["nvidia_driver"] = tc["cuda_driver"]
    out["toolchain"] = tc
    if tc and not ver.get("toolchain"):
        ver["toolchain"] = tc
    if ver and not ver.get("oracle") and ver.get("check"):
        ver["oracle"] = ver["check"]
    ver.setdefault("pass", True)
    out["verified"] = ver
    if "class" not in out:
        out["class"] = infer_record_class(ver.get("oracle") or ver.get("check") or "", detail=ver.get("detail"))
    out.setdefault("probes", [])
    out.setdefault("same_digest_as", [])
    out.setdefault("history", [])
    return out


def write_pin_record(
    pins_dir: str | Path,
    *,
    program: str,
    target: str,
    norm: str,
    bag: str,
    plan: str,
    program_core: str,
    lint: str,
    control_lint: str,
    toolchain: dict[str, Any] | None = None,
    source: str = "",
) -> Path:
    """Write a CPU-only fingerprint pin to ``<pins_dir>/<target>/<program>.pin.json``.

    Pins record ``class == "compiled"`` and NEVER authorize a GPU launch: ``is_valid_record()``
    explicitly rejects ``class == "compiled"`` and ``find_verified()`` never reads ``pins/``.
    """
    dst = Path(pins_dir) / str(target) / f"{program}.pin.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    rec = {
        "schema": 1,
        "class": "compiled",
        "program": str(program),
        "target": str(target),
        "norm": str(norm),
        "bag": str(bag),
        "plan": str(plan),
        "program_core": str(program_core),
        "lint": str(lint),
        "control_lint": str(control_lint),
        "source": str(source),
        "toolchain": dict(toolchain or {}),
    }
    tmp = dst.with_suffix(".pin.json.tmp")
    tmp.write_text(json.dumps(rec, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, dst)
    return dst
