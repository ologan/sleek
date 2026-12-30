# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Content-addressed local CPU AOT ``.so`` cache and general ``Bundle`` builder for ``sleek.remote``.

Compiles any Sleek program (catalog name or user ``@kernel`` ``Program``) once on CPU
(``CUDA_VISIBLE_DEVICES=""``), links a portable shared library (``GLIBC <= 2.39``), runs
``sleek-ptx`` fence lint & PTX fingerprinting, and caches the resulting ``.so``, ``.h``, and
``manifest.json`` under ``$SLEEK_HOME/cache/aot/<target>/<key>/``.

Subsequent runs — across new shapes, local GPU, Modal B200, or Modal B300 — reuse the cached
``.so`` with zero recompilation.
"""
from __future__ import annotations

import hashlib
import io
import json
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Any

from sleek import _cpu_budget
from sleek._aot import (
    AotArtifact as AotArtifact,
    _aot_cache_key as _aot_cache_key,
    _aot_entry_lock as _aot_entry_lock,
    _artifact_from_meta as _artifact_from_meta,
    _atomic_publish_entry as _atomic_publish_entry,
    _compile_catalog_via_worker as _compile_catalog_via_worker,
    _compile_external_aot as _compile_external_aot,
    _compile_file_spec_subprocess as _compile_file_spec_subprocess,
    _compile_in_process_cpu as _compile_in_process_cpu,
    _compile_one_subprocess as _compile_one_subprocess,
    _compile_program_via_worker as _compile_program_via_worker,
    _inspect_so_resources as _inspect_so_resources,
    _is_attention_variant_obj as _is_attention_variant_obj,
    _is_external_kernel_obj as _is_external_kernel_obj,
    _is_program_obj as _is_program_obj,
    _is_supported_user_obj as _is_supported_user_obj,
    _load_program_from_file as _load_program_from_file,
    check_glibc_max as check_glibc_max,
    compile_cute_factory_aot as compile_cute_factory_aot,
    compile_program_aot as compile_program_aot,
    default_aot_cache_dir as default_aot_cache_dir,
    dsl_ptx_for as dsl_ptx_for,
    list_aot_cache as list_aot_cache,
    load_aot_cobject as load_aot_cobject,
    parse_program_spec as parse_program_spec,
    precompile_cute_factories as precompile_cute_factories,
    prune_aot_cache as prune_aot_cache,
    resolve_program as resolve_program,
)
from sleek.dsl._core.paths import source_hash
from sleek.dsl._core.plan.core import make_plan

from .bundle import (
    Bundle,
    KernelSpec,
    _compute_input_digest,
    build_inputs_and_oracle,
)


def default_dims_for(prog, *, manifest: dict[str, Any] | None = None) -> dict[str, int]:
    """Choose sensible default verification/smoke dimensions for any Sleek ``Program`` or ``ExternalKernel``."""
    if _is_external_kernel_obj(prog) and getattr(prog, "default_dims", None):
        return dict(prog.default_dims)
    dim_names: list[str] = []
    if _is_program_obj(prog):
        from ..dsl._device.manifest import program_abi

        abi = program_abi(prog)
        for arg in abi.args:
            for d in getattr(arg, "dims", ()) or ():
                if isinstance(d, str) and d and d not in dim_names:
                    dim_names.append(d)
            b = getattr(arg, "batch", None)
            if isinstance(b, str) and b and b not in dim_names:
                dim_names.append(b)
    if manifest is not None:
        for a in manifest.get("arguments", manifest.get("args", [])):
            for d in a.get("dims", []) or []:
                if isinstance(d, str) and d and d not in dim_names:
                    dim_names.append(d)
            b = a.get("batch")
            if isinstance(b, str) and b and b not in dim_names:
                dim_names.append(b)

    # Smart defaults for grouped GEMM (MoE) manifests so EN == (E1 - 1) * N
    if {"R", "C", "EN", "E1", "N"}.issubset(set(dim_names)):
        moe_defaults = {"R": 1024, "C": 512, "N": 512, "E1": 5, "EN": 4 * 512}
        return {d: moe_defaults.get(d, 128) for d in dim_names}

    # Smart defaults for 4-D batched FlexAttention manifests (BHT=B*HQ*T, BHKV=B*HKV*T, BH=B*HQ)
    if {"BHT", "BHKV", "BH", "T", "D"}.issubset(set(dim_names)):
        head_d = None
        if _is_program_obj(prog):
            try:
                head_d = int(make_plan(prog).get("attn.head_dim") or 0) or None
            except Exception:
                head_d = None
        if head_d is None:
            pname = str(getattr(prog, "name", "") or (manifest or {}).get("program", ""))
            head_d = 64 if ("_d64" in pname or "d64_" in pname) else 128
        b, hq, hkv, t = 2, 8, 2, 256
        flex_defaults = {
            "BHT": b * hq * t,
            "BHKV": b * hkv * t,
            "BH": b * hq,
            "T": t,
            "D": head_d,
            "HQ": hq,
            "HKV": hkv,
            "BMQ": b * 2,
            "MKV": 4,
            "BDOC": b,
            "TDOC": t,
            "SB_LEN": b * hq * t * t,
        }
        return {d: flex_defaults.get(d, 128) for d in dim_names}

    # Smart defaults for packed prefill attention manifests so HQD == HQ*D and HKVD == HKV*D
    if {"R", "TKV", "HQD", "HKVD"}.issubset(set(dim_names)):
        head_d = None
        if _is_program_obj(prog):
            try:
                head_d = int(make_plan(prog).get("attn.head_dim") or 0) or None
            except Exception:
                head_d = None
        if head_d is None:
            pname = str(getattr(prog, "name", "") or (manifest or {}).get("program", ""))
            head_d = 64 if ("_d64" in pname or "d64_" in pname) else 128
        hq = 8
        hkv = 2
        attn_defaults = {
            "R": 256,
            "TKV": 256,
            "HQ": hq,
            "HKV": hkv,
            "HQD": hq * head_d,
            "HKVD": hkv * head_d,
        }
        return {d: attn_defaults.get(d, 128) for d in dim_names}

    defaults = {
        "M": 256,
        "N": 256,
        "K": 256,
        "R": 256,
        "C": 256,
        "B": 2,
        "H": 4,
        "H_KV": 2,
        "Hq": 4,
        "Hkv": 2,
        "T": 128,
        "S": 128,
        "Tq": 128,
        "Tk": 128,
        "D": 64,
        "L": 2,
        "E": 4,
        "V": 256,
    }
    return {d: defaults.get(d, 128) for d in dim_names}


def _compile_to_dir_subprocess(
    prog_name: str,
    target: str,
    out_dir: Path,
    *,
    catalog: str | Path | None = None,
    pins: dict[str, Any] | None = None,
    emitted_module_source: str | None = None,
) -> dict[str, Any]:
    """Compile a program on CPU only (``CUDA_VISIBLE_DEVICES=""``) and return its manifest dict."""
    if emitted_module_source is not None:
        raise NotImplementedError("Custom in-memory Program compile is handled in-process on CPU")
    out_dir.mkdir(parents=True, exist_ok=True)
    return _compile_one_subprocess(
        prog_name,
        str(catalog) if catalog is not None else None,
        target,
        out_dir,
        pins,
    )


def build_bundle_from_artifacts(
    items: list[dict[str, Any]],
    *,
    target: str,
    reps: int = 20,
    warmup: int = 5,
    seed: int = 17401,
    input_mode: str = "oracle",
    measure_noise: bool = False,
    ref_kernel: str = "",
    interleaved: bool = False,
    cuda_graph: bool = True,
    graph_iters: int = 5,
) -> Bundle:
    """Pack already-compiled ``AotArtifact`` items into a compact ``Bundle`` (0s compile on cache hit).

    Each item is a dict: ``{"artifact": AotArtifact, "dims": {...}, "scalars": {...}, "watchdog_s": ...}``.
    ``input_mode``:
      - ``"oracle"``: ship seeded inputs + NumPy expected outputs (when oracle available) for remote verification.
      - ``"minimal"``: ship only ``.so`` + ``.h`` + ``manifest.json`` (runner synthesizes seeded inputs on device/host).
    """
    if not items:
        raise ValueError("build_bundle_from_artifacts requires at least one item")
    if input_mode not in ("oracle", "minimal"):
        raise ValueError(f"Unsupported input_mode {input_mode!r} (expected 'oracle' or 'minimal')")

    from ..dsl._verify.records import default_deterministic

    t0 = time.perf_counter()
    specs: list[KernelSpec] = []
    buf = io.BytesIO()
    first_art = items[0]["artifact"]
    added_blobs: dict[str, str] = {}
    added_npz: dict[str, str] = {}

    def _add_file_dedup(tf_obj: tarfile.TarFile, src_path: Path, arc_dir: str) -> str:
        key = str(src_path.resolve())
        if key in added_blobs:
            return added_blobs[key]
        h12 = hashlib.sha256(src_path.read_bytes()).hexdigest()[:12]
        ckey = f"{arc_dir}/{h12}_{src_path.name}"
        if ckey in added_blobs:
            added_blobs[key] = added_blobs[ckey]
            return added_blobs[ckey]
        tf_obj.add(src_path, arcname=ckey)
        added_blobs[key] = ckey
        added_blobs[ckey] = ckey
        return ckey

    def _serialize_npz_and_digest(arrays: dict[str, Any]) -> tuple[bytes, str]:
        import numpy as np

        raw_buf = io.BytesIO()
        np.savez(raw_buf, **{k: np.ascontiguousarray(v) for k, v in sorted(arrays.items())})
        data = raw_buf.getvalue()
        return data, hashlib.sha256(data).hexdigest()[:16]

    def _add_prepped_npz_dedup(tf_obj: tarfile.TarFile, data: bytes, dig: str, tag: str) -> str:
        if dig in added_npz:
            return added_npz[dig]
        arc_rel = f"shared_npz/{tag}_{dig}.npz"
        ti_n = tarfile.TarInfo(arc_rel)
        ti_n.size = len(data)
        tf_obj.addfile(ti_n, io.BytesIO(data))
        added_npz[dig] = arc_rel
        return arc_rel

    def _prep_item(idx_and_item: tuple[int, dict[str, Any]]) -> dict[str, Any]:
        idx, item = idx_and_item
        if item.get("kind") == "pipeline":
            scalars = dict(item.get("scalars") or {}) or None
            in_arrs = item.get("inputs_arrays") or {}
            exp_arrs = item.get("expected_arrays") or {}
            oracle_checks = item.get("oracle_checks")
            in_npz = _serialize_npz_and_digest(in_arrs) if in_arrs else None
            in_dig = _compute_input_digest(in_arrs, dict(scalars or {})) if in_arrs else ""
            exp_npz = _serialize_npz_and_digest(exp_arrs) if (exp_arrs and oracle_checks) else None
            exp_dig = _compute_input_digest(exp_arrs, {}) if (exp_arrs and oracle_checks) else ""
            return {
                "in_npz": in_npz,
                "input_digest": in_dig,
                "exp_npz": exp_npz,
                "expected_digest": exp_dig,
                "oracle_checks": oracle_checks,
                "deterministic": bool(item.get("deterministic", True)),
            }

        art: AotArtifact = item["artifact"]
        dims = {k: int(v) for k, v in (item.get("dims") or {}).items()}
        scalars = dict(item.get("scalars") or {}) or None
        item_seed = int(item.get("seed", seed + idx))
        deterministic = default_deterministic(art.name)
        eff_input_mode = str(item.get("input_mode", input_mode))
        if eff_input_mode != "oracle":
            return {
                "in_npz": None,
                "input_digest": "",
                "exp_npz": None,
                "expected_digest": None,
                "oracle_checks": None,
                "deterministic": deterministic,
            }
        manifest = art.load_manifest()
        prog_obj = item.get("program")
        eff_inputs_fn = item.get("inputs_fn") or (
            getattr(prog_obj, "inputs_fn", None) if _is_external_kernel_obj(prog_obj) else None
        )
        eff_oracle_fn = item.get("oracle_fn") or (
            getattr(prog_obj, "oracle_fn", None) if _is_external_kernel_obj(prog_obj) else None
        )
        eff_checks = item.get("checks") or (
            getattr(prog_obj, "checks", None) if _is_external_kernel_obj(prog_obj) else None
        )
        in_arrs, exp_arrs, checks, deterministic = build_inputs_and_oracle(
            art.name,
            manifest,
            dims,
            scalars,
            item_seed,
            program=prog_obj,
            inputs_fn=eff_inputs_fn,
            oracle_fn=eff_oracle_fn,
            custom_checks=eff_checks,
        )
        in_npz = _serialize_npz_and_digest(in_arrs)
        in_dig = _compute_input_digest(in_arrs, dict(scalars or {}))
        if exp_arrs and checks:
            exp_npz = _serialize_npz_and_digest(exp_arrs)
            exp_dig = _compute_input_digest(exp_arrs, {})
            oracle_checks = checks
        else:
            exp_npz = None
            exp_dig = ""
            oracle_checks = None
        return {
            "in_npz": in_npz,
            "input_digest": in_dig,
            "exp_npz": exp_npz,
            "expected_digest": exp_dig,
            "oracle_checks": oracle_checks,
            "deterministic": deterministic,
        }

    indexed_items = list(enumerate(items))
    prep_workers = min(_cpu_budget.max_workers(), len(indexed_items))
    if len(indexed_items) <= 1 or prep_workers <= 1:
        prepped_items = [_prep_item(pair) for pair in indexed_items]
    else:
        with ThreadPoolExecutor(max_workers=prep_workers) as pool:
            prepped_items = list(pool.map(_prep_item, indexed_items))

    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for (idx, item), prep in zip(indexed_items, prepped_items, strict=True):
            if item.get("kind") == "pipeline":
                art = item["artifact"]
                dims = {k: int(v) for k, v in (item.get("dims") or {}).items()}
                scalars = dict(item.get("scalars") or {}) or None
                item_reps = int(item.get("reps", reps))
                item_warmup = int(item.get("warmup", warmup))
                item_seed = int(item.get("seed", seed + idx))
                item_watchdog = item.get("watchdog_s")

                stage_specs: list[dict[str, Any]] = []
                for st in item["stage_files"]:
                    so_p = Path(st["so_path"])
                    hdr_p = Path(st["header_path"])
                    so_rel = _add_file_dedup(tf, so_p, f"shared_so/{art.target}")
                    hdr_rel = _add_file_dedup(tf, hdr_p, f"shared_so/{art.target}")
                    st_entry: dict[str, Any] = {
                        "name": st["name"],
                        "so_rel": so_rel,
                        "header_rel": hdr_rel,
                        "scalars": st.get("scalars"),
                        "regs": st.get("regs"),
                        "stack_bytes": st.get("stack_bytes"),
                    }
                    if st.get("arg_map"):
                        st_entry["arg_map"] = dict(st["arg_map"])
                    if st.get("phase"):
                        st_entry["phase"] = str(st["phase"])
                    stage_specs.append(st_entry)

                inputs_rel = ""
                expected_rel = ""
                if prep["in_npz"] is not None:
                    inputs_rel = _add_prepped_npz_dedup(tf, prep["in_npz"][0], prep["in_npz"][1], "in")
                if prep["exp_npz"] is not None:
                    expected_rel = _add_prepped_npz_dedup(tf, prep["exp_npz"][0], prep["exp_npz"][1], "exp")
                item["_expected_digest"] = prep["expected_digest"]

                pipe_dict = {
                    "stages": stage_specs,
                    "buffers": item["buffers"],
                    "outputs": list(item["outputs"]),
                    "bench_buffers": item.get("bench_buffers"),
                    "bench_scalars": item.get("bench_scalars"),
                }
                specs.append(
                    KernelSpec(
                        name=str(item.get("label") or art.name),
                        target=str(item.get("target") or art.target or target),
                        card=art.card,
                        plan_hash=art.plan_hash,
                        program_hash=getattr(art, "program_hash", art.plan_hash),
                        dims=dims,
                        so_rel=stage_specs[0]["so_rel"],
                        header_rel=stage_specs[0]["header_rel"],
                        manifest_rel="",
                        scalars=scalars,
                        seed=item_seed,
                        reps=item_reps,
                        warmup=item_warmup,
                        measure_noise=measure_noise,
                        max_glibc=art.max_glibc,
                        inputs_rel=inputs_rel,
                        input_digest=prep["input_digest"],
                        expected_rel=expected_rel,
                        oracle_checks=prep["oracle_checks"],
                        deterministic=prep["deterministic"],
                        watchdog_s=float(item_watchdog) if item_watchdog is not None else None,
                        ptx_norm=art.ptx_norm,
                        ptx_bag=art.ptx_bag,
                        lint=art.lint,
                        cuda_graph=bool(item.get("cuda_graph", cuda_graph)),
                        graph_iters=int(item.get("graph_iters", graph_iters)),
                        interleave_group=str(item.get("interleave_group", "")),
                        kind="pipeline",
                        pipeline=pipe_dict,
                    )
                )
                continue

            art = item["artifact"]
            dims = {k: int(v) for k, v in (item.get("dims") or {}).items()}
            scalars = dict(item.get("scalars") or {}) or None
            item_reps = int(item.get("reps", reps))
            item_warmup = int(item.get("warmup", warmup))
            item_seed = int(item.get("seed", seed + idx))
            item_watchdog = item.get("watchdog_s")

            rel_prefix = f"kernels/{idx:02d}_{art.name}"
            so_rel = f"{rel_prefix}/{art.so_path.name}"
            hdr_rel = f"{rel_prefix}/{art.header_path.name}"
            man_rel = f"{rel_prefix}/{art.manifest_path.name}"
            tf.add(art.so_path, arcname=so_rel)
            tf.add(art.header_path, arcname=hdr_rel)
            tf.add(art.manifest_path, arcname=man_rel)

            inputs_rel = ""
            expected_rel = ""
            if prep["in_npz"] is not None:
                inputs_rel = _add_prepped_npz_dedup(tf, prep["in_npz"][0], prep["in_npz"][1], "in")
            if prep["exp_npz"] is not None:
                expected_rel = _add_prepped_npz_dedup(tf, prep["exp_npz"][0], prep["exp_npz"][1], "exp")
            if prep["expected_digest"] is not None:
                item["_expected_digest"] = prep["expected_digest"]

            specs.append(
                KernelSpec(
                    name=str(item.get("label") or art.name),
                    target=str(item.get("target") or art.target or target),
                    card=art.card,
                    plan_hash=art.plan_hash,
                    program_hash=art.program_hash,
                    dims=dims,
                    so_rel=so_rel,
                    header_rel=hdr_rel,
                    manifest_rel=man_rel,
                    scalars=scalars,
                    seed=item_seed,
                    reps=item_reps,
                    warmup=item_warmup,
                    measure_noise=measure_noise,
                    max_glibc=art.max_glibc,
                    inputs_rel=inputs_rel,
                    input_digest=prep["input_digest"],
                    expected_rel=expected_rel,
                    oracle_checks=prep["oracle_checks"],
                    deterministic=prep["deterministic"],
                    watchdog_s=float(item_watchdog) if item_watchdog is not None else None,
                    ptx_norm=art.ptx_norm,
                    ptx_bag=art.ptx_bag,
                    lint=art.lint,
                    cuda_graph=bool(item.get("cuda_graph", cuda_graph)),
                    graph_iters=int(item.get("graph_iters", graph_iters)),
                    interleave_group=str(item.get("interleave_group", "")),
                )
            )

        meta = {
            "schema": "sleek.remote.bundle.v2",
            "target": target,
            "card": first_art.card,
            "dsl_version": first_art.dsl_version,
            "source_hash": first_art.source_hash or source_hash(),
            "ref_kernel": ref_kernel,
            "interleaved": bool(interleaved),
            "kernels": [asdict(s) for s in specs],
        }
        meta_bytes = json.dumps(meta, indent=2, sort_keys=True).encode("utf-8")
        ti = tarfile.TarInfo("bundle.json")
        ti.size = len(meta_bytes)
        tf.addfile(ti, io.BytesIO(meta_bytes))

    archive = buf.getvalue()
    bid = hashlib.sha256(archive).hexdigest()
    total_compile_s = sum(float(it["artifact"].compile_s) for it in items)
    return Bundle(
        bundle_id=bid,
        target=target,
        card=first_art.card,
        dsl_version=first_art.dsl_version,
        source_hash=first_art.source_hash or source_hash(),
        kernels=tuple(specs),
        archive_bytes=archive,
        compile_s=round(total_compile_s + (time.perf_counter() - t0), 3),
    )


def default_scalars_for(
    prog_name: str,
    dims: dict[str, int],
    *,
    manifest: dict[str, Any] | None = None,
    program: Any = None,
) -> dict[str, int | float]:
    """Infer sensible default scalar (``kind == 'number'``) arguments from ``dims`` and ``manifest``."""
    out: dict[str, int | float] = {}
    if manifest is None:
        return out
    alias_dim = {
        "t_len": ("R", "T", "M"),
        "cols": ("C", "K", "N"),
        "n_dim": ("N",),
        "k_dim": ("K", "C"),
        "m_dim": ("M", "R"),
        "inter_dim": ("N",),
        "vocab_size": ("V",),
        "max_out": ("MO",),
        "tkv": ("TKV", "S", "Tk"),
        "h_q": ("HQ", "Hq", "H"),
        "h_kv": ("HKV", "Hkv"),
    }
    head_d = 64 if ("_d64" in prog_name or "d64_" in prog_name) else 128
    if "HQD" in dims and "HQ" in dims and int(dims["HQ"]) > 0:
        head_d = int(dims["HQD"]) // int(dims["HQ"])
    elif "HKVD" in dims and "HKV" in dims and int(dims["HKV"]) > 0:
        head_d = int(dims["HKVD"]) // int(dims["HKV"])
    defaults_num: dict[str, int | float] = {
        "eps": 1e-5,
        "q_offset": 0,
        "window": int(getattr(program, "_default_window", 0) or 0),
        "scale": float(1.0 / (head_d ** 0.5)),
        "interleaved": 0,
    }
    for arg in manifest.get("arguments", manifest.get("args", [])):
        if arg.get("kind") != "number":
            continue
        nm = str(arg["name"])
        if nm in defaults_num:
            out[nm] = defaults_num[nm]
            continue
        matched = False
        for dkey in alias_dim.get(nm, ()):
            if dkey in dims:
                out[nm] = int(dims[dkey])
                matched = True
                break
        if matched:
            continue
        if nm == "h_kv" and "HKVD" in dims and head_d > 0:
            out[nm] = max(1, int(dims["HKVD"]) // head_d)
            continue
        if nm == "h_q" and "HQD" in dims and head_d > 0:
            out[nm] = max(1, int(dims["HQD"]) // head_d)
            continue
        if nm.upper() in dims:
            out[nm] = int(dims[nm.upper()])
        elif arg.get("dtype") == "float32":
            out[nm] = 1.0
        else:
            out[nm] = 0
    return out


def build_program_bundle(
    prog_or_name: Any,
    *,
    target: str = "sm_100f",
    dims: dict[str, int] | None = None,
    scalars: dict[str, int | float] | None = None,
    pins: dict[str, Any] | None = None,
    input_mode: str = "oracle",
    reps: int = 20,
    warmup: int = 5,
    seed: int = 17401,
    fresh: bool = False,
    cache_dir: str | Path | None = None,
    catalog: str | Path | None = None,
    inputs_fn: Any = None,
    oracle_fn: Any = None,
    checks: dict[str, dict[str, Any]] | None = None,
    allow_spill: bool = False,
    cuda_graph: bool = True,
    graph_iters: int = 5,
) -> tuple[AotArtifact, Bundle]:
    """Compile (or reuse cached) ``.so`` for ``prog_or_name`` and pack a ``Bundle``."""
    prog, _ = resolve_program(prog_or_name, catalog=catalog, target=target)
    if _is_program_obj(prog):
        from sleek.dsl._verify.autotune_core import clone_program_with_pins

        prog = clone_program_with_pins(prog, target, dict(pins) if pins else {})
    art = compile_program_aot(
        prog_or_name,
        target=target,
        pins=pins,
        cache_dir=cache_dir,
        fresh=fresh,
        catalog=catalog,
        allow_spill=bool(allow_spill),
    )
    manifest = art.load_manifest()
    resolved_dims = dict(dims) if dims else default_dims_for(prog, manifest=manifest)
    resolved_scalars = default_scalars_for(art.name, resolved_dims, manifest=manifest)
    if getattr(prog_or_name, "window", 0) and "window" in resolved_scalars:
        resolved_scalars["window"] = int(prog_or_name.window)
    if _is_external_kernel_obj(prog) and getattr(prog, "default_scalars", None):
        resolved_scalars.update(prog.default_scalars)
    if scalars:
        resolved_scalars.update(scalars)
    bundle = build_bundle_from_artifacts(
        [
            {
                "artifact": art,
                "program": prog,
                "dims": resolved_dims,
                "scalars": resolved_scalars or None,
                "reps": reps,
                "warmup": warmup,
                "seed": seed,
                "inputs_fn": inputs_fn,
                "oracle_fn": oracle_fn,
                "checks": checks,
                "cuda_graph": cuda_graph,
                "graph_iters": graph_iters,
            }
        ],
        target=target,
        reps=reps,
        warmup=warmup,
        seed=seed,
        input_mode=input_mode,
        cuda_graph=cuda_graph,
        graph_iters=graph_iters,
    )
    return art, bundle
