# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Lazy, stdlib-only L2 registry backing ``sleek.aot``.

Uses ``importlib.import_module`` strictly on demand so ``import sleek.aot`` stays
stdlib-only and respects the one-way Layer 2 package DAG (never statically imports
higher-layer feature libraries or ``torch`` / ``cutlass``).
"""
from __future__ import annotations

import importlib
import json
import os
from collections.abc import Callable, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

AOT_RECORD_ENV = "SLEEK_AOT_RECORD"
AOT_OFFLINE_ENV = "SLEEK_AOT_OFFLINE"
AOT_RECORD_SCHEMA = "sleek.aot.record.v1"


@dataclass(frozen=True)
class AotSpecEntry:
    """One registered AOT precompile/spec family."""

    name: str
    module: str = ""
    specs_attr: str = ""
    precompile_attr: str = ""
    specs_fn: Callable[..., list[dict[str, Any]]] | None = None
    precompile_fn: Callable[..., Any] | None = None
    description: str = ""
    tags: tuple[str, ...] = field(default_factory=tuple)


# Lazy registry mapping domain names to existing scattered list_*_aot_specs / precompile_* hooks.
_BUILTIN_ENTRIES: tuple[AotSpecEntry, ...] = (
    AotSpecEntry(
        name="splitk",
        module="sleek.splitk",
        specs_attr="list_splitk_aot_specs",
        precompile_attr="precompile_splitk_kernels",
        description="Split-K GEMM / reduction kernels",
    ),
    AotSpecEntry(
        name="streamk",
        module="sleek.splitk",
        specs_attr="list_streamk_aot_specs",
        precompile_attr="precompile_splitk_kernels",
        description="Stream-K persistent GEMM kernels",
    ),
    AotSpecEntry(
        name="blockwise_fp8",
        module="sleek.blockwise_fp8",
        specs_attr="list_blockwise_fp8_aot_specs",
        precompile_attr="precompile_blockwise_fp8_kernels",
        description="Blockwise FP8 GEMM/quant kernels",
    ),
    AotSpecEntry(
        name="mla",
        module="sleek.mla",
        specs_attr="list_mla_aot_specs",
        precompile_attr="precompile_mla_kernels",
        description="Multi-head Latent Attention (MLA) kernels",
    ),
    AotSpecEntry(
        name="paged_kv",
        module="sleek.paged_kv._kernels",
        specs_attr="list_paged_kv_aot_specs",
        precompile_attr="precompile_paged_kv_kernels",
        description="Paged KV cache kernels",
    ),
    AotSpecEntry(
        name="paged_kv_extended",
        module="sleek.paged_kv._kernels",
        specs_attr="list_paged_kv_extended_aot_specs",
        precompile_attr="precompile_paged_kv_extended_kernels",
        description="Extended Paged KV cache kernels (FP8/INT8/asymmetric, split-KV, fused write+decode, BTHD prefill, gather)",
    ),
    AotSpecEntry(
        name="paged_kv_offload",
        module="sleek.paged_kv._offload",
        specs_attr="list_paged_kv_offload_aot_specs",
        precompile_attr="precompile_paged_kv_offload_kernels",
        description="Paged KV host-RAM offload/reload on-the-fly INT8/FP8 pack/unpack kernels",
    ),
    AotSpecEntry(
        name="quant",
        module="sleek.quant",
        specs_attr="",
        precompile_attr="precompile_quant_kernels",
        description="Quantized GEMM/GEMV/W4A16 kernels",
    ),
    AotSpecEntry(
        name="quant_sparse_col",
        module="sleek.quant",
        specs_attr="list_sparse_col_residual_aot_specs",
        precompile_attr="precompile_sparse_col_residual_kernels",
        description="Sparse-column residual protection kernels",
    ),
    AotSpecEntry(
        name="ssm",
        module="sleek.ssm",
        specs_attr="list_ssm_aot_specs",
        precompile_attr="precompile_ssm_kernels",
        description="State-space model scan/step kernels",
    ),
    AotSpecEntry(
        name="tma_reduce",
        module="sleek.tma_reduce",
        specs_attr="list_tma_reduce_aot_specs",
        precompile_attr="precompile_tma_reduce_kernels",
        description="TMA reduction kernels",
    ),
    AotSpecEntry(
        name="models_adapter",
        module="sleek.models._adapter_cute",
        specs_attr="list_adapter_aot_specs",
        precompile_attr="precompile_adapter_kernels",
        description="Model adapter kernels",
    ),
    AotSpecEntry(
        name="models_attention",
        module="sleek.models._attn_cute",
        specs_attr="list_attention_aot_specs",
        precompile_attr="precompile_attention_kernels",
        description="Model attention kernels",
    ),
    AotSpecEntry(
        name="models_embedding",
        module="sleek.models._embed_cute",
        specs_attr="list_embedding_aot_specs",
        precompile_attr="precompile_embedding_kernels",
        description="Model embedding, reranker, and bidirectional encoder kernels",
    ),
    AotSpecEntry(
        name="models_serve",
        module="sleek.models.serve._speculative",
        specs_attr="list_serving_aot_specs",
        precompile_attr="precompile_serving_kernels",
        description="Serving argmax, token sampling, counter update, and speculative verify kernels",
    ),
    AotSpecEntry(
        name="models_dsl_ops",
        module="sleek.models._dsl_ops",
        specs_attr="",
        precompile_attr="precompile_model_dsl_ops",
        description="Model DSL fused ops",
    ),
    AotSpecEntry(
        name="algorithms_ema",
        module="sleek.algorithms._ema",
        specs_attr="",
        precompile_attr="precompile_gated_ema_scan",
        description="Gated EMA scan kernels",
    ),
    AotSpecEntry(
        name="algorithms_segment",
        module="sleek.algorithms._segment",
        specs_attr="",
        precompile_attr="precompile_segment_kernels",
        description="Segment reduction/scan kernels",
    ),
    AotSpecEntry(
        name="algorithms_ops",
        module="sleek.algorithms._ops",
        specs_attr="",
        precompile_attr="precompile_bounded_row_kernels",
        description="Bounded-row algorithm kernels",
    ),
    AotSpecEntry(
        name="autograd_optim",
        module="sleek.autograd._cute_optim",
        specs_attr="",
        precompile_attr="precompile_optim_aot_batch",
        precompile_fn=lambda target="sm_100f", specs=None, max_workers=None: (
            _precompile_autograd_optim(target=target, specs=specs, max_workers=max_workers)
        ),
        description="Autograd optimizer batch kernels",
    ),
    AotSpecEntry(
        name="autograd_moe",
        module="sleek.autograd",
        specs_attr="",
        precompile_attr="precompile_moe_update_bias",
        description="MoE auxiliary load-balancing bias update kernel",
    ),
    AotSpecEntry(
        name="attn_fp8",
        module="sleek._attn_fp8",
        specs_attr="",
        precompile_attr="precompile_fp8_attn_kernels",
        description="FP8 attention kernels",
    ),
)

_REGISTRY: dict[str, AotSpecEntry] = {e.name: e for e in _BUILTIN_ENTRIES}


def _precompile_autograd_optim(
    *,
    target: str = "sm_100f",
    specs: Sequence[tuple[tuple[Any, ...], dict[str, Any]]] | None = None,
    max_workers: int | None = None,
) -> list[Any]:
    if not specs:
        raise ValueError(
            "autograd_optim warm requires explicit non-empty specs=[(cache_key, spec_dict), ...]"
        )
    mod = importlib.import_module("sleek.autograd._cute_optim")
    return list(
        mod.precompile_optim_aot_batch(
            [(ck, {**sp, "target": target}) for ck, sp in specs],
            max_workers=max_workers,
        )
    )


def _offline_enabled() -> bool:
    return os.environ.get(AOT_OFFLINE_ENV, "").strip().lower() in ("1", "true", "yes", "on")


def _is_non_bool_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def register(
    name: str,
    *,
    module: str = "",
    specs_attr: str = "",
    precompile_attr: str = "",
    specs_fn: Callable[..., list[dict[str, Any]]] | None = None,
    precompile_fn: Callable[..., Any] | None = None,
    description: str = "",
    tags: Sequence[str] = (),
    replace: bool = True,
) -> AotSpecEntry:
    """Register a custom or module-backed AOT kernel family."""
    key = str(name).strip()
    if not key:
        raise ValueError("AOT registry name must be non-empty")
    if (not replace) and key in _REGISTRY:
        raise ValueError(f"AOT registry entry already exists: {key!r}")
    entry = AotSpecEntry(
        name=key,
        module=str(module),
        specs_attr=str(specs_attr),
        precompile_attr=str(precompile_attr),
        specs_fn=specs_fn,
        precompile_fn=precompile_fn,
        description=str(description),
        tags=tuple(str(t) for t in tags),
    )
    _REGISTRY[key] = entry
    return entry


def unregister(name: str) -> bool:
    """Remove ``name`` from the registry (returns True if present)."""
    return _REGISTRY.pop(str(name), None) is not None


def list_registered() -> list[AotSpecEntry]:
    """Return all registered AOT entries sorted by name."""
    return [_REGISTRY[k] for k in sorted(_REGISTRY)]


def _resolve_callable(entry: AotSpecEntry, attr: str, direct: Callable[..., Any] | None) -> Callable[..., Any] | None:
    if direct is not None:
        return direct
    if not entry.module or not attr:
        return None
    mod = importlib.import_module(entry.module)
    fn = getattr(mod, attr, None)
    return fn if callable(fn) else None


def list_specs(
    names: Sequence[str] | None = None,
    *,
    target: str = "sm_100f",
    strict: bool = False,
    **kwargs: Any,
) -> list[dict[str, Any]]:
    """Collect AOT spec dicts lazily from registered entries without eager heavy imports."""
    wanted = list(names) if names is not None else sorted(_REGISTRY)
    out: list[dict[str, Any]] = []
    for nm in wanted:
        entry = _REGISTRY.get(nm)
        if entry is None:
            if strict:
                raise KeyError(f"Unknown AOT family: {nm!r}")
            continue
        try:
            fn = _resolve_callable(entry, entry.specs_attr, entry.specs_fn)
        except ImportError:
            if strict:
                raise
            continue
        if fn is None:
            continue
        specs = fn(target, **kwargs) if kwargs else fn(target)
        for sp in specs or ():
            item = dict(sp) if isinstance(sp, dict) else {"spec": sp}
            item.setdefault("family", entry.name)
            out.append(item)
    return out


def read_records(path: str | Path) -> list[dict[str, Any]]:
    """Read and deduplicate Wave 1 ``SLEEK_AOT_RECORD`` JSONL log entries."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"AOT record log not found: {p}")
    records: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str, str]] = set()
    for lineno, raw in enumerate(p.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON in AOT record {p}:{lineno}: {exc}") from exc
        if not isinstance(obj, dict):
            raise ValueError(f"Expected JSON object in AOT record {p}:{lineno}")
        dedup_key = (
            str(obj.get("kind", "")),
            str(obj.get("name", "")),
            str(obj.get("target", "")),
            str(obj.get("cache_key", "")),
        )
        if dedup_key in seen:
            continue
        seen.add(dedup_key)
        records.append(obj)
    return records


@contextmanager
def record(path: str | Path):
    """Context manager enabling ``SLEEK_AOT_RECORD`` to capture an exact compilation closure."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    prev = os.environ.get(AOT_RECORD_ENV)
    os.environ[AOT_RECORD_ENV] = str(p)
    try:
        yield p
    finally:
        if prev is None:
            os.environ.pop(AOT_RECORD_ENV, None)
        else:
            os.environ[AOT_RECORD_ENV] = prev


def _warm_from_record(
    rec_path: str | Path,
    *,
    targets: Sequence[str] | None = None,
    cache_dir: str | Path | None = None,
    dry_run: bool = False,
    allow_spill: bool = False,
    max_stack_bytes: int = 0,
    compile_fn: Callable[[dict[str, Any], str], Any] | None = None,
) -> dict[str, Any]:
    entries = read_records(rec_path)
    eff_targets = [str(t) for t in targets] if targets else None
    results: list[dict[str, Any]] = []
    offline = _offline_enabled()

    for rec in entries:
        sb = rec.get("stack_bytes")
        if (not allow_spill) and ((not _is_non_bool_int(sb)) or int(sb) > int(max_stack_bytes)):
            raise RuntimeError(
                f"AOT record {rec.get('name')!r} ({rec.get('target')}) violates zero-spill invariant: "
                f"stack_bytes={sb!r} (expected strict non-bool int <= {max_stack_bytes})"
            )
        rec_targets = eff_targets if eff_targets else [str(rec.get("target") or "sm_100f")]
        for tgt in rec_targets:
            so_p = Path(str(rec.get("so_path") or "")) if rec.get("so_path") else None
            already_cached = bool(so_p is not None and so_p.is_file() and tgt == str(rec.get("target")))
            if dry_run:
                results.append(
                    {
                        "name": rec.get("name", ""),
                        "kind": rec.get("kind", ""),
                        "target": tgt,
                        "status": "cached" if already_cached else "would_compile",
                        "cache_key": rec.get("cache_key", ""),
                    }
                )
                continue
            if already_cached:
                results.append(
                    {
                        "name": rec.get("name", ""),
                        "kind": rec.get("kind", ""),
                        "target": tgt,
                        "status": "cached",
                        "so_path": str(so_p),
                        "cache_key": rec.get("cache_key", ""),
                    }
                )
                continue
            if offline:
                raise RuntimeError(
                    f"SLEEK_AOT_OFFLINE=1 refused missing AOT artifact for {rec.get('name')!r} ({tgt}, kind={rec.get('kind')!r})"
                )
            if compile_fn is not None:
                res = compile_fn(dict(rec), tgt)
                results.append(
                    {
                        "name": rec.get("name", ""),
                        "kind": rec.get("kind", ""),
                        "target": tgt,
                        "status": "compiled",
                        "detail": res,
                    }
                )
                continue
            aot_mod = importlib.import_module("sleek._aot")
            kind = str(rec.get("kind", ""))
            if kind == "cute_factory":
                fk = json.loads(str(rec.get("factory_kwargs_json") or "{}"))
                as_raw = json.loads(str(rec.get("arg_specs_json") or "[]"))
                art = aot_mod.compile_cute_factory_aot(
                    mod_name=rec["mod_name"],
                    qualname=rec["qualname"],
                    factory_kwargs=fk,
                    arg_specs=as_raw,
                    target=tgt,
                    cache_dir=cache_dir,
                    max_regs=rec.get("max_regs"),
                    min_blocks_per_mp=rec.get("min_blocks_per_mp"),
                    nofma=bool(rec.get("nofma", False)),
                    frontend_next=bool(rec.get("frontend_next", False)),
                )
                results.append(
                    {
                        "name": rec.get("name", ""),
                        "kind": kind,
                        "target": tgt,
                        "status": "cached" if art.cached else "compiled",
                        "so_path": str(art.so_path),
                    }
                )
            elif kind == "program":
                art = aot_mod.compile_program_aot(
                    rec["name"],
                    target=tgt,
                    cache_dir=cache_dir,
                )
                results.append(
                    {
                        "name": rec.get("name", ""),
                        "kind": kind,
                        "target": tgt,
                        "status": "cached" if art.cached else "compiled",
                        "so_path": str(art.so_path),
                    }
                )
            else:
                raise RuntimeError(
                    f"Cannot automatically warm AOT record kind={kind!r} ({rec.get('name')!r}) without compile_fn"
                )

    return {
        "mode": "from_record",
        "record_path": str(rec_path),
        "count": len(results),
        "dry_run": dry_run,
        "offline": offline,
        "results": results,
    }


def warm(
    targets: Sequence[str] | str | None = None,
    *,
    names: Sequence[str] | None = None,
    from_record: str | Path | None = None,
    cache_dir: str | Path | None = None,
    dry_run: bool = False,
    allow_spill: bool = False,
    max_stack_bytes: int = 0,
    compile_fn: Callable[[dict[str, Any], str], Any] | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Warm AOT artifacts either from a ``SLEEK_AOT_RECORD`` log or registered families."""
    if isinstance(targets, str):
        eff_targets: list[str] | None = [targets]
    elif targets is not None:
        eff_targets = [str(t) for t in targets]
    else:
        eff_targets = None

    if from_record is not None:
        return _warm_from_record(
            from_record,
            targets=eff_targets,
            cache_dir=cache_dir,
            dry_run=dry_run,
            allow_spill=allow_spill,
            max_stack_bytes=max_stack_bytes,
            compile_fn=compile_fn,
        )

    offline = _offline_enabled()
    if offline and not dry_run:
        raise RuntimeError("SLEEK_AOT_OFFLINE=1 refused sleek.aot.warm() compilation")

    wanted = list(names) if names is not None else sorted(_REGISTRY)
    tgt_list = eff_targets or ["sm_100f"]
    results: list[dict[str, Any]] = []
    for nm in wanted:
        entry = _REGISTRY.get(nm)
        if entry is None:
            raise KeyError(f"Unknown AOT family: {nm!r}")
        for tgt in tgt_list:
            if dry_run:
                results.append({"family": nm, "target": tgt, "status": "would_warm"})
                continue
            if compile_fn is not None:
                detail = compile_fn({"family": nm, "target": tgt, "module": entry.module}, tgt)
                results.append({"family": nm, "target": tgt, "status": "compiled", "detail": detail})
                continue
            fn = _resolve_callable(entry, entry.precompile_attr, entry.precompile_fn)
            if fn is None:
                results.append({"family": nm, "target": tgt, "status": "skipped_no_precompile"})
                continue
            out = fn(target=tgt, **kwargs) if kwargs else fn(target=tgt)
            if isinstance(out, (list, tuple, dict)) and len(out) == 0:
                raise RuntimeError(
                    f"AOT family {nm!r} ({tgt}) compiled zero artifacts (refusing silent no-op)"
                )
            results.append({"family": nm, "target": tgt, "status": "compiled", "detail": repr(out)})

    return {
        "mode": "registry",
        "targets": tgt_list,
        "count": len(results),
        "dry_run": dry_run,
        "offline": offline,
        "results": results,
    }


def status(cache_dir: str | Path | None = None, *, target: str | None = None) -> dict[str, Any]:
    """Summarize AOT cache occupancy, targets, and registered families."""
    aot_mod = importlib.import_module("sleek._aot")
    cdir = Path(cache_dir) if cache_dir is not None else Path(aot_mod.default_aot_cache_dir())
    entries = list(aot_mod.list_aot_cache(cdir))
    if target is not None:
        entries = [e for e in entries if e.get("target") == target]
    by_target: dict[str, int] = {}
    total_bytes = 0
    for e in entries:
        t = str(e.get("target", "unknown"))
        by_target[t] = by_target.get(t, 0) + 1
        total_bytes += int(e.get("size_bytes", 0))
    return {
        "cache_dir": str(cdir),
        "count": len(entries),
        "total_bytes": total_bytes,
        "by_target": by_target,
        "registered_families": [e.name for e in list_registered()],
        "offline": _offline_enabled(),
        "entries": entries,
    }


def prune(
    cache_dir: str | Path | None = None,
    *,
    keep_days: float | None = None,
    all_entries: bool = False,
) -> dict[str, Any]:
    """Prune AOT cache entries via ``sleek._aot.prune_aot_cache``."""
    aot_mod = importlib.import_module("sleek._aot")
    cdir = Path(cache_dir) if cache_dir is not None else Path(aot_mod.default_aot_cache_dir())
    return dict(aot_mod.prune_aot_cache(cdir, keep_days=keep_days, all_entries=all_entries))


__all__ = [
    "AOT_OFFLINE_ENV",
    "AOT_RECORD_ENV",
    "AOT_RECORD_SCHEMA",
    "AotSpecEntry",
    "list_registered",
    "list_specs",
    "prune",
    "read_records",
    "record",
    "register",
    "status",
    "unregister",
    "warm",
]
