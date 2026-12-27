# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""First-class 3-kernel ``tcgen05`` attention backward AOT compiler, oracle, and ``PipelineSpec`` builder.

Compiles the dynamic-shape ``preprocess -> main_bwd -> dq_postprocess`` triad once on CPU
(``CUDA_VISIBLE_DEVICES=""``) into the content-addressed ``$SLEEK_HOME/cache/aot/`` cache, runs
zero-cost CPU preflight (``0 B`` stack across all 3 stages, ``sleek-ptx`` fence lint, ``GLIBC <= 2.39``),
builds exact pure-NumPy float64 ``(O, LSE, dQ, dK, dV)`` oracles, and packs a ``kind="pipeline"``
``KernelSpec`` that executes on ``local`` or ``modal:<GPU>`` through the exact same ``Bundle``,
``runner.py`` CUDA-graphed / interleaved worker, ``VerdictCache``, and ``BudgetLedger``.
"""
from __future__ import annotations

import concurrent.futures
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None  # type: ignore[assignment]

import numpy as np

from sleek._dtype import bf16_u16_to_f32 as _bf16_u16_to_f32, f32_to_bf16_u16 as _f32_to_bf16_u16
from sleek.dsl._core.base import default_card_for
from sleek.dsl._core.paths import source_hash
from sleek.dsl.attention import AttentionVariant

from .aot_cache import _is_attention_variant_obj, _load_program_from_file, default_aot_cache_dir, parse_program_spec
from .bundle import PipelineSpec, PipelineStageSpec, check_glibc_max
from .preflight import PreflightError, PreflightResult


@dataclass(frozen=True)
class AttnBwdArtifact:
    """Cached ahead-of-time compiled 3-kernel ``tcgen05`` attention backward triad."""

    name: str
    target: str
    card: str
    head_dim: int
    cta_group: int
    nondet_dq: bool
    q_stages: int
    plan_hash: str
    ptx_norm: str
    ptx_bag: str
    toolchain_sig: str
    cache_key: str
    max_glibc: str
    compile_s: float
    cached: bool
    stages: dict[str, dict[str, Any]]
    regs: int | None = None
    stack_bytes: int | None = None
    lint: dict[str, Any] | None = None
    dsl_version: str = ""
    source_hash: str = ""
    use_spt: bool | None = None
    pack_factor: int = 0
    from_thd: bool = False
    q_block_size: int = 128
    kv_block_size: int = 128
    persistent: bool = False
    use_pdl: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@contextmanager
def _entry_file_lock(lock_path: Path):
    """Cross-process (and cross-thread via distinct open file descriptions) exclusive lock."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with open(lock_path, "a+b") as lock_f:
        if fcntl is not None:
            fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            if fcntl is not None:
                fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)


def resolve_attention_variant(variant_or_spec: Any) -> AttentionVariant:
    """Resolve an ``AttentionVariant`` from an object, ``file.py[:symbol]``, or catalog attention name."""
    if _is_attention_variant_obj(variant_or_spec):
        return variant_or_spec
    if isinstance(variant_or_spec, str):
        fspec = parse_program_spec(variant_or_spec)
        if fspec is not None:
            fpath, sym = fspec
            obj = _load_program_from_file(fpath, sym)
            if _is_attention_variant_obj(obj):
                return obj
            raise TypeError(
                f"{variant_or_spec!r} resolved to {type(obj).__name__}, expected an AttentionVariant for --backward"
            )
        low = variant_or_spec.strip().lower()
        if "attn" in low:
            d = 256 if "d256" in low else (64 if "d64" in low else 128)
            return AttentionVariant(name=variant_or_spec.strip(), head_dim=d, causal=True)
    raise TypeError(
        f"Expected an AttentionVariant, file.py[:symbol] exporting one, or attention catalog name, "
        f"got {variant_or_spec!r}"
    )


def _bwd_fake_calls(
    head_dim: int,
    cta_group: int,
    *,
    nondet_dq: bool,
    from_thd: bool = False,
    block_mask: bool = False,
    doc_mask: bool = False,
    key_mask: bool = False,
    head_bias: bool = False,
    score_bias: bool = False,
    score_bias_grad: bool = False,
    t_divisibility: int = 128,
) -> dict[str, str]:
    t_sym = f"cute.sym_int32(divisibility={int(t_divisibility)})" if int(t_divisibility) > 1 else "cute.sym_int32()"
    dyn_hdr = (
        f"D = {int(head_dim)}\n"
        "B = cute.sym_int32()\n"
        "Hq = cute.sym_int32()\n"
        "Hkv = cute.sym_int32()\n"
        f"T = {t_sym}\n"
        "QB = cute.sym_int32()\n"
        "t4q = cute.runtime.make_fake_compact_tensor(cutlass.BFloat16, (B, Hq, T, D), stride_order=(3, 2, 1, 0), assumed_align=16)\n"
        "t4k = cute.runtime.make_fake_compact_tensor(cutlass.BFloat16, (B, Hkv, T, D), stride_order=(3, 2, 1, 0), assumed_align=16)\n"
        "t3s = cute.runtime.make_fake_compact_tensor(cutlass.Float32, (B, Hq, T), stride_order=(2, 1, 0), assumed_align=16)\n"
        "tdq = cute.runtime.make_fake_compact_tensor(cutlass.Float32, (B, Hq, T, D), stride_order=(3, 2, 1, 0), assumed_align=16)\n"
    )
    if from_thd:
        dyn_hdr += (
            "HD = cute.sym_int32(divisibility=128)\n"
            "t2o = cute.runtime.make_fake_compact_tensor(cutlass.BFloat16, (T, HD), stride_order=(1, 0), assumed_align=16)\n"
            "t2l = cute.runtime.make_fake_compact_tensor(cutlass.Float32, (T, Hq), stride_order=(1, 0), assumed_align=16)\n"
        )
        o_arg, l_arg = "t2o", "t2l"
    else:
        o_arg, l_arg = "t4q", "t3s"
    extra_tensors: list[str] = []
    extra_scalars: list[str] = []
    if block_mask:
        dyn_hdr += (
            "BM_R = cute.sym_int32()\n"
            "BM_C = cute.sym_int32()\n"
            "tqnb = cute.runtime.make_fake_compact_tensor(cutlass.Int32, (BM_R,), stride_order=(0,), assumed_align=4)\n"
            "tqix = cute.runtime.make_fake_compact_tensor(cutlass.Int32, (BM_R, BM_C), stride_order=(1, 0), assumed_align=4)\n"
        )
        extra_tensors.extend(["tqnb", "tqix"])
        if not nondet_dq:
            extra_tensors.append("tqix")
        extra_scalars.extend(["cutlass.Int32(0)", "cutlass.Int32(0)", "cutlass.Int32(4)"])
    if doc_mask:
        dyn_hdr += "tdoc = cute.runtime.make_fake_compact_tensor(cutlass.Int32, (B, T), stride_order=(1, 0), assumed_align=4)\n"
        extra_tensors.append("tdoc")
    if key_mask:
        dyn_hdr += "tkm = cute.runtime.make_fake_compact_tensor(cutlass.Uint8, (B, T), stride_order=(1, 0), assumed_align=1)\n"
        extra_tensors.append("tkm")
    if head_bias:
        dyn_hdr += "thb = cute.runtime.make_fake_compact_tensor(cutlass.Float32, (Hq,), stride_order=(0,), assumed_align=4)\n"
        extra_tensors.append("thb")
    if score_bias:
        dyn_hdr += (
            "SB_LEN = cute.sym_int32()\n"
            "tsb = cute.runtime.make_fake_compact_tensor(cutlass.Float32, (SB_LEN,), stride_order=(0,), assumed_align=4)\n"
        )
        extra_tensors.append("tsb")
        if score_bias_grad:
            dyn_hdr += "tdsb = cute.runtime.make_fake_compact_tensor(cutlass.Float32, (SB_LEN,), stride_order=(0,), assumed_align=4)\n"
            extra_tensors.append("tdsb")
        extra_scalars.extend(["cutlass.Int32(1)", "cutlass.Int32(0)", "cutlass.Int32(0)", "cutlass.Int32(512)"])

    if not nondet_dq:
        dyn_hdr += (
            "tsem = cute.runtime.make_fake_compact_tensor(cutlass.Int32, (B, Hq, QB, 2), stride_order=(3, 2, 1, 0), assumed_align=16)\n"
            if cta_group == 2
            else "tsem = cute.runtime.make_fake_compact_tensor(cutlass.Int32, (B, Hq, QB), stride_order=(2, 1, 0), assumed_align=16)\n"
        )
        pre_fc = dyn_hdr + f"args = (t4q, {o_arg}, {l_arg}, t3s, t3s, tdq, tsem, cutlass.Int32(1), cutlass.Int32(512), cutlass.Int32(8), cutlass.Int32(2), cuda.CUstream(0))\n"
        main_args = ["t4q", "t4k", "t4k", "t4q", "t3s", "t3s", "tdq", "t4k", "t4k", "tsem", *extra_tensors, "cutlass.Int32(1)", "cutlass.Int32(512)", "cutlass.Int32(8)", "cutlass.Int32(2)", "cutlass.Float32(0.125)", *extra_scalars, "cuda.CUstream(0)"]
        main_fc = dyn_hdr + f"args = ({', '.join(main_args)})\n"
    else:
        pre_fc = dyn_hdr + f"args = (t4q, {o_arg}, {l_arg}, t3s, t3s, tdq, cutlass.Int32(1), cutlass.Int32(512), cutlass.Int32(8), cutlass.Int32(2), cuda.CUstream(0))\n"
        main_args = ["t4q", "t4k", "t4k", "t4q", "t3s", "t3s", "tdq", "t4k", "t4k", *extra_tensors, "cutlass.Int32(1)", "cutlass.Int32(512)", "cutlass.Int32(8)", "cutlass.Int32(2)", "cutlass.Float32(0.125)", *extra_scalars, "cuda.CUstream(0)"]
        main_fc = dyn_hdr + f"args = ({', '.join(main_args)})\n"
    post_fc = dyn_hdr + "args = (tdq, t4q, cutlass.Int32(1), cutlass.Int32(512), cutlass.Int32(8), cutlass.Float32(0.125), cuda.CUstream(0))\n"
    return {"preprocess": pre_fc, "main_bwd": main_fc, "dq_postprocess": post_fc}


def _compile_stage_cpu(
    stage_key: str,
    src: str,
    *,
    c_prefix: str,
    target: str,
    fake_call: str,
    out_dir: Path,
    max_glibc: tuple[int, int],
) -> dict[str, Any]:
    """Compile one CuTe DSL backward stage module on CPU (``CUDA_VISIBLE_DEVICES=""``) to ``.so`` + ``.h``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    mod_p = out_dir / f"{c_prefix}_mod.py"
    mod_p.write_text(src, encoding="utf-8")
    drv = out_dir / f"{c_prefix}_drv.py"
    ptx_dir = out_dir / f"{c_prefix}.ptx"
    ptx_dir.mkdir(parents=True, exist_ok=True)
    drv.write_text(
        "import os, sys\n"
        "os.environ['CUDA_VISIBLE_DEVICES'] = ''\n"
        f"os.environ['CUTE_DSL_ARCH'] = {target!r}\n"
        "os.environ['CUTE_DSL_KEEP_PTX'] = '1'\n"
        f"os.environ['CUTE_DSL_DUMP_DIR'] = {str(ptx_dir)!r}\n"
        f"sys.path.insert(0, {str(out_dir)!r})\n"
        "import cutlass, cutlass.cute as cute, cuda.bindings.driver as cuda\n"
        f"import {c_prefix}_mod as mod\n"
        f"{fake_call}\n"
        "fn = mod.make_kernel()\n"
        "compiled = cute.compile[cute.FrontendNext](fn, *args)\n"
        f"compiled.export_to_c(file_path={str(out_dir)!r}, file_name={c_prefix!r}, function_prefix={c_prefix!r})\n",
        encoding="utf-8",
    )
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["CUTE_DSL_ARCH"] = str(target)
    t0 = time.perf_counter()
    proc = subprocess.run([sys.executable, str(drv)], env=env, capture_output=True, text=True, timeout=240)
    if proc.returncode != 0:
        raise RuntimeError(
            f"CPU AOT compile failed for attn_bwd stage {stage_key!r} ({c_prefix}, {target}):\n"
            f"{(proc.stderr or proc.stdout)[-2500:]}"
        )
    obj_p = out_dir / f"{c_prefix}.o"
    hdr_p = out_dir / f"{c_prefix}.h"
    so_p = out_dir / f"{c_prefix}.so"
    cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if not cc:
        raise RuntimeError("No C linker (cc/gcc/clang) found to link attn_bwd .so")
    subprocess.run([cc, "-shared", "-o", str(so_p), str(obj_p)], check=True, capture_output=True)
    glibc_str = check_glibc_max(so_p, max_ver=max_glibc)

    from sleek.dsl.inspect import inspect_artifact

    ptxs = sorted(p for p in ptx_dir.rglob("*.ptx") if p.is_file())
    rep = inspect_artifact(so_p, ptx_path=ptxs[0] if ptxs else None, target=target, max_stack_bytes=-1)
    return {
        "stage": stage_key,
        "c_prefix": c_prefix,
        "so_path": str(so_p),
        "header_path": str(hdr_p),
        "regs": rep.regs,
        "stack_bytes": rep.stack_bytes,
        "fence_lint": rep.fence_lint,
        "fence_releases": rep.fence_releases,
        "fence_fenced": rep.fence_fenced,
        "async_free": rep.async_free,
        "ptx_norm": rep.ptx_norm,
        "ptx_bag": rep.ptx_bag,
        "max_glibc": glibc_str,
        "compile_s": round(time.perf_counter() - t0, 3),
    }


def _glibc_tuple(s: str) -> tuple[int, int]:
    if not s or not s.startswith("GLIBC_"):
        return (0, 0)
    parts = s.split("_", 1)[1].split(".")
    return (int(parts[0]), int(parts[1]))


def compile_attention_bwd_aot(
    variant_or_spec: Any,
    *,
    target: str = "sm_100f",
    cta_group: int | None = None,
    q_stages: int | None = None,
    nondet_dq: bool = False,
    use_spt: bool | None = None,
    pack_factor: int = 0,
    from_thd: bool = False,
    use_pdl: bool | None = False,
    persistent: bool | None = None,
    cache_dir: str | Path | None = None,
    fresh: bool = False,
    max_glibc: tuple[int, int] = (2, 39),
    jobs: int = 3,
    name: str | None = None,
) -> AttnBwdArtifact:
    """Compile (or reuse cached) 3-kernel dynamic-shape Blackwell attention backward ``.so`` triad on CPU."""
    from sleek.dsl._device.compile import _cutlass_dsl_version, toolchain_signature

    variant = resolve_attention_variant(variant_or_spec)
    tgt = str(target)
    is_sm12 = tgt.startswith("sm_12")
    if not (is_sm12 or tgt.startswith(("sm_100", "sm_103"))):
        raise ValueError(
            f"3-kernel attention backward requires a Blackwell target (sm_120a/sm_121a/sm_100f/sm_103f/sm_100a/sm_103a), got {tgt!r}"
        )

    base_name = name or f"{variant.default_name()}_bwd"
    c_safe = "".join(ch if (ch.isalnum() or ch == "_") else "_" for ch in base_name)
    if c_safe and c_safe[0].isdigit():
        c_safe = f"k_{c_safe}"

    if is_sm12:
        from sleek.dsl._core.emit.sm12x.attn_bwd import (
            emit_sm12x_attn_bwd_dq_postprocess_module,
            emit_sm12x_attn_bwd_preprocess_module,
            sm12x_bwd_tile_shape,
        )

        eff_cg = 1
        eff_qs = 1
        eff_pdl = False
        eff_persistent = False
        q_blk, kv_blk = sm12x_bwd_tile_shape(variant.head_dim)
        qkv_dt = "float16" if variant.precision == "f16" else "bfloat16"
        main_src, _spec, bwd_plan = variant.backward_module(
            target=tgt,
            nondet_dq=nondet_dq,
            name=f"{c_safe}_main",
        )
        pre_src = emit_sm12x_attn_bwd_preprocess_module(
            head_dim=variant.head_dim,
            zero_sem=(not nondet_dq),
            from_thd=bool(from_thd),
            qkv_dtype=qkv_dt,
            target=tgt,
            name=f"{c_safe}_pre",
        )
        post_src = emit_sm12x_attn_bwd_dq_postprocess_module(
            head_dim=variant.head_dim,
            qkv_dtype=qkv_dt,
            target=tgt,
            name=f"{c_safe}_post",
        )
    else:
        from sleek.dsl._core.emit.sm10x.attn_bwd import (
            emit_attn_bwd_dq_postprocess_module,
            emit_attn_bwd_preprocess_module,
        )
        from sleek.dsl._core.ws.tcgen05_attn_bwd import attn_bwd_default_stages, attn_bwd_tile_shape
        from sleek.dsl.schedule import auto_attention_bwd_schedule

        sched = auto_attention_bwd_schedule(head_dim=variant.head_dim, target=tgt, nondet_dq=nondet_dq)
        eff_cg = int(sched.cta_group if cta_group is None else cta_group)
        eff_qs = int(attn_bwd_default_stages(variant.head_dim, cta_group=eff_cg)[0] if q_stages is None else q_stages)
        kv_blk, q_blk, _ = attn_bwd_tile_shape(variant.head_dim, cta_group=eff_cg)
        if int(variant.head_dim) == 256:
            if use_pdl is True:
                raise ValueError(
                    "compile_attention_bwd_aot: use_pdl=True is not supported for head_dim=256 "
                    "(d256 backward kernel does not emit PDL griddepcontrol); pass use_pdl=False"
                )
            eff_pdl = False
            eff_persistent = False
        else:
            eff_pdl = bool(use_pdl)
            eff_persistent = bool(persistent)
        qkv_dt = "float16" if variant.precision == "f16" else "bfloat16"
        main_src, _spec, bwd_plan = variant.backward_module(
            target=tgt,
            cta_group=eff_cg,
            q_stages=eff_qs,
            nondet_dq=nondet_dq,
            use_spt=use_spt,
            pack_factor=int(pack_factor),
            persistent=eff_persistent,
            use_pdl=eff_pdl,
            name=f"{c_safe}_main",
        )
        pre_src = emit_attn_bwd_preprocess_module(
            head_dim=variant.head_dim,
            cta_group=eff_cg,
            zero_sem=(not nondet_dq),
            from_thd=bool(from_thd),
            use_pdl=eff_pdl,
            qkv_dtype=qkv_dt,
            target=tgt,
            name=f"{c_safe}_pre",
        )
        post_src = emit_attn_bwd_dq_postprocess_module(
            head_dim=variant.head_dim,
            cta_group=eff_cg,
            use_pdl=eff_pdl,
            qkv_dtype=qkv_dt,
            target=tgt,
            name=f"{c_safe}_post",
        )

    plan_hash = bwd_plan.hash() if hasattr(bwd_plan, "hash") else hashlib.sha256(main_src.encode("utf-8")).hexdigest()[:16]
    tc_sig = toolchain_signature()
    src_digest = hashlib.sha256(
        (pre_src + "\n---\n" + main_src + "\n---\n" + post_src).encode("utf-8")
    ).hexdigest()[:24]
    ckey = hashlib.sha256(
        f"aot-bwd-v2|{base_name}|{tgt}|{plan_hash}|{use_spt}|{int(pack_factor)}|{bool(from_thd)}|{src_digest}|{tc_sig}".encode("utf-8")
    ).hexdigest()[:24]

    root = Path(cache_dir) if cache_dir is not None else default_aot_cache_dir()
    entry_dir = root / tgt / f"bwd_{c_safe}_{ckey}"
    meta_file = entry_dir / "bwd_aot_meta.json"

    def _load_cached_bwd(cand_dir: Path, meta: dict[str, Any]) -> AttnBwdArtifact | None:
        st_raw = meta.get("stages") or {}
        st_map: dict[str, Any] = {}
        for st_k in ("preprocess", "main_bwd", "dq_postprocess"):
            if st_k not in st_raw:
                return None
            ent = dict(st_raw[st_k])
            sp = Path(ent["so_path"])
            hp = Path(ent["header_path"])
            if not sp.is_file():
                sp = cand_dir / sp.name
            if not hp.is_file():
                hp = cand_dir / hp.name
            if not (sp.is_file() and hp.is_file()):
                return None
            ent["so_path"] = str(sp)
            ent["header_path"] = str(hp)
            st_map[st_k] = ent
        return AttnBwdArtifact(
            name=base_name,
            target=tgt,
            card=meta.get("card", default_card_for(tgt)),
            head_dim=int(meta["head_dim"]),
            cta_group=int(meta["cta_group"]),
            nondet_dq=bool(meta["nondet_dq"]),
            q_stages=int(meta["q_stages"]),
            plan_hash=meta["plan_hash"],
            ptx_norm=meta.get("ptx_norm", ""),
            ptx_bag=meta.get("ptx_bag", ""),
            toolchain_sig=str(meta.get("toolchain_sig", tc_sig)),
            cache_key=str(meta.get("cache_key", ckey)),
            max_glibc=meta.get("max_glibc", ""),
            compile_s=0.0,
            cached=True,
            stages=st_map,
            regs=meta.get("regs"),
            stack_bytes=meta.get("stack_bytes"),
            lint=meta.get("lint"),
            dsl_version=meta.get("dsl_version", ""),
            source_hash=meta.get("source_hash", ""),
            use_spt=meta.get("use_spt"),
            pack_factor=int(meta.get("pack_factor", 0)),
            from_thd=bool(meta.get("from_thd", False)),
            q_block_size=int(meta.get("q_block_size", q_blk)),
            kv_block_size=int(meta.get("kv_block_size", kv_blk)),
            persistent=bool(meta.get("persistent", False)),
            use_pdl=bool(meta.get("use_pdl", False)),
        )

    if (not fresh) and meta_file.is_file():
        try:
            hit = _load_cached_bwd(entry_dir, json.loads(meta_file.read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError):
            hit = None
        if hit is not None:
            return hit

    if os.environ.get("SLEEK_AOT_OFFLINE") == "1":
        tgt_dir = root / tgt
        if tgt_dir.is_dir():
            for cand_dir in sorted(tgt_dir.glob(f"bwd_{c_safe}_*")):
                cm = cand_dir / "bwd_aot_meta.json"
                if not cm.is_file():
                    continue
                meta = json.loads(cm.read_text(encoding="utf-8"))
                if (
                    meta.get("plan_hash") == plan_hash
                    and int(meta.get("cta_group", -1)) == eff_cg
                    and bool(meta.get("nondet_dq", False)) == bool(nondet_dq)
                    and bool(meta.get("use_pdl", False)) == eff_pdl
                    and bool(meta.get("persistent", False)) == eff_persistent
                ):
                    hit = _load_cached_bwd(cand_dir, meta)
                    if hit is not None:
                        return hit
        raise RuntimeError(
            f"SLEEK_AOT_OFFLINE=1: precompiled attention backward artifact not found for {base_name!r} "
            f"(target={tgt}, cta_group={eff_cg}, plan={plan_hash[:12]}) in {tgt_dir}"
        )

    entry_dir.mkdir(parents=True, exist_ok=True)
    with _entry_file_lock(entry_dir / ".aot.lock"):
        if (not fresh) and meta_file.is_file():
            try:
                hit = _load_cached_bwd(entry_dir, json.loads(meta_file.read_text(encoding="utf-8")))
            except (OSError, json.JSONDecodeError):
                hit = None
            if hit is not None:
                return hit

        t0 = time.perf_counter()
        fcs = _bwd_fake_calls(
            variant.head_dim,
            eff_cg,
            nondet_dq=nondet_dq,
            from_thd=bool(from_thd),
            block_mask=bool(variant.block_mask),
            doc_mask=bool(variant.doc_mask),
            key_mask=bool(variant.key_mask),
            head_bias=bool(variant.head_bias),
            score_bias=bool(variant.score_bias),
            score_bias_grad=bool(variant.score_bias_grad),
            t_divisibility=(1 if (is_sm12 or variant.head_dim == 256) else 128),
        )
        stage_jobs = [
            ("preprocess", pre_src, f"{c_safe}_pre", fcs["preprocess"]),
            ("main_bwd", main_src, f"{c_safe}_main", fcs["main_bwd"]),
            ("dq_postprocess", post_src, f"{c_safe}_post", fcs["dq_postprocess"]),
        ]
        stage_tmp = Path(tempfile.mkdtemp(prefix=f"sleek_bwd_aot_{c_safe}_"))
        tid_tag = f"{os.getpid()}.{threading.get_ident()}"
        pending_tmps: list[Path] = []
        try:
            results: dict[str, dict[str, Any]] = {}
            n_workers = max(1, min(int(jobs), 3))
            if n_workers == 1:
                for sk, ssrc, pref, fc in stage_jobs:
                    results[sk] = _compile_stage_cpu(
                        sk, ssrc, c_prefix=pref, target=tgt, fake_call=fc, out_dir=stage_tmp / sk, max_glibc=max_glibc,
                    )
            else:
                with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as pool:
                    futs = {
                        pool.submit(
                            _compile_stage_cpu,
                            sk,
                            ssrc,
                            c_prefix=pref,
                            target=tgt,
                            fake_call=fc,
                            out_dir=stage_tmp / sk,
                            max_glibc=max_glibc,
                        ): sk
                        for sk, ssrc, pref, fc in stage_jobs
                    }
                    for fut, sk in futs.items():
                        results[sk] = fut.result()

            final_stages: dict[str, dict[str, Any]] = {}
            for sk in ("preprocess", "main_bwd", "dq_postprocess"):
                r = results[sk]
                so_dst = entry_dir / Path(r["so_path"]).name
                hdr_dst = entry_dir / Path(r["header_path"]).name
                so_tmp = entry_dir / f"{so_dst.name}.tmp.{tid_tag}"
                hdr_tmp = entry_dir / f"{hdr_dst.name}.tmp.{tid_tag}"
                pending_tmps.extend((so_tmp, hdr_tmp))
                shutil.copy2(r["so_path"], so_tmp)
                os.replace(so_tmp, so_dst)
                shutil.copy2(r["header_path"], hdr_tmp)
                os.replace(hdr_tmp, hdr_dst)
                final_stages[sk] = {
                    "name": sk,
                    "c_prefix": r["c_prefix"],
                    "so_path": str(so_dst),
                    "header_path": str(hdr_dst),
                    "regs": r["regs"],
                    "stack_bytes": r["stack_bytes"],
                    "fence_lint": r["fence_lint"],
                    "max_glibc": r["max_glibc"],
                    "compile_s": r["compile_s"],
                }

            main_r = results["main_bwd"]
            worst_glibc = max((r["max_glibc"] for r in results.values()), key=_glibc_tuple)
            max_stack = max((int(r["stack_bytes"] or 0) for r in results.values()), default=0)
            lint_info = {
                "lint": main_r["fence_lint"],
                "releases": int(main_r.get("fence_releases") or 0),
                "fenced": int(main_r.get("fence_fenced") or 0),
                "async_free": bool(main_r.get("async_free", False)),
            }
            card = default_card_for(tgt)
            sh = source_hash()
            dsl_ver = _cutlass_dsl_version()
            meta = {
                "schema": "sleek.aot.bwd.v1",
                "name": base_name,
                "target": tgt,
                "card": card,
                "head_dim": int(variant.head_dim),
                "cta_group": eff_cg,
                "nondet_dq": bool(nondet_dq),
                "q_stages": eff_qs,
                "plan_hash": plan_hash,
                "ptx_norm": main_r["ptx_norm"],
                "ptx_bag": main_r["ptx_bag"],
                "toolchain_sig": tc_sig,
                "cache_key": ckey,
                "max_glibc": worst_glibc,
                "stages": final_stages,
                "regs": main_r["regs"],
                "stack_bytes": max_stack,
                "lint": lint_info,
                "dsl_version": dsl_ver,
                "source_hash": sh,
                "use_spt": use_spt,
                "pack_factor": int(pack_factor),
                "from_thd": bool(from_thd),
                "use_pdl": eff_pdl,
                "persistent": eff_persistent,
                "q_block_size": int(q_blk),
                "kv_block_size": int(kv_blk),
            }
            tmp_meta = entry_dir / f"bwd_aot_meta.json.tmp.{tid_tag}"
            pending_tmps.append(tmp_meta)
            tmp_meta.write_text(json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")
            os.replace(tmp_meta, meta_file)
            elapsed = round(time.perf_counter() - t0, 3)

            return AttnBwdArtifact(
                name=base_name,
                target=tgt,
                card=card,
                head_dim=int(variant.head_dim),
                cta_group=eff_cg,
                nondet_dq=bool(nondet_dq),
                q_stages=eff_qs,
                plan_hash=plan_hash,
                ptx_norm=main_r["ptx_norm"],
                ptx_bag=main_r["ptx_bag"],
                toolchain_sig=tc_sig,
                cache_key=ckey,
                max_glibc=worst_glibc,
                compile_s=elapsed,
                cached=False,
                stages=final_stages,
                regs=main_r["regs"],
                stack_bytes=max_stack,
                lint=lint_info,
                dsl_version=dsl_ver,
                source_hash=sh,
                use_spt=use_spt,
                pack_factor=int(pack_factor),
                from_thd=bool(from_thd),
                q_block_size=int(q_blk),
                kv_block_size=int(kv_blk),
                persistent=eff_persistent,
                use_pdl=eff_pdl,
            )
        finally:
            for _tp in pending_tmps:
                try:
                    if _tp.exists():
                        _tp.unlink()
                except OSError:
                    pass
            shutil.rmtree(stage_tmp, ignore_errors=True)


def preflight_attention_bwd(
    art: AttnBwdArtifact,
    *,
    allow_spill: bool = False,
    require_lint_pass: bool = True,
    raise_on_fail: bool = True,
) -> PreflightResult:
    """Zero-cost CPU preflight for a 3-kernel ``AttnBwdArtifact`` before any GPU spend."""
    errors: list[str] = []
    warnings: list[str] = []
    for sk in ("preprocess", "main_bwd", "dq_postprocess"):
        st = art.stages.get(sk)
        if not st:
            errors.append(f"missing stage {sk!r}")
            continue
        sb = st.get("stack_bytes")
        if sb is not None and int(sb) > 0:
            msg = f"stage {sk} spills {sb} B local stack (regs={st.get('regs')})"
            if allow_spill:
                warnings.append(msg)
            else:
                errors.append(msg)
        if sk == "main_bwd" and require_lint_pass:
            fl = str(st.get("fence_lint") or "")
            if fl not in ("pass", "vacuous"):
                errors.append(f"main_bwd fence_lint={fl!r} (expected 'pass')")
    res = PreflightResult(
        ok=(len(errors) == 0),
        name=art.name,
        target=art.target,
        regs=art.regs,
        stack_bytes=art.stack_bytes,
        fence_lint=str((art.lint or {}).get("lint") or ""),
        max_glibc=art.max_glibc,
        has_oracle=True,
        errors=tuple(errors),
        warnings=tuple(warnings),
    )
    if raise_on_fail and not res.ok:
        raise PreflightError(res)
    return res


def _fwd_o_lse_f64(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    variant: AttentionVariant,
    *,
    block_mask: Any = None,
    doc_id: Any = None,
    key_mask: Any = None,
    head_bias: Any = None,
    score_bias: Any = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact float64 ``(O, LSE)`` matching ``AttentionVariant.backward_oracle``."""
    return variant.oracle(
        q,
        k,
        v,
        block_mask=block_mask,
        doc_id=doc_id,
        key_mask=key_mask,
        head_bias=head_bias,
        score_bias=score_bias,
    )


def build_attention_bwd_oracle(
    variant: AttentionVariant,
    *,
    dims: dict[str, int],
    seed: int = 17401,
    rel_l2_tol: float = 0.03,
    block_mask: Any = None,
    doc_id: Any = None,
    key_mask: Any = None,
    head_bias: Any = None,
    score_bias: Any = None,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, dict[str, Any]]]:
    """Generate seeded BF16 inputs + exact float64 ``(dQ, dK, dV)`` reference tensors for ``variant``."""
    B = int(dims["B"])
    Hq = int(dims["Hq"])
    Hkv = int(dims["Hkv"])
    T = int(dims["T"])
    D = int(dims["D"])
    rng = np.random.default_rng(int(seed))
    q_u16 = _f32_to_bf16_u16((rng.standard_normal((B, Hq, T, D)) * 0.25).astype(np.float32))
    k_u16 = _f32_to_bf16_u16((rng.standard_normal((B, Hkv, T, D)) * 0.25).astype(np.float32))
    v_u16 = _f32_to_bf16_u16((rng.standard_normal((B, Hkv, T, D)) * 0.25).astype(np.float32))
    do_u16 = _f32_to_bf16_u16((rng.standard_normal((B, Hq, T, D)) * 0.25).astype(np.float32))

    q_f = _bf16_u16_to_f32(q_u16)
    k_f = _bf16_u16_to_f32(k_u16)
    v_f = _bf16_u16_to_f32(v_u16)
    do_f = _bf16_u16_to_f32(do_u16)

    hb_f32 = None
    if variant.head_bias:
        hb_f32 = (
            np.ascontiguousarray(head_bias, dtype=np.float32).reshape(Hq)
            if head_bias is not None
            else np.ascontiguousarray(rng.uniform(-0.25, 0.25, size=(Hq,)), dtype=np.float32)
        )
    doc_i32 = None
    if variant.doc_mask:
        if doc_id is not None:
            doc_i32 = np.ascontiguousarray(doc_id, dtype=np.int32).reshape(B, T)
        elif block_mask is not None and getattr(block_mask, "doc_id", None) is not None:
            doc_i32 = np.ascontiguousarray(block_mask.doc_id, dtype=np.int32).reshape(B, T)
        else:
            doc_i32 = np.zeros((B, T), dtype=np.int32)

    km_u8 = None
    if variant.key_mask:
        from sleek.dsl._oracle.model_oracles import normalize_key_mask_2d

        if key_mask is not None:
            km_u8 = normalize_key_mask_2d(key_mask, B, T)
        else:
            km_u8 = np.ones((B, T), dtype=np.uint8)
            for b_i in range(B):
                v_len = max(1, T - ((b_i * 19) % max(1, T // 2)))
                km_u8[b_i, v_len:] = 0

    sb_f32 = None
    if variant.score_bias:
        sb_f32 = (
            np.ascontiguousarray(score_bias, dtype=np.float32)
            if score_bias is not None
            else np.ascontiguousarray(rng.standard_normal((B, Hq, T, T)) * 0.25, dtype=np.float32)
        )

    o_f64, lse_f64 = _fwd_o_lse_f64(
        q_f, k_f, v_f, variant, block_mask=block_mask, doc_id=doc_i32, key_mask=km_u8, head_bias=hb_f32, score_bias=sb_f32,
    )
    o_u16 = _f32_to_bf16_u16(o_f64.astype(np.float32))
    lse_f32 = np.ascontiguousarray(lse_f64.astype(np.float32))

    bwd_out = variant.backward_oracle(
        q_f,
        k_f,
        v_f,
        do_f,
        scale=(1.0 / math.sqrt(D)),
        block_mask=block_mask,
        doc_id=doc_i32,
        key_mask=km_u8,
        head_bias=hb_f32,
        score_bias=sb_f32,
        return_d_score_bias=bool(variant.score_bias_grad),
    )
    if variant.score_bias_grad:
        dq_ref, dk_ref, dv_ref, _delta_ref, dsb_ref = bwd_out
    else:
        dq_ref, dk_ref, dv_ref, _delta_ref = bwd_out
        dsb_ref = None
    inputs: dict[str, np.ndarray] = {
        "q": q_u16,
        "k": k_u16,
        "v": v_u16,
        "do": do_u16,
        "o": o_u16,
        "lse": lse_f32,
    }
    if doc_i32 is not None:
        inputs["doc_id"] = doc_i32
    if km_u8 is not None:
        inputs["key_mask"] = km_u8
    if hb_f32 is not None:
        inputs["head_bias"] = hb_f32
    if sb_f32 is not None:
        inputs["score_bias"] = sb_f32
    expected = {
        "dq": np.ascontiguousarray(dq_ref.astype(np.float32)),
        "dk": np.ascontiguousarray(dk_ref.astype(np.float32)),
        "dv": np.ascontiguousarray(dv_ref.astype(np.float32)),
    }
    checks = {
        "dq": {"mode": "rel_l2", "rel_l2": float(rel_l2_tol)},
        "dk": {"mode": "rel_l2", "rel_l2": float(rel_l2_tol)},
        "dv": {"mode": "rel_l2", "rel_l2": float(rel_l2_tol)},
    }
    if dsb_ref is not None:
        expected["d_score_bias"] = np.ascontiguousarray(dsb_ref.reshape(-1).astype(np.float32))
        checks["d_score_bias"] = {"mode": "rel_l2", "rel_l2": float(rel_l2_tol)}
    return inputs, expected, checks


def _bwd_buffer_specs(
    dims: dict[str, int],
    *,
    cta_group: int,
    nondet_dq: bool,
    for_bench: bool,
    q_block_size: int = 128,
) -> list[dict[str, Any]]:
    B, Hq, Hkv, T, D = int(dims["B"]), int(dims["Hq"]), int(dims["Hkv"]), int(dims["T"]), int(dims["D"])
    qb_end = (T + int(q_block_size) - 1) // int(q_block_size)
    t_pad = qb_end * int(q_block_size)
    in_init = "bf16_rand" if for_bench else "input"
    bufs: list[dict[str, Any]] = [
        {"name": "q", "shape": [B, Hq, T, D], "dtype": "bfloat16", "init": in_init},
        {"name": "k", "shape": [B, Hkv, T, D], "dtype": "bfloat16", "init": in_init},
        {"name": "v", "shape": [B, Hkv, T, D], "dtype": "bfloat16", "init": in_init},
        {"name": "do", "shape": [B, Hq, T, D], "dtype": "bfloat16", "init": in_init},
        {"name": "o", "shape": [B, Hq, T, D], "dtype": "bfloat16", "init": in_init},
        {"name": "lse", "shape": [B, Hq, T], "dtype": "float32", "init": ("zeros" if for_bench else "input")},
        {"name": "delta", "shape": [B, Hq, t_pad], "dtype": "float32", "init": "zeros"},
        {"name": "lse_log2", "shape": [B, Hq, t_pad], "dtype": "float32", "init": "zeros"},
        {"name": "dq_accum", "shape": [B, Hq, t_pad, D], "dtype": "float32", "init": "zeros"},
        {"name": "dq", "shape": [B, Hq, T, D], "dtype": "bfloat16", "init": "zeros"},
        {"name": "dk", "shape": [B, Hkv, T, D], "dtype": "bfloat16", "init": "zeros"},
        {"name": "dv", "shape": [B, Hkv, T, D], "dtype": "bfloat16", "init": "zeros"},
    ]
    if not nondet_dq:
        sem_shape = [B, Hq, qb_end, 2] if cta_group == 2 else [B, Hq, qb_end]
        bufs.append({"name": "dq_sem", "shape": sem_shape, "dtype": "int32", "init": "zeros"})
    return bufs


def default_bwd_dims(variant: AttentionVariant, overrides: dict[str, int] | None = None) -> dict[str, int]:
    d = {"B": 1, "Hq": 8, "Hkv": 2, "T": 512, "D": int(variant.head_dim)}
    if overrides:
        d.update({k: int(v) for k, v in overrides.items()})
    d["D"] = int(variant.head_dim)
    return d


def prepare_attention_bwd_bundle_item(
    art: AttnBwdArtifact,
    variant: AttentionVariant,
    *,
    label: str | None = None,
    dims: dict[str, int] | None = None,
    bench_dims: dict[str, int] | None = None,
    block_mask: Any = None,
    bench_block_mask: Any = None,
    doc_id: Any = None,
    bench_doc_id: Any = None,
    key_mask: Any = None,
    bench_key_mask: Any = None,
    head_bias: Any = None,
    score_bias: Any = None,
    bench_score_bias: Any = None,
    reps: int = 20,
    warmup: int = 5,
    seed: int = 17401,
    input_mode: str = "oracle",
    interleave_group: str = "",
    cuda_graph: bool = True,
    graph_iters: int = 5,
    watchdog_s: float | None = 45.0,
) -> dict[str, Any]:
    """Build a ``kind='pipeline'`` item dict consumable by ``build_bundle_from_artifacts``."""
    v_dims = default_bwd_dims(variant, dims)
    sm_scale = 1.0 / math.sqrt(float(v_dims["D"]))
    scalars: dict[str, Any] = {
        "batch_size": v_dims["B"],
        "t_len": v_dims["T"],
        "h_q": v_dims["Hq"],
        "h_kv": v_dims["Hkv"],
        "sm_scale": sm_scale,
    }
    bwd_q_blk = int(getattr(art, "q_block_size", 128))
    bwd_kv_blk = int(getattr(art, "kv_block_size", 256 if art.cta_group == 2 else 128))
    bufs = _bwd_buffer_specs(
        v_dims,
        cta_group=art.cta_group,
        nondet_dq=art.nondet_dq,
        for_bench=(input_mode != "oracle"),
        q_block_size=bwd_q_blk,
    )

    in_arrs: dict[str, np.ndarray] = {}
    exp_arrs: dict[str, np.ndarray] = {}
    checks: dict[str, dict[str, Any]] | None = None
    if input_mode == "oracle":
        in_arrs, exp_arrs, checks = build_attention_bwd_oracle(
            variant,
            dims=v_dims,
            seed=seed,
            block_mask=block_mask,
            doc_id=doc_id,
            key_mask=key_mask,
            head_bias=head_bias,
            score_bias=score_bias,
        )

    def _attach_flex_bwd(
        d_map: dict[str, int],
        bm_obj: Any,
        did_obj: Any,
        km_obj: Any,
        hb_obj: Any,
        sb_obj: Any,
        target_bufs: list[dict[str, Any]],
        target_scalars: dict[str, Any],
        key_prefix: str,
    ) -> None:
        if variant.block_mask:
            if bm_obj is None:
                raise ValueError(f"{art.name}: block_mask=True requires block_mask / bench_block_mask")
            bm_ad = bm_obj.adapt(bwd_q_blk, bwd_kv_blk, h_kv=int(d_map["Hkv"]))
            bm_b, bm_h, n_kvb = bm_ad.q_num_blocks.shape
            mqb = bm_ad.q_indices.shape[-1]
            qnb = np.ascontiguousarray(bm_ad.q_num_blocks.reshape(-1), dtype=np.int32)
            qix = np.ascontiguousarray(bm_ad.q_indices.reshape(-1, mqb), dtype=np.int32)
            in_arrs[f"{key_prefix}q_num_blocks"] = qnb
            in_arrs[f"{key_prefix}q_indices"] = qix
            target_bufs.append({"name": "q_num_blocks", "shape": list(qnb.shape), "dtype": "int32", "init": "input", "input_key": f"{key_prefix}q_num_blocks"})
            target_bufs.append({"name": "q_indices", "shape": list(qix.shape), "dtype": "int32", "init": "input", "input_key": f"{key_prefix}q_indices"})
            if not art.nondet_dq:
                qsr = np.ascontiguousarray(bm_ad.q_sem_ranks.reshape(-1, mqb), dtype=np.int32)
                in_arrs[f"{key_prefix}q_sem_ranks"] = qsr
                target_bufs.append({"name": "q_sem_ranks", "shape": list(qsr.shape), "dtype": "int32", "init": "input", "input_key": f"{key_prefix}q_sem_ranks"})
            target_scalars["bm_b_stride"] = int(bm_h if bm_b > 1 else 0)
            target_scalars["bm_h_stride"] = int(1 if bm_h > 1 else 0)
            target_scalars["n_kv_blocks"] = int(n_kvb)
        if variant.doc_mask:
            if did_obj is not None:
                did_a = np.ascontiguousarray(did_obj, dtype=np.int32).reshape(int(d_map["B"]), int(d_map["T"]))
            elif bm_obj is not None and getattr(bm_obj, "doc_id", None) is not None:
                did_a = np.ascontiguousarray(bm_obj.doc_id, dtype=np.int32).reshape(int(d_map["B"]), int(d_map["T"]))
            else:
                did_a = np.zeros((int(d_map["B"]), int(d_map["T"])), dtype=np.int32)
            in_arrs[f"{key_prefix}doc_id"] = did_a
            target_bufs.append({"name": "doc_id", "shape": list(did_a.shape), "dtype": "int32", "init": "input", "input_key": f"{key_prefix}doc_id"})
        if variant.key_mask:
            from sleek.dsl._oracle.model_oracles import normalize_key_mask_2d

            if km_obj is not None:
                km_a = normalize_key_mask_2d(km_obj, int(d_map["B"]), int(d_map["T"]))
            elif "key_mask" in in_arrs and key_prefix == "":
                km_a = normalize_key_mask_2d(in_arrs["key_mask"], int(d_map["B"]), int(d_map["T"]))
            else:
                km_a = np.ones((int(d_map["B"]), int(d_map["T"])), dtype=np.uint8)
            in_arrs[f"{key_prefix}key_mask"] = km_a
            target_bufs.append({"name": "key_mask", "shape": list(km_a.shape), "dtype": "uint8", "init": "input", "input_key": f"{key_prefix}key_mask"})
        if variant.head_bias:
            if hb_obj is not None:
                hb_a = np.ascontiguousarray(hb_obj, dtype=np.float32).reshape(int(d_map["Hq"]))
            elif f"{key_prefix}head_bias" in in_arrs:
                hb_a = in_arrs[f"{key_prefix}head_bias"]
            elif "head_bias" in in_arrs and in_arrs["head_bias"].shape == (int(d_map["Hq"]),):
                hb_a = in_arrs["head_bias"]
            else:
                hb_a = np.linspace(-0.2, 0.2, int(d_map["Hq"]), dtype=np.float32)
            in_arrs[f"{key_prefix}head_bias"] = hb_a
            target_bufs.append({"name": "head_bias", "shape": list(hb_a.shape), "dtype": "float32", "init": "input", "input_key": f"{key_prefix}head_bias"})
        if variant.score_bias:
            from sleek.dsl._oracle.model_oracles import resolve_score_bias_strides

            if sb_obj is not None:
                sb_raw = np.ascontiguousarray(sb_obj, dtype=np.float32)
            elif "score_bias" in in_arrs and key_prefix == "":
                sb_raw = np.ascontiguousarray(in_arrs["score_bias"], dtype=np.float32)
            else:
                sb_raw = np.zeros((1, int(d_map["Hq"]), int(d_map["T"]), int(d_map["T"])), dtype=np.float32)
            sb_div, sb_bs, sb_hs, sb_qs = resolve_score_bias_strides(
                sb_raw.shape, int(d_map["B"]), int(d_map["Hq"]), int(d_map["T"]), int(d_map["T"]),
            )
            sb_flat = np.ascontiguousarray(sb_raw.reshape(-1), dtype=np.float32)
            in_arrs[f"{key_prefix}score_bias"] = sb_flat
            target_bufs.append({"name": "score_bias", "shape": list(sb_flat.shape), "dtype": "float32", "init": "input", "input_key": f"{key_prefix}score_bias"})
            if variant.score_bias_grad:
                target_bufs.append({"name": "d_score_bias", "shape": list(sb_flat.shape), "dtype": "float32", "init": "zeros"})
            target_scalars["sb_b_div"] = sb_div
            target_scalars["sb_b_stride"] = sb_bs
            target_scalars["sb_h_stride"] = sb_hs
            target_scalars["sb_q_stride"] = sb_qs

    _attach_flex_bwd(v_dims, block_mask, doc_id, key_mask, head_bias, score_bias, bufs, scalars, "")

    b_buffers = None
    b_scalars = None
    if bench_dims is not None:
        bd = dict(v_dims)
        bd.update({k: int(v) for k, v in bench_dims.items()})
        bd["D"] = int(variant.head_dim)
        b_buffers = _bwd_buffer_specs(
            bd,
            cta_group=art.cta_group,
            nondet_dq=art.nondet_dq,
            for_bench=True,
            q_block_size=bwd_q_blk,
        )
        b_scalars = {
            "batch_size": bd["B"],
            "t_len": bd["T"],
            "h_q": bd["Hq"],
            "h_kv": bd["Hkv"],
            "sm_scale": 1.0 / math.sqrt(float(bd["D"])),
        }
        _attach_flex_bwd(
            bd,
            bench_block_mask if bench_block_mask is not None else block_mask,
            bench_doc_id if bench_doc_id is not None else doc_id,
            bench_key_mask,
            head_bias,
            bench_score_bias,
            b_buffers,
            b_scalars,
            "bench_",
        )

    stage_files: list[dict[str, Any]] = []
    for sk in ("preprocess", "main_bwd", "dq_postprocess"):
        st = art.stages[sk]
        stage_files.append({
            "name": sk,
            "so_path": Path(st["so_path"]),
            "header_path": Path(st["header_path"]),
            "regs": st.get("regs"),
            "stack_bytes": st.get("stack_bytes"),
        })

    return {
        "kind": "pipeline",
        "label": label or art.name,
        "target": art.target,
        "artifact": art,
        "variant": variant,
        "dims": v_dims,
        "scalars": scalars,
        "stage_files": stage_files,
        "buffers": bufs,
        "outputs": ["dq", "dk", "dv", *(["d_score_bias"] if variant.score_bias_grad else [])],
        "bench_buffers": b_buffers,
        "bench_scalars": b_scalars,
        "inputs_arrays": in_arrs,
        "expected_arrays": exp_arrs,
        "oracle_checks": checks,
        "deterministic": (not art.nondet_dq),
        "reps": int(reps),
        "warmup": int(warmup),
        "seed": int(seed),
        "interleave_group": str(interleave_group or ""),
        "cuda_graph": bool(cuda_graph),
        "graph_iters": int(graph_iters),
        "watchdog_s": watchdog_s,
    }


def prepare_attention_fwd_bwd_bundle_item(
    fwd_art: Any,
    bwd_art: AttnBwdArtifact,
    variant: AttentionVariant,
    *,
    label: str | None = None,
    dims: dict[str, int] | None = None,
    bench_dims: dict[str, int] | None = None,
    block_mask: Any = None,
    bench_block_mask: Any = None,
    doc_id: Any = None,
    bench_doc_id: Any = None,
    key_mask: Any = None,
    bench_key_mask: Any = None,
    head_bias: Any = None,
    score_bias: Any = None,
    bench_score_bias: Any = None,
    reps: int = 20,
    warmup: int = 5,
    seed: int = 17401,
    input_mode: str = "oracle",
    interleave_group: str = "",
    cuda_graph: bool = True,
    graph_iters: int = 5,
    watchdog_s: float | None = 60.0,
) -> dict[str, Any]:
    """Build a 4-stage ``fwd -> preprocess -> main_bwd -> dq_postprocess`` ``PipelineSpec`` item.

    Supports both legacy 3-D ``[T, H*D]`` (``from_thd=True``) and 4-D batched ``[B, H, T, D]``
    (zero-copy ``alias_of`` views, ``from_thd=False``) with optional ``BlockMask``, ``doc_id``,
    and ``head_bias``. Verifies all 5 tensors ``(o, lse, dq, dk, dv)`` against the exact float64
    oracle and reports per-phase ``fwd`` / ``bwd`` timings in ``stage_metrics``.
    """
    is_batched = bool(getattr(variant, "batched", False))
    if (not is_batched) and (not bwd_art.from_thd):
        raise ValueError("prepare_attention_fwd_bwd_bundle_item requires from_thd=True for 3-D variants")
    v_dims = default_bwd_dims(variant, dims)
    if not is_batched:
        v_dims["B"] = 1
    D = int(v_dims["D"])
    is_sm12_fwd = str(getattr(fwd_art, "target", "")).startswith("sm_12")
    fwd_q_blk = 64 if is_sm12_fwd else (512 if ("2cta" in str(getattr(fwd_art, "name", ""))) else 256)
    try:
        fwd_man = json.loads(Path(fwd_art.manifest_path).read_text(encoding="utf-8"))
        fwd_plan = fwd_man.get("plan") or {}
        if is_sm12_fwd:
            fwd_q_blk = int(fwd_plan.get("attn.q_block", 64))
        else:
            fwd_plan_cg = int(fwd_plan.get("tcgen05.attn_cta_group", 1))
            fwd_q_blk = 512 if fwd_plan_cg == 2 else 256
        fwd_kv_blk = int(fwd_plan.get("softmax.block", 64 if is_sm12_fwd else 128))
    except Exception:
        fwd_kv_blk = int(variant.block_kv or (64 if is_sm12_fwd else 128))
    bwd_q_blk = int(getattr(bwd_art, "q_block_size", 128))
    bwd_kv_blk = int(getattr(bwd_art, "kv_block_size", 256 if bwd_art.cta_group == 2 else 128))

    def _make_bufs(d_map: dict[str, int], *, for_bench: bool) -> list[dict[str, Any]]:
        B, Hq, Hkv, T, Dv = int(d_map["B"]), int(d_map["Hq"]), int(d_map["Hkv"]), int(d_map["T"]), int(d_map["D"])
        qb_end = (T + bwd_q_blk - 1) // bwd_q_blk
        in_init = "bf16_rand" if for_bench else "input"
        if is_batched:
            bufs: list[dict[str, Any]] = [
                {"name": "q", "shape": [B, Hq, T, Dv], "dtype": "bfloat16", "init": in_init},
                {"name": "k", "shape": [B, Hkv, T, Dv], "dtype": "bfloat16", "init": in_init},
                {"name": "v", "shape": [B, Hkv, T, Dv], "dtype": "bfloat16", "init": in_init},
                {"name": "o", "shape": [B, Hq, T, Dv], "dtype": "bfloat16", "init": "zeros"},
                {"name": "lse", "shape": [B, Hq, T], "dtype": "float32", "init": "zeros"},
                # Zero-copy 2-D physical views for forward (same GPU device pointers!)
                {"name": "q_fwd", "shape": [B * Hq * T, Dv], "dtype": "bfloat16", "alias_of": "q"},
                {"name": "k_fwd", "shape": [B * Hkv * T, Dv], "dtype": "bfloat16", "alias_of": "k"},
                {"name": "v_fwd", "shape": [B * Hkv * T, Dv], "dtype": "bfloat16", "alias_of": "v"},
                {"name": "o_fwd", "shape": [B * Hq * T, Dv], "dtype": "bfloat16", "alias_of": "o"},
                {"name": "lse_fwd", "shape": [B * Hq, T], "dtype": "float32", "alias_of": "lse"},
                {"name": "do", "shape": [B, Hq, T, Dv], "dtype": "bfloat16", "init": in_init},
                {"name": "delta", "shape": [B, Hq, qb_end * bwd_q_blk], "dtype": "float32", "init": "zeros"},
                {"name": "lse_log2", "shape": [B, Hq, qb_end * bwd_q_blk], "dtype": "float32", "init": "zeros"},
                {"name": "dq_accum", "shape": [B, Hq, qb_end * bwd_q_blk, Dv], "dtype": "float32", "init": "zeros"},
                {"name": "dq", "shape": [B, Hq, T, Dv], "dtype": "bfloat16", "init": "zeros"},
                {"name": "dk", "shape": [B, Hkv, T, Dv], "dtype": "bfloat16", "init": "zeros"},
                {"name": "dv", "shape": [B, Hkv, T, Dv], "dtype": "bfloat16", "init": "zeros"},
            ]
        else:
            bufs = [
                # Forward [T, H*D] & [T, H] live buffers
                {"name": "q_thd", "shape": [T, Hq * Dv], "dtype": "bfloat16", "init": in_init},
                {"name": "k_thd", "shape": [T, Hkv * Dv], "dtype": "bfloat16", "init": in_init},
                {"name": "v_thd", "shape": [T, Hkv * Dv], "dtype": "bfloat16", "init": in_init},
                {"name": "o_thd", "shape": [T, Hq * Dv], "dtype": "bfloat16", "init": "zeros"},
                {"name": "lse_thd", "shape": [T, Hq], "dtype": "float32", "init": "zeros"},
                # Backward [1, H, T, D] buffers
                {"name": "q", "shape": [B, Hq, T, Dv], "dtype": "bfloat16", "init": in_init},
                {"name": "k", "shape": [B, Hkv, T, Dv], "dtype": "bfloat16", "init": in_init},
                {"name": "v", "shape": [B, Hkv, T, Dv], "dtype": "bfloat16", "init": in_init},
                {"name": "do", "shape": [B, Hq, T, Dv], "dtype": "bfloat16", "init": in_init},
                {"name": "delta", "shape": [B, Hq, qb_end * bwd_q_blk], "dtype": "float32", "init": "zeros"},
                {"name": "lse_log2", "shape": [B, Hq, qb_end * bwd_q_blk], "dtype": "float32", "init": "zeros"},
                {"name": "dq_accum", "shape": [B, Hq, qb_end * bwd_q_blk, Dv], "dtype": "float32", "init": "zeros"},
                {"name": "dq", "shape": [B, Hq, T, Dv], "dtype": "bfloat16", "init": "zeros"},
                {"name": "dk", "shape": [B, Hkv, T, Dv], "dtype": "bfloat16", "init": "zeros"},
                {"name": "dv", "shape": [B, Hkv, T, Dv], "dtype": "bfloat16", "init": "zeros"},
            ]
        if not bwd_art.nondet_dq:
            sem_shape = [B, Hq, qb_end, 2] if bwd_art.cta_group == 2 else [B, Hq, qb_end]
            bufs.append({"name": "dq_sem", "shape": sem_shape, "dtype": "int32", "init": "zeros"})
        return bufs

    def _make_scalars(d_map: dict[str, int]) -> dict[str, int | float]:
        B, T, Hq, Hkv, Dv = int(d_map["B"]), int(d_map["T"]), int(d_map["Hq"]), int(d_map["Hkv"]), int(d_map["D"])
        sc = 1.0 / math.sqrt(float(Dv))
        return {
            "batch_size": B,
            "t_len": T,
            "tkv": T,
            "h_q": Hq,
            "h_kv": Hkv,
            "q_offset": 0,
            "window": int(variant.window),
            "scale": sc,
            "sm_scale": sc,
        }

    scalars = _make_scalars(v_dims)
    v_bufs = _make_bufs(v_dims, for_bench=(input_mode != "oracle"))

    in_arrs: dict[str, np.ndarray] = {}
    exp_arrs: dict[str, np.ndarray] = {}
    checks: dict[str, dict[str, Any]] | None = None
    if input_mode == "oracle":
        bwd_in, bwd_exp, bwd_chk = build_attention_bwd_oracle(
            variant,
            dims=v_dims,
            seed=seed,
            block_mask=block_mask,
            doc_id=doc_id,
            key_mask=key_mask,
            head_bias=head_bias,
            score_bias=score_bias,
        )
        q_bhtd, k_bhtd, v_bhtd = bwd_in["q"], bwd_in["k"], bwd_in["v"]
        if is_batched:
            in_arrs = {
                "q": q_bhtd,
                "k": k_bhtd,
                "v": v_bhtd,
                "do": bwd_in["do"],
            }
            if "key_mask" in bwd_in:
                in_arrs["key_mask"] = bwd_in["key_mask"]
            if "score_bias" in bwd_in:
                in_arrs["score_bias"] = bwd_in["score_bias"]
            exp_arrs = {
                "o": _bf16_u16_to_f32(bwd_in["o"]),
                "lse": bwd_in["lse"],
                "dq": bwd_exp["dq"],
                "dk": bwd_exp["dk"],
                "dv": bwd_exp["dv"],
            }
            if "d_score_bias" in bwd_exp:
                exp_arrs["d_score_bias"] = bwd_exp["d_score_bias"]
            checks = {
                "o": {"mode": "rel_l2", "rel_l2": 2e-2},
                "lse": {"mode": "rel_l2", "rel_l2": 2e-2},
                **bwd_chk,
            }
        else:
            T, Hq, Hkv = int(v_dims["T"]), int(v_dims["Hq"]), int(v_dims["Hkv"])
            q_thd = np.ascontiguousarray(np.transpose(q_bhtd[0], (1, 0, 2)).reshape(T, Hq * D))
            k_thd = np.ascontiguousarray(np.transpose(k_bhtd[0], (1, 0, 2)).reshape(T, Hkv * D))
            v_thd = np.ascontiguousarray(np.transpose(v_bhtd[0], (1, 0, 2)).reshape(T, Hkv * D))
            o_thd_ref = np.ascontiguousarray(np.transpose(bwd_in["o"][0], (1, 0, 2)).reshape(T, Hq * D))
            lse_thd_ref = np.ascontiguousarray(np.transpose(bwd_in["lse"][0], (1, 0)))
            in_arrs = {
                "q_thd": q_thd,
                "k_thd": k_thd,
                "v_thd": v_thd,
                "q": q_bhtd,
                "k": k_bhtd,
                "v": v_bhtd,
                "do": bwd_in["do"],
            }
            if "key_mask" in bwd_in:
                in_arrs["key_mask"] = bwd_in["key_mask"]
            if "score_bias" in bwd_in:
                in_arrs["score_bias"] = bwd_in["score_bias"]
            exp_arrs = {
                "o_thd": _bf16_u16_to_f32(o_thd_ref),
                "lse_thd": lse_thd_ref,
                "dq": bwd_exp["dq"],
                "dk": bwd_exp["dk"],
                "dv": bwd_exp["dv"],
            }
            if "d_score_bias" in bwd_exp:
                exp_arrs["d_score_bias"] = bwd_exp["d_score_bias"]
            checks = {
                "o_thd": {"mode": "rel_l2", "rel_l2": 2e-2},
                "lse_thd": {"mode": "rel_l2", "rel_l2": 2e-2},
                **bwd_chk,
            }

    def _attach_flex_fwdbwd(
        d_map: dict[str, int],
        bm_obj: Any,
        did_obj: Any,
        km_obj: Any,
        hb_obj: Any,
        sb_obj: Any,
        target_bufs: list[dict[str, Any]],
        target_scalars: dict[str, Any],
        key_prefix: str,
    ) -> None:
        if variant.block_mask:
            if bm_obj is None:
                raise ValueError(f"{bwd_art.name}: block_mask=True requires block_mask / bench_block_mask")
            # Forward BlockMask arrays
            bm_f = bm_obj.adapt(fwd_q_blk, fwd_kv_blk)
            fb, fh, fnqb = bm_f.kv_num_blocks.shape
            fmkv = bm_f.kv_indices.shape[-1]
            knb = np.ascontiguousarray(bm_f.kv_num_blocks.reshape(-1), dtype=np.int32)
            kix = np.ascontiguousarray(bm_f.kv_indices.reshape(-1, fmkv), dtype=np.int32)
            in_arrs[f"{key_prefix}kv_num_blocks"] = knb
            in_arrs[f"{key_prefix}kv_indices"] = kix
            target_bufs.append({"name": "kv_num_blocks", "shape": list(knb.shape), "dtype": "int32", "init": "input", "input_key": f"{key_prefix}kv_num_blocks"})
            target_bufs.append({"name": "kv_indices", "shape": list(kix.shape), "dtype": "int32", "init": "input", "input_key": f"{key_prefix}kv_indices"})
            target_scalars["fwd_bm_b_stride"] = int(fh if fb > 1 else 0)
            target_scalars["fwd_bm_h_stride"] = int(1 if fh > 1 else 0)
            target_scalars["n_q_blocks"] = int(fnqb)
            # Backward BlockMask arrays
            bm_b = bm_obj.adapt(bwd_q_blk, bwd_kv_blk, h_kv=int(d_map["Hkv"]))
            bb, bh, bnkvb = bm_b.q_num_blocks.shape
            bmqb = bm_b.q_indices.shape[-1]
            qnb = np.ascontiguousarray(bm_b.q_num_blocks.reshape(-1), dtype=np.int32)
            qix = np.ascontiguousarray(bm_b.q_indices.reshape(-1, bmqb), dtype=np.int32)
            in_arrs[f"{key_prefix}q_num_blocks"] = qnb
            in_arrs[f"{key_prefix}q_indices"] = qix
            target_bufs.append({"name": "q_num_blocks", "shape": list(qnb.shape), "dtype": "int32", "init": "input", "input_key": f"{key_prefix}q_num_blocks"})
            target_bufs.append({"name": "q_indices", "shape": list(qix.shape), "dtype": "int32", "init": "input", "input_key": f"{key_prefix}q_indices"})
            if not bwd_art.nondet_dq:
                qsr = np.ascontiguousarray(bm_b.q_sem_ranks.reshape(-1, bmqb), dtype=np.int32)
                in_arrs[f"{key_prefix}q_sem_ranks"] = qsr
                target_bufs.append({"name": "q_sem_ranks", "shape": list(qsr.shape), "dtype": "int32", "init": "input", "input_key": f"{key_prefix}q_sem_ranks"})
            target_scalars["bm_b_stride"] = int(bh if bb > 1 else 0)
            target_scalars["bm_h_stride"] = int(1 if bh > 1 else 0)
            target_scalars["n_kv_blocks"] = int(bnkvb)
        if variant.doc_mask:
            if did_obj is not None:
                did_a = np.ascontiguousarray(did_obj, dtype=np.int32).reshape(int(d_map["B"]), int(d_map["T"]))
            elif bm_obj is not None and getattr(bm_obj, "doc_id", None) is not None:
                did_a = np.ascontiguousarray(bm_obj.doc_id, dtype=np.int32).reshape(int(d_map["B"]), int(d_map["T"]))
            else:
                did_a = np.zeros((int(d_map["B"]), int(d_map["T"])), dtype=np.int32)
            in_arrs[f"{key_prefix}doc_id"] = did_a
            target_bufs.append({"name": "doc_id", "shape": list(did_a.shape), "dtype": "int32", "init": "input", "input_key": f"{key_prefix}doc_id"})
        if variant.key_mask:
            from sleek.dsl._oracle.model_oracles import normalize_key_mask_2d

            if km_obj is not None:
                km_a = normalize_key_mask_2d(km_obj, int(d_map["B"]), int(d_map["T"]))
            elif "key_mask" in in_arrs and key_prefix == "":
                km_a = normalize_key_mask_2d(in_arrs["key_mask"], int(d_map["B"]), int(d_map["T"]))
            else:
                km_a = np.ones((int(d_map["B"]), int(d_map["T"])), dtype=np.uint8)
            in_arrs[f"{key_prefix}key_mask"] = km_a
            target_bufs.append({"name": "key_mask", "shape": list(km_a.shape), "dtype": "uint8", "init": "input", "input_key": f"{key_prefix}key_mask"})
        if variant.head_bias:
            if hb_obj is not None:
                hb_a = np.ascontiguousarray(hb_obj, dtype=np.float32).reshape(int(d_map["Hq"]))
            elif "head_bias" in in_arrs and in_arrs["head_bias"].shape == (int(d_map["Hq"]),):
                hb_a = in_arrs["head_bias"]
            else:
                hb_a = np.linspace(-0.2, 0.2, int(d_map["Hq"]), dtype=np.float32)
            in_arrs[f"{key_prefix}head_bias"] = hb_a
            target_bufs.append({"name": "head_bias", "shape": list(hb_a.shape), "dtype": "float32", "init": "input", "input_key": f"{key_prefix}head_bias"})
        if variant.score_bias:
            from sleek.dsl._oracle.model_oracles import resolve_score_bias_strides

            if sb_obj is not None:
                sb_raw = np.ascontiguousarray(sb_obj, dtype=np.float32)
            elif "score_bias" in in_arrs and key_prefix == "":
                sb_raw = np.ascontiguousarray(in_arrs["score_bias"], dtype=np.float32)
            else:
                sb_raw = np.zeros((1, int(d_map["Hq"]), int(d_map["T"]), int(d_map["T"])), dtype=np.float32)
            sb_div, sb_bs, sb_hs, sb_qs = resolve_score_bias_strides(
                sb_raw.shape, int(d_map["B"]), int(d_map["Hq"]), int(d_map["T"]), int(d_map["T"]),
            )
            sb_flat = np.ascontiguousarray(sb_raw.reshape(-1), dtype=np.float32)
            in_arrs[f"{key_prefix}score_bias"] = sb_flat
            target_bufs.append({"name": "score_bias", "shape": list(sb_flat.shape), "dtype": "float32", "init": "input", "input_key": f"{key_prefix}score_bias"})
            if variant.score_bias_grad:
                target_bufs.append({"name": "d_score_bias", "shape": list(sb_flat.shape), "dtype": "float32", "init": "zeros"})
            target_scalars["sb_b_div"] = sb_div
            target_scalars["sb_b_stride"] = sb_bs
            target_scalars["sb_h_stride"] = sb_hs
            target_scalars["sb_q_stride"] = sb_qs

    _attach_flex_fwdbwd(v_dims, block_mask, doc_id, key_mask, head_bias, score_bias, v_bufs, scalars, "")

    b_buffers = None
    b_scalars = None
    if bench_dims is not None:
        bd = dict(v_dims)
        bd.update({k: int(v) for k, v in bench_dims.items()})
        if not is_batched:
            bd["B"] = 1
        bd["D"] = D
        b_buffers = _make_bufs(bd, for_bench=True)
        b_scalars = _make_scalars(bd)
        _attach_flex_fwdbwd(
            bd,
            bench_block_mask if bench_block_mask is not None else block_mask,
            bench_doc_id if bench_doc_id is not None else doc_id,
            bench_key_mask,
            head_bias,
            bench_score_bias,
            b_buffers,
            b_scalars,
            "__bench_",
        )

    fwd_arg_map = (
        {"q": "q_fwd", "k": "k_fwd", "v": "v_fwd", "o": "o_fwd", "lse": "lse_fwd"}
        if is_batched
        else {"q": "q_thd", "k": "k_thd", "v": "v_thd", "o": "o_thd", "lse": "lse_thd"}
    )
    if variant.block_mask:
        fwd_arg_map["bm_b_stride"] = "fwd_bm_b_stride"
        fwd_arg_map["bm_h_stride"] = "fwd_bm_h_stride"

    stage_files: list[dict[str, Any]] = [
        {
            "name": "fwd",
            "so_path": Path(fwd_art.so_path),
            "header_path": Path(fwd_art.header_path),
            "regs": fwd_art.regs,
            "stack_bytes": fwd_art.stack_bytes,
            "arg_map": fwd_arg_map,
            "phase": "fwd",
        },
    ]
    for sk in ("preprocess", "main_bwd", "dq_postprocess"):
        st = bwd_art.stages[sk]
        st_entry: dict[str, Any] = {
            "name": sk,
            "so_path": Path(st["so_path"]),
            "header_path": Path(st["header_path"]),
            "regs": st.get("regs"),
            "stack_bytes": st.get("stack_bytes"),
            "phase": "bwd",
        }
        if (sk == "preprocess") and (not is_batched):
            st_entry["arg_map"] = {"o": "o_thd", "lse": "lse_thd"}
        stage_files.append(st_entry)

    return {
        "kind": "pipeline",
        "label": label or f"{variant.default_name()}_fwd_bwd",
        "target": bwd_art.target,
        "artifact": bwd_art,
        "fwd_artifact": fwd_art,
        "variant": variant,
        "dims": v_dims,
        "scalars": scalars,
        "stage_files": stage_files,
        "buffers": v_bufs,
        "outputs": (
            (["o", "lse", "dq", "dk", "dv"] if is_batched else ["o_thd", "lse_thd", "dq", "dk", "dv"])
            + (["d_score_bias"] if variant.score_bias_grad else [])
        ),
        "bench_buffers": b_buffers,
        "bench_scalars": b_scalars,
        "inputs_arrays": in_arrs,
        "expected_arrays": exp_arrs,
        "oracle_checks": checks,
        "deterministic": (not bwd_art.nondet_dq),
        "reps": int(reps),
        "warmup": int(warmup),
        "seed": int(seed),
        "interleave_group": str(interleave_group or ""),
        "cuda_graph": bool(cuda_graph),
        "graph_iters": int(graph_iters),
        "watchdog_s": watchdog_s,
    }


__all__ = [
    "AttnBwdArtifact",
    "PipelineSpec",
    "PipelineStageSpec",
    "build_attention_bwd_oracle",
    "compile_attention_bwd_aot",
    "default_bwd_dims",
    "preflight_attention_bwd",
    "prepare_attention_bwd_bundle_item",
    "prepare_attention_fwd_bwd_bundle_item",
    "resolve_attention_variant",
]
