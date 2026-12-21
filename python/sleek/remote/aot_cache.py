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
import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from sleek.dsl._core.base import default_card_for, resolve_compile_target
from sleek.dsl._core.paths import sleek_home, source_hash
from sleek.dsl._core.plan.core import make_plan

from .bundle import (
    Bundle,
    KernelSpec,
    _compile_one_subprocess,
    _compute_input_digest,
    build_inputs_and_oracle,
    check_glibc_max,
)


@dataclass(frozen=True)
class AotArtifact:
    """Cached ahead-of-time compiled kernel artifact ready for local or remote execution."""

    name: str
    target: str
    card: str
    program_hash: str
    plan_hash: str
    toolchain_sig: str
    cache_key: str
    so_path: Path
    header_path: Path
    manifest_path: Path
    ptx_norm: str
    ptx_bag: str
    lint: dict[str, Any] | None
    max_glibc: str
    compile_s: float
    cached: bool
    dsl_version: str = ""
    source_hash: str = ""
    regs: int | None = None
    stack_bytes: int | None = None
    insn_counts: dict[str, int] | None = None
    requested_target: str = ""

    def load_manifest(self) -> dict[str, Any]:
        return json.loads(self.manifest_path.read_text(encoding="utf-8"))

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["so_path"] = str(self.so_path)
        d["header_path"] = str(self.header_path)
        d["manifest_path"] = str(self.manifest_path)
        return d


def default_aot_cache_dir() -> Path:
    """Default root directory for content-addressed AOT ``.so`` artifacts."""
    return Path(sleek_home()) / "cache" / "aot"


def parse_program_spec(spec: str) -> tuple[Path, str | None] | None:
    """Parse ``path/to/kernel.py[:symbol]`` into ``(path, symbol)``, or return ``None`` for catalog names."""
    if not isinstance(spec, str):
        return None
    raw = spec.strip()
    if not raw:
        return None
    if ":" in raw:
        left, right = raw.rsplit(":", 1)
        if left.endswith(".py"):
            return Path(left).expanduser().resolve(), (right.strip() or None)
    if raw.endswith(".py"):
        return Path(raw).expanduser().resolve(), None
    return None


def _is_program_obj(obj: Any) -> bool:
    from sleek.dsl._core.lang import Program

    return isinstance(obj, Program)


def _is_external_kernel_obj(obj: Any) -> bool:
    from sleek.dsl.external import ExternalKernel

    return isinstance(obj, ExternalKernel)


def _is_attention_variant_obj(obj: Any) -> bool:
    from sleek.dsl.attention import AttentionVariant

    return isinstance(obj, AttentionVariant)


def _is_supported_user_obj(obj: Any) -> bool:
    return _is_program_obj(obj) or _is_external_kernel_obj(obj) or _is_attention_variant_obj(obj)


def _load_program_from_file(file_path: Path, symbol: str | None = None):
    """Load a Sleek ``Program`` from a user Python file (``file.py`` or ``file.py:symbol``)."""
    if not file_path.is_file():
        raise FileNotFoundError(f"Kernel file not found: {file_path}")
    mod_name = f"_sleek_user_{hashlib.sha256(str(file_path).encode('utf-8')).hexdigest()[:12]}"
    spec = importlib.util.spec_from_file_location(mod_name, str(file_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load Python module from {file_path}")
    mod = importlib.util.module_from_spec(spec)
    parent_str = str(file_path.parent)
    added_path = False
    if parent_str not in sys.path:
        sys.path.insert(0, parent_str)
        added_path = True
    try:
        spec.loader.exec_module(mod)
    finally:
        if added_path and parent_str in sys.path:
            sys.path.remove(parent_str)

    if symbol is not None:
        if not hasattr(mod, symbol):
            raise AttributeError(f"Symbol {symbol!r} not found in {file_path}")
        obj = getattr(mod, symbol)
        if _is_supported_user_obj(obj):
            return obj
        if callable(obj):
            res = obj()
            if _is_supported_user_obj(res):
                return res
        raise TypeError(
            f"{file_path}:{symbol} must be a Sleek @kernel Program, AttentionVariant, ExternalKernel, "
            f"or 0-arg callable returning one, got {type(obj).__name__}"
        )

    found = [
        (nm, val)
        for nm, val in vars(mod).items()
        if not nm.startswith("_") and _is_supported_user_obj(val)
    ]
    if len(found) == 1:
        return found[0][1]
    if not found:
        raise ValueError(
            f"No Sleek @kernel Program, AttentionVariant, or ExternalKernel found in {file_path}. "
            f"Define one or specify `{file_path}:<symbol>`."
        )
    candidates = ", ".join(f"{file_path.name}:{nm}" for nm, _ in found)
    raise ValueError(f"Multiple Sleek Programs found in {file_path}; pick one explicitly: {candidates}")


def resolve_program(prog_or_name: Any, *, catalog: str | Path | None = None, target: str | None = None):
    """Resolve a Sleek ``Program`` or ``ExternalKernel`` from an object, ``file.py[:symbol]``, or catalog name."""
    if _is_attention_variant_obj(prog_or_name):
        return prog_or_name.program(target=target or "sm_100f", catalog=str(catalog) if catalog else None), None
    if isinstance(prog_or_name, str):
        fspec = parse_program_spec(prog_or_name)
        if fspec is not None:
            fpath, sym = fspec
            obj = _load_program_from_file(fpath, sym)
            if _is_attention_variant_obj(obj):
                return obj.program(target=target or "sm_100f", catalog=str(catalog) if catalog else None), None
            return obj, None
        from sleek.dsl._core.catalog import load_catalog

        cat = load_catalog(str(catalog) if catalog is not None else None)
        return cat.program(prog_or_name), getattr(cat, "__file__", None)
    return prog_or_name, (str(catalog) if catalog is not None else None)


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


def _aot_cache_key(name: str, target: str, program_hash: str, plan_hash: str, tc_sig: str, src_hash: str = "") -> str:
    payload = f"aot-v2|{name}|{target}|{program_hash}|{plan_hash}|{tc_sig}|{src_hash}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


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


def _compile_file_spec_subprocess(
    file_path: Path,
    symbol: str | None,
    target: str,
    out_dir: Path,
    *,
    pins: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compile a user ``file.py[:symbol]`` kernel in a clean CPU-only subprocess (``CUDA_VISIBLE_DEVICES=""``)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["CUTE_DSL_ARCH"] = target
    spec_str = f"{file_path}:{symbol}" if symbol else str(file_path)
    code = (
        "import json, sys\n"
        "from pathlib import Path\n"
        "from sleek.remote.aot_cache import resolve_program\n"
        "from sleek.dsl._device import compile as dcomp\n"
        "spec, target, out_dir, pins_json = sys.argv[1:5]\n"
        "prog, _ = resolve_program(spec)\n"
        "prog.target = target\n"
        "pins = json.loads(pins_json)\n"
        "if pins: prog.pins.update(pins)\n"
        "dcomp.build(prog, out_dir, check_lock=False)\n"
        "print((Path(out_dir) / f'{prog.name}.manifest.json').read_text(encoding='utf-8'))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code, spec_str, target, str(out_dir), json.dumps(pins or {})],
        env=env,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"CPU AOT compile failed for {spec_str} ({target}):\n{proc.stderr.strip() or proc.stdout.strip()}"
        )
    man_files = sorted(out_dir.glob("*.manifest.json"))
    if not man_files:
        raise RuntimeError(f"CPU AOT compile produced no manifest in {out_dir}")
    return json.loads(man_files[0].read_text(encoding="utf-8"))


def _compile_in_process_cpu(prog, target: str, out_dir: Path) -> dict[str, Any]:
    """Compile an in-memory user ``Program`` in an isolated CPU-only subprocess (thread-safe & zero disk temp file)."""
    import pickle

    out_dir.mkdir(parents=True, exist_ok=True)
    payload = pickle.dumps(prog)
    code = (
        "import pickle, sys\n"
        "from sleek.dsl._device import compile as dcomp\n"
        "target, out_dir = sys.argv[1:3]\n"
        "prog = pickle.loads(sys.stdin.buffer.read())\n"
        "prog.target = target\n"
        "dcomp.build(prog, out_dir, check_lock=False)\n"
    )
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["CUTE_DSL_ARCH"] = str(target)
    proc = subprocess.run(
        [sys.executable, "-c", code, str(target), str(out_dir)],
        input=payload,
        env=env,
        capture_output=True,
    )
    if proc.returncode != 0:
        err_txt = (proc.stderr or proc.stdout or b"").decode("utf-8", errors="replace").strip()
        raise RuntimeError(
            f"CPU AOT compile failed for in-memory Program {getattr(prog, 'name', '?')!r} ({target}):\n{err_txt}"
        )
    return json.loads((out_dir / f"{prog.name}.manifest.json").read_text(encoding="utf-8"))


def _inspect_so_resources(so_path: Path) -> tuple[int | None, int | None, dict[str, int] | None]:
    """Collect optional static REG/STACK/SASS stats on CPU with graceful fallback if cuobjdump absent."""
    try:
        from sleek.dsl.inspect import inspect_artifact

        rep = inspect_artifact(so_path, max_stack_bytes=-1, with_sass=True)
        return rep.regs, rep.stack_bytes, (rep.tracked or None)
    except Exception:
        return None, None, None


def _compile_external_aot(
    ext: Any,
    *,
    target: str,
    cache_dir: str | Path | None = None,
    fresh: bool = False,
    max_glibc: tuple[int, int] = (2, 39),
) -> AotArtifact:
    """Compile an ``ExternalKernel`` on CPU into the content-addressed AOT ``.so`` cache."""
    from ..dsl._device.compile import toolchain_signature
    from ..dsl.external import ExternalKernel

    t0 = time.perf_counter()
    pname = str(ext.name)
    tc_sig = toolchain_signature()
    root = Path(cache_dir) if cache_dir is not None else default_aot_cache_dir()
    stage = Path(tempfile.mkdtemp(prefix=f"sleek_ext_aot_{pname}_"))
    try:
        # Pass oracle_fn=None to build() so top-level compile_fn always runs in a clean isolated CPU subprocess
        # (prevents CUTE_DSL_ARCH / dump-dir contamination in multi-kernel and parallel Sessions).
        ext_for_tgt = ExternalKernel(
            ext.name,
            ext.compile_fn,
            target=str(target),
            contract=ext.contract,
            symbol=ext.symbol,
            oracle_fn=None,
            control_compile_fn=ext.control_compile_fn,
            family=ext.family,
            inputs_fn=getattr(ext, "inputs_fn", None),
            default_dims=getattr(ext, "default_dims", None),
            default_scalars=getattr(ext, "default_scalars", None),
            checks=getattr(ext, "checks", None),
        )
        b = ext_for_tgt.build(stage)
        so_src = b.so_path
        hdr_src = b.hdr_path
        man_src = stage / f"{pname}.manifest.json"
        if so_src is None or not Path(so_src).is_file():
            if b.obj_path is not None and Path(b.obj_path).is_file():
                cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
                if not cc:
                    raise RuntimeError("No C linker (cc/gcc/clang) found to link ExternalKernel .so")
                so_src = stage / f"{pname}.so"
                subprocess.run([cc, "-shared", "-o", str(so_src), str(b.obj_path)], check=True, capture_output=True)
            else:
                raise RuntimeError(
                    f"ExternalKernel({pname!r}).compile_fn must return 'so' (or 'obj') + 'hdr' via compile_cute_to_so() "
                    "to run on sleek.remote"
                )
        if hdr_src is None or not Path(hdr_src).is_file():
            raise RuntimeError(f"ExternalKernel({pname!r}): missing exported C header ('hdr') for sleek.remote")
        if not man_src.is_file():
            raise RuntimeError(f"ExternalKernel({pname!r}): missing {man_src.name} (use sleek.dsl.external.compile_cute_to_so)")

        glibc_str = check_glibc_max(so_src, max_ver=max_glibc)
        regs, stack_bytes, insn_counts = _inspect_so_resources(Path(so_src))
        prog_hash = f"ext:{b.norm[:16]}"
        plan_hash = f"ext:{b.bag[:16]}"
        ckey = _aot_cache_key(pname, target, prog_hash, plan_hash, tc_sig)

        entry_dir = root / target / f"{pname}_{ckey}"
        meta_file = entry_dir / "aot_meta.json"
        so_file = entry_dir / f"{pname}.so"
        hdr_file = entry_dir / f"{pname}.h"
        man_file = entry_dir / f"{pname}.manifest.json"

        card = default_card_for(target)
        sh = source_hash()
        entry_dir.mkdir(parents=True, exist_ok=True)
        tid_tag = f"{os.getpid()}.{threading.get_ident()}"
        for _src, _dst in ((so_src, so_file), (hdr_src, hdr_file), (man_src, man_file)):
            _tmp = _dst.parent / f"{_dst.name}.tmp.{tid_tag}"
            shutil.copy2(_src, _tmp)
            os.replace(_tmp, _dst)
        meta = {
            "schema": "sleek.aot.v1",
            "kind": "external",
            "name": pname,
            "target": target,
            "card": card,
            "program_hash": prog_hash,
            "plan_hash": plan_hash,
            "toolchain_sig": tc_sig,
            "cache_key": ckey,
            "ptx_norm": b.norm,
            "ptx_bag": b.bag,
            "lint": b.lint_dict,
            "max_glibc": glibc_str,
            "dsl_version": "external",
            "source_hash": sh,
            "regs": regs,
            "stack_bytes": stack_bytes,
            "insn_counts": insn_counts,
        }
        tmp_meta = entry_dir / f"aot_meta.json.tmp.{tid_tag}"
        tmp_meta.write_text(json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(tmp_meta, meta_file)
        elapsed = round(time.perf_counter() - t0, 3)
        return AotArtifact(
            name=pname,
            target=target,
            card=card,
            program_hash=prog_hash,
            plan_hash=plan_hash,
            toolchain_sig=tc_sig,
            cache_key=ckey,
            so_path=so_file,
            header_path=hdr_file,
            manifest_path=man_file,
            ptx_norm=b.norm,
            ptx_bag=b.bag,
            lint=b.lint_dict,
            max_glibc=glibc_str,
            compile_s=elapsed,
            cached=False,
            dsl_version="external",
            source_hash=sh,
            regs=regs,
            stack_bytes=stack_bytes,
            insn_counts=insn_counts,
        )
    finally:
        shutil.rmtree(stage, ignore_errors=True)


def compile_program_aot(
    prog_or_name: Any,
    *,
    target: str = "sm_100f",
    pins: dict[str, Any] | None = None,
    cache_dir: str | Path | None = None,
    fresh: bool = False,
    max_glibc: tuple[int, int] = (2, 39),
    catalog: str | Path | None = None,
) -> AotArtifact:
    """Compile (or fetch from cache) a portable C-ABI ``.so`` artifact for ``prog_or_name`` on CPU."""
    from ..dsl._device.compile import toolchain_signature

    file_spec = parse_program_spec(prog_or_name) if isinstance(prog_or_name, str) else None
    is_catalog_name = isinstance(prog_or_name, str) and file_spec is None
    requested_target = str(target)
    prog, cat_file = resolve_program(prog_or_name, catalog=catalog, target=requested_target)
    if _is_external_kernel_obj(prog):
        return _compile_external_aot(prog, target=requested_target, cache_dir=cache_dir, fresh=fresh, max_glibc=max_glibc)
    target = resolve_compile_target(prog, requested_target)
    if _is_program_obj(prog):
        from sleek.dsl._verify.autotune_core import clone_program_with_pins

        prog = clone_program_with_pins(prog, target, dict(pins) if pins else {})
    else:
        prog.target = target
        if pins:
            prog.pin(pins, "sleek.remote pin")
    plan = make_plan(prog)
    pname = prog.name
    prog_hash = str(plan["program.core"])
    plan_hash = plan.hash()
    tc_sig = toolchain_signature()
    sh_cur = source_hash()
    ckey = _aot_cache_key(pname, target, prog_hash, plan_hash, tc_sig, sh_cur)

    root = Path(cache_dir) if cache_dir is not None else default_aot_cache_dir()
    entry_dir = root / target / f"{pname}_{ckey}"
    meta_file = entry_dir / "aot_meta.json"
    so_file = entry_dir / f"{pname}.so"
    hdr_file = entry_dir / f"{pname}.h"
    man_file = entry_dir / f"{pname}.manifest.json"

    if (not fresh) and meta_file.is_file() and so_file.is_file() and hdr_file.is_file() and man_file.is_file():
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        return AotArtifact(
            name=pname,
            target=target,
            card=meta.get("card", default_card_for(target)),
            program_hash=prog_hash,
            plan_hash=plan_hash,
            toolchain_sig=tc_sig,
            cache_key=ckey,
            so_path=so_file,
            header_path=hdr_file,
            manifest_path=man_file,
            ptx_norm=meta.get("ptx_norm", ""),
            ptx_bag=meta.get("ptx_bag", ""),
            lint=meta.get("lint"),
            max_glibc=meta.get("max_glibc", ""),
            compile_s=0.0,
            cached=True,
            dsl_version=meta.get("dsl_version", ""),
            source_hash=meta.get("source_hash", ""),
            regs=meta.get("regs"),
            stack_bytes=meta.get("stack_bytes"),
            insn_counts=meta.get("insn_counts"),
            requested_target=(requested_target if requested_target != target else ""),
        )

    if os.environ.get("SLEEK_AOT_OFFLINE") == "1":
        tgt_dir = root / target
        if tgt_dir.is_dir():
            for cand_dir in sorted(tgt_dir.glob(f"{pname}_*")):
                cm = cand_dir / "aot_meta.json"
                cs = cand_dir / f"{pname}.so"
                ch = cand_dir / f"{pname}.h"
                cf = cand_dir / f"{pname}.manifest.json"
                if not (cm.is_file() and cs.is_file() and ch.is_file() and cf.is_file()):
                    continue
                meta = json.loads(cm.read_text(encoding="utf-8"))
                if meta.get("program_hash") == prog_hash and meta.get("plan_hash") == plan_hash:
                    return AotArtifact(
                        name=pname,
                        target=target,
                        card=meta.get("card", default_card_for(target)),
                        program_hash=prog_hash,
                        plan_hash=plan_hash,
                        toolchain_sig=str(meta.get("toolchain_sig", tc_sig)),
                        cache_key=str(meta.get("cache_key", cand_dir.name.removeprefix(f"{pname}_"))),
                        so_path=cs,
                        header_path=ch,
                        manifest_path=cf,
                        ptx_norm=meta.get("ptx_norm", ""),
                        ptx_bag=meta.get("ptx_bag", ""),
                        lint=meta.get("lint"),
                        max_glibc=meta.get("max_glibc", ""),
                        compile_s=0.0,
                        cached=True,
                        dsl_version=meta.get("dsl_version", ""),
                        source_hash=meta.get("source_hash", ""),
                        regs=meta.get("regs"),
                        stack_bytes=meta.get("stack_bytes"),
                        insn_counts=meta.get("insn_counts"),
                        requested_target=(requested_target if requested_target != target else ""),
                    )
        raise RuntimeError(
            f"SLEEK_AOT_OFFLINE=1: precompiled AOT artifact not found for {pname!r} "
            f"(target={target}, prog={prog_hash[:12]}, plan={plan_hash[:12]}) in {tgt_dir}"
        )

    cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if not cc:
        raise RuntimeError("No C linker (cc/gcc/clang) found to link AOT .so")

    t0 = time.perf_counter()
    stage = Path(tempfile.mkdtemp(prefix=f"sleek_aot_{pname}_"))
    try:
        if is_catalog_name:
            manifest = _compile_to_dir_subprocess(pname, target, stage, catalog=cat_file, pins=pins)
        elif file_spec is not None:
            manifest = _compile_file_spec_subprocess(file_spec[0], file_spec[1], target, stage, pins=pins)
        else:
            manifest = _compile_in_process_cpu(prog, target, stage)

        obj_src = stage / manifest["object"]["file"]
        hdr_src = stage / manifest["object"]["header"]
        man_src = stage / f"{pname}.manifest.json"
        so_stage = stage / f"{pname}.so"
        subprocess.run([cc, "-shared", "-o", str(so_stage), str(obj_src)], check=True, capture_output=True)
        glibc_str = check_glibc_max(so_stage, max_ver=max_glibc)
        regs, stack_bytes, insn_counts = _inspect_so_resources(so_stage)

        ptx_m = manifest.get("ptx") or {}
        ptx_norm = str(ptx_m.get("norm") or "")
        ptx_bag = str(ptx_m.get("bag") or "")
        lm = manifest.get("lint") or {}
        lint_info = (
            {
                "lint": lm.get("kernel", lm.get("lint", "")),
                "control_lint": lm.get("unfenced_control", lm.get("control_lint", "not built")),
                "releases": lm.get("releases", 0),
                "fenced": lm.get("fenced", 0),
                "async_free": lm.get("async_free", False),
                "pdl_wait_count": int(lm.get("pdl_wait_count", 0) or 0),
                "pdl_launch_count": int(lm.get("pdl_launch_count", 0) or 0),
                "pdl_lint": str(lm.get("pdl_lint", "inactive") or "inactive"),
            }
            if lm
            else None
        )
        card = manifest.get("card", default_card_for(target))
        sh = source_hash()
        dsl_ver = str((manifest.get("toolchain") or {}).get("cutlass_dsl") or "")

        entry_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(so_stage, so_file)
        shutil.copy2(hdr_src, hdr_file)
        shutil.copy2(man_src, man_file)
        meta = {
            "schema": "sleek.aot.v1",
            "name": pname,
            "target": target,
            "card": card,
            "program_hash": prog_hash,
            "plan_hash": plan_hash,
            "toolchain_sig": tc_sig,
            "cache_key": ckey,
            "ptx_norm": ptx_norm,
            "ptx_bag": ptx_bag,
            "lint": lint_info,
            "max_glibc": glibc_str,
            "dsl_version": dsl_ver,
            "source_hash": sh,
            "regs": regs,
            "stack_bytes": stack_bytes,
            "insn_counts": insn_counts,
        }
        tmp_meta = entry_dir / f"aot_meta.json.tmp.{os.getpid()}.{threading.get_ident()}"
        tmp_meta.write_text(json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(tmp_meta, meta_file)
        elapsed = round(time.perf_counter() - t0, 3)

        return AotArtifact(
            name=pname,
            target=target,
            card=card,
            program_hash=prog_hash,
            plan_hash=plan_hash,
            toolchain_sig=tc_sig,
            cache_key=ckey,
            so_path=so_file,
            header_path=hdr_file,
            manifest_path=man_file,
            ptx_norm=ptx_norm,
            ptx_bag=ptx_bag,
            lint=lint_info,
            max_glibc=glibc_str,
            compile_s=elapsed,
            cached=False,
            dsl_version=dsl_ver,
            source_hash=sh,
            regs=regs,
            stack_bytes=stack_bytes,
            insn_counts=insn_counts,
            requested_target=(requested_target if requested_target != target else ""),
        )
    finally:
        shutil.rmtree(stage, ignore_errors=True)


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

    def _add_npz_dedup(tf_obj: tarfile.TarFile, arrays: dict[str, Any], tag: str) -> str:
        import numpy as np

        raw_buf = io.BytesIO()
        np.savez(raw_buf, **{k: np.ascontiguousarray(v) for k, v in sorted(arrays.items())})
        data = raw_buf.getvalue()
        dig = hashlib.sha256(data).hexdigest()[:16]
        if dig in added_npz:
            return added_npz[dig]
        arc_rel = f"shared_npz/{tag}_{dig}.npz"
        ti_n = tarfile.TarInfo(arc_rel)
        ti_n.size = len(data)
        tf_obj.addfile(ti_n, io.BytesIO(data))
        added_npz[dig] = arc_rel
        return arc_rel

    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for idx, item in enumerate(items):
            if item.get("kind") == "pipeline":
                art = item["artifact"]
                dims = {k: int(v) for k, v in (item.get("dims") or {}).items()}
                scalars = dict(item.get("scalars") or {}) or None
                item_reps = int(item.get("reps", reps))
                item_warmup = int(item.get("warmup", warmup))
                item_seed = int(item.get("seed", seed + idx))
                item_watchdog = item.get("watchdog_s")

                rel_prefix = f"pipelines/{idx:02d}_{art.name}"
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
                input_digest = ""
                expected_rel = ""
                oracle_checks = item.get("oracle_checks")
                in_arrs = item.get("inputs_arrays") or {}
                exp_arrs = item.get("expected_arrays") or {}
                if in_arrs:
                    inputs_rel = _add_npz_dedup(tf, in_arrs, "in")
                    input_digest = _compute_input_digest(in_arrs, dict(scalars or {}))
                if exp_arrs and oracle_checks:
                    expected_rel = _add_npz_dedup(tf, exp_arrs, "exp")
                    item["_expected_digest"] = _compute_input_digest(exp_arrs, {})
                else:
                    item["_expected_digest"] = ""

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
                        input_digest=input_digest,
                        expected_rel=expected_rel,
                        oracle_checks=oracle_checks,
                        deterministic=bool(item.get("deterministic", True)),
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

            art: AotArtifact = item["artifact"]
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
            input_digest = ""
            expected_rel = ""
            oracle_checks: dict[str, dict[str, Any]] | None = None
            deterministic = default_deterministic(art.name)

            eff_input_mode = str(item.get("input_mode", input_mode))
            if eff_input_mode == "oracle":
                manifest = art.load_manifest()
                prog_obj = item.get("program")
                eff_inputs_fn = item.get("inputs_fn") or (getattr(prog_obj, "inputs_fn", None) if _is_external_kernel_obj(prog_obj) else None)
                eff_oracle_fn = item.get("oracle_fn") or (getattr(prog_obj, "oracle_fn", None) if _is_external_kernel_obj(prog_obj) else None)
                eff_checks = item.get("checks") or (getattr(prog_obj, "checks", None) if _is_external_kernel_obj(prog_obj) else None)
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
                inputs_rel = _add_npz_dedup(tf, in_arrs, "in")
                input_digest = _compute_input_digest(in_arrs, dict(scalars or {}))
                if exp_arrs and checks:
                    expected_rel = _add_npz_dedup(tf, exp_arrs, "exp")
                    oracle_checks = checks
                    item["_expected_digest"] = _compute_input_digest(exp_arrs, {})
                else:
                    item["_expected_digest"] = ""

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
                    input_digest=input_digest,
                    expected_rel=expected_rel,
                    oracle_checks=oracle_checks,
                    deterministic=deterministic,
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


def list_aot_cache(cache_dir: str | Path | None = None) -> list[dict[str, Any]]:
    """List cached content-addressed AOT ``.so`` entries under ``cache_dir``."""
    root = Path(cache_dir) if cache_dir is not None else default_aot_cache_dir()
    if not root.is_dir():
        return []
    entries: list[dict[str, Any]] = []
    for meta_file in sorted(root.glob("*/*/aot_meta.json")):
        try:
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
        except Exception:
            continue
        edir = meta_file.parent
        size_bytes = sum(p.stat().st_size for p in edir.rglob("*") if p.is_file())
        mtime = meta_file.stat().st_mtime
        entries.append(
            {
                "name": meta.get("name", edir.name),
                "target": meta.get("target", edir.parent.name),
                "cache_key": meta.get("cache_key", ""),
                "max_glibc": meta.get("max_glibc", ""),
                "ptx_norm": meta.get("ptx_norm", ""),
                "size_bytes": size_bytes,
                "mtime": mtime,
                "dir": str(edir),
            }
        )
    entries.sort(key=lambda e: (e["target"], e["name"], e["cache_key"]))
    return entries


def prune_aot_cache(
    cache_dir: str | Path | None = None,
    *,
    keep_days: float | None = None,
    all_entries: bool = False,
) -> dict[str, Any]:
    """Remove cached AOT entries older than ``keep_days`` (or all entries if ``all_entries=True``)."""
    root = Path(cache_dir) if cache_dir is not None else default_aot_cache_dir()
    entries = list_aot_cache(root)
    now = time.time()
    cutoff = None if all_entries else (now - float(keep_days) * 86400.0 if keep_days is not None else None)
    removed = 0
    freed_bytes = 0
    for ent in entries:
        should_rm = all_entries or (cutoff is not None and ent["mtime"] < cutoff)
        if should_rm:
            shutil.rmtree(ent["dir"], ignore_errors=True)
            removed += 1
            freed_bytes += int(ent["size_bytes"])
    return {
        "cache_dir": str(root),
        "removed": removed,
        "remaining": len(entries) - removed,
        "freed_bytes": freed_bytes,
    }
