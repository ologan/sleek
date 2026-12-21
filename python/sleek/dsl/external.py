# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""First-class external hand-written CuTe DSL kernel contract, verification, and C5 record path.

Replaces the legacy PTX-harvesting ``sleek.dsl.registered`` CLI (deleted in B7) with one
clean route shared by every kernel source (generated, external family, or hand-written CuTe DSL):

    compile(target) -> PTX fingerprint -> fence_lint (+ control) -> GPU oracle -> C5 record -> launch

Key properties:
  - Standard library only at import time (CuTe DSL / CUDA imported only when compiling or verifying).
  - Supports cross-compilation for ANY target (``sm_120a``, ``sm_100a``, ``sm_103a``, ``sm_100f``),
    including data-centre Blackwell targets that a desk machine cannot execute locally (T4).
  - Preserves all launch contract & precondition guards (``Arg``, ``Extent``, ``Precondition``,
    ``PreconditionError``, ``check_launch``, ``check_device``, ``debug_preconditions``) used by
    ``PreparedCall`` and external consumers.
  - Refuses to write lint-only records: an oracle pass (local GPU or remote Modal verdict) is required.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

DEBUG_PRECONDITIONS = "SLEEK_DEBUG_PRECONDITIONS"

DTYPES = (
    "bfloat16", "float16", "float32", "float64", "int64", "uint64", "int32", "uint32",
    "int16", "uint16", "int8", "uint8", "bool",
    "float8_e4m3fn", "float8_e5m2", "float8_e8m0fnu", "float4_e2m1fn",
)
ROLES = ("input", "output", "inout", "unused", "scalar", "absent", "static")
NO_PARAM = ("absent", "static")
RULES = ("any", "equal", "multiple", "max", "min")


class ContractError(ValueError):
    """Invalid external kernel contract declaration."""


class VerificationError(RuntimeError):
    """External kernel failed verification, lint, target guard, or record lookup."""


class PreconditionError(ValueError):
    """A launch breaks a rule declared by a kernel's Contract; raised before execution."""


@dataclass(frozen=True)
class Arg:
    name: str
    dtype: Any
    dims: tuple = ()
    role: str = "input"
    note: str = ""

    @property
    def dtypes(self) -> list[Any]:
        return list(self.dtype) if isinstance(self.dtype, tuple) else [self.dtype]


@dataclass(frozen=True)
class Extent:
    dim: str
    rule: str
    value: Any
    why: str


@dataclass(frozen=True)
class Precondition:
    name: str
    why: str
    where: str
    check: Any = field(compare=False, default=None)


@dataclass
class LaunchEnv:
    dims: dict[str, int]
    args: dict[str, Any]


@dataclass(frozen=True)
class Contract:
    """Declared argument, extent, and precondition contract for an external kernel."""

    key: str
    arguments: tuple[Arg, ...] = ()
    extents: tuple[Extent, ...] = ()
    preconditions: tuple[Precondition, ...] = ()
    symbol: str = ""
    note: str = ""


def arg(name: str, dtype: Any, dims: tuple = (), role: str = "input", note: str = "") -> Arg:
    if role not in ROLES:
        raise ContractError(f"arg {name!r}: role {role!r} not in {ROLES}")
    if role not in NO_PARAM:
        dts = dtype if isinstance(dtype, tuple) else (dtype,)
        for d in dts:
            if d not in DTYPES:
                raise ContractError(f"arg {name!r}: dtype {d!r} not in {DTYPES}")
    return Arg(name=name, dtype=dtype, dims=tuple(dims), role=role, note=note)


def extent(dim: str, rule: Any, why: str) -> Extent:
    if rule == "any":
        r, v = "any", None
    elif isinstance(rule, tuple) and len(rule) == 2 and rule[0] in RULES:
        r, v = rule[0], rule[1]
    else:
        raise ContractError(f"extent {dim!r}: invalid rule {rule!r}")
    if not str(why).strip():
        raise ContractError(f"extent {dim!r}: why is required")
    return Extent(dim=dim, rule=r, value=v, why=why)


def precondition(name: str, why: str, *, host: Callable | None = None, device: Callable | None = None) -> Precondition:
    if (host is None) == (device is None):
        raise ContractError(f"precondition {name!r}: pass exactly one of host= or device=")
    if not str(why).strip() or len(str(why).split()) < 3:
        raise ContractError(f"precondition {name!r}: state the reason (a short sentence)")
    return Precondition(name=name, why=why, where="host" if host is not None else "device", check=host or device)


def contract(
    key: str,
    *,
    arguments: list[Arg] | tuple[Arg, ...] = (),
    extents: list[Extent] | tuple[Extent, ...] = (),
    preconditions: list[Precondition] | tuple[Precondition, ...] = (),
    symbol: str = "",
    note: str = "",
) -> Contract:
    pnames = [p.name for p in preconditions]
    if len(pnames) != len(set(pnames)):
        raise ContractError(f"contract {key!r}: precondition names must be distinct ({pnames})")
    return Contract(
        key=str(key),
        arguments=tuple(arguments),
        extents=tuple(extents),
        preconditions=tuple(preconditions),
        symbol=str(symbol),
        note=str(note),
    )


def debug_preconditions() -> bool:
    return os.environ.get(DEBUG_PRECONDITIONS, "") not in ("", "0")


def _shape(name: str, v: Any) -> tuple[int, ...]:
    try:
        return tuple(int(x) for x in v.shape)
    except (AttributeError, TypeError):
        raise PreconditionError(f"argument {name!r}: a tensor was declared, got {type(v).__name__} (no .shape)") from None


def _rule_text(e: Extent) -> str:
    return "any" if e.rule == "any" else f"{e.rule} {e.value}"


def _rule_ok(e: Extent, v: int) -> bool:
    return {
        "any": True,
        "equal": v == e.value,
        "multiple": bool(e.value) and v % e.value == 0,
        "max": v <= e.value if e.value is not None else True,
        "min": v >= e.value if e.value is not None else True,
    }[e.rule]


def check_launch(decl: Contract, args: dict[str, Any], *, device: bool | None = None) -> LaunchEnv:
    """Validate arguments, dims, extent rules, host preconditions, and optional debug device preconditions."""
    who = decl.key
    declared = {a.name: a for a in decl.arguments}
    unknown = sorted(set(args) - set(declared))
    if unknown:
        raise PreconditionError(f"{who}: unknown argument(s) {unknown}; the declaration has {list(declared)}")
    dims: dict[str, int] = {}
    where: dict[str, str] = {}
    for a in decl.arguments:
        v = args.get(a.name)
        if a.role in NO_PARAM:
            continue
        if v is None:
            raise PreconditionError(f"{who}: argument {a.name!r} ({a.role}) is required and was not given")
        if a.role == "scalar":
            continue
        elems = list(v) if isinstance(a.dtype, tuple) else [v]
        if isinstance(a.dtype, tuple) and len(elems) != len(a.dtype):
            raise PreconditionError(f"{who}: argument {a.name!r} is {len(a.dtype)} tensors, got {len(elems)}")
        for ei, el in enumerate(elems):
            sh = _shape(a.name, el)
            tag = a.name + (f"[{ei}]" if isinstance(a.dtype, tuple) else "")
            if len(sh) != len(a.dims):
                raise PreconditionError(f"{who}: {tag} has rank {len(sh)}, declared dims {list(a.dims)}")
            for d, n in zip(a.dims, sh):
                if isinstance(d, int):
                    if n != d:
                        raise PreconditionError(f"{who}: {tag} has extent {n} where the declaration fixes {d}")
                elif isinstance(a.dtype, tuple):
                    for e in decl.extents:
                        if e.dim == d and not _rule_ok(e, n):
                            raise PreconditionError(
                                f"{who}: {d} = {n} of {tag} breaks the extent rule '{_rule_text(e)}': {e.why}"
                            )
                elif d in dims and dims[d] != n:
                    raise PreconditionError(f"{who}: dim {d} is {dims[d]} in {where[d]} but {n} in {tag}")
                else:
                    dims[d], where[d] = n, tag
    for e in decl.extents:
        if e.dim in dims and not _rule_ok(e, dims[e.dim]):
            raise PreconditionError(f"{who}: {e.dim} = {dims[e.dim]} breaks the extent rule '{_rule_text(e)}': {e.why}")
    env = LaunchEnv(dims, dict(args))
    for p in decl.preconditions:
        if p.where != "host":
            continue
        r = p.check(env)
        if r is not True and r is not None and (r is False or isinstance(r, str)):
            raise PreconditionError(
                f"{who}: precondition {p.name!r} is violated"
                + (f" ({r})" if isinstance(r, str) else "")
                + f": {p.why}"
            )
    if debug_preconditions() if device is None else device:
        check_device(decl, env)
    return env


def check_device(decl: Contract, env: LaunchEnv) -> None:
    for p in decl.preconditions:
        if p.where == "device":
            r = p.check(env.args)
            if r is False or (r is not True and r is not None and not bool(r)):
                raise PreconditionError(f"{decl.key}: device precondition {p.name!r} is violated: {p.why}")


def manifest(decl: Contract, records=None) -> dict[str, Any]:
    """Serialize a ``Contract`` into a declarative manifest dictionary."""
    return {
        "manifest_schema": 8,
        "kind": "external",
        "program": decl.key,
        "symbol": decl.symbol,
        "arguments": [
            {
                "index": i, "name": a.name, "role": a.role,
                **({"dtype": list(a.dtype) if isinstance(a.dtype, tuple) else a.dtype, "dims": list(a.dims)}
                   if a.role not in NO_PARAM else {}),
                **({"tuple": True} if isinstance(a.dtype, tuple) else {}),
                **({"note": a.note} if a.note else {}),
            }
            for i, a in enumerate(decl.arguments)
        ],
        "extents": [
            {"dim": e.dim, "rule": e.rule, **({"value": e.value} if e.value is not None else {}), "why": e.why}
            for e in decl.extents
        ],
        "preconditions": [
            {"name": p.name, "where": "host" if p.where == "host" else "device (debug)", "why": p.why}
            for p in decl.preconditions
        ],
        **({"note": decl.note} if decl.note else {}),
        **({"ptx": records} if records is not None else {}),
    }


# --------------------------------------------------------------------------- ExternalKernel on the unified C5 pipeline

@dataclass
class ExternalBuild:
    """Artifacts and static checks produced by compiling an external CuTe DSL kernel for ``target``."""

    name: str
    target: str
    ptx_path: Path
    symbol: str
    norm: str
    bag: str
    lint: str
    releases: int
    fenced: int
    async_free: bool
    control_lint: str = "not built"
    pdl_wait_count: int = 0
    pdl_launch_count: int = 0
    pdl_lint: str = "inactive"
    obj_path: Path | None = None
    hdr_path: Path | None = None
    so_path: Path | None = None
    compiled: Any = None
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def lint_dict(self) -> dict[str, Any]:
        return {
            "lint": self.lint,
            "control_lint": self.control_lint,
            "releases": self.releases,
            "fenced": self.fenced,
            "async_free": self.async_free,
            "pdl_wait_count": self.pdl_wait_count,
            "pdl_launch_count": self.pdl_launch_count,
            "pdl_lint": self.pdl_lint,
        }


def inspect_ptx(
    ptx_path: str | Path,
    *,
    symbol_regex: str | None = None,
    control_ptx_path: str | Path | None = None,
) -> dict[str, Any]:
    """Fingerprint and fence-lint a compiled external PTX file (works on CPU for ANY target, e.g. sm_100a)."""
    from sleek_ptx import fence_lint as fl
    from sleek_ptx import ptx_fingerprint as pf

    p = Path(ptx_path)
    fps = pf.fingerprint(str(p))
    entries = [(sym, rec) for sym, rec in fps.items() if rec.get("kind") == "entry"]
    if symbol_regex:
        pat = re.compile(symbol_regex)
        matched = [(sym, rec) for sym, rec in entries if pat.search(sym)]
        if matched:
            entries = matched
    if not entries:
        raise RuntimeError(f"sleek.dsl.external.inspect_ptx: no matching .entry in {p}")
    sym, rec = entries[0]
    text = p.read_text(encoding="utf-8", errors="replace")
    reports = fl.lint_text(text)
    verdict = fl.verdict(reports)
    releases = sum(r["releases"] for r in reports)
    fenced = sum(r["fenced"] for r in reports)
    async_free = fl.async_free(text)
    pdl_rep = fl.pdl_lint_text(text)

    ctl_lint = "not built"
    if control_ptx_path is not None and Path(control_ptx_path).exists():
        ctext = Path(control_ptx_path).read_text(encoding="utf-8", errors="replace")
        ctl_lint = fl.verdict(fl.lint_text(ctext))

    return {
        "symbol": sym,
        "norm": rec["hash_norm"],
        "bag": rec["hash_bag"],
        "lint": verdict,
        "control_lint": ctl_lint,
        "releases": releases,
        "fenced": fenced,
        "async_free": async_free,
        "pdl_wait_count": int(pdl_rep["wait_count"]),
        "pdl_launch_count": int(pdl_rep["launch_count"]),
        "pdl_lint": str(pdl_rep["verdict"]),
    }


_SHORT_DTYPES = {
    "f32": "float32", "bf16": "bfloat16", "f16": "float16", "f64": "float64",
    "i32": "int32", "u32": "uint32", "i64": "int64", "u64": "uint64",
    "i16": "int16", "u16": "uint16", "i8": "int8", "u8": "uint8",
}
_SHORT_ROLES = {"in": "input", "out": "output"}


def _normalize_arg_tuples(args: list[Arg | tuple]) -> tuple[Arg, ...]:
    out: list[Arg] = []
    for item in args:
        if isinstance(item, Arg):
            out.append(item)
            continue
        if not isinstance(item, tuple) or len(item) not in (3, 4):
            raise ContractError(f"Expected Arg or (name, dtype, dims[, role]) tuple, got {item!r}")
        nm, dt_raw, dims_raw = item[0], item[1], item[2]
        role_raw = item[3] if len(item) == 4 else ("scalar" if not dims_raw else "input")
        dt_norm = _SHORT_DTYPES.get(str(dt_raw), str(dt_raw))
        role_norm = _SHORT_ROLES.get(str(role_raw), str(role_raw))
        dims_norm = tuple(dims_raw) if isinstance(dims_raw, (list, tuple)) else ((dims_raw,) if dims_raw else ())
        out.append(arg(str(nm), dt_norm, dims_norm, role=role_norm))
    return tuple(out)


class _CuteFactoryCompiler:
    """Subprocess-safe descriptor compiling a user CuTe host factory with auto-synthesized fake args."""

    def __init__(
        self,
        host_factory: Callable,
        *,
        name: str,
        decl: Contract,
        default_scalars: dict[str, int | float] | None = None,
        compile_options: str = "",
    ):
        self.host_factory = host_factory
        self.name = str(name)
        self.decl = decl
        self.default_scalars = dict(default_scalars or {})
        self.compile_options = str(compile_options)

    def __call__(self, out_dir: Path, target: str) -> dict[str, Any]:
        from ._device.compile import make_cute_fake_args

        host_fn = self.host_factory() if not hasattr(self.host_factory, "__cute_jit__") and callable(self.host_factory) else self.host_factory
        arg_specs = _arguments_from_contract(self.decl)
        fake_args = make_cute_fake_args(arg_specs, self.default_scalars)
        return compile_cute_to_so(
            host_fn,
            fake_args,
            out_dir,
            name=self.name,
            target=target,
            contract=self.decl,
            compile_options=self.compile_options,
        )


def _run_cute_factory_in_subprocess(comp: _CuteFactoryCompiler, out: Path, target: str) -> dict[str, Any]:
    """Run ``_CuteFactoryCompiler`` in a clean isolated CPU subprocess with ``CUTE_DSL_ARCH=target``."""
    import sys

    fn = comp.host_factory
    mod_name = getattr(fn, "__module__", None)
    qual = getattr(fn, "__qualname__", "")
    mod_obj = sys.modules.get(mod_name) if mod_name else None
    mod_file = getattr(mod_obj, "__file__", "") if mod_obj is not None else ""
    if not qual or "<locals>" in qual or (not mod_name and not mod_file):
        return comp(out, target)
    arg_specs = _arguments_from_contract(comp.decl)
    payload = json.dumps({
        "mod_name": mod_name or "",
        "mod_file": mod_file or "",
        "qual": qual,
        "name": comp.name,
        "arg_specs": arg_specs,
        "default_scalars": comp.default_scalars,
        "compile_options": comp.compile_options,
        "out": str(out),
        "target": str(target),
    })
    code = (
        "import importlib, importlib.util, json, sys\n"
        "from pathlib import Path\n"
        "from sleek.dsl._device.compile import make_cute_fake_args\n"
        "from sleek.dsl.external import compile_cute_to_so\n"
        "cfg = json.loads(sys.argv[1])\n"
        "try:\n"
        "    if cfg['mod_name'] == '__main__' and cfg['mod_file']:\n"
        "        raise ImportError('__main__')\n"
        "    obj = importlib.import_module(cfg['mod_name'])\n"
        "except Exception:\n"
        "    sp = importlib.util.spec_from_file_location('_ext_cute_mod', cfg['mod_file'])\n"
        "    obj = importlib.util.module_from_spec(sp)\n"
        "    sp.loader.exec_module(obj)\n"
        "for part in cfg['qual'].split('.'):\n"
        "    obj = getattr(obj, part)\n"
        "host_fn = obj() if callable(obj) and not hasattr(obj, '__cute_jit__') else obj\n"
        "fake_args = make_cute_fake_args(cfg['arg_specs'], cfg['default_scalars'])\n"
        "res = compile_cute_to_so(host_fn, fake_args, Path(cfg['out']), name=cfg['name'], target=cfg['target'], "
        "arg_specs=cfg['arg_specs'], compile_options=cfg['compile_options'])\n"
        "ser = {k: str(res[k]) for k in ('ptx', 'obj', 'hdr', 'so') if res.get(k) is not None}\n"
        "if res.get('extra') is not None:\n"
        "    ser['extra'] = res['extra']\n"
        "print('__EXT_RES__=' + json.dumps(ser))\n"
    )
    env = {**os.environ, "CUTE_DSL_ARCH": str(target), "CUDA_VISIBLE_DEVICES": ""}
    proc = subprocess.run([sys.executable, "-c", code, payload], capture_output=True, text=True, env=env)
    if proc.returncode != 0:
        raise RuntimeError(
            f"ExternalKernel.from_cute subprocess compile for {target!r} failed (rc={proc.returncode}):\n"
            f"{proc.stdout[-800:]}\n{proc.stderr[-1200:]}"
        )
    for ln in reversed(proc.stdout.splitlines()):
        if ln.startswith("__EXT_RES__="):
            return json.loads(ln[len("__EXT_RES__="):])
    raise RuntimeError(f"ExternalKernel.from_cute subprocess produced no result marker:\n{proc.stdout[-800:]}")


def _is_top_level_importable(fn: Callable) -> bool:
    import sys
    mod_name = getattr(fn, "__module__", None)
    qual = getattr(fn, "__qualname__", "")
    mod_obj = sys.modules.get(mod_name) if mod_name else None
    mod_file = getattr(mod_obj, "__file__", "") if mod_obj is not None else ""
    return bool(qual and "<locals>" not in qual and (mod_name or mod_file))


def _run_compile_in_subprocess(compile_fn: Callable, out: Path, target: str) -> dict[str, Any]:
    """Run an importable ``compile_fn(out_dir, target)`` in a clean child process with ``CUTE_DSL_ARCH=target``."""
    import json
    import subprocess
    import sys

    mod_name = getattr(compile_fn, "__module__", None)
    qual = getattr(compile_fn, "__qualname__", "")
    mod_obj = sys.modules.get(mod_name) if mod_name else None
    mod_file = getattr(mod_obj, "__file__", "") if mod_obj is not None else ""
    if not qual or "<locals>" in qual or (not mod_name and not mod_file):
        raise RuntimeError(
            f"ExternalKernel: cannot switch CUTE_DSL_ARCH to {target!r} inside a process where 'cutlass' "
            f"is already imported for another target; pass a top-level importable compile_fn or invoke in a "
            f"fresh process with CUTE_DSL_ARCH={target}"
        )
    code = (
        "import importlib, importlib.util, json, sys\n"
        "from pathlib import Path\n"
        "mod_name, mod_file, qual, out_s, target = sys.argv[1:6]\n"
        "try:\n"
        "    if mod_name == '__main__' and mod_file:\n"
        "        raise ImportError('__main__')\n"
        "    obj = importlib.import_module(mod_name)\n"
        "except Exception:\n"
        "    if not mod_file:\n"
        "        raise\n"
        "    sp = importlib.util.spec_from_file_location('_ext_subproc_mod', mod_file)\n"
        "    obj = importlib.util.module_from_spec(sp)\n"
        "    sp.loader.exec_module(obj)\n"
        "for part in qual.split('.'):\n"
        "    obj = getattr(obj, part)\n"
        "res = obj(Path(out_s), target)\n"
        "ser = {}\n"
        "for k in ('ptx', 'obj', 'hdr', 'so'):\n"
        "    if res.get(k) is not None:\n"
        "        ser[k] = str(res[k])\n"
        "if res.get('extra') is not None:\n"
        "    ser['extra'] = res['extra']\n"
        "print('__EXT_RES__=' + json.dumps(ser))\n"
    )
    env = {**os.environ, "CUTE_DSL_ARCH": target, "CUDA_VISIBLE_DEVICES": ""}
    proc = subprocess.run(
        [sys.executable, "-c", code, mod_name or "", mod_file or "", qual, str(out), target],
        capture_output=True,
        text=True,
        env=env,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"ExternalKernel subprocess compile for {target!r} failed (rc={proc.returncode}):\n"
            f"{proc.stdout[-800:]}\n{proc.stderr[-1200:]}"
        )
    for ln in reversed(proc.stdout.splitlines()):
        if ln.startswith("__EXT_RES__="):
            return json.loads(ln[len("__EXT_RES__="):])
    raise RuntimeError(f"ExternalKernel subprocess compile produced no result marker:\n{proc.stdout[-800:]}")


class ExternalKernel:
    """A hand-written CuTe DSL kernel routed through Sleek's unified compile -> lint -> oracle -> C5 record pipeline.

    ``compile_fn(out_dir: Path, target: str) -> dict`` compiles the external kernel for ``target``
    (including cross-compiling for ``sm_100a``/``sm_103a`` on a desk card) and returns a dict with
    at least ``{"ptx": Path}`` and optionally ``"compiled"``, ``"obj"``, ``"hdr"``, ``"so"``, ``"extra"``.
    """

    def __init__(
        self,
        name: str,
        compile_fn: Callable[[Path, str], dict[str, Any]],
        *,
        target: str,
        contract: Contract | None = None,
        symbol: str | None = None,
        oracle_fn: Callable[..., Any] | None = None,
        control_compile_fn: Callable[[Path, str], dict[str, Any]] | None = None,
        family: str = "external",
        inputs_fn: Callable[..., dict[str, Any]] | None = None,
        default_dims: dict[str, int] | None = None,
        default_scalars: dict[str, int | float] | None = None,
        checks: dict[str, dict[str, Any]] | None = None,
    ):
        if not target or not str(target).strip():
            raise ValueError("ExternalKernel requires an explicit target (e.g. 'sm_120a' or 'sm_100a')")
        self.name = str(name)
        self.compile_fn = compile_fn
        self.target = str(target)
        self.contract = contract
        self.symbol = symbol or (contract.symbol if contract else "")
        self.oracle_fn = oracle_fn
        self.control_compile_fn = control_compile_fn
        self.family = str(family)
        self.inputs_fn = inputs_fn
        self.default_dims = dict(default_dims) if default_dims else None
        self.default_scalars = dict(default_scalars) if default_scalars else None
        self.checks = dict(checks) if checks else None

    def explain(self) -> str:
        """Render a human-readable summary of this external kernel's target, contract, and oracle."""
        lines = [
            f"ExternalKernel: {self.name}  [target={self.target}, family={self.family}]",
        ]
        if self.symbol:
            lines.append(f"  symbol : {self.symbol}")
        if self.contract is not None:
            if self.contract.note:
                lines.append(f"  note   : {self.contract.note}")
            if self.contract.arguments:
                lines.append("  args   :")
                for a in self.contract.arguments:
                    dims_s = f"[{', '.join(str(d) for d in a.dims)}]" if a.dims else " (scalar)"
                    dt_s = "/".join(str(x) for x in a.dtypes)
                    note_s = f"  # {a.note}" if a.note else ""
                    lines.append(f"    - {a.name}: {dt_s}{dims_s} ({a.role}){note_s}")
            if self.contract.extents:
                ext_s = ", ".join(
                    f"{e.dim} {e.rule}" + (f"={e.value}" if e.value is not None else "")
                    for e in self.contract.extents
                )
                lines.append(f"  extents: {ext_s}")
        if self.default_dims:
            lines.append(f"  dims   : {self.default_dims}")
        if self.default_scalars:
            lines.append(f"  scalars: {self.default_scalars}")
        lines.append(f"  oracle : {'configured' if self.oracle_fn is not None else 'none'}")
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.explain()

    @classmethod
    def from_cute(
        cls,
        name: str,
        host_factory: Callable,
        *,
        args: list[Arg | tuple],
        target: str = "sm_100f",
        extents: list[Extent] | tuple[Extent, ...] = (),
        oracle_fn: Callable[..., Any] | None = None,
        inputs_fn: Callable[..., dict[str, Any]] | None = None,
        default_dims: dict[str, int] | None = None,
        default_scalars: dict[str, int | float] | None = None,
        checks: dict[str, dict[str, Any]] | None = None,
        compile_options: str = "",
        family: str = "external",
    ) -> ExternalKernel:
        """High-level constructor eliminating ``Contract`` + ``make_fake_compact_tensor`` boilerplate.

        Accepts concise ``args`` tuples like ``("q", "f32", ("R", "HQD"), "in")`` and a top-level
        ``host_factory()`` returning a ``@cute.jit`` host launcher. Compiles in an isolated CPU
        subprocess and auto-validates the exported C-ABI header against ``args``.
        """
        decl = contract(name, arguments=_normalize_arg_tuples(args), extents=extents)
        comp = _CuteFactoryCompiler(
            host_factory,
            name=name,
            decl=decl,
            default_scalars=default_scalars,
            compile_options=compile_options,
        )
        return cls(
            name,
            comp,
            target=target,
            contract=decl,
            oracle_fn=oracle_fn,
            inputs_fn=inputs_fn,
            default_dims=default_dims,
            default_scalars=default_scalars,
            checks=checks,
            family=family,
        )

    def build(self, out_dir: str | Path) -> ExternalBuild:
        """Compile for ``self.target`` (isolating in a subprocess whenever cross-compiling or ``cutlass`` is
        already loaded for another arch), verify PTX ``.target``, fingerprint PTX, and run ``fence_lint``."""
        from ._device.compile import active_cutlass_arch, verify_ptx_target

        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        imported_arch = active_cutlass_arch()
        is_factory = isinstance(self.compile_fn, _CuteFactoryCompiler)
        can_subproc = is_factory or (
            _is_top_level_importable(self.compile_fn)
            and (self.control_compile_fn is None or _is_top_level_importable(self.control_compile_fn))
        )
        # Always isolate top-level cross-compilers that do not need an in-process callable handle,
        # preventing cutlass import / CUTE_DSL_ARCH contamination in the parent process.
        need_subproc = is_factory or (imported_arch is not None and imported_arch != self.target) or (
            can_subproc and self.oracle_fn is None
        )

        if need_subproc:
            res = (
                _run_cute_factory_in_subprocess(self.compile_fn, out, self.target)
                if is_factory
                else _run_compile_in_subprocess(self.compile_fn, out, self.target)
            )
            ctl_ptx = None
            if self.control_compile_fn is not None:
                cdir = out / "_control"
                cdir.mkdir(parents=True, exist_ok=True)
                cres = _run_compile_in_subprocess(self.control_compile_fn, cdir, self.target)
                ctl_ptx = Path(cres["ptx"])
        else:
            prev_arch = os.environ.get("CUTE_DSL_ARCH")
            os.environ["CUTE_DSL_ARCH"] = self.target
            try:
                res = self.compile_fn(out, self.target)
                ctl_ptx = None
                if self.control_compile_fn is not None:
                    cdir = out / "_control"
                    cdir.mkdir(parents=True, exist_ok=True)
                    cres = self.control_compile_fn(cdir, self.target)
                    ctl_ptx = Path(cres["ptx"])
            finally:
                if prev_arch is None:
                    os.environ.pop("CUTE_DSL_ARCH", None)
                else:
                    os.environ["CUTE_DSL_ARCH"] = prev_arch

        ptx_path = Path(res["ptx"])
        verify_ptx_target([str(ptx_path)], self.target, name=self.name)
        if ctl_ptx is not None:
            verify_ptx_target([str(ctl_ptx)], self.target, name=f"{self.name}:control")
        info = inspect_ptx(ptx_path, symbol_regex=self.symbol or None, control_ptx_path=ctl_ptx)
        return ExternalBuild(
            name=self.name,
            target=self.target,
            ptx_path=ptx_path,
            symbol=info["symbol"],
            norm=info["norm"],
            bag=info["bag"],
            lint=info["lint"],
            control_lint=info["control_lint"],
            releases=info["releases"],
            fenced=info["fenced"],
            async_free=info["async_free"],
            pdl_wait_count=int(info.get("pdl_wait_count", 0) or 0),
            pdl_launch_count=int(info.get("pdl_launch_count", 0) or 0),
            pdl_lint=str(info.get("pdl_lint", "inactive") or "inactive"),
            obj_path=Path(res["obj"]) if res.get("obj") else None,
            hdr_path=Path(res["hdr"]) if res.get("hdr") else None,
            so_path=Path(res["so"]) if res.get("so") else None,
            compiled=res.get("compiled"),
            extra=dict(res.get("extra") or {}),
        )

    def verify(
        self,
        out_dir: str | Path,
        *,
        record_dir: str | Path | None = None,
        require_lint: bool = True,
        why: str = "external kernel oracle verification",
        deterministic: bool | None = True,
        record_class: str | None = None,
    ) -> tuple[ExternalBuild, Path]:
        """Compile, lint, run required GPU oracle on the active device, and write a Schema-3 record."""
        from ._verify import baseline as _bl
        from ._verify import records as _rec

        if self.oracle_fn is None:
            raise VerificationError(f"ExternalKernel({self.name!r}): oracle_fn is required to write a verification record")
        dev_arch = _rec.active_device_arch()
        if dev_arch is None or not _rec.target_matches_device(self.target, dev_arch):
            raise VerificationError(
                f"ExternalKernel({self.name!r}): target {self.target!r} cannot verify locally on device {dev_arch!r}; "
                "use sleek.remote for off-host targets"
            )
        b = self.build(out_dir)
        if require_lint:
            from sleek_ptx import fence_lint as fl
            if not fl.lint_accepts(b.lint, b.control_lint, b.releases, self.family, b.async_free):
                raise VerificationError(
                    f"ExternalKernel({self.name!r}): fence_lint refused (lint={b.lint!r}, control={b.control_lint!r}, "
                    f"fenced={b.fenced}/{b.releases})"
                )
        ores = self.oracle_fn(b)
        probes = None
        cls = record_class
        if isinstance(ores, dict):
            oracle_desc = str(ores.get("oracle") or "").strip()
            shapes = ores.get("shapes")
            seeds = ores.get("seeds")
            detail = ores.get("detail")
            probes = ores.get("probes")
            if cls is None and ores.get("class"):
                cls = str(ores["class"])
        else:
            oracle_desc = str(ores or "").strip()
            shapes = seeds = detail = None
        if not oracle_desc:
            raise VerificationError(f"ExternalKernel({self.name!r}): oracle_fn returned an empty summary")
        # Opaque user oracle_fn (where Sleek did not run reference comparison itself) defaults to "attested"
        # unless explicitly upgraded by sleek.kernel(..., reference=..., probe=...).
        if cls is None:
            cls = "attested"
        rec = _rec.make_record(
            program=self.name,
            target=self.target,
            norm=b.norm,
            bag=b.bag,
            plan=f"external:{b.norm[:16]}",
            lint=b.lint_dict,
            oracle=oracle_desc,
            device=dev_arch,
            toolchain=_bl._toolchain_info(),
            why=why,
            detail=detail,
            shapes=shapes,
            seeds=seeds,
            deterministic=deterministic,
            record_class=cls,
            probes=probes,
        )
        base_dir = Path(record_dir) if record_dir else (Path(out_dir) / "records")
        rpath = _rec.write_record(_rec.record_path(base_dir, self.name, self.target), rec)
        return b, rpath

    def launch(self, build: ExternalBuild, record_dirs: list[str | Path], *args, **kwargs):
        """Guard with content-keyed Schema-3 record + active device target + Contract before executing."""
        from ._verify import records as _rec

        dev_arch = _rec.active_device_arch()
        if dev_arch is not None and not _rec.target_matches_device(build.target, dev_arch):
            raise VerificationError(
                f"ExternalKernel({self.name!r}): target {build.target!r} does not match active device {dev_arch!r}"
            )
        hit = _rec.find_verified(build.norm, build.bag, build.target, record_dirs)
        if hit is None:
            raise VerificationError(
                f"ExternalKernel({self.name!r}): no verification record for norm={build.norm} "
                f"bag={build.bag} target={build.target}"
            )
        if self.contract is not None and kwargs:
            check_launch(self.contract, kwargs)
        if build.compiled is None:
            raise RuntimeError(f"ExternalKernel({self.name!r}): build has no callable compiled handle")
        _, rec = hit
        rec_cls = rec.get("class") or "attested"
        try:
            import importlib
            hosted_mod = importlib.import_module("sleek.hosted")
            hosted_mod.record_class_launch(self.name, rec_cls, source="local", count_source=True)
        except Exception:
            pass
        return build.compiled(*args, **kwargs)


def _validate_header_args(header_text: str, arguments: list[dict[str, Any]], name: str) -> None:
    """Validate that exported CuTe C-ABI header parameter names/order match ``manifest['arguments']``."""
    wrapper = re.search(r"static inline int32_t cute_dsl_\w+_wrapper\(([^)]*)\)", header_text)
    if not wrapper:
        raise ContractError(f"{name}: unrecognized export_to_c header (missing cute_dsl_*_wrapper)")
    raw_params = [p.strip() for p in wrapper.group(1).split(",") if p.strip()][1:]  # skip metadata
    param_names = [p.split()[-1].lstrip("*") for p in raw_params]
    expected_names = [str(a["name"]) for a in arguments]
    if len(param_names) < len(expected_names):
        raise ContractError(
            f"{name}: C-ABI header has {len(param_names)} params {param_names}, "
            f"fewer than manifest arguments {expected_names}"
        )
    got_prefix = param_names[: len(expected_names)]
    if got_prefix != expected_names:
        raise ContractError(
            f"{name}: C-ABI header parameter order {got_prefix} does not match manifest arguments {expected_names}"
        )


def _arguments_from_contract(decl: Contract) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for a in decl.arguments:
        if a.role in NO_PARAM:
            continue
        if a.role == "scalar":
            out.append({"name": a.name, "kind": "number", "dtype": str(a.dtype), "role": "input"})
        else:
            out.append({
                "name": a.name,
                "kind": "data",
                "dtype": str(a.dtype),
                "dims": list(a.dims),
                "role": a.role,
            })
    return out


def compile_cute_to_so(
    fn: Callable,
    fake_args: tuple[Any, ...] | list[Any],
    out_dir: str | Path,
    *,
    name: str,
    target: str,
    contract: Contract | None = None,
    arg_specs: list[dict[str, Any]] | None = None,
    compile_options: str = "",
    max_glibc: tuple[int, int] = (2, 39),
) -> dict[str, Any]:
    """Compile a hand-written ``@cute.jit`` host launcher on CPU into a portable C-ABI ``.so`` + manifest.

    Produces the exact ``.so``, ``.h``, ``.ptx``, and ``manifest.json`` layout expected by
    ``sleek.remote.Executor`` / ``ModalBackend`` and validates C-ABI parameter order on CPU.
    """
    from ._core.base import default_card_for
    from ._device.compile import compile_external_cute_to_c, verify_ptx_target
    from .inspect import inspect_artifact

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ptx_dir = out / f"{name}.ptx"
    ptx_dir.mkdir(parents=True, exist_ok=True)

    opts = f"--keep-ptx --dump-dir {ptx_dir}"
    if compile_options:
        opts = f"{opts} {compile_options}"

    compiled = compile_external_cute_to_c(
        fn,
        fake_args,
        str(out),
        name=name,
        target=str(target),
        options=opts,
    )

    ptxs = sorted(ptx_dir.glob("*.ptx"))
    if not ptxs:
        ptxs = sorted(out.glob("*.ptx"))
    if not ptxs:
        raise RuntimeError(f"compile_cute_to_so({name!r}): no PTX emitted in {ptx_dir}")
    ptx_path = ptxs[0]
    verify_ptx_target([str(ptx_path)], target, name=name)

    obj_path = out / f"{name}.o"
    hdr_path = out / f"{name}.h"
    so_path = out / f"{name}.so"
    if not obj_path.is_file() or not hdr_path.is_file():
        raise RuntimeError(f"compile_cute_to_so({name!r}): export_to_c did not produce {obj_path.name}/{hdr_path.name}")

    cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if not cc:
        raise RuntimeError("compile_cute_to_so: no C linker (cc/gcc/clang) found in PATH")
    subprocess.run([cc, "-shared", "-o", str(so_path), str(obj_path)], check=True, capture_output=True)

    arguments = list(arg_specs) if arg_specs is not None else (_arguments_from_contract(contract) if contract else [])
    if not arguments:
        raise ContractError(f"compile_cute_to_so({name!r}): pass either contract= or arg_specs= to declare C-ABI arguments")
    _validate_header_args(hdr_path.read_text(encoding="utf-8"), arguments, name)

    info = inspect_ptx(ptx_path, symbol_regex=(contract.symbol if contract and contract.symbol else None))
    rep = inspect_artifact(so_path, ptx_path=ptx_path, target=target, max_stack_bytes=-1, max_glibc=max_glibc)
    if not rep.glibc_ok:
        raise RuntimeError(f"compile_cute_to_so({name!r}): {'; '.join(rep.errors)}")

    man = {
        "manifest_schema": 8,
        "kind": "external",
        "program": name,
        "target": str(target),
        "card": default_card_for(str(target)),
        "arguments": arguments,
        "launch_arguments": [{"name": "stream"}],
        "object": {"file": obj_path.name, "header": hdr_path.name, "so": so_path.name},
        "ptx": {"norm": info["norm"], "bag": info["bag"], "symbol": info["symbol"]},
        "lint": {
            "kernel": info["lint"],
            "lint": info["lint"],
            "control_lint": info["control_lint"],
            "releases": info["releases"],
            "fenced": info["fenced"],
            "async_free": info["async_free"],
        },
        "toolchain": {"cutlass_dsl": "external"},
    }
    man_path = out / f"{name}.manifest.json"
    man_path.write_text(json.dumps(man, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {
        "ptx": ptx_path,
        "obj": obj_path,
        "hdr": hdr_path,
        "so": so_path,
        "manifest": man_path,
        "compiled": compiled,
        "extra": {
            "regs": rep.regs,
            "stack_bytes": rep.stack_bytes,
            "max_glibc": rep.max_glibc,
            "tracked": rep.tracked,
        },
    }


__all__ = [
    "Arg", "Contract", "ContractError", "DEBUG_PRECONDITIONS", "DTYPES", "Extent",
    "ExternalBuild", "ExternalKernel", "LaunchEnv", "Precondition", "PreconditionError",
    "ROLES", "RULES", "VerificationError", "arg", "check_device", "check_launch",
    "compile_cute_to_so", "contract", "debug_preconditions", "extent", "inspect_ptx",
    "manifest", "precondition",
]
