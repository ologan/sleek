# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""`sleek.kernels`: compile and cache CuTe DSL kernels.

    @sleek.kernels.cached
    def _compile_norm(dtype, n, eps_bits): ...        # returns sleek.kernels.compile(..., options="--enable-tvm-ffi")

    fn = _compile_norm(sleek.bfloat16, 768, 0x3727c5ac)    # memory, then disk, then compile

**A stale kernel is the worst failure, so the key over-approximates.** It holds:

- the **closure** of the compile function's module: its source and that of every module of the same project
  (top-level package) it can reach by import, followed transitively over the AST (top-level imports, imports in
  functions and branches, relative imports, parent packages). A closure module with a dynamic import
  (`importlib.import_module`, `__import__`, `exec`, `eval`) pulls in its whole project. Every non-Python file under
  the project's directory is part of every closure from it. A class or function passed as an argument adds its
  module's closure;
- the **arguments** in canonical form, bound to the signature (so `f(4, 2)` and `f(4, b=2)` are one key). Anything
  without a canonical form is refused (`TypeError`);
- the **toolchain**: the DSL's version, a hash of its Python sources and its compile settings (target architecture
  included), `CUTE_DSL_ARCH`, `CUTE_DSL_PTXAS_PATH`, TVM-FFI's and Python's versions, the compile options the
  function declares, and this format's version;
- the **stack's compile options** (`STACK`: the compiler route and the divmod semantics). Every compile a
  cached function makes goes through `sleek.kernels.compile`, which adds them; a build that never called it fails
  (`StackOptionsError`), and so does an environment that would override them. A kernel may declare another compiler route
  or DSL frontend (`@cached(route="b")`, `@cached(frontend="next")`): its compiles take them, and they enter its
  key and its index entry's `stack`; a kernel that declares neither keeps the default key;
- the **plan slot** (`key_of(..., plan=TEXT)`): an opaque canonical text, hashed as given, only when set.

The store (`$SLEEK_KERNELS`, default `~/.cache/sleek/kernels`): `objects/<key>.o` (written to a temporary name and
renamed), `objects/<key>.so` (linked into a shared library), `objects/<key>.ptx` (the PTX kept from compile),
then `index/<key>.json` (the commit marker: kernel name, canonical arguments, the closure, toolchain, build time, size, the
call in canonical form for rebuilds, `object_sha256` and the PTX fingerprint `ptx_sha256`). A compile holds a per-key lock;
others wait and load.

**Registered kernels' PTX.** `SLEEK_KERNELS_PTX_LOG=DIR` makes every compile through `compile` write the PTX it
kept to `DIR/<hash>.ptx` and a line to `DIR/log.jsonl`.

Thread safety: the decorator may be called from any thread; a compile of one key happens once per process.
"""
import ast
import contextlib
import dataclasses
import enum
import fcntl
import functools
import hashlib
import importlib
import importlib.util
import inspect
import json
import os
import pickle
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

__all__ = ["cached", "calls", "precompile", "key_of", "Store", "store", "toolchain", "closure", "dry_run", "worker_limit",
           "MAX_WORKERS_OUTSIDE_CPU_HOLD", "compile", "STACK", "StackOptionsError", "to_canon", "from_canon", "audit",
           "closure_files", "ref", "KernelRef", "used_keys", "fingerprint", "ptx_report"]

from ._kernel_store import (
    Store, _EXPORT, _FileLock, _LOADED, _PTX_LINE, _fsync_replace, _is_ptx, _link, _linker, _load_shared, _lock,
    _runtime_libraries, _sha256, _what, store,
)

FORMAT = 2             # 2: stack compile options included in every key
_CALLS = {}            # call key -> (ref, args, kwargs items), in first-call order (`_record_call`)
_USED = {}             # store keys this process loaded or built -> None, in first-use order


def used_keys():
    """The store keys this process has loaded or built, in first-use order."""
    return list(_USED)


# ------------------------------------------------------------------------------------------------- toolchain
def _tree_hash(root):
    h = hashlib.sha256()
    for p in sorted(Path(root).rglob("*.py")):
        if "__pycache__" in p.parts:
            continue
        h.update(p.relative_to(root).as_posix().encode() + b"\0" + p.read_bytes() + b"\0")
    return h.hexdigest()


def _dsl_root():
    spec = importlib.util.find_spec("cutlass")
    return Path(next(iter(spec.submodule_search_locations))).resolve() if spec and spec.submodule_search_locations else None


def _stat_tree_digest(root: Path | None) -> str:
    """Stat-based digest of Python files under ``root`` (fast change detection without importing)."""
    digest = hashlib.sha256()
    digest.update(str(root).encode("utf-8"))
    if root is None:
        return digest.hexdigest()
    entries = sorted(p for p in root.rglob("*.py") if "__pycache__" not in p.parts)
    for fp in entries:
        info = fp.stat()
        rel = fp.relative_to(root).as_posix()
        record = f"{rel}|{info.st_size}|{info.st_mtime_ns}|{info.st_ctime_ns}|{info.st_ino}\n"
        digest.update(record.encode("utf-8"))
    return digest.hexdigest()


def _detect_target_arch() -> list[int] | str | None:
    """Return active GPU compute capability when ``CUTE_DSL_ARCH`` is unset, else ``None``."""
    if "CUTE_DSL_ARCH" in os.environ:
        return None
    try:
        from . import cuda as _cuda
        if not _cuda.is_available():
            return "no device"
        return list(_cuda.get_device_capability())
    except Exception as exc:
        return f"unknown: {type(exc).__name__}"


def _toolchain_stamp():
    """Fast metadata stamp of the active compile toolchain, computed without importing the DSL."""
    from importlib.metadata import version

    dsl_env = sorted((k, v) for k, v in os.environ.items() if k.startswith("CUTE_DSL_"))
    return {
        "format": FORMAT,
        "python": f"{sys.version_info[0]}.{sys.version_info[1]}",
        "dsl": version("nvidia-cutlass-dsl"),
        "dsl_files": _stat_tree_digest(_dsl_root()),
        "env": dsl_env,
        "arch": _detect_target_arch(),
        "tvm_ffi": version("apache-tvm-ffi"),
    }


@functools.cache
def toolchain_record():
    """{"stamp", "toolchain", "runtime_libraries"}: the toolchain computed once per stamp (with the DSL imported) and kept in
    the store (`toolchain/<stamp digest>.json`); later processes with the same stamp read it and import no DSL."""
    stamp = _toolchain_stamp()
    p = store().root / "toolchain" / (hashlib.sha256(json.dumps(stamp, sort_keys=True).encode()).hexdigest()[:32] + ".json")
    try:
        rec = json.loads(p.read_text())
        if rec.get("stamp") == json.loads(json.dumps(stamp)):
            return rec
    except (OSError, ValueError):
        pass
    from cutlass.runtime import find_runtime_libraries
    rec = {"stamp": stamp, "toolchain": _toolchain_computed(),
           "runtime_libraries": [str(x) for x in find_runtime_libraries(enable_tvm_ffi=True)]}
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(f".json.tmp.{os.getpid()}.{threading.get_ident()}")
        tmp.write_text(json.dumps(rec, indent=1, sort_keys=True))
        _fsync_replace(tmp, p)
    except OSError:
        pass
    return rec


def toolchain():
    """The toolchain part of every key (cached per stamp in the store; computed with the DSL imported on a new stamp)."""
    return toolchain_record()["toolchain"]


def _toolchain_computed():
    """The toolchain part of every key, computed (imports the DSL; ~40 ms)."""
    from importlib.metadata import version
    import cutlass
    from cutlass.cutlass_dsl import CuTeDSL
    settings = CuTeDSL._get_dsl().envar.cache_key_str()
    # library paths differ between venvs, not their contents (the wheel version identifies them)
    settings = re.sub(r"shared_libs='([^']*)'", lambda m: "shared_libs='" + ",".join(
        os.path.basename(x) for x in re.split(r"[,:\s]+", m.group(1)) if x) + "'", settings)
    import tvm_ffi
    return {"format": FORMAT, "python": "%d.%d" % sys.version_info[:2],
            "dsl": version("nvidia-cutlass-dsl"), "dsl_tree": _tree_hash(Path(cutlass.__file__).parent),
            "dsl_settings": settings, "CUTE_DSL_ARCH": os.environ.get("CUTE_DSL_ARCH", ""),
            "CUTE_DSL_PTXAS_PATH": os.environ.get("CUTE_DSL_PTXAS_PATH", ""), "tvm_ffi": tvm_ffi.__version__}


@functools.cache
def _toolchain_digest():
    return hashlib.sha256(json.dumps(toolchain(), sort_keys=True).encode()).hexdigest()


# ------------------------------------------------------------------------------------------------- the stack's options
STACK = {"route": "c", "divmod": "legacy"}
"""Default compile options for CuTe DSL builds: route ``"c"`` selects the classic pipeline
(``DisableCuteExtCompile``) and ``"legacy"`` selects legacy integer divmod semantics."""


_ROUTES = ("c", "b")
"""The compiler routes a kernel may declare (`cached(route=...)`): "c", classic, and "b", the extension compiler."""
_FRONTENDS = ("classic", "next")
"""The DSL frontends a kernel may declare (`cached(frontend=...)`): "classic" (plain `@cute.kernel` / `@cute.jit`), and
"next" (PyIR `cute.FrontendNext`)."""
_FRONTEND = "classic"   # default frontend


class StackOptionsError(RuntimeError):
    """A compile would not carry the stack's options (`STACK`)."""


def _effective_stack(route=None, frontend=None):
    """Effective compile options for a kernel's declared route and frontend."""
    route = STACK["route"] if route is None else route
    frontend = _FRONTEND if frontend is None else frontend
    if route not in _ROUTES:
        raise ValueError(f"sleek.kernels: unknown compiler route {route!r} (one of {', '.join(_ROUTES)})")
    if frontend not in _FRONTENDS:
        raise ValueError(f"sleek.kernels: unknown frontend {frontend!r} (one of {', '.join(_FRONTENDS)})")
    eff = dict(STACK)
    if route != STACK["route"]:
        eff["route"] = route
    if frontend != _FRONTEND:
        eff["frontend"] = frontend
    return eff


class _Build:
    """One build of a cached function, in progress on this thread: its declared route and frontend (what `compile` uses), and
    the compiles made through `compile` since it began (how many, and each one's object with the PTX it kept)."""
    __slots__ = ("route", "frontend", "n", "compiled")

    def __init__(self, route, frontend):
        self.route, self.frontend, self.n, self.compiled = route, frontend, 0, []     # compiled: (object, its PTX)


_BUILD = threading.local()             # .ctx: this thread's build in progress (a _Build), or None


def _refuse_environment():
    """Refuse ``CUTE_DSL_COMPILER_OPT`` overrides that alter divmod semantics behind ``STACK``."""
    from cutlass.cutlass_dsl import CuTeDSL
    for where, v in (("CUTE_DSL_COMPILER_OPT", os.environ.get("CUTE_DSL_COMPILER_OPT", "")),
                     ("the DSL's compiler_opt setting", CuTeDSL._get_dsl().envar.compiler_opt or "")):
        if "divmod" in v.lower():
            raise StackOptionsError(f"{where} = {v!r} sets the divmod semantics, which would override the stack's "
                                    f"({STACK['divmod']!r}) on every compile: unset it")


def _arch_pair(a):
    """(major, minor) of an arch name such as 'sm_120a', 'sm120' or '120'; None if it is not one."""
    m = re.fullmatch(r"(?:sm_?)?(\d+)(\d)[af]?", a.strip(), re.IGNORECASE)
    return (int(m.group(1)), int(m.group(2))) if m else None


def compile(fn, *args, options=None, **kwargs):
    """`cute.compile(fn, *args, options=..., **kwargs)` with the stack's options (`STACK`). The divmod semantics go into the
    options string beside the call's own: an options string replaces a compile's option objects (measured: given both, the
    objects' divmod and keep options are dropped), except the route, which has no string flag and goes as an object. Inside a
    build of a cached function, the route and frontend are the ones it declares (`cached(route=, frontend=)`, the store; the
    frontend "next" goes as `cute.FrontendNext`); elsewhere, the stack's. Every compile keeps its PTX (`--keep-ptx`, into a
    directory of its own), which a build hands to the store with its object; files the user asked to keep (CUTE_DSL_KEEP, or
    --keep-ptx / --keep-cubin / --keep-sass) still reach the user's directory (--dump-dir, else CUTE_DSL_DUMP_DIR's)."""
    from . import CaptureError, _capture
    if _capture.depth > 0:
        raise CaptureError("sleek.kernels.compile: cannot compile a kernel during CUDA Graph capture; warm up eagerly before capture")
    import cutlass.cute as cute
    _refuse_environment()
    own = (options or "").strip()
    if "divmod" in own.lower() or "ext-compile" in own.lower():
        raise StackOptionsError(f"options {own!r} name a stack option: the stack sets them ({STACK})")
    own, user_dir = _take_dump_dir(own)
    flags = own.split()
    own = " ".join(f for f in flags if f != "--keep-ptx")     # every compile here keeps the PTX
    wanted = _kept_wanted(flags)
    ctx = getattr(_BUILD, "ctx", None)
    route, frontend = (ctx.route, ctx.frontend) if ctx is not None else (STACK["route"], _FRONTEND)
    objs = ({"c": cute.DisableCuteExtCompile, "b": cute.EnableCuteExtCompile}[route],) \
        + ((cute.FrontendNext,) if frontend == "next" else ())
    if ctx is not None:
        ctx.n += 1
    # the PTX, kept by this one compile into a directory of its own (the DSL names a kept file after the launcher, not the build:
    # concurrent compiles must not share one), read before the directory goes; the PTX only if a file was kept (else the DSL's
    # text is a placeholder). Byte-neutral for the object. The option's directory takes every PTX, CUBIN and SASS dump of the compile, so the files the user asked
    # for (the DSL's keep settings or --keep-* options) are handed to theirs: their --dump-dir, else the DSL's dump directory.
    with tempfile.TemporaryDirectory(prefix="sleek-kernels-ptx-") as d:
        out = cute.compile[objs](fn, *args, options=f"{own} --divmod-semantics={STACK['divmod']} --keep-ptx --dump-dir={d}".strip(),
                                 **kwargs)
        kept = sorted(os.listdir(d))
        ptx = out.__ptx__ if any(n.endswith(".ptx") for n in kept) else None
        if not _is_ptx(ptx):
            ptx = None
        if wanted:
            _hand_over(d, kept, user_dir, wanted)
    if ctx is not None:
        ctx.compiled.append((out, ptx))
    if ptx is not None and os.environ.get(PTX_LOG):
        f = sys._getframe(1)
        test = os.environ.get("PYTEST_CURRENT_TEST", "")
        log_ptx(os.environ[PTX_LOG], ptx, {"compile": f"{f.f_globals.get('__name__')}:{f.f_code.co_qualname}",
                                           "cached": ctx is not None, "test": test.rsplit(" (", 1)[0] if test else None})
    return out


PTX_LOG = "SLEEK_KERNELS_PTX_LOG"


def log_ptx(out, ptx, source, extra=None):
    """Write `ptx` (a PTX module's text) to `out/<sha256[:32]>.ptx` (once) and append {"ptx": that name, "source": `source`,
    **extra} to `out/log.jsonl`: the harvest format `python -m sleek.dsl registered record` reads. One `write` per
    line on a file opened for appending, so concurrent processes do not interleave lines."""
    dest = Path(out)
    dest.mkdir(parents=True, exist_ok=True)
    name = hashlib.sha256(ptx.encode()).hexdigest()[:32]
    p = dest / f"{name}.ptx"
    if not p.exists():
        tmp = dest / f".{name}.{os.getpid()}.{threading.get_ident()}.tmp"
        tmp.write_text(ptx)
        os.replace(tmp, p)
    line = json.dumps({"ptx": name, "source": source, **(extra or {})}, sort_keys=True) + "\n"
    fd = os.open(dest / "log.jsonl", os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        os.write(fd, line.encode())
    finally:
        os.close(fd)
    return name


def ptx_of_calls(call_list, out, workers=None, preload=()):
    """build the calls the store lacks (`precompile`), then write each call's stored PTX to `out` (`log_ptx`), its
    source {"call": the call in canonical form} and its store entry's key, object and PTX hashes. A call whose entry has no PTX
    (stored previously) is listed, not rebuilt: `python -m sleek.kernels fingerprint` gives it one."""
    built = precompile(call_list, workers=workers, preload=preload)
    st, written, missing = store(), [], []
    for ref, args, kwargs in call_list:
        key = _key_for(_resolve(ref), args, kwargs)[0]
        e, p = st.entry(key), st.ptx(key)
        if e is None or not p.exists():
            missing.append({"ref": ref, "key": key, "why": "no entry" if e is None else "no PTX"})
            continue
        written.append(log_ptx(out, p.read_text(), {"call": _call_record(ref, args, kwargs)},
                               {"key": key, "object_sha256": e.get("object_sha256"), "ptx_sha256": e.get("ptx_sha256")}))
    return {"calls": len(call_list), "written": len(written), "missing": missing, "precompile": built}


_DUMP_DIR = re.compile(r"(?:^|\s)--dump-dir(?:=|\s+)(\S+)")


def _take_dump_dir(own):
    """(the options without --dump-dir, the directory it named or None)."""
    found = _DUMP_DIR.findall(own)
    if len(found) > 1:
        raise StackOptionsError(f"options {own!r} name --dump-dir {len(found)} times")
    return _DUMP_DIR.sub(" ", own).strip(), (found[0] if found else None)


def _kept_wanted(flags):
    """The kinds of file the user asked a compile to keep: the DSL's keep settings (CUTE_DSL_KEEP) and the call's --keep-* options."""
    from cutlass.cutlass_dsl import CuTeDSL
    env = CuTeDSL._get_dsl().envar
    return {k for k in ("ptx", "cubin", "sass") if getattr(env, f"keep_{k}") or f"--keep-{k}" in flags}


def _hand_over(d, names, user_dir, wanted):
    """Copy the files a compile kept in its own directory `d` to the user's dump directory (`user_dir`, else the DSL's), each
    written to a temporary name and renamed: the PTX only if the user asked for it (this compile keeps it anyway), every other
    kept file. A directory that cannot be written raises."""
    from cutlass.cutlass_dsl import CuTeDSL
    dest = Path(user_dir or CuTeDSL._get_dsl().envar.dump_dir or os.getcwd())
    dest.mkdir(parents=True, exist_ok=True)
    for n in names:
        if n.endswith(".ptx") and "ptx" not in wanted:
            continue
        tmp = dest / f".{n}.tmp.{os.getpid()}.{threading.get_ident()}"
        shutil.copyfile(os.path.join(d, n), tmp)
        os.replace(tmp, dest / n)


def _build(ref, fn, args, kwargs, route=None, frontend=None):
    """One build of cached function `ref`: `fn(*args, **kwargs)`, its compiles on the route and frontend it declares (the stack's
    when None). A build that returns a compiled kernel (an object the store can export: `export_to_c`) must have compiled through
    `compile` (a compile function calling `cute.compile` itself would lose the stack's options). What compiles nothing (a test's
    stand-in) is not checked. A nested build's compiles count for the outer one; each build compiles on its own declaration.
    Returns (the result, the PTX that the compile which made it kept, or None)."""
    prev = getattr(_BUILD, "ctx", None)
    ctx = _BUILD.ctx = _Build(STACK["route"] if route is None else route, _FRONTEND if frontend is None else frontend)
    try:
        out = fn(*args, **kwargs)
    finally:
        _BUILD.ctx = prev
        if prev is not None:
            prev.n += ctx.n
            prev.compiled += ctx.compiled
    n = ctx.n
    if n == 0 and hasattr(out, "export_to_c"):
        raise StackOptionsError(f"{ref} built without sleek.kernels.compile (it calls cute.compile itself?): the stack's "
                                f"options ({STACK}) would be missing")
    return out, next((p for o, p in ctx.compiled if o is out), None)


# ------------------------------------------------------------------------------------------------- closures
_DYNAMIC = {"import_module", "__import__", "exec", "eval"}


@functools.cache
def _file_digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@functools.cache
def _project_root(project):
    spec = importlib.util.find_spec(project)
    if spec is None or not spec.submodule_search_locations:
        return None
    return Path(next(iter(spec.submodule_search_locations))).resolve()


@functools.cache
def _module_file(name):
    """(path, is_package) of module `name`, or None, found without importing anything: `importlib.util.find_spec`
    on a dotted name imports its parents, and a closure scan asks about `pkg.mod.name` for every `from pkg.mod import name`,
    which imported `pkg.mod` itself (a kernel module, with the DSL) while a by-name lookup only meant to hash its source. The
    top-level name goes through `find_spec` (no import for a top-level name; editable installs' finders still apply), each
    further part through the parent's search locations; a parent that is a plain module has no submodules."""
    import importlib.machinery
    parts = name.split(".")
    try:
        spec = importlib.util.find_spec(parts[0])
        for i in range(1, len(parts)):
            if spec is None or not spec.submodule_search_locations:
                return None
            locs = (
                [os.path.dirname(spec.origin)]
                if spec.origin and spec.origin.endswith(".py")
                else list(spec.submodule_search_locations)
            )
            spec = importlib.machinery.PathFinder.find_spec(".".join(parts[:i + 1]), locs)
    except (ImportError, ValueError, KeyError):
        return None
    if spec is None or not spec.origin or not spec.origin.endswith(".py"):
        return None
    return spec.origin, bool(spec.submodule_search_locations)


@functools.cache
def _scan(path, modname, is_pkg):
    """(imported absolute module names, uses a dynamic import) of one source file."""
    tree = ast.parse(Path(path).read_bytes())
    pkg = modname if is_pkg else modname.rpartition(".")[0]
    names, dynamic = set(), False
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                parts = a.name.split(".")
                names.update(".".join(parts[:i]) for i in range(1, len(parts) + 1))
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = pkg.split(".")
                base = base[:len(base) - node.level + 1] if node.level > 1 else base
                mod = ".".join(base + ([node.module] if node.module else []))
            else:
                mod = node.module or ""
            parts = mod.split(".")
            names.update(".".join(parts[:i]) for i in range(1, len(parts) + 1))
            names.update(f"{mod}.{a.name}" for a in node.names if a.name != "*")
        elif isinstance(node, ast.Call):
            f = node.func
            n = f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else None
            if n in _DYNAMIC:
                dynamic = True
    return frozenset(names), dynamic


@functools.cache
def _data_files(root):
    return tuple(sorted(p for p in root.rglob("*") if p.is_file() and p.suffix not in (".py", ".pyc")
                        and "__pycache__" not in p.parts))


def closure_files(modname):
    """(files, modules, project, has_external): the files a module's closure holds (its project modules reached by import,
    and the project's data files a closure module names), as `closure` hashes them."""
    project = modname.split(".")[0]
    root = _project_root(project)
    seen, todo, dynamic = {}, [modname], False
    while todo:
        name = todo.pop()
        if name in seen:
            continue
        mf = _module_file(name)
        if mf is None:
            seen[name] = None
            continue
        path, is_pkg = mf
        seen[name] = path
        imported, dyn = _scan(path, name, is_pkg)
        dynamic |= dyn
        for n in imported:
            if n == project or n.startswith(project + "."):
                todo.append(n)
        parent = name.rpartition(".")[0]
        if parent:
            todo.append(parent)
    files = {p for p in seen.values() if p}
    if dynamic and root is not None:
        files |= {str(p) for p in root.rglob("*.py") if "__pycache__" not in p.parts}
    if root is not None:
        # a data file under the project is in the closure when any closure module names it or a directory it is in
        # (a string or an identifier holding that name): a module that reads a file must spell part of its path
        text = b"".join(Path(p).read_bytes() for p in sorted(files))
        for d in _data_files(root):
            names = [d.name] + [q.name for q in d.relative_to(root).parents if q.name]
            if dynamic or any(n.encode() in text for n in names):
                files.add(str(d))
    return files, tuple(m for m, p in seen.items() if p), project, False


@functools.cache
def closure(modname):
    """(digest, modules, project) of a module's closure: the project modules it reaches by import, hashed."""
    files, modules, project, _ = closure_files(modname)
    root = _project_root(project)
    rel = sorted((os.path.relpath(p, root.parent) if root else p, _file_digest(p)) for p in files)
    h = hashlib.sha256(json.dumps(rel).encode())
    return h.hexdigest(), modules, project


# ------------------------------------------------------------------------------------------------- canonical form
def _ref(obj):
    return f"{obj.__module__}:{obj.__qualname__}"


def _canon(x, extra):
    if x is None or isinstance(x, (bool, str)):
        return x
    if isinstance(x, int) and not isinstance(x, enum.Enum):
        return {"i": str(x)} if abs(x) >= 1 << 53 else x
    if isinstance(x, float):
        return {"f": x.hex()}
    if isinstance(x, bytes):
        return {"b": x.hex()}
    if isinstance(x, enum.Enum):
        return {"enum": _ref(type(x)), "v": _canon(x.value, extra)}
    if isinstance(x, tuple) and hasattr(x, "_fields"):       # NamedTuple
        extra.add(type(x).__module__)
        return {"nt": _ref(type(x)), "f": [_canon(getattr(x, f), extra) for f in x._fields]}
    if isinstance(x, tuple):
        return {"t": [_canon(v, extra) for v in x]}
    if isinstance(x, list):
        return {"l": [_canon(v, extra) for v in x]}
    if isinstance(x, (set, frozenset)):
        return {"s": sorted((_canon(v, extra) for v in x), key=lambda v: json.dumps(v, sort_keys=True))}
    if isinstance(x, dict):
        items = [[_canon(k, extra), _canon(v, extra)] for k, v in x.items()]
        return {"d": sorted(items, key=lambda kv: json.dumps(kv[0], sort_keys=True))}
    t = type(x)
    if t.__module__ == "sleek._dtype" and t.__name__ in ("dtype", "device"):
        return {t.__name__: str(x) if t.__name__ == "device" else x.name}
    if dataclasses.is_dataclass(x) and not isinstance(x, type) and t.__dataclass_params__.frozen:
        extra.add(t.__module__)
        return {"dc": _ref(t), "f": {f.name: _canon(getattr(x, f.name), extra) for f in dataclasses.fields(x)}}
    if isinstance(x, type) or inspect.isfunction(x) or inspect.isbuiltin(x):
        if "<" in x.__qualname__:       # a lambda or a local: not identified by its name
            raise TypeError(f"sleek.kernels: {x.__qualname__} in {x.__module__} has no stable identity; pass a "
                            "module-level function or class")
        extra.add(x.__module__)
        return {"ref": _ref(x)}
    raise TypeError(f"sleek.kernels: an argument of type {t.__module__}.{t.__qualname__} has no canonical form "
                    f"({x!r:.60}); pass plain values, tuples, enums, dtypes, frozen dataclasses or classes")


def _call_record(ref, args, kwargs):
    """A store entry's call, for `verify`, `gc` and rebuilds: canonical (JSON), never a pickle."""
    return {"ref": ref, "args": to_canon(tuple(args)), "kwargs": to_canon(dict(kwargs))}


def _entry_call(e):
    """(ref, args, kwargs) of a store entry. An entry whose call is a pickle (written previously) is refused, not loaded."""
    c = e.get("call")
    if not isinstance(c, dict) or set(c) != {"ref", "args", "kwargs"}:
        raise ValueError(f"store entry {e.get('key', '?')[:16]} ({e.get('name')}): its call is not in canonical form (an entry "
                         "written previously keeps a pickle, which this Sleek does not load): drop it with `python -m "
                         "sleek.kernels gc` and build it again")
    return c["ref"], tuple(from_canon(c["args"])), dict(from_canon(c["kwargs"]))


def _read_call_set(path):
    """A call set for `precompile`: a JSON list of calls, each {"ref", "args", "kwargs"} in canonical form (`to_canon`), as a
    store entry keeps its call. A pickle is refused."""
    with open(path, "rb") as f:
        raw = f.read()
    try:
        calls = json.loads(raw)
    except (UnicodeDecodeError, ValueError):
        raise ValueError(f"{path}: not a JSON call set (a list of {{\"ref\", \"args\", \"kwargs\"}} in canonical form); "
                         "pickled call sets are no longer read") from None
    if not isinstance(calls, list):
        raise ValueError(f"{path}: a call set is a JSON list")
    return [_entry_call({"call": c, "key": f"{path}[{i}]", "name": c.get("ref") if isinstance(c, dict) else None})
            for i, c in enumerate(calls)]


def to_canon(x):
    """A value in the service's canonical form (what keys are made of: JSON-able, `from_canon` reverses it). Raises for a value
    without one, as a key would."""
    return _canon(x, set())


def from_canon(c):
    """The value a canonical form (`to_canon`) stands for. Raises for a form it does not know."""
    if c is None or isinstance(c, (bool, str, int, float)):
        return c
    if isinstance(c, dict) and len(c) == 1:
        (k, v), = c.items()
        if k == "i":
            return int(v)
        if k == "f":
            return float.fromhex(v)
        if k == "b":
            return bytes.fromhex(v)
        if k == "t":
            return tuple(from_canon(x) for x in v)
        if k == "l":
            return [from_canon(x) for x in v]
        if k == "s":
            return frozenset(from_canon(x) for x in v)
        if k == "d":
            return {from_canon(a): from_canon(b) for a, b in v}
        if k == "ref":
            return _resolve(v)
        if k == "dtype":
            import sleek
            return getattr(sleek, v)
        if k == "device":
            import sleek
            return sleek.device(v)
    if isinstance(c, dict) and set(c) == {"enum", "v"}:
        return _resolve(c["enum"])(from_canon(c["v"]))
    if isinstance(c, dict) and set(c) == {"nt", "f"}:
        return _resolve(c["nt"])(*(from_canon(x) for x in c["f"]))
    if isinstance(c, dict) and set(c) == {"dc", "f"}:
        return _resolve(c["dc"])(**{k: from_canon(v) for k, v in c["f"].items()})
    raise ValueError(f"sleek.kernels.from_canon: not a canonical form: {c!r:.120}")


def key_of(fn, args, kwargs, options=None, *, route=None, frontend=None, plan=None):
    """(key, meta) of a call of compile function `fn` (the undecorated function), built on `route` and `frontend` (the stack's
    when None). A route or frontend other than the stack's enters the key and the index's `stack` (`_effective_stack`); the
    stack's own leave the key as it was previously. `plan` is the plan slot: an opaque text beside the
    arguments, canonical as its producer makes it, hashed as given; when set it enters the key and the meta (`plan`), and None
    leaves both as they were. Nothing fills it yet."""
    if plan is not None and not isinstance(plan, str):
        raise TypeError(f"sleek.kernels: a plan is a str (its producer's canonical text), not {type(plan).__name__}")
    stack = _effective_stack(route, frontend)
    sig = inspect.signature(fn)
    bound = sig.bind(*args, **kwargs)
    bound.apply_defaults()
    extra = set()
    canon = {n: _canon(v, extra) for n, v in bound.arguments.items()}
    digest, modules, project = closure(fn.__module__)
    extra_digests = {}
    for m in sorted(extra - {fn.__module__}):
        if m.split(".")[0] == project:
            extra_digests[m] = closure(m)[0]
    body = {"fn": _ref(fn), "args": canon, "closure": digest, "extra": extra_digests,
            "toolchain": _toolchain_digest(), "options": options, "stack": stack}
    if plan is not None:
        body["plan"] = plan
    key = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
    meta = {"name": _ref(fn), "args": canon, "closure": digest, "closure_modules": list(modules),
            "extra": extra_digests, "toolchain": toolchain(), "options": options, "stack": dict(stack)}
    if plan is not None:
        meta["plan"] = plan
    return key, meta


def _declaration(w):
    """(compile function, options, route, frontend) of a cached function: from its `cached` wrapper `w`, or from the `cached`
    wrapper that `w` wraps (`w.service`), whose compile function `w`'s own must be. Raises for
    anything else: a key made without the declaration would call a kernel on another route stale, or worse."""
    for o in (w, getattr(w, "service", None)):
        if o is not None and hasattr(o, "compile_function") and hasattr(o, "route") and hasattr(o, "frontend"):
            own = getattr(w, "compile_function", o.compile_function)
            if own is not o.compile_function:
                raise TypeError(f"sleek.kernels: {w!r} names compile function {own!r} but wraps a cached {o.compile_function!r}")
            return o.compile_function, o.options, o.route, o.frontend
    raise TypeError(f"sleek.kernels: {w!r} is not a cached compile function (sleek.kernels.cached) nor wraps one as `.service`")


def _key_for(w, args, kwargs):
    """(key, meta) of a call of cached function `w`, with what it declares (`_declaration`): the one way the tools (precompile,
    verify, gc, moved, audit) key a stored call."""
    fn, options, route, frontend = _declaration(w)
    return key_of(fn, args, kwargs, options, route=route, frontend=frontend)


# ------------------------------------------------------------------------------------------------- the decorator
def cached(fn=None, *, options=None, route=None, frontend=None):
    """Decorator for a compile function: memory, then disk, then compile. `options` (any canonical value) names
    the compile options the function uses, so they are part of the key. `route` ("c" or "b") and `frontend` ("classic" or
    "next") declare the compiler route and the DSL frontend of the function's compiles when they are not the stack's ("c",
    "classic"; the store): `sleek.kernels.compile` takes them inside its builds, and they are part of its keys."""
    if fn is None:
        return functools.partial(cached, options=options, route=route, frontend=frontend)
    _effective_stack(route, frontend)                 # an unknown route or frontend fails at the declaration
    route = STACK["route"] if route is None else route
    frontend = _FRONTEND if frontend is None else frontend
    memory, building = {}, {}
    ref = _ref(fn)

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            h = (args, tuple(sorted(kwargs.items())))
            hit = memory.get(h)
        except TypeError:        # unhashable arguments: the canonical key is the memory key
            h, hit = None, None
        if hit is not None:
            return hit
        _record_call(ref, args, kwargs, h)
        key, meta = key_of(fn, args, kwargs, options, route=route, frontend=frontend)
        with _lock:
            ev = building.get(key)
            if ev is None:
                building[key] = ev = threading.Event()
                owner = True
            else:
                owner = False
        if not owner:             # another thread builds this key: wait, then take its result (or retry)
            ev.wait()
            obj = wrapper.by_key.get(key)
            return obj if obj is not None else wrapper(*args, **kwargs)
        try:
            obj = _load_or_build(fn, key, meta, args, kwargs, ref, route, frontend)
            if isinstance(obj, _Stub):
                return obj
            _byname_note(ref, args, kwargs, key)
            wrapper.by_key[key] = obj
            if h is not None:
                memory[h] = obj
            return obj
        finally:
            ev.set()
            with _lock:
                building.pop(key, None)

    local = {}

    def in_process(*args, **kwargs):
        """Compile in this process only, without the store (assembly captures, debugging): memory-cached, and the
        call is still recorded (`calls()`)."""
        h = (args, tuple(sorted(kwargs.items())))
        hit = local.get(h)
        if hit is None:
            _record_call(ref, args, kwargs, h)
            hit = local[h] = _build(ref, fn, args, kwargs, route, frontend)[0]
        return hit

    wrapper.in_process = in_process
    wrapper.memory = memory
    wrapper.by_key = {}
    wrapper.compile_function = fn
    wrapper.options = options
    wrapper.route = route
    wrapper.frontend = frontend
    wrapper.key = lambda *a, **k: key_of(fn, a, k, options, route=route, frontend=frontend)[0]
    return wrapper


STATS = {"hits_disk": 0, "hits_byname": 0, "compiles": 0, "load_s": 0.0, "compile_s": 0.0}
_dry = None      # a list while dry_run() is active: the calls that would have compiled


class _Stub:
    """What a compile function returns during `dry_run()`: a kernel that launches nothing."""
    __slots__ = ("ref",)

    def __init__(self, ref):
        self.ref = ref

    def __call__(self, *args, **kwargs):
        return None


@contextlib.contextmanager
def dry_run():
    """Run code to learn which kernels it would compile, without compiling them: inside the block, a call whose
    kernel is in neither memory nor the store records itself and returns a stub that launches nothing (stored
    kernels load and run as usual). Yields the list of recorded (ref, args, kwargs) calls, for `precompile`.
    The code's results are meaningless; only its compile calls are."""
    global _dry
    prev, _dry = _dry, []
    try:
        yield _dry
    finally:
        _dry = prev


def _load_or_build(fn, key, meta, args, kwargs, ref, route, frontend):
    st = store()
    t = time.perf_counter()
    obj = st.load(key)
    _USED.setdefault(key, None)
    if obj is not None:
        STATS["hits_disk"] += 1
        STATS["load_s"] += time.perf_counter() - t
        return obj
    if _dry is not None:
        _dry.append((ref, args, dict(kwargs)))
        return _Stub(ref)
    with st.lock(key):
        obj = st.load(key)                 # another process may have built it meanwhile
        if obj is not None:
            STATS["hits_disk"] += 1
            return obj
        t = time.perf_counter()
        compiled, ptx = _build(ref, fn, args, kwargs, route, frontend)
        dt = time.perf_counter() - t
        STATS["compiles"] += 1
        STATS["compile_s"] += dt
        st.save(key, compiled, dict(meta, build_s=round(dt, 3), call=_call_record(ref, args, kwargs)), ptx)
        return compiled


# ------------------------------------------------------------------------------------------------- references by name (M5)
def _byname_key(ref, args, kwargs):
    """A by-name lookup key for a call, computed without importing the compile function's module: the reference,
    the arguments as given (canonical; no signature: defaults and the decorator's options are in the module's source), the
    closure digests of its module and of the modules the arguments name, the toolchain, the stack. Whatever changes the call's
    store key changes this key too; two spellings of one call (a default given or not) may map to the same store key."""
    extra = set()
    canon = {"args": [_canon(v, extra) for v in args], "kwargs": {k: _canon(v, extra) for k, v in sorted(kwargs.items())}}
    module = ref.split(":")[0]
    digest, _, project = closure(module)
    ex = {m: closure(m)[0] for m in sorted(extra - {module}) if m.split(".")[0] == project}
    body = {"ref": ref, "call": canon, "closure": digest, "extra": ex, "toolchain": _toolchain_digest(), "stack": STACK,
            "format": FORMAT}
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


def _byname_note(ref, args, kwargs, key):
    """Record a call's store key under its by-name key (`byname/`), once."""
    try:
        p = store().root / "byname" / (_byname_key(ref, args, kwargs) + ".json")
        if p.exists():
            return
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(f".json.tmp.{os.getpid()}.{threading.get_ident()}")
        tmp.write_text(json.dumps({"ref": ref, "key": key}))
        _fsync_replace(tmp, p)
    except (OSError, TypeError, ValueError):
        pass


class KernelRef:
    """A compile function by name ("package.module:function"), for host code that should not import kernel modules: a call is looked up by name (`_byname_key`, read without importing the module) and loaded from the store through
    TVM-FFI; only a miss imports the module and calls its compile function (which compiles and stores, and records the name).
    Calls are recorded as the compile function's own (`calls()`, for manifests)."""

    def __init__(self, name):
        self.name = name
        self.memory = {}

    def __repr__(self):
        return f"sleek.kernels.ref({self.name!r})"

    def __call__(self, *args, **kwargs):
        try:
            h = (args, tuple(sorted(kwargs.items())))
            hit = self.memory.get(h)
        except TypeError:
            h, hit = None, None
        if hit is not None:
            return hit
        _record_call(self.name, args, kwargs, h)
        obj = None
        if _dry is None:
            t = time.perf_counter()
            try:
                rec = json.loads((store().root / "byname" / (_byname_key(self.name, args, kwargs) + ".json")).read_text())
                obj = store().load(rec["key"])
                if obj is not None:
                    _USED.setdefault(rec["key"], None)
            except (OSError, ValueError, KeyError):
                obj = None
            if obj is not None:
                STATS["hits_byname"] += 1
                STATS["load_s"] += time.perf_counter() - t
        if obj is None:
            obj = _resolve(self.name)(*args, **kwargs)
        if h is not None and not isinstance(obj, _Stub):
            self.memory[h] = obj
        return obj


_REFS = {}


def ref(name):
    """The `KernelRef` of a compile function ("package.module:function"), one per name."""
    with _lock:
        r = _REFS.get(name)
        if r is None:
            r = _REFS[name] = KernelRef(name)
        return r


def _record_call(ref, args, kwargs, h):
    """Note a compile call for `calls()` (manifests), once: by its arguments `h` (args, sorted kwargs items), or, when they are not
    hashable (None: a list, a dict, a set, legal in the canonical form), by their canonical form."""
    if h is not None:
        _CALLS.setdefault((ref, h[0], h[1]), (ref, h[0], h[1]))
    else:
        canon = json.dumps([to_canon(tuple(args)), to_canon(dict(kwargs))], sort_keys=True)
        _CALLS.setdefault((ref, canon), (ref, tuple(args), tuple(sorted(kwargs.items()))))


def calls():
    """This process's compile calls, in first-call order: [(ref, args, kwargs)]."""
    return [(ref, a, dict(k)) for ref, a, k in _CALLS.values()]



try:
    from ._kernel_audit import (
        AUDIT_ENV_ALLOW,
        _AUDIT_CHILD,
        _EXPERIMENTAL_REASON,
        _audit_build,
        _dsl_env,
        _keyed_env,
        audit,
        audit_classify,
    )
except ImportError:
    pass

try:
    from ._kernel_precompile import (
        MAX_WORKERS_OUTSIDE_CPU_HOLD,
        _SERVERS,
        _call_identity,
        _normalized_ptx,
        _precompile_log,
        _read_frame,
        _resolve,
        _server,
        _server_init,
        _server_main,
        _stop_servers,
        _stored_ptx,
        _verify,
        _worker_build,
        _write_frame,
        fingerprint,
        main,
        moved,
        precompile,
        ptx_report,
        runlog_trees,
        worker_limit,
    )
except ImportError:
    pass

if __name__ == "__main__":
    # Short-lived CLI invocation: flush and exit cleanly without slow teardown hooks.
    _main = globals().get("main")
    if not callable(_main):
        sys.stderr.write(
            "sleek.kernels CLI is unavailable in release wheels "
            "(development-only `sleek._kernel_precompile` is excluded).\n"
            "Use `sleek build`, `sleek cache`, or `sleek audit` instead, "
            "or run from a development source checkout.\n"
        )
        sys.stderr.flush()
        os._exit(2)
    try:
        rc = _main()
    except SystemExit as e:
        rc = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(rc or 0)
