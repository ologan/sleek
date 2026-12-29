# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Compile and export an emitted module on the CPU (no GPU needed), keeping its PTX.

The DSL reads its dump settings (CUTE_DSL_KEEP, CUTE_DSL_DUMP_DIR) once, when ``cutlass`` is imported,
so each compile that must keep its PTX runs in a fresh process: ``python -m sleek.dsl._device.compile
CATALOG NAME OUT [--control]`` (the baseline tool runs several in parallel).  ``build()`` is the
in-process form for one program in a process that has not imported ``cutlass`` yet.

Outputs in OUT (``build/`` by default):
  <name>.py                 the emitted module
  <name>.o, <name>.h        the exported object and its C header (``export_to_c``)
  <name>.ptx/*.ptx          the kernel's PTX
  <name>.meta.json          what the compile knew: plan hash, launch entries, extents, seconds
  <name>.manifest.json      the manifest (docs/MANIFEST.md), written by ``manifest.write``
  <name>.ctl.ptx/*.ptx      ``--control``: the same program with recipe.release_fence = False (PTX only;
                            the fence lint must fail it)
"""
import ast
import base64
import contextlib
import glob
import hashlib
import json
import operator
import os
import pickle
import re
import secrets
import shutil
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any


_TOOLCHAIN_LOCK = threading.Lock()
_CUTLASS_VER_CACHE: dict[tuple[str, ...], str] = {}
_TC_SIG_CACHE: dict[tuple[Any, ...], str] = {}
_CUBIN_CACHE_SCHEMA = 2
_CUTLASS_SUBSTR_RE = re.compile(r"cutlass", re.IGNORECASE)
_PTX_ENTRY_RE = re.compile(r"^\s*(?:\.visible\s+)?\.entry\s+([A-Za-z0-9_.$]+)", re.MULTILINE)


def clear_toolchain_cache() -> None:
    """Clear process-local toolchain version/signature caches (including ``ptx.py``)."""
    from ...ptx import clear_ptxas_version_cache

    with _TOOLCHAIN_LOCK:
        _CUTLASS_VER_CACHE.clear()
        _TC_SIG_CACHE.clear()
    clear_ptxas_version_cache()


def _cutlass_dsl_version() -> str:
    sp_key = tuple(sys.path)
    with _TOOLCHAIN_LOCK:
        cached = _CUTLASS_VER_CACHE.get(sp_key)
        if cached is not None:
            return cached
    import importlib.metadata

    ver = "unknown"
    for pkg in ("nvidia-cutlass-dsl", "nvidia_cutlass_dsl", "cutlass"):
        try:
            ver = importlib.metadata.version(pkg)
            break
        except importlib.metadata.PackageNotFoundError:
            continue
    with _TOOLCHAIN_LOCK:
        _CUTLASS_VER_CACHE[sp_key] = ver
    return ver


def _ptxas_stat_key(path: str | None) -> tuple[str, int, int] | None:
    if not path:
        return None
    try:
        st = os.stat(path)
        return (os.path.realpath(path), int(st.st_mtime_ns), int(st.st_size))
    except OSError:
        return None


def _ptxas_version_output() -> str:
    from ...ptx import parse_ptxas_version

    info = parse_ptxas_version()
    return str(info["raw"]) if info["found"] and info["raw"] else "unknown"


def _active_acf_provenance() -> tuple[str | None, str]:
    """Return ``(abs_path, sha256[:12])`` when ``SLEEK_PTXAS_ACF`` is configured (fails loud if missing)."""
    from ...ptx import resolve_acf_provenance

    path, full_sha = resolve_acf_provenance()
    return path, full_sha[:12]


def sanitize_kernel_symbol(name: str) -> str:
    """Strip any case-insensitive ``"cutlass"`` substring from a kernel symbol name (NVIDIA/cutlass#3389).

    ``ptxas -O3`` applies legacy register/scheduling heuristics to ``.entry`` names containing
    ``"cutlass"``, which can trigger unexpected local-memory spilling. Replacing ``cutlass`` with
    ``slk`` guarantees emitted PTX entry symbols never trip that heuristic.
    """
    s = str(name)
    if not _CUTLASS_SUBSTR_RE.search(s):
        return s
    return _CUTLASS_SUBSTR_RE.sub("slk", s)


def sanitize_cute_callable(fn: Any, *, prefix: str = "") -> Any:
    """Sanitize a ``@cute.jit`` / ``@cute.kernel`` callable (and nested closures) against ``#3389``.

    Applies ``set_name_prefix(..., remove_cutlass_symbol=True)`` on CuTe DSL 4.9+ callables and
    sanitizes ``__name__`` / ``__qualname__`` whenever ``"cutlass"`` appears case-insensitively.
    """
    seen: set[int] = set()

    def _visit(obj: Any, is_root: bool) -> None:
        if obj is None or id(obj) in seen:
            return
        seen.add(id(obj))
        for attr in ("__name__", "__qualname__"):
            val = getattr(obj, attr, None)
            if isinstance(val, str) and _CUTLASS_SUBSTR_RE.search(val):
                try:
                    setattr(obj, attr, sanitize_kernel_symbol(val))
                except (AttributeError, TypeError):
                    pass
        set_pref = getattr(obj, "set_name_prefix", None)
        if callable(set_pref):
            eff_prefix = sanitize_kernel_symbol(prefix) if (is_root and prefix) else ""
            set_pref(eff_prefix, remove_cutlass_symbol=True)
        wrapped = getattr(obj, "__wrapped__", None)
        if wrapped is not None:
            _visit(wrapped, False)
        closure = getattr(obj, "__closure__", None)
        if closure:
            for cell in closure:
                try:
                    cell_val = cell.cell_contents
                except ValueError:
                    continue
                if callable(cell_val):
                    _visit(cell_val, False)

    _visit(fn, True)
    return fn


@contextlib.contextmanager
def _sanitize_cute_entry_names(cute: Any):
    """Wrap ``cute.kernel`` and ``cute.jit`` during module instantiation so emitted ``.entry`` names never contain ``cutlass``."""
    orig_kernel = getattr(cute, "kernel", None)
    orig_jit = getattr(cute, "jit", None)

    def _wrap_decorator(orig):
        def _wrapped(*dargs, **dkwargs):
            if len(dargs) == 1 and callable(dargs[0]) and not dkwargs:
                sanitize_cute_callable(dargs[0])
                res = orig(dargs[0])
                return sanitize_cute_callable(res)
            dec = orig(*dargs, **dkwargs)
            if not callable(dec):
                return dec

            def _inner(f):
                sanitize_cute_callable(f)
                return sanitize_cute_callable(dec(f))

            return _inner

        return _wrapped

    if callable(orig_kernel):
        cute.kernel = _wrap_decorator(orig_kernel)
    if callable(orig_jit):
        cute.jit = _wrap_decorator(orig_jit)
    try:
        yield
    finally:
        if callable(orig_kernel):
            cute.kernel = orig_kernel
        if callable(orig_jit):
            cute.jit = orig_jit


_MIN_BLOCKS_LOCK = threading.Lock()
_MIN_BLOCKS_TLS = threading.local()
_MIN_BLOCKS_PATCHED: dict[type, list[Any]] = {}


def validate_min_blocks_per_mp(value: Any, *, context: str = "min_blocks_per_mp") -> int | None:
    """Validate optional ``min_blocks_per_mp`` launch bound (``None`` or ``int`` in ``[1, 32]``, rejecting ``bool``)."""
    if value is None:
        return None
    if isinstance(value, bool):
        raise TypeError(f"{context} must be an int in [1, 32] or None, got bool ({value!r})")
    try:
        iv = operator.index(value)
    except TypeError as exc:
        raise TypeError(
            f"{context} must be an int in [1, 32] or None, got {type(value).__name__} ({value!r})"
        ) from exc
    if not (1 <= iv <= 32):
        raise ValueError(f"{context} must be in [1, 32], got {value!r}")
    return int(iv)


@contextlib.contextmanager
def _override_min_blocks_per_mp(min_blocks_per_mp: int | None):
    """Apply ``min_blocks_per_mp`` on CuTe 4.9 ``KernelLauncher.launch`` via a thread-safe, nesting-safe TLS stack."""
    eff_mb = validate_min_blocks_per_mp(min_blocks_per_mp, context="compile.min_blocks_per_mp")
    stack: list[int | None] | None = getattr(_MIN_BLOCKS_TLS, "stack", None)
    if eff_mb is None:
        if not stack:
            yield
            return
        stack.append(None)
        try:
            yield
        finally:
            stack.pop()
        return

    import cutlass.cutlass_dsl as _cutlass_dsl

    launcher_cls = getattr(_cutlass_dsl, "KernelLauncher", None)
    if launcher_cls is None:
        raise RuntimeError(
            f"CuTe DSL KernelLauncher.launch is unavailable; cannot apply min_blocks_per_mp={eff_mb}"
        )

    with _MIN_BLOCKS_LOCK:
        rec = _MIN_BLOCKS_PATCHED.get(launcher_cls)
        if rec is None:
            orig_launch = getattr(launcher_cls, "launch", None)
            if not callable(orig_launch):
                raise RuntimeError(
                    f"CuTe DSL KernelLauncher.launch is unavailable; cannot apply min_blocks_per_mp={eff_mb}"
                )

            def _dispatch_launch(self, *largs, _orig=orig_launch, **lkwargs):
                cur_stack = getattr(_MIN_BLOCKS_TLS, "stack", None)
                if cur_stack:
                    mb = cur_stack[-1]
                    if mb is not None:
                        if len(largs) >= 10:
                            largs = largs[:9] + (mb,) + largs[10:]
                            lkwargs.pop("min_blocks_per_mp", None)
                        else:
                            lkwargs["min_blocks_per_mp"] = mb
                return _orig(self, *largs, **lkwargs)

            _MIN_BLOCKS_PATCHED[launcher_cls] = [orig_launch, 1, _dispatch_launch]
            launcher_cls.launch = _dispatch_launch
        else:
            rec[1] += 1

    if stack is None:
        stack = []
        _MIN_BLOCKS_TLS.stack = stack
    stack.append(eff_mb)
    try:
        yield
    finally:
        stack.pop()
        if not stack:
            with contextlib.suppress(AttributeError):
                delattr(_MIN_BLOCKS_TLS, "stack")
        with _MIN_BLOCKS_LOCK:
            rec = _MIN_BLOCKS_PATCHED.get(launcher_cls)
            if rec is not None:
                rec[1] -= 1
                if rec[1] == 0:
                    launcher_cls.launch = rec[0]
                    _MIN_BLOCKS_PATCHED.pop(launcher_cls, None)


def verify_ptx_entry_names(ptx_paths, *, name: str = "", strict: bool = True) -> list[str]:
    """Verify dumped PTX ``.entry`` symbol names never contain ``"cutlass"`` (NVIDIA/cutlass#3389)."""
    offenders: list[str] = []
    for p in ptx_paths:
        with open(p, encoding="utf-8", errors="replace") as fh:
            txt = fh.read()
        for m in _PTX_ENTRY_RE.finditer(txt):
            sym = m.group(1)
            if _CUTLASS_SUBSTR_RE.search(sym):
                offenders.append(sym)
    if offenders and strict:
        raise RuntimeError(
            f"{name or 'kernel'}: emitted PTX .entry symbol(s) {offenders!r} contain 'cutlass' "
            f"(trips ptxas -O3 spilling heuristic, NVIDIA/cutlass#3389)"
        )
    return offenders


def resolve_compile_arch(target: str | None = None, *, default: str = "sm_120a") -> str:
    """Resolve an explicit non-empty ``CUTE_DSL_ARCH`` value for CPU/cross-compile invocations (#3681)."""
    if target is not None:
        s = str(target).strip()
        if s:
            return s
    for env_key in ("CUTE_DSL_ARCH", "SLEEK_TARGET"):
        val = os.environ.get(env_key, "").strip()
        if val:
            return val
    return str(default)


def divmod_semantics(explicit: str | None = None) -> str | None:
    """Resolve opt-in CuTe DSL 4.9 ``--divmod-semantics`` mode (``'python'``, ``'legacy'``, or ``None``)."""
    raw = explicit if explicit is not None else os.environ.get("SLEEK_CUTE_DIVMOD_SEMANTICS")
    if raw is None:
        return None
    val = str(raw).strip().lower()
    if not val:
        return None
    if val in ("python", "1", "true", "yes"):
        return "python"
    if val in ("legacy", "0", "false", "no"):
        return "legacy"
    raise ValueError(
        f"SLEEK_CUTE_DIVMOD_SEMANTICS / divmod_semantics must be 'python' or 'legacy', got {raw!r}"
    )


def cute_ext_compile_disabled() -> bool:
    """True when CuTe extension compiler fallback is active (``SLEEK_DISABLE_CUTE_EXT_COMPILE=1``, #3966)."""
    if os.environ.get("SLEEK_DISABLE_CUTE_EXT_COMPILE", "").strip().lower() in ("1", "true", "yes"):
        return True
    if os.environ.get("CUTE_DSL_USE_EXTENSION_COMPILER", "").strip().lower() in ("0", "false", "no"):
        return True
    return False


def compile_subprocess_env(
    target: str | None = None,
    *,
    base_env: dict[str, str] | None = None,
    fresh: bool = False,
) -> dict[str, str]:
    """Build deterministic compile subprocess environment with explicit ``CUTE_DSL_ARCH`` (#3681) and `#3966` toggles."""
    env = dict(os.environ if base_env is None else base_env)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["CUTE_DSL_ARCH"] = resolve_compile_arch(target)
    if _lineinfo_enabled():
        env["CUTE_DSL_LINEINFO"] = "1"
    if cute_ext_compile_disabled():
        env["CUTE_DSL_USE_EXTENSION_COMPILER"] = "0"
    if fresh:
        env["SLEEK_DSL_NO_CUBIN_CACHE"] = "1"
    return env


def _cute_compile_fn(cute: Any, *, frontend_next: bool = True):
    """Select ``cute.compile`` entry point honoring ``FrontendNext`` and ``DisableCuteExtCompile`` (#3966)."""
    disable_ext = cute_ext_compile_disabled() and hasattr(cute, "DisableCuteExtCompile")
    if frontend_next:
        if disable_ext:
            return cute.compile[cute.FrontendNext, cute.DisableCuteExtCompile]
        return cute.compile[cute.FrontendNext]
    if disable_ext:
        return cute.compile[cute.DisableCuteExtCompile]
    return cute.compile


def _dsl_compile_options(
    nofma: bool,
    *,
    max_regs: int | None = None,
    divmod_semantics_mode: str | None = None,
) -> dict[str, str]:
    """Build CuTe-DSL ``options`` string combining ``--fmad=false``, ``--maxrregcount``, ACF, and ``--divmod-semantics``."""
    tokens: list[str] = []
    ptxas_opts: list[str] = []
    if nofma:
        ptxas_opts.append("--fmad=false")
    if max_regs is not None:
        ptxas_opts.append(f"--maxrregcount={int(max_regs)}")
    acf_path, _ = _active_acf_provenance()
    if acf_path is not None:
        ptxas_opts.append(f"--apply-controls={acf_path}")
    if ptxas_opts:
        if len(ptxas_opts) == 1:
            tokens.append(f"--ptxas-options={ptxas_opts[0]}")
        else:
            tokens.append(f'--ptxas-options="{" ".join(ptxas_opts)}"')
    eff_divmod = divmod_semantics(divmod_semantics_mode)
    if eff_divmod is not None:
        tokens.append(f"--divmod-semantics={eff_divmod}")
    if not tokens:
        return {}
    return {"options": " ".join(tokens)}


def toolchain_signature() -> str:
    """Cached compiler toolchain signature keyed on ``(cutlass_ver, ptxas_stat, acf_tag)``."""
    from ...ptx import parse_ptxas_version

    cver = _cutlass_dsl_version()
    pv = parse_ptxas_version()
    _, acf_tag = _active_acf_provenance()
    stat_key = _ptxas_stat_key(pv.get("path"))
    cache_key = (cver, stat_key, acf_tag)
    if stat_key is not None:
        with _TOOLCHAIN_LOCK:
            cached = _TC_SIG_CACHE.get(cache_key)
        if cached is not None:
            return cached
    parts = []
    if cver != "unknown":
        parts.append(f"cutlass={cver}")
    if pv["found"] and pv["short"] and pv["short"] != "unknown":
        parts.append(f"ptxas={pv['short']}")
    base = "|".join(parts) or "unknown"
    sig = f"{base}|acf={acf_tag}" if acf_tag else base
    if stat_key is not None:
        with _TOOLCHAIN_LOCK:
            _TC_SIG_CACHE[cache_key] = sig
    return sig


def cubin_cache_disabled() -> bool:
    """Return True when the global cubin/PTX cache is explicitly disabled by environment."""
    return os.environ.get("SLEEK_DSL_NO_CUBIN_CACHE", "").strip().lower() in ("1", "true", "yes")


def cubin_cache_dir() -> str | None:
    """Return the active global content-addressed cubin/PTX cache directory, or None if disabled."""
    if cubin_cache_disabled():
        return None
    override = os.environ.get("SLEEK_DSL_CUBIN_CACHE_DIR", "").strip()
    if override:
        return os.path.expanduser(override)
    return os.path.expanduser("~/.cache/sleek/dsl/cubin_cache")


def _module_racy_flag(module_py_text: str) -> bool:
    """Extract top-level boolean ``RACY`` literal from emitted module source without importing cutlass."""
    try:
        tree = ast.parse(module_py_text)
    except SyntaxError:
        return False
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id == "RACY":
                    if isinstance(node.value, ast.Constant) and isinstance(node.value.value, bool):
                        return node.value.value
    return False


def _fake_args_signature(prog, plan) -> list:
    """Pure-Python canonical signature of the compile-time fake-tensor ABI passed to ``cute.compile``."""
    from .manifest import program_abi
    abi = program_abi(prog)
    free = not abi.is_gemm
    sb = None
    static_cols = None
    family = plan.get("family")
    if free:
        from .._core.emit.families import row_stride_bytes
        sb = row_stride_bytes(plan)
        static_cols = plan["row.cols"] if plan.get("compile.static_stride") else None
    order = list(abi.args) if free else (
        [g for g in abi.args if g.role != "scalar_in"]
        + [g for g in abi.args if g.role == "scalar_in"]
    )
    sig = [
        {"free": free, "family": family, "sb": sb, "static_cols": static_cols},
        [
            [g.name, g.role, g.kind, g.dtype.name, int(g.dtype.width), list(g.dims), g.major, bool(g.batch)]
            for g in order
        ],
    ]
    return sig


def cubin_cache_key(
    *,
    module_py_text: str,
    module_name: str,
    target_arch: str,
    allow_racy: bool,
    control: bool = False,
    nofma: bool = False,
    max_regs: int | None = None,
    min_blocks_per_mp: int | None = None,
    fake_args_sig=None,
    cutlass_version: str | None = None,
    ptxas_version: str | None = None,
    divmod_semantics_mode: str | None = None,
    disable_ext_compile: bool = False,
) -> str:
    """Compute a deterministic SHA-256 cache key for compiled cubin/PTX/C-export artifacts.

    Includes ``module_name`` (embedded in exported C header and object symbol names), exact emitted
    Python source, target arch, ``allow_racy``, ``control``, ``fmad=false``, ``max_regs``, and
    ``min_blocks_per_mp`` options, fake-arg ABI signature, ``cutlass_dsl`` version, ``ptxas --version``
    output, and CuTe 4.9 toggles.
    """
    eff_mb = validate_min_blocks_per_mp(min_blocks_per_mp, context="cubin_cache_key(min_blocks_per_mp)")
    payload = {
        "cache_schema": _CUBIN_CACHE_SCHEMA,
        "module_sha256": hashlib.sha256(module_py_text.encode("utf-8")).hexdigest(),
        "module_name": str(module_name),
        "target_arch": str(target_arch or "sm_120a"),
        "allow_racy": bool(allow_racy),
        "control": bool(control),
        "nofma": bool(nofma),
        "fake_args_sig": fake_args_sig,
        "cutlass_dsl": _cutlass_dsl_version() if cutlass_version is None else str(cutlass_version),
        "ptxas_version": _ptxas_version_output() if ptxas_version is None else str(ptxas_version),
    }
    if max_regs is not None:
        payload["max_regs"] = int(max_regs)
    if eff_mb is not None:
        payload["min_blocks_per_mp"] = eff_mb
    if divmod_semantics_mode:
        payload["divmod_semantics"] = str(divmod_semantics_mode)
    if disable_ext_compile:
        payload["disable_ext_compile"] = True
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _atomic_copy_file(src: str, dst: str) -> None:
    parent = os.path.dirname(os.path.abspath(dst))
    os.makedirs(parent, exist_ok=True)
    tmp = os.path.join(
        parent,
        f".{os.path.basename(dst)}.tmp.{os.getpid()}.{threading.get_ident()}.{secrets.token_hex(4)}",
    )
    try:
        shutil.copyfile(src, tmp)
        os.replace(tmp, dst)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _atomic_write_text(dst: str, text: str) -> None:
    parent = os.path.dirname(os.path.abspath(dst))
    os.makedirs(parent, exist_ok=True)
    tmp = os.path.join(
        parent,
        f".{os.path.basename(dst)}.tmp.{os.getpid()}.{threading.get_ident()}.{secrets.token_hex(4)}",
    )
    try:
        with open(tmp, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp, dst)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _try_restore_cubin_cache(
    cache_dir: str,
    key: str,
    out: str,
    name: str,
    *,
    control: bool,
    target_arch: str,
) -> dict | None:
    """Restore cached compiled artifacts into ``out`` atomically on cache hit, else return None."""
    entry_dir = os.path.join(cache_dir, key)
    meta_path = os.path.join(entry_dir, "cache_meta.json")
    if not os.path.isfile(meta_path):
        return None
    try:
        with open(meta_path, encoding="utf-8") as fh:
            cmeta = json.load(fh)
    except (OSError, ValueError):
        return None
    if (
        not isinstance(cmeta, dict)
        or cmeta.get("cache_schema") != _CUBIN_CACHE_SCHEMA
        or cmeta.get("module_name") != name
        or bool(cmeta.get("control")) != bool(control)
        or str(cmeta.get("target") or "") != str(target_arch or "")
    ):
        return None
    ptx_names = cmeta.get("ptx_files")
    if not isinstance(ptx_names, list) or not ptx_names:
        return None
    cached_ptx = []
    for bn in ptx_names:
        if not isinstance(bn, str) or not bn or os.path.basename(bn) != bn or not bn.endswith(".ptx"):
            return None
        sp = os.path.join(entry_dir, "ptx", bn)
        if not os.path.isfile(sp) or os.path.getsize(sp) <= 0:
            return None
        cached_ptx.append((bn, sp))
    if not control:
        if not isinstance(cmeta.get("mac_entry"), dict):
            return None
        cached_o = os.path.join(entry_dir, name + ".o")
        cached_h = os.path.join(entry_dir, name + ".h")
        if not (os.path.isfile(cached_o) and os.path.getsize(cached_o) > 0 and os.path.isfile(cached_h) and os.path.getsize(cached_h) > 0):
            return None

    ptx_dir = os.path.join(out, name + (".ctl.ptx" if control else ".ptx"))
    os.makedirs(out, exist_ok=True)
    os.makedirs(ptx_dir, exist_ok=True)
    # Remove any stale PTX files from an earlier compile of this name in ``out``.
    want_set = set(ptx_names)
    for existing in glob.glob(os.path.join(ptx_dir, "*.ptx")):
        if os.path.basename(existing) not in want_set:
            try:
                os.unlink(existing)
            except OSError:
                pass
    restored_ptx = []
    try:
        for bn, sp in cached_ptx:
            dst_p = os.path.join(ptx_dir, bn)
            _atomic_copy_file(sp, dst_p)
            restored_ptx.append(dst_p)
        verify_ptx_target(restored_ptx, target_arch, name=name)
        if not control:
            _atomic_copy_file(cached_o, os.path.join(out, name + ".o"))
            _atomic_copy_file(cached_h, os.path.join(out, name + ".h"))
    except (OSError, RuntimeError):
        return None
    return cmeta


def _populate_cubin_cache(
    cache_dir: str,
    key: str,
    out: str,
    name: str,
    ptx_paths: list[str],
    *,
    control: bool,
    target_arch: str,
    mac_info: dict,
) -> None:
    """Atomically publish compiled artifacts into ``<cache_dir>/<key>/`` (safe under parallel races)."""
    if not ptx_paths:
        return
    entry_dir = os.path.join(cache_dir, key)
    if os.path.isfile(os.path.join(entry_dir, "cache_meta.json")):
        return
    try:
        os.makedirs(cache_dir, exist_ok=True)
    except OSError:
        return
    tmp_dir = os.path.join(
        cache_dir,
        f".tmp.{key[:16]}.{os.getpid()}.{threading.get_ident()}.{secrets.token_hex(4)}",
    )
    try:
        os.makedirs(os.path.join(tmp_dir, "ptx"), exist_ok=False)
        ptx_names = []
        for p in sorted(ptx_paths):
            bn = os.path.basename(p)
            shutil.copyfile(p, os.path.join(tmp_dir, "ptx", bn))
            ptx_names.append(bn)
        if not control:
            shutil.copyfile(os.path.join(out, name + ".o"), os.path.join(tmp_dir, name + ".o"))
            shutil.copyfile(os.path.join(out, name + ".h"), os.path.join(tmp_dir, name + ".h"))
        cmeta = {
            "cache_schema": _CUBIN_CACHE_SCHEMA,
            "module_name": name,
            "control": bool(control),
            "target": str(target_arch or ""),
            "ptx_files": ptx_names,
            "mac_entry": dict(mac_info) if not control else {},
        }
        with open(os.path.join(tmp_dir, "cache_meta.json"), "w", encoding="utf-8") as fh:
            json.dump(cmeta, fh, indent=1, sort_keys=True)
        try:
            os.replace(tmp_dir, entry_dir)
        except OSError:
            # Another concurrent worker populated entry_dir first (ENOTEMPTY/EEXIST on POSIX).
            shutil.rmtree(tmp_dir, ignore_errors=True)
    except OSError:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def _build_compile_meta(prog, art, mac_info: dict, elapsed_s: float) -> dict:
    from .._core.paths import source_hash
    name = prog.name
    meta = {
        "obj": name + ".o",
        "header": name + ".h",
        "prefix": name,
        "plan": art.plan.hash(),
        "program_hash": art.plan["program.core"],
        **mac_info,
        "seconds": round(elapsed_s, 1),
        "source": source_hash(),
        "module_sha256": hashlib.sha256(art.module.encode("utf-8")).hexdigest(),
        "target": getattr(prog, "target", "sm_120a"),
        "toolchain": toolchain_signature(),
    }
    if str(art.plan.get("mma_op", "")).startswith("tcgen05.") and art.plan.get("shape") != "tcgen05_chain":
        from .._core.ws import build_tcgen05_attn_spec, build_tcgen05_gemm_spec
        if art.plan.get("family") == "attention":
            from .._core.graph.program import opaque_lowp_spec
            if opaque_lowp_spec(prog.graph if hasattr(prog, "graph") else prog) is not None:
                from .._core.ws.tcgen05_attn_lowp import build_tcgen05_attn_lowp_spec
                meta["expected_ptx"] = build_tcgen05_attn_lowp_spec(prog, art.plan).expected_ptx_counts(allow_racy=False)
            else:
                meta["expected_ptx"] = build_tcgen05_attn_spec(prog, art.plan).expected_ptx_counts(allow_racy=False)
        elif art.plan.get("family") == "grouped_gemm":
            from .._core.ws.tcgen05_grouped import build_tcgen05_grouped_spec
            meta["expected_ptx"] = build_tcgen05_grouped_spec(prog, art.plan).expected_ptx_counts(allow_racy=False)
        elif art.plan.get("family") == "windowed_pointer":
            from .._core.ws.tcgen05_windowed_pointer import build_tcgen05_windowed_pointer_spec
            meta["expected_ptx"] = build_tcgen05_windowed_pointer_spec(prog, art.plan).expected_ptx_counts(allow_racy=False)
        else:
            meta["expected_ptx"] = build_tcgen05_gemm_spec(prog, art.plan).expected_ptx_counts(allow_racy=False)
    return meta


def _lineinfo_enabled() -> bool:
    return os.environ.get("SLEEK_LINEINFO", "").strip().lower() in ("1", "true", "yes")


def _env(ptx_dir, target=None):
    shutil.rmtree(ptx_dir, ignore_errors=True)
    os.makedirs(ptx_dir)
    os.environ.update(
        CUTE_DSL_KEEP="ptx",
        CUTE_DSL_DUMP_DIR=ptx_dir,
        CUTE_DSL_NO_CACHE="1",
        CUTE_DSL_ARCH=resolve_compile_arch(target),
    )
    if _lineinfo_enabled():
        os.environ["CUTE_DSL_LINEINFO"] = "1"
    if cute_ext_compile_disabled():
        os.environ["CUTE_DSL_USE_EXTENSION_COMPILER"] = "0"


def verify_ptx_target(ptx_paths, expected_target, name=""):
    """Verify every dumped PTX file targets ``expected_target`` (catches silent arch drift on normal builds)."""
    if not expected_target:
        return
    for p in ptx_paths:
        with open(p, encoding="utf-8", errors="replace") as fh:
            for ln in fh.read(2048).splitlines()[:40]:
                s = ln.strip()
                if s.startswith(".target "):
                    got = s.split()[1]
                    if got != expected_target:
                        raise RuntimeError(
                            f"{name or p}: compiled PTX .target {got!r} != requested {expected_target!r}"
                        )
                    break


def _load(path, modname):
    import importlib.util
    sp = importlib.util.spec_from_file_location(modname, path)
    mod = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(mod)
    return mod


def _import_cutlass():
    try:
        import cutlass
        import cutlass.cute as cute
    except ImportError as exc:
        raise ImportError(
            "Sleek kernel compilation requires the optional 'compile' extra. "
            'Install it with `pip install "ologan-sleek[compile]"` (`nvidia-cutlass-dsl[cu13]==4.9.1`).'
        ) from exc
    return cutlass, cute


def fake_args(prog):
    """The compile's host arguments without memory: a fake tensor (``cute.runtime.make_fake_tensor``, generic
    memspace) per argument, in order, with the element type and layout the emitted module's ``example_args``
    gives its CPU tensors (data: every mode dynamic but the leading stride, FP4's column extent and strides
    divisible by 2; scales: a dynamic flat buffer; a tap: one float32), so the build imports no torch (
    M1). The kernels are the same: each one's PTX equals its baseline."""
    cutlass, cute = _import_cutlass()
    from cutlass.cute.runtime import make_fake_tensor
    gen = cute.AddressSpace.generic
    scale = {"float8_e8m0fnu": cutlass.Float8E8M0FNU, "float8_e4m3fn": cutlass.Float8E4M3FN}
    out = []
    static_cols = None
    from .manifest import program_abi
    abi = program_abi(prog)
    free = not abi.is_gemm   # non-GEMM (map/row/reduce/model_ops/attention): 2-D rows x columns, 1-D vectors
    if free:
        from .._core.emit.families import row_stride_bytes
        from .._core.plan.core import make_plan
        _plan = make_plan(prog)
        sb = row_stride_bytes(_plan)
        static_cols = _plan["row.cols"] if _plan.get("compile.static_stride") else None
    # a product's host takes its run-time scalars by value after the tensors; a program without a product,
    # in declaration order
    order = list(abi.args) if free else ([g for g in abi.args if g.role != "scalar_in"]
                                         + [g for g in abi.args if g.role == "scalar_in"])
    for g in order:
        if g.role == "scalar_in" and g.kind == "dscalar":     # W1/W2: one float32 or int32 in device memory
            dt_sc = cutlass.Int32 if g.dtype.name == "int32" else cutlass.Float32
            out.append(make_fake_tensor(dt_sc, (1,), stride=(1,), assumed_align=4, memspace=gen))
        elif g.role == "scalar_in":    # a run-time scalar by value
            sc_map = {"float32": cutlass.Float32(0.0), "int32": cutlass.Int32(0), "uint32": cutlass.Uint32(0), "int64": cutlass.Int64(0)}
            out.append(sc_map[g.dtype.name])
        elif free and g.kind != "scale" and g.dtype.name in ("int32", "int64") and len(g.dims) == 1 and g.role == "input":  # W2: an index vector
            out.append(make_fake_tensor(cutlass.Int32 if g.dtype.name == "int32" else cutlass.Int64, (cute.sym_int(),),
                                        stride=(1,), assumed_align=8, memspace=gen))
        elif free and g.kind != "scale" and g.batch:        # batched rows: the host tensor (L, rows[, cols]), strides of any kind (a unit one along the columns)
            dt = {32: cutlass.Float32, 16: cutlass.BFloat16 if g.dtype.name == "bfloat16" else cutlass.Float16}[g.dtype.width]
            div = sb * 8 // g.dtype.width if sb else 1
            if len(g.dims) == 1:
                out.append(make_fake_tensor(dt, (cute.sym_int(), cute.sym_int()), stride=(1, cute.sym_int64()),
                                            assumed_align=4, memspace=gen))      # (L, rows): the batch entries of a row adjacent
            else:
                out.append(make_fake_tensor(dt, (cute.sym_int(), cute.sym_int(), cute.sym_int()),
                                            stride=(cute.sym_int64(divisibility=div), cute.sym_int64(divisibility=div), 1),
                                            assumed_align=16, memspace=gen))
        elif free and g.kind != "scale":
            dt = {"float32": cutlass.Float32, "int32": cutlass.Int32, "uint32": cutlass.Uint32, "uint16": cutlass.Uint16,
                  "uint8": cutlass.Uint8, "int64": cutlass.Int64, "bfloat16": cutlass.BFloat16, "float16": cutlass.Float16,
                  "float8_e4m3fn": cutlass.Float8E4M3FN, "float8_e5m2": cutlass.Float8E5M2,
                  "float4_e2m1fn": cutlass.Float4E2M1FN}[g.dtype.name]
            small_row = len(g.dims) == 2 and g.dims[-1].startswith(("Q", "K"))
            _fam = _plan.get("family")
            _dyn_cta_row = (_fam == "row" and bool(_plan.get("row.threads")) and _plan.get("row.cols") is None)
            _map_tail = (_fam == "map" and bool(_plan.get("map.tail")))
            align = (g.dtype.width // 8) if ((_fam == "histogram" and g.role == "input") or _fam == "gemv" or _dyn_cta_row or _map_tail) else (
                4 if small_row else 16)
            if len(g.dims) == 1:
                out.append(make_fake_tensor(dt, (cute.sym_int(),), stride=(1,), assumed_align=align, memspace=gen))
            elif len(g.dims) == 3:
                div = sb * 8 // g.dtype.width if sb and not small_row else 1
                out.append(make_fake_tensor(dt, (cute.sym_int(), cute.sym_int(), cute.sym_int()),
                                            stride=(cute.sym_int64(divisibility=div), cute.sym_int64(divisibility=div), 1),
                                            assumed_align=align, memspace=gen))
            else:
                div = sb * 8 // g.dtype.width if sb and not small_row else 1        # row strides of 16 bytes: the vector copies' proof (packed row tables are element-addressed)
                if static_cols is not None and g.dims[-1] == "C":      # W3: the row stride compiled in: constant offsets between rows
                    out.append(make_fake_tensor(dt, (cute.sym_int(), static_cols), stride=(static_cols, 1), assumed_align=align, memspace=gen))
                    continue
                out.append(make_fake_tensor(dt, (cute.sym_int(), cute.sym_int()),
                                            stride=(cute.sym_int64(divisibility=div), 1), assumed_align=align,
                                            memspace=gen))
        elif g.role == "scalar_out":
            out.append(make_fake_tensor(cutlass.Float32, (1,), stride=(1,), assumed_align=4, memspace=gen))
        elif g.kind == "scale":
            dt = scale[g.dtype.name] if g.role == "input" else cutlass.Uint8
            out.append(make_fake_tensor(dt, (cute.sym_int(),), stride=(1,), assumed_align=16, memspace=gen))
        elif len(g.dims) == 1:       # L2: a product's row / column vector, the kernel's (extent, L) view
            dt = {"int32": cutlass.Int32, "int64": cutlass.Int64, "float32": cutlass.Float32, "bfloat16": cutlass.BFloat16,
                  "float16": cutlass.Float16}[g.dtype.name]
            out.append(make_fake_tensor(dt, (cute.sym_int(), cute.sym_int()), stride=(1, cute.sym_int64()),
                                        assumed_align=16, memspace=gen))
        else:
            w = g.dtype.width
            dt = {32: cutlass.Float32, 16: cutlass.BFloat16 if g.dtype.name == "bfloat16" else cutlass.Float16,
                  8: cutlass.Float8E5M2 if g.dtype.name == "float8_e5m2" else cutlass.Float8E4M3FN,
                  4: cutlass.Float4E2M1FN}[w]
            div = 2 if w == 4 else 1
            lead = 0 if g.major == g.dims[0] else 1
            shape = (cute.sym_int(), cute.sym_int(divisibility=div), cute.sym_int())
            stride = tuple(1 if i == lead else cute.sym_int64(divisibility=div) for i in range(3))
            out.append(make_fake_tensor(dt, shape, stride=stride, assumed_align=16, memspace=gen))
    return out


def compile_module(prog, out, *, catalog=None, control=False, check_lock=True, fresh=False):
    """Emit ``prog``, compile it (FrontendNext, the extension compiler's defaults) with PTX kept and,
    unless ``control``, export it.  Must run before ``cutlass`` is imported in this process on a cache miss."""
    from .._core.artefacts import artefacts
    from .._core.base import resolve_compile_target
    from .._core.catalog import load_catalog
    from .._core.paths import LOCKS, locks_of
    from .launch import mac_entry
    from .manifest import program_abi
    name = prog.name
    raw_tgt = getattr(prog, "target", None)
    if raw_tgt:
        eff_tgt = resolve_compile_target(prog, raw_tgt)
        if eff_tgt != raw_tgt:
            prog.target = eff_tgt
    if control and program_abi(prog).is_gemm:
        prog.pin({"recipe.release_fence": False}, "the unfenced control: the fence lint must fail it")
    if catalog is None:
        lock_dir = LOCKS
    elif isinstance(catalog, (str, os.PathLike)) or hasattr(catalog, "_mod"):
        lock_dir = locks_of(load_catalog(catalog))
    else:
        lock_dir = locks_of(catalog)
    art = artefacts(prog, lock_dir=lock_dir, check_lock=check_lock and not control, control=control)
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, name + ("_ctl.py" if control else ".py"))
    _atomic_write_text(path, art.module)

    target_arch = resolve_compile_arch(getattr(prog, "target", None))
    nofma = art.plan.get("compile.fmad") is False             # W3: a program whose hand kernel rounds every product on its own
    max_regs = art.plan.get("compile.max_regs")
    min_blocks_per_mp = validate_min_blocks_per_mp(
        art.plan.get("compile.min_blocks_per_mp"), context="compile.min_blocks_per_mp"
    )
    eff_divmod = divmod_semantics()
    ext_disabled = cute_ext_compile_disabled()
    allow_racy = bool(_module_racy_flag(art.module) or control)
    cache_dir = None if fresh else cubin_cache_dir()
    ckey = None
    if cache_dir is not None:
        ckey = cubin_cache_key(
            module_py_text=art.module,
            module_name=name,
            target_arch=target_arch,
            allow_racy=allow_racy,
            control=control,
            nofma=nofma,
            max_regs=max_regs,
            min_blocks_per_mp=min_blocks_per_mp,
            fake_args_sig=_fake_args_signature(prog, art.plan),
            divmod_semantics_mode=eff_divmod,
            disable_ext_compile=ext_disabled,
        )
        t0 = time.time()
        hit = _try_restore_cubin_cache(
            cache_dir, ckey, out, name, control=control, target_arch=target_arch
        )
        if hit is not None:
            if control:
                return None
            meta = _build_compile_meta(prog, art, hit["mac_entry"], time.time() - t0)
            _atomic_write_text(os.path.join(out, name + ".meta.json"), json.dumps(meta, indent=1))
            return meta

    ptx_dir = os.path.join(out, name + (".ctl.ptx" if control else ".ptx"))
    if "cutlass" in sys.modules and os.environ.get("CUTE_DSL_DUMP_DIR") != ptx_dir:
        raise RuntimeError("cutlass is already imported in this process: its dump directory is fixed; build "
                           "in a fresh process (python -m sleek.dsl build NAME)")
    _env(ptx_dir, target=target_arch)
    import cuda.bindings.driver as cuda_driver
    import cutlass.cute as cute
    t0 = time.time()
    with _sanitize_cute_entry_names(cute), _override_min_blocks_per_mp(min_blocks_per_mp):
        mod = _load(path, ("ctl_" if control else "mod_") + sanitize_kernel_symbol(name))
        mac = (mod.MAX_ACTIVE_CLUSTERS,) if hasattr(mod, "MAX_ACTIVE_CLUSTERS") else ()   # none: map, row, reduction
        eff_racy = bool(mod.RACY or control)
        host_fn = sanitize_cute_callable(mod.make_kernel(allow_racy=eff_racy))
        compile_fn = _cute_compile_fn(cute, frontend_next=True)
        fn = compile_fn(host_fn, *fake_args(prog), *mac, cuda_driver.CUstream(0),
                        **_dsl_compile_options(nofma, max_regs=max_regs, divmod_semantics_mode=eff_divmod))
    dumped = sorted(glob.glob(os.path.join(ptx_dir, "*.ptx")))
    verify_ptx_target(dumped, getattr(prog, "target", None), name=name)
    verify_ptx_entry_names(dumped, name=name)
    if control:
        if cache_dir is not None and ckey is not None:
            _populate_cubin_cache(
                cache_dir, ckey, out, name, dumped, control=True, target_arch=target_arch, mac_info={}
            )
        return None
    fn.export_to_c(file_path=out, file_name=name, function_prefix=name)
    mac_info = mac_entry(mod)
    meta = _build_compile_meta(prog, art, mac_info, time.time() - t0)
    _atomic_write_text(os.path.join(out, name + ".meta.json"), json.dumps(meta, indent=1))
    if cache_dir is not None and ckey is not None:
        _populate_cubin_cache(
            cache_dir, ckey, out, name, dumped, control=False, target_arch=target_arch, mac_info=mac_info
        )
    return meta


def ptx_files(out, name, control=False):
    return sorted(glob.glob(os.path.join(out, name + (".ctl.ptx" if control else ".ptx"), "*.ptx")))


def ptx_of(out, name, control=False):
    files = ptx_files(out, name, control=control)
    return files[0] if files else None


def fingerprint_and_lint(out, name, *, require_pdl_entry_wait=False, expected_tcgen05=None):
    """Multi-entry PTX fingerprint (bag, norm) across every `.entry` in every `.ptx` file of the module,
    and the fence lint of the kernel and of its unfenced control.  None if the kernel's PTX is missing.

    Single-entry modules keep the exact entry `(hash_norm, hash_bag)` unchanged; multi-entry modules
    hash the sorted list of all entry `(hash_norm, hash_bag)` values so every kernel in the module is
    covered.
    """
    from sleek_ptx import fence_lint as fl
    from sleek_ptx import ptx_fingerprint as pf
    files = ptx_files(out, name)
    if not files:
        return None
    entries = []
    lint = []
    is_async_free = True
    pdl_waits = 0
    pdl_launches = 0
    pdl_any_fail = False
    pdl_any_pass = False
    for ptx in files:
        fps = pf.fingerprint(ptx)
        for ename, f in fps.items():
            if f["kind"] == "entry":
                entries.append((ptx, ename, f))
        ptx_txt = open(ptx).read()
        lint.extend(fl.lint_text(ptx_txt))
        is_async_free = is_async_free and fl.async_free(ptx_txt)
        pdl_rep = fl.pdl_lint_text(ptx_txt)
        pdl_waits += int(pdl_rep["wait_count"])
        pdl_launches += int(pdl_rep["launch_count"])
        if pdl_rep["verdict"] == "fail":
            pdl_any_fail = True
        elif pdl_rep["verdict"] == "pass":
            pdl_any_pass = True
    if not entries:
        return None
    if len(entries) == 1:
        norm = entries[0][2]["hash_norm"]
        bag = entries[0][2]["hash_bag"]
    else:
        norm = hashlib.sha256("\n".join(sorted(f["hash_norm"] for _, _, f in entries)).encode()).hexdigest()[:16]
        bag = hashlib.sha256("\n".join(sorted(f["hash_bag"] for _, _, f in entries)).encode()).hexdigest()[:16]
    cfiles = ptx_files(out, name, control=True)
    if cfiles:
        clint = []
        for cptx in cfiles:
            clint.extend(fl.lint_text(open(cptx).read()))
        ctl = fl.verdict(clint)
    else:
        ctl = "not built"
    pdl_verdict = "fail" if pdl_any_fail else ("pass" if pdl_any_pass else "inactive")
    out_fp = {
        "bag": bag, "norm": norm,
        "entries": len(entries),
        "lint": fl.verdict(lint, require_pdl_entry_wait=require_pdl_entry_wait), "control_lint": ctl,
        "async_free": is_async_free,
        "releases": sum(r["releases"] for r in lint), "fenced": sum(r["fenced"] for r in lint),
        "fence_and_warp_sync": sum(r["warp_synced"] for r in lint),
        "pdl_wait_count": pdl_waits,
        "pdl_launch_count": pdl_launches,
        "pdl_lint": pdl_verdict,
    }
    tc5_reps = [r["tcgen05"] for r in lint if r.get("tcgen05", {}).get("active")]
    if tc5_reps:
        actual_10 = {
            "alloc": sum(int(t.get("counts", {}).get("alloc", 0)) for t in tc5_reps),
            "dealloc": sum(int(t.get("counts", {}).get("dealloc", 0)) for t in tc5_reps),
            "relinquish": sum(int(t.get("counts", {}).get("relinquish", 0)) for t in tc5_reps),
            "commit": sum(int(t.get("counts", {}).get("commit", t.get("commits", 0))) for t in tc5_reps),
            "tmem_load": sum(int(t.get("counts", {}).get("ld", 0)) for t in tc5_reps),
            "tmem_store": sum(int(t.get("counts", {}).get("st", 0)) for t in tc5_reps),
            "wait_ld": sum(int(t.get("counts", {}).get("wait_ld", 0)) for t in tc5_reps),
            "wait_st": sum(int(t.get("counts", {}).get("wait_st", 0)) for t in tc5_reps),
            "tma_store": sum(int(t.get("counts", {}).get("tma_store", 0)) for t in tc5_reps),
            "fence_proxy_async": sum(int(t.get("counts", {}).get("fence_proxy_async", 0)) for t in tc5_reps),
        }
        exp_map = expected_tcgen05
        if exp_map is None:
            meta_p = os.path.join(out, f"{name}.meta.json")
            if os.path.isfile(meta_p):
                try:
                    exp_map = json.loads(open(meta_p).read()).get("expected_ptx")
                except Exception:
                    exp_map = None
        _advice_ids = {r.rule_id for r in fl.RULES.values() if r.default_severity == "advice"} if hasattr(fl, "RULES") else {"SLK-FENCE-002", "SLK-TCGEN05-005", "SLK-TCGEN05-007"}
        _err_v = 0
        _adv_v = 0
        for t in tc5_reps:
            for v in t.get("violations", ()):
                rid = v.get("rule_id") if isinstance(v, dict) else None
                if rid in _advice_ids or (isinstance(v, dict) and v.get("severity_override") == "advice"):
                    _adv_v += 1
                else:
                    _err_v += 1
        tc5_summary = {
            "active": True,
            "commits": actual_10["commit"],
            "allocs": actual_10["alloc"],
            "deallocs": actual_10["dealloc"],
            "relinquish": actual_10["relinquish"],
            "tmem_load": actual_10["tmem_load"],
            "tmem_store": actual_10["tmem_store"],
            "wait_ld": actual_10["wait_ld"],
            "wait_st": actual_10["wait_st"],
            "tma_stores": actual_10["tma_store"],
            "fence_proxy_async": actual_10["fence_proxy_async"],
            "violations": _err_v,
            "advice": _adv_v,
        }
        if isinstance(exp_map, dict):
            diffs = {
                k: {"actual": actual_10.get(k), "expected": int(v)}
                for k, v in exp_map.items()
                if actual_10.get(k) != int(v)
            }
            tc5_summary["expected_ptx_match"] = (len(diffs) == 0)
            if diffs:
                tc5_summary["expected_ptx_diffs"] = diffs
        out_fp["tcgen05"] = tc5_summary
    return out_fp


def build(prog, out_dir=None, *, catalog=None, check_lock=True, fresh=False):
    """The public build of one program, in this process (which must not have imported ``cutlass``):
    module, lock check, compile, export, PTX fingerprint, the fence lint of the kernel and of its
    control (the control compiles in a child process), and the manifest.  Returns the manifest."""
    import subprocess
    from .._core.base import resolve_compile_target
    from .._core.catalog import load_catalog
    from .._core.paths import BUILD
    from . import manifest
    out = out_dir or BUILD
    os.makedirs(out, exist_ok=True)
    raw_tgt = getattr(prog, "target", None)
    if raw_tgt:
        eff_tgt = resolve_compile_target(prog, raw_tgt)
        if eff_tgt != raw_tgt:
            prog.target = eff_tgt
    if catalog is None:
        cat = load_catalog()
    elif isinstance(catalog, (str, os.PathLike)) or hasattr(catalog, "_mod"):
        cat = load_catalog(catalog)
    else:
        cat = catalog
    abi = manifest.program_abi(prog)
    has_ctrl_pre = abi.is_gemm or (abi.family == "grouped_gemm")
    if not has_ctrl_pre:
        try:
            from .._core.plan.core import make_plan as _make_plan

            _pl = _make_plan(prog)
            if str(_pl.get("mma_op", "")).startswith("tcgen05.") and _pl.get("shape") != "tcgen05_chain":
                has_ctrl_pre = True
        except Exception:
            has_ctrl_pre = False
    target = getattr(prog, "target", None)
    can_have_ctrl = cat is not None and prog.name in getattr(cat, "PROGRAMS", {})

    def _run_control_subproc(ctrl_env: dict[str, str]) -> None:
        cmd = [
            sys.executable,
            "-m",
            f"{__package__.rsplit('.', 1)[0]}._device.compile",
            cat.__file__,
            prog.name,
            out,
            "--control",
        ]
        if fresh:
            cmd.append("--fresh")
        if target:
            cmd.extend(["--target", resolve_compile_arch(target)])
        subprocess.run(cmd, check=True, env=ctrl_env)

    from ...ptx import _cpu_budget

    ctrl_ran = False
    if can_have_ctrl and has_ctrl_pre and _cpu_budget.max_workers(None) >= 2:
        # Snapshot child subprocess env BEFORE compile_module() mutates os.environ in this process.
        ctrl_env = compile_subprocess_env(resolve_compile_arch(target), fresh=fresh)
        with ThreadPoolExecutor(max_workers=2) as pool:
            main_fut = pool.submit(compile_module, prog, out, catalog=cat, check_lock=check_lock, fresh=fresh)
            ctrl_fut = pool.submit(_run_control_subproc, ctrl_env)
            meta = main_fut.result()
            ctrl_fut.result()
        ctrl_ran = True
    else:
        meta = compile_module(prog, out, catalog=cat, check_lock=check_lock, fresh=fresh)
    # the control needs a fresh process, which rebuilds the program from the catalog: a program outside
    # the catalog gets no control (its lint verdict then says "control not built")
    has_ctrl = has_ctrl_pre or ("expected_ptx" in meta)
    if (not ctrl_ran) and can_have_ctrl and has_ctrl:
        _run_control_subproc(compile_subprocess_env(resolve_compile_arch(target), fresh=fresh))
    fp = fingerprint_and_lint(out, prog.name)
    return manifest.write(prog, meta, fp, out)


def main(argv):
    """(child process) python -m sleek.dsl._device.compile CATALOG NAME OUT [--control | --sibling] [--target ARCH] [--fresh]
    or ``python -m sleek.dsl._device.compile --worker`` (persistent JSON-lines compile worker).
    --sibling compiles the program's sibling kernel (sleek/dsl/_oracle/interp.py: the same operands and K loop,
    the accumulator stored exactly), exported as sib_<name>, for the exact-mode check."""
    if argv and argv[0] == "--worker":
        _worker_loop()
        return
    from .._core.catalog import load_catalog
    cat = load_catalog(argv[0])
    name, out = argv[1], argv[2]
    os.makedirs(out, exist_ok=True)
    prog = cat.program(name)
    if "--target" in argv:
        idx = argv.index("--target")
        prog.target = argv[idx + 1]
    if "--sibling" in argv:
        from .._oracle.interp import sibling
        prog = sibling(prog)
    compile_module(prog, out, catalog=cat, control="--control" in argv, fresh="--fresh" in argv)


# ------------------------------------------------------------------------------ persistent compile pool
_POOL_DUMP_DIR = None
_POOL_CATS = {}
_POOL_FACTORY_SIGS: dict[str, tuple[str, int, int]] = {}
_POOL_SEQ = 0


def _pool_init():
    """Initialize one persistent compile worker: hide GPU, claim a private CUTE_DSL_DUMP_DIR,
    and import cutlass / MLIR once for the lifetime of the worker."""
    import atexit
    import tempfile
    global _POOL_DUMP_DIR
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    os.environ["CUTE_DSL_ARCH"] = resolve_compile_arch(None)
    _POOL_DUMP_DIR = tempfile.mkdtemp(prefix=f"sleek-w-{os.getpid()}-")
    os.environ["CUTE_DSL_KEEP"] = "ptx"
    os.environ["CUTE_DSL_DUMP_DIR"] = _POOL_DUMP_DIR
    os.environ["CUTE_DSL_NO_CACHE"] = "1"
    if _lineinfo_enabled():
        os.environ["CUTE_DSL_LINEINFO"] = "1"
    if cute_ext_compile_disabled():
        os.environ["CUTE_DSL_USE_EXTENSION_COMPILER"] = "0"
    atexit.register(lambda d=_POOL_DUMP_DIR: shutil.rmtree(d, ignore_errors=True))
    import cuda.bindings.driver  # noqa: F401
    import cutlass.cute  # noqa: F401


def _pool_get_catalog(cat_path: str | None):
    """Load and cache a catalog module inside a warm worker, invalidating if its file changes on disk."""
    from .._core.catalog import load_catalog

    key = cat_path or ""
    sig: tuple[int, int] | None = None
    if key and os.path.isfile(key):
        try:
            st = os.stat(key)
            sig = (st.st_mtime_ns, st.st_size)
        except OSError:
            sig = None
    cached = _POOL_CATS.get(key)
    if cached is not None and isinstance(cached, tuple) and len(cached) == 2 and cached[0] == sig:
        return cached[1]
    cat = load_catalog(None if not key else key)
    _POOL_CATS[key] = (sig, cat)
    return cat


def _pool_compile_prog(prog, cat, out: str, *, control: bool, check_lock: bool, fresh: bool):
    """Compile one already-resolved ``Program`` inside a warm worker (reusing imported ``cutlass``)."""
    global _POOL_SEQ
    from .._core.artefacts import artefacts
    from .._core.base import resolve_compile_target
    from .._core.paths import LOCKS, locks_of
    from .launch import mac_entry
    from .manifest import program_abi
    import cuda.bindings.driver as cuda_driver
    import cutlass.cute as cute

    raw_tgt = getattr(prog, "target", None)
    if raw_tgt:
        eff_tgt = resolve_compile_target(prog, raw_tgt)
        if eff_tgt != raw_tgt:
            prog.target = eff_tgt
    pname = prog.name
    if control and program_abi(prog).is_gemm:
        prog.pin({"recipe.release_fence": False}, "the unfenced control: the fence lint must fail it")
    os.makedirs(out, exist_ok=True)
    lock_dir = locks_of(cat) if cat is not None else LOCKS
    art = artefacts(prog, lock_dir=lock_dir, check_lock=check_lock and not control, control=control)
    path = os.path.join(out, pname + ("_ctl.py" if control else ".py"))
    _atomic_write_text(path, art.module)

    target_arch = resolve_compile_arch(getattr(prog, "target", None))
    nofma = art.plan.get("compile.fmad") is False
    max_regs = art.plan.get("compile.max_regs")
    min_blocks_per_mp = validate_min_blocks_per_mp(
        art.plan.get("compile.min_blocks_per_mp"), context="compile.min_blocks_per_mp"
    )
    eff_divmod = divmod_semantics()
    ext_disabled = cute_ext_compile_disabled()
    allow_racy = bool(_module_racy_flag(art.module) or control)
    cache_dir = None if fresh else cubin_cache_dir()
    ckey = None
    if cache_dir is not None:
        ckey = cubin_cache_key(
            module_py_text=art.module,
            module_name=pname,
            target_arch=target_arch,
            allow_racy=allow_racy,
            control=control,
            nofma=nofma,
            max_regs=max_regs,
            min_blocks_per_mp=min_blocks_per_mp,
            fake_args_sig=_fake_args_signature(prog, art.plan),
            divmod_semantics_mode=eff_divmod,
            disable_ext_compile=ext_disabled,
        )
        t_hit = time.time()
        hit = _try_restore_cubin_cache(
            cache_dir, ckey, out, pname, control=control, target_arch=target_arch
        )
        if hit is not None:
            if control:
                return None
            meta = _build_compile_meta(prog, art, hit["mac_entry"], time.time() - t_hit)
            _atomic_write_text(os.path.join(out, pname + ".meta.json"), json.dumps(meta, indent=1))
            return meta

    ptx_dir = os.path.join(out, pname + (".ctl.ptx" if control else ".ptx"))
    shutil.rmtree(ptx_dir, ignore_errors=True)
    os.makedirs(ptx_dir, exist_ok=True)
    for f in glob.glob(os.path.join(_POOL_DUMP_DIR, "*")):
        try:
            os.unlink(f)
        except OSError:
            pass
    _POOL_SEQ += 1
    t0 = time.time()
    with _sanitize_cute_entry_names(cute), _override_min_blocks_per_mp(min_blocks_per_mp):
        mod = _load(path, ("ctl_" if control else "mod_") + sanitize_kernel_symbol(pname) + f"_{_POOL_SEQ}")
        mac = (mod.MAX_ACTIVE_CLUSTERS,) if hasattr(mod, "MAX_ACTIVE_CLUSTERS") else ()
        host_fn = sanitize_cute_callable(mod.make_kernel(allow_racy=mod.RACY or control))
        compile_fn = _cute_compile_fn(cute, frontend_next=True)
        fn = compile_fn(
            host_fn,
            *fake_args(prog), *mac, cuda_driver.CUstream(0),
            **_dsl_compile_options(nofma, max_regs=max_regs, divmod_semantics_mode=eff_divmod),
        )
    dumped = sorted(glob.glob(os.path.join(_POOL_DUMP_DIR, "*.ptx")))
    if not dumped:
        raise RuntimeError(f"compile_batch: no PTX dumped for {pname}")
    verify_ptx_target(dumped, getattr(prog, "target", None), name=pname)
    verify_ptx_entry_names(dumped, name=pname)
    copied_ptx = []
    for p in dumped:
        dst_p = os.path.join(ptx_dir, os.path.basename(p))
        _atomic_copy_file(p, dst_p)
        copied_ptx.append(dst_p)
    if control:
        if cache_dir is not None and ckey is not None:
            _populate_cubin_cache(
                cache_dir, ckey, out, pname, copied_ptx, control=True, target_arch=target_arch, mac_info={}
            )
        return None
    fn.export_to_c(file_path=out, file_name=pname, function_prefix=pname)
    mac_info = mac_entry(mod)
    meta = _build_compile_meta(prog, art, mac_info, time.time() - t0)
    _atomic_write_text(os.path.join(out, pname + ".meta.json"), json.dumps(meta, indent=1))
    if cache_dir is not None and ckey is not None:
        _populate_cubin_cache(
            cache_dir, ckey, out, pname, copied_ptx, control=False, target_arch=target_arch, mac_info=mac_info
        )
    return meta


def _pool_import_factory(mod_name: str, qualname: str, mod_file: str | None = None):
    """Import ``mod_name`` and resolve dotted ``qualname`` inside a warm compile worker.

    Tracks ``(realpath, sha256_bytes)`` per imported ``mod_name`` and reloads ``mod``
    whenever the factory source file bytes change on disk (removing any stale ``.pyc``)
    so ``fresh=True`` and same-byte-length edits within coarse mtime granularity always
    recompile updated code.
    """
    import hashlib
    import importlib
    import importlib.util

    try:
        mod = importlib.import_module(mod_name)
    except ModuleNotFoundError:
        if mod_file and os.path.isfile(mod_file):
            mod = _load(mod_file, mod_name)
        else:
            raise
    else:
        mod_origin = getattr(mod, "__file__", None)
        if mod_file and os.path.isfile(mod_file) and (
            not mod_origin or os.path.realpath(mod_file) != os.path.realpath(mod_origin)
        ):
            mod = _load(mod_file, mod_name)
        else:
            src_path = mod_file or mod_origin
            if src_path and os.path.isfile(src_path):
                try:
                    real_p = os.path.realpath(src_path)
                    with open(real_p, "rb") as _fh:
                        digest = hashlib.sha256(_fh.read()).digest()
                    sig = (real_p, digest)
                except OSError:
                    sig = None
                if sig is not None:
                    prev = _POOL_FACTORY_SIGS.get(mod_name)
                    if prev is not None and prev != sig:
                        try:
                            pyc = importlib.util.cache_from_source(real_p)
                            if os.path.isfile(pyc):
                                os.unlink(pyc)
                        except (OSError, NotImplementedError, ValueError):
                            pass
                        importlib.invalidate_caches()
                        mod = importlib.reload(mod)
                    _POOL_FACTORY_SIGS[mod_name] = sig
    obj = mod
    for part in str(qualname).split("."):
        if not part:
            continue
        obj = getattr(obj, part)
    return obj


def _pool_compile_cute_factory(task: dict[str, Any]) -> None:
    """Compile a hand-written ``@cute.jit`` factory inside a warm worker and export ``.o``/``.h``/``.ptx``/manifest."""
    import cutlass.cute as cute
    from .._core.base import default_card_for

    mod_name = str(task["mod_name"])
    qualname = str(task["qualname"])
    mod_file = task.get("mod_file")
    factory_kwargs = dict(task.get("factory_kwargs") or {})
    target_arch = resolve_compile_arch(task.get("target"))
    max_regs = task.get("max_regs")
    if max_regs is not None:
        max_regs = int(max_regs)
    min_blocks_per_mp = validate_min_blocks_per_mp(
        task.get("min_blocks_per_mp"), context="compile_cute_factory_aot(min_blocks_per_mp)"
    )
    nofma = bool(task.get("nofma", False))
    out = str(task["out_dir"])
    export_name = sanitize_kernel_symbol(str(task["export_name"]))
    control = bool(task.get("control", False))
    frontend_next = bool(task.get("frontend_next", True))
    eff_divmod = divmod_semantics(task.get("divmod_semantics"))

    os.makedirs(out, exist_ok=True)
    ptx_dir = os.path.join(out, export_name + (".ctl.ptx" if control else ".ptx"))
    shutil.rmtree(ptx_dir, ignore_errors=True)
    os.makedirs(ptx_dir, exist_ok=True)
    for f in glob.glob(os.path.join(_POOL_DUMP_DIR, "*")):
        try:
            os.unlink(f)
        except OSError:
            pass

    factory = _pool_import_factory(mod_name, qualname, mod_file=mod_file)
    t0 = time.time()
    with _sanitize_cute_entry_names(cute), _override_min_blocks_per_mp(min_blocks_per_mp):
        produced = factory(**factory_kwargs)
        if not isinstance(produced, tuple) or len(produced) not in (2, 3):
            raise TypeError(
                f"{mod_name}:{qualname} must return (host_fn, fake_args) or (host_fn, fake_args, extra_meta)"
            )
        if len(produced) == 3:
            host_fn, fake_args_val, extra_meta = produced
        else:
            host_fn, fake_args_val = produced
            extra_meta = {}
        host_fn = sanitize_cute_callable(host_fn, prefix=export_name)
        compile_fn = _cute_compile_fn(cute, frontend_next=frontend_next)
        compiled = compile_fn(
            host_fn,
            *tuple(fake_args_val),
            **_dsl_compile_options(nofma, max_regs=max_regs, divmod_semantics_mode=eff_divmod),
        )
    elapsed = round(time.time() - t0, 3)

    dumped = sorted(glob.glob(os.path.join(_POOL_DUMP_DIR, "*.ptx")))
    if not dumped:
        raise RuntimeError(f"cute_factory: no PTX dumped for {export_name} ({mod_name}:{qualname})")
    verify_ptx_target(dumped, target_arch, name=export_name)
    verify_ptx_entry_names(dumped, name=export_name)
    for p in dumped:
        _atomic_copy_file(p, os.path.join(ptx_dir, os.path.basename(p)))
    if control:
        return

    compiled.export_to_c(file_path=out, file_name=export_name, function_prefix=export_name)
    extra_dict = dict(extra_meta) if isinstance(extra_meta, dict) else {}
    meta = {
        "kind": "cute_factory",
        "obj": export_name + ".o",
        "header": export_name + ".h",
        "prefix": export_name,
        "mod_name": mod_name,
        "qualname": qualname,
        "target": target_arch,
        "max_regs": max_regs,
        "nofma": nofma,
        "toolchain": toolchain_signature(),
        "seconds": elapsed,
        "extra_meta": extra_dict,
    }
    if min_blocks_per_mp is not None:
        meta["min_blocks_per_mp"] = min_blocks_per_mp
    _atomic_write_text(os.path.join(out, export_name + ".meta.json"), json.dumps(meta, indent=1, sort_keys=True))

    fp = fingerprint_and_lint(out, export_name)
    if fp is None:
        raise RuntimeError(f"cute_factory: fingerprint_and_lint produced no PTX entries for {export_name}")
    manifest_doc: dict[str, Any] = {
        "manifest_schema": 8,
        "kind": "cute_factory",
        "program": export_name,
        "target": target_arch,
        "card": default_card_for(target_arch),
        "object": {
            "file": export_name + ".o",
            "header": export_name + ".h",
            "symbol_prefix": export_name,
        },
        "ptx": {
            "norm": fp["norm"],
            "bag": fp["bag"],
            "entries": fp["entries"],
        },
        "lint": {
            "kernel": fp["lint"],
            "unfenced_control": fp["control_lint"],
            "releases": fp["releases"],
            "fenced": fp["fenced"],
            "async_free": fp["async_free"],
            "pdl_wait_count": fp["pdl_wait_count"],
            "pdl_launch_count": fp["pdl_launch_count"],
            "pdl_lint": fp["pdl_lint"],
        },
        "toolchain": {
            "cutlass_dsl": _cutlass_dsl_version(),
            "ptxas": _ptxas_version_output(),
            "signature": toolchain_signature(),
        },
        "extra_meta": extra_dict,
    }
    for passthrough_key in ("arguments", "extents", "launch_arguments", "family"):
        if passthrough_key in extra_dict and passthrough_key not in manifest_doc:
            manifest_doc[passthrough_key] = extra_dict[passthrough_key]
    _atomic_write_text(
        os.path.join(out, export_name + ".manifest.json"),
        json.dumps(manifest_doc, indent=1, sort_keys=True),
    )


def _pool_build_aot_one(task: dict[str, Any]) -> tuple[str, bool, str]:
    """Build one full AOT artifact (main + optional control + fingerprint/lint + manifest) inside a warm worker."""
    tag = str(task.get("tag") or task.get("export_name") or task.get("name") or "aot")
    env_ov = task.get("env") or {}
    saved_env: dict[str, str | None] = {}
    for k, v in env_ov.items():
        saved_env[k] = os.environ.get(k)
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = str(v)
    try:
        kind = str(task.get("kind", "catalog"))
        if kind == "cute_factory":
            _pool_compile_cute_factory(task)
            return tag, True, ""

        from .._core.base import resolve_compile_target
        from . import manifest

        out = str(task["out_dir"])
        target = task.get("target")
        fresh = bool(task.get("fresh", False))
        check_lock = bool(task.get("check_lock", False))
        with_control = bool(task.get("with_control", True))
        cat_path = task.get("catalog")
        cat = _pool_get_catalog(cat_path)

        if kind == "catalog":
            name = str(task["name"])
            prog = cat.program(name)
            if target:
                prog.target = resolve_compile_target(prog, str(target))
            pins = task.get("pins") or {}
            if pins:
                norm = {}
                for k, v in pins.items():
                    if (
                        isinstance(v, list)
                        and len(v) == 2
                        and isinstance(v[1], str)
                        and not (k in ("rewrite.rules", "contracts") and isinstance(v[0], str))
                    ):
                        v = v[0]
                    norm[k] = tuple(v) if isinstance(v, list) else v
                prog.pin(norm, "sleek.remote worker")
        elif kind == "program":
            prog = pickle.loads(base64.b64decode(str(task["prog_b64"]).encode("ascii")))
            if target:
                prog.target = resolve_compile_target(prog, str(target))
        else:
            raise ValueError(f"Unsupported worker AOT task kind: {kind!r}")

        meta = _pool_compile_prog(prog, cat, out, control=False, check_lock=check_lock, fresh=fresh)
        abi = manifest.program_abi(prog)
        has_ctrl = abi.is_gemm or (abi.family == "grouped_gemm") or ("expected_ptx" in meta)
        if with_control and has_ctrl and cat is not None and prog.name in getattr(cat, "PROGRAMS", {}):
            ctrl_prog = cat.program(prog.name)
            if getattr(prog, "target", None):
                ctrl_prog.target = prog.target
            _pool_compile_prog(ctrl_prog, cat, out, control=True, check_lock=False, fresh=fresh)
        fp = fingerprint_and_lint(out, prog.name)
        manifest.write(prog, meta, fp, out)
        return tag, True, ""
    except Exception as e:  # noqa: BLE001
        return tag, False, f"{type(e).__name__}: {e}"
    finally:
        for k, prev in saved_env.items():
            if prev is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = prev


def _pool_compile_one(task):
    """Compile one (tag, cat_path, name, out, control, sibling, check_lock[, target[, fresh]]) inside a warm worker."""
    tag, cat_path, name, out, control, is_sibling, check_lock = task[:7]
    target_override = task[7] if len(task) > 7 else None
    fresh = bool(task[8]) if len(task) > 8 else False
    try:
        cat = _pool_get_catalog(cat_path)
        prog = cat.program(name)
        if target_override:
            prog.target = target_override
        if is_sibling:
            from .._oracle.interp import sibling as _sibling
            prog = _sibling(prog)
        _pool_compile_prog(prog, cat, out, control=control, check_lock=check_lock, fresh=fresh)
        return tag, True, ""
    except Exception as e:  # noqa: BLE001
        return tag, False, f"{type(e).__name__}: {e}"


def _worker_loop():
    """Persistent JSON-lines compile worker: redirects stdout->stderr so DSL warnings never corrupt the
    reply channel, imports cutlass once, then compiles tasks streamed on stdin."""
    reply_fd = os.dup(1)
    os.dup2(2, 1)
    reply = os.fdopen(reply_fd, "w", buffering=1)
    _pool_init()
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        task = json.loads(line)
        if isinstance(task, dict):
            tag, ok, err = _pool_build_aot_one(task)
        else:
            tag, ok, err = _pool_compile_one(task)
        reply.write(json.dumps([tag, ok, err]) + "\n")
        reply.flush()


def compile_batch(tasks, jobs=1, *, target=None, fresh=False):
    """Compile a batch of ``(tag, cat_path, name, out, control, sibling, check_lock[, target])`` tuples
    using ``min(jobs, len(tasks))`` persistent worker subprocesses (importing cutlass once per worker,
    immune to ``__main__``/<stdin>/CUDA parent state).  Returns ``[(tag, [err_lines])]`` for failures."""
    if not tasks:
        return []
    import queue
    import subprocess
    from collections import OrderedDict
    from .._core.catalog import load_catalog

    # Group tasks by their effective CUDA target so every worker subprocess receives an explicit
    # CUTE_DSL_ARCH before importing cutlass (required when CUDA_VISIBLE_DEVICES="" in a clean env,
    # where cutlass 4.9.1 would otherwise default to sm_100a regardless of the program's target).
    groups: OrderedDict[str, list[list]] = OrderedDict()
    cat_cache: dict[str, object] = {}
    for raw in tasks:
        t = list(raw)
        eff = str(target) if target else (str(t[7]) if len(t) > 7 and t[7] else None)
        if not eff:
            cp = t[1]
            cat = cat_cache.get(cp)
            if cat is None:
                cat = load_catalog(cp)
                cat_cache[cp] = cat
            try:
                eff = str(getattr(cat.program(t[2]), "target", None) or "sm_120a")
            except Exception:
                eff = "sm_120a"
        groups.setdefault(eff, []).append(t)

    fails = []
    flk = threading.Lock()
    pkg = __package__.rsplit(".", 1)[0]
    cmd = [sys.executable, "-m", f"{pkg}._device.compile", "--worker"]
    base_env = dict(os.environ)
    sp = [p for p in sys.path if p]
    if base_env.get("PYTHONPATH"):
        sp.append(base_env["PYTHONPATH"])
    if sp:
        base_env["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(sp))

    for eff_target, grp_tasks in groups.items():
        n = max(1, min(int(jobs), len(grp_tasks)))
        q = queue.Queue()
        for t in grp_tasks:
            q.put(t)
        env = compile_subprocess_env(eff_target, base_env=base_env, fresh=fresh)

        def _run_worker(q=q, env=env):
            import tempfile
            err_fh = tempfile.TemporaryFile(mode="w+t", encoding="utf-8", errors="replace")
            p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err_fh,
                                 text=True, env=env)
            try:
                while True:
                    try:
                        task = q.get_nowait()
                    except queue.Empty:
                        break
                    p.stdin.write(json.dumps(task) + "\n")
                    p.stdin.flush()
                    line = p.stdout.readline()
                    if not line:
                        err_fh.flush()
                        err_fh.seek(0)
                        err = (err_fh.read() or "worker exited unexpectedly")[-400:]
                        with flk:
                            fails.append((task[0], [err]))
                        break
                    tag, ok, err = json.loads(line)
                    if not ok:
                        with flk:
                            fails.append((tag, [err]))
            finally:
                try:
                    p.stdin.close()
                except Exception:
                    pass
                p.wait(timeout=30)
                err_fh.close()

        threads = [threading.Thread(target=_run_worker) for _ in range(n)]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
    return fails


def active_cutlass_arch() -> str | None:
    """Return the arch cached by ``cutlass`` if already imported in this process, else None."""
    if "cutlass" not in sys.modules:
        return None
    try:
        from cutlass.cutlass_dsl import CuTeDSL
        envar = getattr(CuTeDSL._get_dsl(), "envar", None)
        if envar is not None and getattr(envar, "arch", None):
            return str(envar.arch)
    except Exception:
        pass
    try:
        from cutlass.base_dsl.env_manager import EnvironmentVarManager
        a = getattr(EnvironmentVarManager(), "arch", None)
        if a:
            return str(a)
    except Exception:
        pass
    try:
        from cutlass.base_dsl.env_manager import get_arch
        a = get_arch()
        return str(a) if a else None
    except Exception:
        pass
    return os.environ.get("CUTE_DSL_ARCH") or "__imported_unknown__"


def compile_external_cute_to_c(fn, fake_args, out_dir: str, *, name: str, target: str, options: str):
    """Compile an external ``@cute.jit`` function on CPU and export its C-ABI object + header."""
    import cutlass.cute as cute

    prev_arch = os.environ.get("CUTE_DSL_ARCH")
    prev_ext = os.environ.get("CUTE_DSL_USE_EXTENSION_COMPILER")
    os.environ["CUTE_DSL_ARCH"] = resolve_compile_arch(target)
    if cute_ext_compile_disabled():
        os.environ["CUTE_DSL_USE_EXTENSION_COMPILER"] = "0"
    eff_options = str(options or "").strip()
    eff_divmod = divmod_semantics()
    if eff_divmod is not None and "--divmod-semantics" not in eff_options:
        eff_options = f"{eff_options} --divmod-semantics={eff_divmod}".strip()
    try:
        sanitize_cute_callable(fn)
        compile_fn = _cute_compile_fn(cute, frontend_next=False)
        compiled = compile_fn(fn, *fake_args, options=eff_options)
        compiled.export_to_c(file_path=str(out_dir), file_name=name, function_prefix=name)
        return compiled
    finally:
        if prev_arch is None:
            os.environ.pop("CUTE_DSL_ARCH", None)
        else:
            os.environ["CUTE_DSL_ARCH"] = prev_arch
        if prev_ext is None:
            os.environ.pop("CUTE_DSL_USE_EXTENSION_COMPILER", None)
        else:
            os.environ["CUTE_DSL_USE_EXTENSION_COMPILER"] = prev_ext


def make_cute_fake_args(arg_specs: list[dict[str, Any]], default_scalars: dict[str, int | float] | None = None):
    """Synthesize CuTe symbolic fake tensors, scalar dummies, and a fake CUstream from manifest arg specs."""
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import make_fake_compact_tensor

    dt_map = {
        "float32": cutlass.Float32,
        "bfloat16": cutlass.BFloat16,
        "float16": cutlass.Float16,
        "int32": cutlass.Int32,
        "uint32": cutlass.Uint32,
        "int64": cutlass.Int64,
        "uint16": cutlass.Uint16,
        "uint8": cutlass.Uint8,
        "float8_e4m3fn": cutlass.Float8E4M3FN,
        "float8_e5m2": cutlass.Float8E5M2,
        "float8_e8m0fnu": cutlass.Float8E8M0FNU,
        "float4_e2m1fn": cutlass.Float4E2M1FN,
    }
    sc_defaults = dict(default_scalars or {})
    sym_dims: dict[str, Any] = {}
    out: list[Any] = []
    for spec in arg_specs:
        dt = dt_map[str(spec["dtype"])]
        if spec["kind"] == "number":
            val = sc_defaults.get(spec["name"], 1.0 if spec["dtype"] in ("float32", "float16") else 1)
            out.append(dt(val))
            continue
        dims_list = list(spec.get("dims") or ())
        shape = []
        for idx, d in enumerate(dims_list):
            if isinstance(d, int):
                shape.append(d)
            else:
                if d not in sym_dims:
                    if idx == len(dims_list) - 1 and spec["dtype"] == "float4_e2m1fn":
                        div = 32
                    elif idx == len(dims_list) - 1 and spec["dtype"] in ("float32", "bfloat16", "float16"):
                        div = 4
                    else:
                        div = 1
                    sym_dims[d] = cute.sym_int32(divisibility=div) if div > 1 else cute.sym_int32()
                shape.append(sym_dims[d])
        ndim = len(shape)
        stride_order = tuple(reversed(range(ndim)))
        align = 1 if spec["name"] == "key_mask" else 16
        out.append(make_fake_compact_tensor(dt, tuple(shape), stride_order=stride_order, assumed_align=align))
    out.append(cuda_driver.CUstream(0))
    return tuple(out)


if __name__ == "__main__":
    main(sys.argv[1:])
