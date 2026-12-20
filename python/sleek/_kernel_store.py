# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""On-disk compiled-kernel store, shared-library linker/loader, and file lock for `sleek.kernels`."""
import fcntl
import functools
import hashlib
import json
import os
import re
import shutil
import subprocess
import threading
import time
from pathlib import Path

_EXPORT = "func"
_lock = threading.Lock()
_LOADED = []           # (library handles, TVM-FFI modules): never unloaded (a loaded kernel may be held anywhere)
_PTX_LINE = re.compile(r"^\s*\.(version|target)\s", re.MULTILINE)


class Store:
    def __init__(self, root):
        self.root = Path(root)
        self.objects, self.index, self.locks = self.root / "objects", self.root / "index", self.root / "locks"

    def object(self, key):
        return self.objects / f"{key}.o"

    def ptx(self, key):
        """The stored kernel's PTX, kept from its compile; the index entry's `ptx_sha256` is its fingerprint."""
        return self.objects / f"{key}.ptx"

    def entry(self, key):
        p = self.index / f"{key}.json"
        try:
            return json.loads(p.read_text())
        except (OSError, ValueError):
            return None

    def entries(self):
        """The index entries that parse (`unreadable()` lists the others)."""
        return self._scan()[0]

    def unreadable(self):
        """The index files that do not parse, [{"key", "name": None, "error"}]: `verify`, `ptx_report` and `ls` name them, `gc`
        drops them ( a truncated entry passed verify while `load` still served its object)."""
        return self._scan()[1]

    def _scan(self):
        out, bad = [], []
        if not self.index.is_dir():
            return out, bad
        for p in sorted(self.index.glob("*.json")):
            try:
                out.append(json.loads(p.read_text()))
            except ValueError as e:
                bad.append({"key": p.stem, "name": None, "error": f"index/{p.name} does not parse: {type(e).__name__}: {e}"[:300]})
        return out, bad

    def lock(self, key):
        self.locks.mkdir(parents=True, exist_ok=True)
        return _FileLock(self.locks / f"{key}.lock")

    def shared(self, key):
        return self.objects / f"{key}.so"

    def load(self, key):
        """The stored kernel, or None (absent, or not committed by its index entry). through TVM-FFI from the object
        linked into a shared library (`_link`, beside the object; linked here for an entry stored without one), with the DSL's
        runtime library and TVM-FFI's loaded first: no DSL Python. Without a linker, the DSL's loader."""
        o = self.object(key)
        if not (self.index / f"{key}.json").exists() or not o.exists():
            return None
        so = self.shared(key)
        if so.exists() or _link(o, so):
            libs = _runtime_libraries()
            if libs is not None:
                return _load_shared(so, libs)
        import cutlass.cute as cute
        return cute.runtime.load_module(str(o), enable_tvm_ffi=True)[_EXPORT]

    def save(self, key, compiled, meta, ptx):
        """Store a compiled kernel: its object, the object linked into a shared library, its PTX (`ptx`, the text its compile
        kept alongside the object), then the index entry, which commits them (with `object_sha256` and `ptx_sha256`). A kernel without PTX
        is refused: every stored kernel has a fingerprint."""
        if not _is_ptx(ptx):
            raise RuntimeError(f"sleek.kernels: {meta.get('name')} ({key[:16]}): its compile kept no PTX ({_what(ptx)}), so the "
                               "store cannot fingerprint it (the build returned an object no compile in it made, or the DSL kept none)")
        data = ptx.encode("utf-8")
        for d in (self.objects, self.index):
            d.mkdir(parents=True, exist_ok=True)
        o = self.object(key)
        tmp = o.with_suffix(f".o.tmp.{os.getpid()}.{threading.get_ident()}")
        compiled.export_to_c(object_file_path=str(tmp), function_name=_EXPORT)
        _fsync_replace(tmp, o)
        _link(o, self.shared(key))
        self._write_ptx(key, data)
        meta = dict(meta, key=key, object=o.name, size=o.stat().st_size, created=time.time(),
                    object_sha256=_sha256(o.read_bytes()), ptx_sha256=_sha256(data))
        self._write_entry(key, meta)

    def _write_ptx(self, key, data):
        """Write the PTX's bytes (UTF-8, as hashed: never through the locale's encoding)."""
        p = self.ptx(key)
        tmp = p.with_suffix(f".ptx.tmp.{os.getpid()}.{threading.get_ident()}")
        tmp.write_bytes(data)
        _fsync_replace(tmp, p)

    def _write_entry(self, key, meta):
        j = self.index / f"{key}.json"
        tmpj = j.with_suffix(f".json.tmp.{os.getpid()}.{threading.get_ident()}")
        tmpj.write_text(json.dumps(meta, indent=1, sort_keys=True))
        _fsync_replace(tmpj, j)

    def remove(self, key):
        for p in (self.index / f"{key}.json", self.object(key), self.shared(key), self.ptx(key), self.locks / f"{key}.lock"):
            try:
                p.unlink()
            except FileNotFoundError:
                pass


def _linker():
    """The C compiler driver that links a stored object into a shared library (`$CC`, else `cc`), or None."""
    return shutil.which(os.environ.get("CC") or "cc")


def _link(obj, so):
    """Link a stored object into a shared library (`cc -shared`: its undefined symbols are the DSL runtime's and TVM-FFI's,
    loaded globally before it); True when the library exists afterwards. Written beside the object, atomically."""
    cc = _linker()
    if cc is None:
        return False
    tmp = so.with_suffix(f".so.tmp.{os.getpid()}.{threading.get_ident()}")
    r = subprocess.run([cc, "-shared", "-o", str(tmp), str(obj)], capture_output=True, text=True)
    if r.returncode != 0 or not tmp.exists():
        tmp.unlink(missing_ok=True)
        return False
    _fsync_replace(tmp, so)
    return True


def _runtime_libraries():
    """The DSL runtime's and TVM-FFI's shared libraries, as the DSL names them (`cutlass.runtime.find_runtime_libraries`),
    recorded with the toolchain (so read without importing the DSL); falls back to ``SLEEK_RUNTIME_LIBS`` or
    ``/opt/sleek/lib/libcute_dsl_runtime.so`` in runtime-only containers without ``nvidia-cutlass-dsl`` installed."""
    import importlib.metadata
    env = os.environ.get("SLEEK_RUNTIME_LIBS")
    if env:
        libs = [p for p in env.split(os.pathsep) if p and Path(p).is_file()]
        if libs:
            return libs
    from . import kernels
    try:
        libs = kernels.toolchain_record().get("runtime_libraries")
        if libs:
            return libs
    except importlib.metadata.PackageNotFoundError:
        pass
    for cand in (Path("/opt/sleek/lib/libcute_dsl_runtime.so"),):
        if cand.is_file():
            return [str(cand)]
    return None


def _load_shared(so, libs):
    import ctypes

    import tvm_ffi
    with _lock:
        if not _LOADED or _LOADED[0][0] != libs:
            _LOADED.insert(0, (libs, [ctypes.CDLL(p, mode=ctypes.RTLD_GLOBAL) for p in libs]))
    m = tvm_ffi.load_module(str(so))
    _LOADED.append((str(so), m))
    return m[_EXPORT]


def _sha256(b):
    return hashlib.sha256(b).hexdigest()


def _is_ptx(text):
    """Whether `text` is a PTX module (a str with its `.version` and `.target` directives), not what the DSL leaves when it kept
    no file (a placeholder such as "PTX")."""
    return isinstance(text, str) and {m.group(1) for m in _PTX_LINE.finditer(text)} == {"version", "target"}


def _what(x):
    return f"{type(x).__name__} {x!r:.40}" if x is not None else "None"


def _fsync_replace(tmp, final):
    with open(tmp, "rb") as f:
        os.fsync(f.fileno())
    os.replace(tmp, final)


class _FileLock:
    def __init__(self, path):
        self.path = path

    def __enter__(self):
        self.f = open(self.path, "a")
        fcntl.flock(self.f, fcntl.LOCK_EX)
        return self

    def __exit__(self, *exc):
        fcntl.flock(self.f, fcntl.LOCK_UN)
        self.f.close()


@functools.cache
def store():
    return Store(os.environ.get("SLEEK_KERNELS") or Path.home() / ".cache" / "sleek" / "kernels")
