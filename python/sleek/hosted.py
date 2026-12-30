# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""`sleek.hosted`: Sleek hosts the DSL's exported kernels.

    k = sleek.hosted.kernel("up_projection")         # the stored object; built once (`python -m sleek.dsl build`, GPU hidden)
    run = k.prepare(a=a, b=b, a_sf=a_sf, b_sf=b_sf, c=c, q=q, q_sf=q_sf)      # every check of the manifest, once
    run()                                             # one launch on the current stream; in a graph capture too
    k(a=a, ...)                                       # prepare, then launch (the checks every call)

**The object** is the DSL's own exported object (`export_to_c`: the `.o`, its C header and its manifest, docs/dsl/MANIFEST.md),
the one the baselines verified. Sleek calls its C entry point (the header's `cute_dsl_<prefix>_wrapper` does the same): the
argument structs (`{data, dynamic_shapes[], dynamic_strides[]}`) and the argument array are built once at prepare time; a
launch writes the current stream into its slot and makes one C call. No TVM-FFI (an object that takes device tensors
through TVM-FFI is a different kernel, 01-host.md) and no torch.

**The store:** Sleek's kernel store, under `dsl/` (`<store>/dsl/objects/<key>.o|.h|.so|.ptx`, `<store>/dsl/index/<key>.json`;
the TVM-FFI store's `verify` and `gc` do not see it). The key is `sleek.kernels.key_of`'s (the closure of this module, which
reaches the whole of Sleek's package and so the generator; the toolchain, with the DSL's version) with the **plan slot**
holding the program's identity, `{program, program_hash, plan_hash, target, dsl_version, source_hash}`
(docs/dsl/CARRYOVER.md): a change to the program, its plan, the target, the DSL or the generator's source is a new key.

**Verified** means: the stored PTX's kernel entry has the fingerprint (bag and norm) of a checked-in baseline
(`baselines/<program>.json`, computed again at every load) or of an oracle-verified local record
(`local_verified/`, written by `verify_local_kernel()`), the fence lint passes it, and the build's control failed the
lint. Anything else is refused with `UnverifiedError`: `kernel()` has no `unverified=` bypass. Unfenced race controls
for verification tests are derived solely from verified instances through the internal control hook.

**The checks** (`check_arguments`, at prepare): every argument named, no other; each tensor on the device; its dtype the
manifest's (8- and 4-bit codes and scale bytes may also be `uint8`, as the DSL's own harness allocates them); data
arguments 2-D `(rows, cols)` or 3-D `(rows, cols, 1)`, unit stride along the manifest's contiguous dim, 16-byte aligned,
the other strides multiples of 16 bytes; scales 1-D, contiguous, aligned, of the manifest's size; a tap one float32; every
program dim the same extent in every argument that has it, and a multiple of its `extents` entry (the error names the dim
and the manifest's `why`). Each refusal is an `ArgumentError` (or its `ExtentError`) naming the argument or the dim, before
any launch. A tap's target is zeroed on the stream before each launch; `max_active_clusters` is the device's SM count.
"""
import ctypes
import hashlib
import importlib.util
import json
import os
import re
import shutil
import sys
import tempfile
import threading
from pathlib import Path

from . import _capture, _hosted_launch, _native
from ._hosted_launch import (  # noqa: F401
    _C_TYPES,
    _CODE_BYTES,
    _CObject,
    _LIBS,
    _SM,
    _dtype_ok,
    _header,
    _launch_mac,
    _sm_count,
    _struct_type,
    AliasError,
    ArgumentError,
    ExtentError,
    Kernel,
    Launch,
    LaunchCache,
    MANIFEST_SCHEMAS,
    ManifestError,
    UnverifiedError,
    alias_refusal,
    check_arguments,
    extent_refusal,
    known_manifest,
)

__all__ = ["kernel", "is_cached", "Kernel", "Launch", "LaunchCache", "ArgumentError", "ExtentError", "AliasError", "UnverifiedError", "check_arguments",
           "extent_refusal", "alias_refusal", "identity", "resolve_target", "store", "ensure", "ensure_many",
           "launch_stats", "reset_launch_stats", "record_class_launch",
           "native_extension_path", "preload_runtime_lib"]

_lock = threading.Lock()
_KERNELS = {}          # (program, catalog, target) -> Kernel, this process


# ----------------------------------------------------------------------------------------------------- identity, store
def _dsl_object(program):
    """The compile function the store keys DSL objects on. Never called: the key is this module's closure and the plan
    slot (the program's identity); the object comes from `python -m sleek.dsl build`."""
    raise NotImplementedError


def resolve_target(target=None, fallback=None):
    """Resolve the effective CUDA target for ``sleek.hosted`` when ``target`` is omitted.

    Resolution order:
      1. Explicit ``target`` argument (never overridden — preserves strict active-device mismatch refusal).
      2. ``SLEEK_TARGET`` environment variable (when non-empty).
      3. Active CUDA device architecture: ``sm_100a`` / ``sm_103a`` (SM10x family) -> ``sm_100f``;
         ``sm_120a`` -> ``sm_120a``.
      4. ``fallback`` (e.g. ``prog.target``) when no CUDA device is active / CPU-only.
    """
    from .ptx import resolve_target as _resolve_target
    from .dsl._verify import records as _rec

    return _resolve_target(
        target,
        fallback=fallback,
        sm10_family=True,
        device_arch_fn=_rec.active_device_arch,
    )


def identity(program, catalog=None, target=None):
    """(the core program, its identity): CARRYOVER's keys and the program's name. Pure: no cutlass import.

    A catalog that keeps its own locks (``LOCKS``: a project that declares its programs) must hold both
    this program's numeric lock (``<name>.numeric.lock.json``) and its target schedule lock
    (``<target>/<name>.lock.json``), and the plan must equal both (E-LOCK naming the field, before any build or
    launch): the store may already hold the object, built from another catalog's same program, so the build's own
    lock check is not enough."""
    from importlib.metadata import PackageNotFoundError, version

    from sleek.dsl._core.base import EmitError
    from sleek.dsl._core.catalog import load_catalog
    from sleek.dsl._core.paths import lock_path_for, numeric_lock_path_for, source_hash
    from sleek.dsl._core.plan.core import make_plan
    cat = load_catalog(catalog)
    prog = cat.program(program)
    eff_target = resolve_target(target, fallback=getattr(prog, "target", None))
    if eff_target is not None:
        prog.target = eff_target
    plan = make_plan(prog)
    own = getattr(cat, "LOCKS", None)
    if own is not None:
        num_path = Path(numeric_lock_path_for(own, program))
        if not num_path.exists():
            raise EmitError("E-LOCK-MISSING", f"{program}: the catalog {cat.__file__} keeps its locks in {own}, and "
                            f"{num_path.name} is not there", None,
                            f"python -m sleek.dsl refresh {program} --catalog {cat.__file__} writes it; commit it")
        plan.check_numeric_lock(json.loads(num_path.read_text()))
        sched_path = Path(lock_path_for(own, program, plan["target"]))
        if not sched_path.exists():
            raise EmitError("E-LOCK-MISSING", f"{program}: the catalog {cat.__file__} keeps its locks in {own}, and "
                            f"{plan['target']}/{sched_path.name} is not there", None,
                            f"python -m sleek.dsl refresh {program} --catalog {cat.__file__} writes it; commit it")
        plan.check_schedule_lock(json.loads(sched_path.read_text()))
    try:
        dsl_ver = version("nvidia-cutlass-dsl")
    except PackageNotFoundError:
        dsl_ver = os.environ.get("SLEEK_PRECOMPILED_DSL_VERSION") or "runtime"
    return prog, {"program": program, "program_hash": plan["program.core"], "plan_hash": plan.hash(),
                  "numeric_hash": plan.numeric_hash(),
                  "target": plan["target"], "dsl_version": dsl_ver,
                  "source_hash": source_hash(), "fp_schema": 2}


def store():
    """Sleek's kernel store's `dsl/` part."""
    from ._kernel_store import Store, store as kstore
    return Store(kstore().root / "dsl")


def _sha256(b):
    return hashlib.sha256(b).hexdigest()


_VERIFICATION_STATS = {"committed": 0, "local": 0, "unverified": 0, "control": 0}
_VERIFICATION_PROGRAMS = {"committed": set(), "local": set(), "unverified": set(), "control": set()}
_CLASS_STATS = {"exact": 0, "exact-on-product": 0, "bound": 0, "attested": 0, "contract": 0}
_CLASS_PROGRAMS = {"exact": set(), "exact-on-product": set(), "bound": set(), "attested": set(), "contract": set()}


def _record_control_launch(program: str) -> None:
    """Internal hook recording an unfenced race-control launch for verification tests."""
    with _lock:
        _VERIFICATION_STATS["control"] += 1
        _VERIFICATION_PROGRAMS["control"].add(str(program))


def record_class_launch(program: str, record_class: str, *, source: str = "local", count_source: bool = True) -> None:
    """Record a verified/attested kernel load/launch by Schema-3 verification class."""
    cls = str(record_class or "bound")
    if cls not in _CLASS_STATS:
        cls = "bound"
    with _lock:
        _CLASS_STATS[cls] += 1
        _CLASS_PROGRAMS[cls].add(str(program))
        if count_source and source in _VERIFICATION_STATS:
            _VERIFICATION_STATS[source] += 1
            _VERIFICATION_PROGRAMS[source].add(str(program))


def launch_stats():
    """Return process-wide kernel verification load counts: by source and by Schema-3 record class."""
    with _lock:
        return {
            "committed": int(_VERIFICATION_STATS["committed"]),
            "local": int(_VERIFICATION_STATS["local"]),
            "unverified": int(_VERIFICATION_STATS["unverified"]),
            "control": int(_VERIFICATION_STATS["control"]),
            "attested": int(_CLASS_STATS["attested"]),
            "by_class": {k: int(v) for k, v in _CLASS_STATS.items()},
            "by_class_programs": {k: sorted(v) for k, v in _CLASS_PROGRAMS.items()},
            "local_programs": sorted(_VERIFICATION_PROGRAMS["local"]),
            "unverified_programs": sorted(_VERIFICATION_PROGRAMS["unverified"]),
            "control_programs": sorted(_VERIFICATION_PROGRAMS["control"]),
        }


def reset_launch_stats():
    """Reset process-wide kernel verification counters (for tests)."""
    with _lock:
        for k in _VERIFICATION_STATS:
            _VERIFICATION_STATS[k] = 0
            _VERIFICATION_PROGRAMS[k].clear()
        for k in _CLASS_STATS:
            _CLASS_STATS[k] = 0
            _CLASS_PROGRAMS[k].clear()


def _local_verified_dir(st):
    return Path(st.root) / "local_verified"


def _local_verified_path(st, norm, bag, target):
    if not target or not str(target).strip():
        raise ValueError("sleek.hosted: target is required for local verification records")
    t = re.sub(r"[^a-zA-Z0-9_.-]+", "_", str(target))
    return _local_verified_dir(st) / t / f"{norm}_{bag}.json"


def record_local_verification(program, key, norm, bag, *, target, check_summary="local verification",
                              oracle="gpu_oracle", toolchain=None, shapes=None, seeds=None,
                              plan_hash="", numeric_hash="", lint=None, deterministic=None):
    """Persist an oracle-backed C5 schema-2 local verification record keyed by (norm, bag, target)."""
    from .dsl._verify import records as _rec
    if not target or not str(target).strip():
        raise UnverifiedError(f"sleek.hosted.record_local_verification: {program} requires an explicit target")
    if not oracle or not str(oracle).strip():
        raise UnverifiedError(f"sleek.hosted.record_local_verification: {program} requires a non-empty oracle summary")
    st = store()
    p = _local_verified_path(st, norm, bag, target)
    if toolchain is None:
        try:
            from ._kernel_store import toolchain as _toolchain
            toolchain = _toolchain()
        except (ImportError, OSError, RuntimeError, ValueError):  # optional toolchain probe metadata
            toolchain = {}
    dev = _rec.active_device_arch() or str(target)
    rec = _rec.make_record(
        program=program,
        target=str(target),
        norm=norm,
        bag=bag,
        plan=str(plan_hash or key),
        lint=dict(lint or {}),
        oracle=str(oracle),
        device=dev,
        toolchain=toolchain,
        why=str(check_summary),
        shapes=shapes,
        seeds=seeds,
        deterministic=deterministic,
        numeric_hash=str(numeric_hash or ""),
    )
    rec["key"] = key
    rec["oracle"] = str(oracle)
    rec["check"] = str(check_summary)
    return _rec.write_record(p, rec)


class _OracleRunner:
    """Private launcher for ``dsl._verify.verify_one`` to execute a freshly built `.so` on seeded inputs before recording."""

    def __init__(self, st, key, man):
        self.name = man.get("program", "oracle_probe")
        self.manifest = man
        self._obj = _CObject(st.shared(key), (st.objects / f"{key}.h").read_text())
        self._raster = any(a["name"] == "raster_m" for a in man["launch_arguments"])
        self._mac = any(a["name"] == "max_active_clusters" for a in man["launch_arguments"])

    def __call__(self, **tensors):
        _, plan = check_arguments(self.manifest, tensors)
        extra = ([_sm_count()] if self._mac else []) + ([0] if self._raster else [])
        Launch(self, plan, extra)()


def _ptx_module_norm_bag(ptx_path) -> tuple[str, str]:
    """Multi-entry PTX (norm, bag) matching ``sleek.dsl._device.compile.fingerprint_and_lint`` (Stage 0.1).

    Single-entry PTX returns the entry's ``(hash_norm, hash_bag)`` unchanged; multi-entry PTX hashes
    the sorted list of all entry hashes so every kernel in a multi-kernel module is covered.
    """
    from sleek_ptx import ptx_fingerprint as pf
    fps = pf.fingerprint(str(ptx_path))
    entries = [f for f in fps.values() if f["kind"] == "entry"]
    if not entries:
        raise StopIteration("no kernel entry in PTX")
    if len(entries) == 1:
        return entries[0]["hash_norm"], entries[0]["hash_bag"]
    norm = hashlib.sha256("\n".join(sorted(f["hash_norm"] for f in entries)).encode()).hexdigest()[:16]
    bag = hashlib.sha256("\n".join(sorted(f["hash_bag"] for f in entries)).encode()).hexdigest()[:16]
    return norm, bag


def verify_local_kernel(program, catalog, *, target=None, check_fn=None, check_summary="local verification"):
    """Explicitly build, fence-lint, GPU-oracle-verify, and locally record a dynamically generated DSL program.

    Refuses during CUDA Graph capture (``CaptureError``). Delegates oracle verification to the single
    unified verifier ``sleek.dsl._verify.verify_one`` (C5; zero duplicate verifier code in ``hosted``).
    Subsequent ``kernel(program, catalog=catalog)`` calls load the verified record strictly by content
    ``(norm, bag, target)``.
    """
    from . import CaptureError, _capture
    from sleek_ptx import fence_lint as fl
    from .dsl._verify import records as _rec
    from .dsl._verify import verify_one as _vo

    if _capture.depth > 0:
        raise CaptureError(
            f"sleek.hosted.verify_local_kernel: cannot verify {program!r} during CUDA Graph capture; "
            "call plan()/prepare() eagerly before capture"
        )
    st, key, entry, _ = ensure(program, catalog) if target is None else ensure(program, catalog, target=target)
    ptx_path = st.ptx(key)
    man = known_manifest(entry["manifest"])
    target = man.get("target")
    if not target:
        raise UnverifiedError(f"sleek.hosted.verify_local_kernel: {program} manifest has no target")
    dev_arch = _rec.active_device_arch()
    if dev_arch is not None and not _rec.target_matches_device(target, dev_arch):
        raise UnverifiedError(
            f"sleek.hosted.verify_local_kernel: {program} built for {target!r} cannot verify on active device {dev_arch!r}"
        )
    try:
        norm, bag = _ptx_module_norm_bag(ptx_path)
    except (OSError, StopIteration) as exc:
        raise RuntimeError(f"sleek.hosted: {program}: no kernel entry in stored PTX") from exc
    man_nh = str(man.get("numeric_hash") or "")
    existing = _rec.find_verified(norm, bag, target, [_local_verified_dir(st)], numeric_hash=man_nh or None)
    if existing is None:
        text = Path(ptx_path).read_text()
        reports = fl.lint_text(text)
        lint = fl.verdict(reports)
        ctl = (man.get("lint") or {}).get("unfenced_control")
        family = man.get("family", "gemm")
        if not fl.lint_accepts(lint, ctl, sum(r["releases"] for r in reports), family, fl.async_free(text)):
            raise UnverifiedError(
                f"sleek.hosted.verify_local_kernel: {program} failed fence lint ({lint!r}, control {ctl!r})"
            )
        shapes = seeds = None
        if check_fn is not None:
            res = check_fn(st, key, man)
            oracle_desc = str(res) if isinstance(res, str) and res.strip() else f"custom check_fn ({check_summary})"
        else:
            vres = _vo.verify_compiled_kernel(
                program, catalog, _OracleRunner(st, key, man), man, error_cls=UnverifiedError
            )
            oracle_desc = vres["oracle"]
            shapes = vres.get("shapes")
            seeds = vres.get("seeds")
        record_local_verification(
            program, key, norm, bag, target=target, check_summary=check_summary,
            oracle=oracle_desc, shapes=shapes, seeds=seeds,
            plan_hash=str(man.get("plan_hash", "")),
            numeric_hash=man_nh,
            lint={"lint": lint, "control_lint": ctl},
        )
    return kernel(program, catalog=catalog, target=target)


def _verdict_full(name, ptx_path, manifest, catalog=None, *, check_device=True):
    """(status, detail, record): strictly content-keyed C5 lookup by ``(norm, bag, target)``.

    Never looks up by filename or program name, and never falls back from a consumer catalog's
    baselines directory to Sleek's ``BASELINES``. Also verifies active GPU target compatibility.
    """
    from sleek.dsl._core.catalog import load_catalog
    from sleek.dsl._core.paths import BASELINES, baselines_of
    from sleek_ptx import fence_lint as fl
    from .dsl._verify import records as _rec
    target = manifest.get("target")
    if not target:
        return "no target", "manifest does not specify a CUDA target", None
    if check_device:
        dev_arch = _rec.active_device_arch()
        if dev_arch is not None and not _rec.target_matches_device(target, dev_arch):
            return "target mismatch", f"kernel target {target!r} does not match active device {dev_arch!r}", None
    else:
        dev_arch = None
    try:
        norm, bag = _ptx_module_norm_bag(ptx_path)
    except (OSError, StopIteration):
        return "not built", "no kernel entry in the stored PTX", None
    from sleek.dsl._core.paths import BASELINES, CATALOG
    if catalog is None:
        cbase = BASELINES
        search_dirs = [BASELINES]
    else:
        cat_mod = load_catalog(catalog)
        cat_file = getattr(cat_mod, "__file__", None) or ""
        if cat_file and os.path.realpath(cat_file) == os.path.realpath(CATALOG):
            cbase = BASELINES
            search_dirs = [BASELINES]
        else:
            cbase = getattr(cat_mod, "BASELINES", None)
            search_dirs = [cbase] if cbase else []
    req_contracts = tuple(manifest.get("contracts") or ())
    man_nh = str(manifest.get("numeric_hash") or "") or None
    local_dirs = [_local_verified_dir(store())]
    hit = (
        _rec.find_verified(norm, bag, target, search_dirs, required_contracts=req_contracts, numeric_hash=man_nh)
        if search_dirs
        else None
    )
    is_local = False
    if hit is not None:
        _, base = hit
    else:
        lhit = _rec.find_verified(norm, bag, target, local_dirs, required_contracts=req_contracts, numeric_hash=man_nh)
        if lhit is not None:
            is_local = True
            _, base = lhit
        else:
            # Fall back to PTX-only lookup so an existing record with a different numeric_hash
            # still reports "numeric mismatch" instead of "no baseline".
            fb = (
                _rec.find_verified(norm, bag, target, search_dirs, required_contracts=req_contracts)
                if (man_nh and search_dirs)
                else None
            )
            if fb is None and man_nh:
                fb = _rec.find_verified(norm, bag, target, local_dirs, required_contracts=req_contracts)
            if fb is not None:
                _, base = fb
            else:
                drift = (
                    _rec.diagnose_toolchain_drift(
                        name,
                        target,
                        search_dirs,
                        norm=norm,
                        bag=bag,
                        plan_hash=str(manifest.get("plan_hash") or "") or None,
                        numeric_hash=man_nh,
                        required_contracts=req_contracts,
                    )
                    if search_dirs
                    else None
                )
                if drift is not None:
                    drift_detail, drift_rec = drift
                    return ("toolchain drift", drift_detail, drift_rec)
                return (
                    "no baseline",
                    f"no C5 verification record for norm={norm} bag={bag} target={target} in {cbase}",
                    None,
                )
    if manifest.get("numeric_hash") and base.get("numeric_hash") != manifest.get("numeric_hash"):
        return (
            "numeric mismatch",
            f"record numeric_hash {base.get('numeric_hash')!r} != manifest {manifest.get('numeric_hash')!r}",
            base,
        )
    if check_device and dev_arch is not None:
        v_cards = base.get("verified_on")
        if v_cards is not None:
            active_card = _rec.card_for_device_arch(dev_arch)
            if not isinstance(v_cards, list) or active_card is None or active_card not in v_cards:
                return (
                    "card unverified",
                    f"record verified_on={v_cards!r} does not include active card {active_card or dev_arch!r} ({dev_arch})",
                    base,
                )
    text = Path(ptx_path).read_text()
    reports = fl.lint_text(text)
    lint = fl.verdict(reports)
    ctl = (manifest.get("lint") or {}).get("unfenced_control")
    family = manifest.get("family", "gemm")
    if not fl.lint_accepts(lint, ctl, sum(r["releases"] for r in reports), family, fl.async_free(text)):
        if family != "gemm":
            return "lint", (f"the fence lint on a {family} kernel: {lint!r} with its control {ctl!r} (needs 'vacuous', "
                            "'not built' with no asynchronous shared-memory traffic in the PTX, else 'pass' and 'fail')"), base
        return "lint", f"the fence lint: kernel {lint!r} (needs 'pass'), its control {ctl!r} (needs 'fail')", base
    if is_local:
        return "local", base.get("verified", {}).get("oracle") or base.get("check", "local verification"), base
    return "equal", base.get("verified", {}).get("oracle") or base.get("verified", {}).get("check", ""), base


def _verdict(name, ptx_path, manifest, catalog=None, *, check_device=True):
    """(status, detail) wrapper around ``_verdict_full``."""
    st, detail, _ = _verdict_full(name, ptx_path, manifest, catalog=catalog, check_device=check_device)
    return st, detail


def _module_cache_dir(st):
    """Content-addressed object cache keyed by emitted module text + compile flags + target + DSL version.
    Avoids recompiling unchanged kernels whenever an unrelated DSL file changes `source_hash()`."""
    env = os.environ.get("SLEEK_DSL_MODULE_CACHE")
    return Path(env) if env else (st.root / "by_module")


def _module_cache_key(prog, art, ident):
    """Deterministic content hash of the exact emitted module and compilation inputs."""
    from .dsl._verify import records as _rec

    h = hashlib.sha256()
    parts = [
        ident["program"],
        ident["target"],
        ident["dsl_version"],
        "1" if art.plan.get("compile.fmad") is False else "0",
        "1" if prog.acc is not None else "0",
        art.module,
    ]
    ptxas_ver = _rec.active_compiler_toolchain().get("ptxas", "")
    if ptxas_ver:
        parts.append(f"ptxas={ptxas_ver}")
    max_regs = art.plan.get("compile.max_regs")
    if max_regs is not None:
        parts.append(f"max_regs={int(max_regs)}")
    min_blocks = art.plan.get("compile.min_blocks_per_mp")
    if min_blocks is not None:
        parts.append(f"min_blocks_per_mp={int(min_blocks)}")
    for p in parts:
        b = p.encode("utf-8")
        h.update(len(b).to_bytes(8, "little"))
        h.update(b)
    return h.hexdigest()[:32]


def _link_or_copy(src, dst):
    """Hardlink ``src`` -> ``dst`` when on the same filesystem to avoid duplicating objects, else copy."""
    try:
        os.link(src, dst)
    except OSError:
        shutil.copyfile(src, dst)


def _content_ident_json(ident):
    """Canonical identity JSON excluding repo-wide ``source_hash`` so unrelated edits keep the same key."""
    return json.dumps({k: v for k, v in ident.items() if k != "source_hash"}, sort_keys=True)


def _commit_built_files(
    st, program, key, meta, ident, files, ptx_src, manifest, mod_key=None, *, link_sources=False, write_module_cache=True
):
    """Atomically install built `.o`, `.h`, `.ptx`, `.so` and index entry into `st` (and optionally `by_module`)."""
    from .dsl._verify import records as _rec
    from ._kernel_store import _fsync_replace, _link
    for k, v in ident.items():
        if k not in ("program", "source_hash") and k in manifest and manifest[k] != v:
            raise RuntimeError(f"sleek.hosted: {program}: the build's manifest has {k} = {manifest[k]!r}, the "
                               f"identity {v!r} (the catalog or the generator changed during the build)")
    # Carry current source_hash on manifest when re-binding a content-identical module cache hit
    manifest = dict(manifest)
    if "source_hash" in ident:
        manifest["source_hash"] = ident["source_hash"]
    for d in (st.objects, st.index):
        d.mkdir(parents=True, exist_ok=True)
    tag = f"tmp.{os.getpid()}.{threading.get_ident()}"
    place = _link_or_copy if link_sources else shutil.copyfile
    for src, dst in ((files["o"], st.object(key)), (files["h"], st.objects / f"{key}.h"), (ptx_src, st.ptx(key))):
        t = dst.with_name(dst.name + "." + tag)
        place(src, t)
        _fsync_replace(t, dst)
    if files.get("so") and Path(files["so"]).exists():
        t = st.shared(key).with_name(st.shared(key).name + "." + tag)
        place(files["so"], t)
        _fsync_replace(t, st.shared(key))
    elif not _link(st.object(key), st.shared(key)):
        raise RuntimeError(f"sleek.hosted: {program}: could not link the object (a C compiler driver: $CC or cc)")
    entry = dict(meta, key=key, kind="sleek.dsl exported object", identity=ident, manifest=manifest,
                 compiled_by="python -m sleek.dsl build (the DSL's own compile: FrontendNext, its defaults)",
                 object_sha256=_sha256(st.object(key).read_bytes()), ptx_sha256=_sha256(st.ptx(key).read_bytes()),
                 header_sha256=_sha256((st.objects / f"{key}.h").read_bytes()))
    if mod_key:
        entry["module_cache_key"] = mod_key
    cur_ptxas = _rec.active_compiler_toolchain().get("ptxas", "")
    if cur_ptxas:
        entry["ptxas"] = cur_ptxas
    st._write_entry(key, entry)
    with _lock:
        _PRECOMPILED_IDX.pop(str(st.root.resolve()), None)
    if mod_key and write_module_cache:
        mdir = _module_cache_dir(st) / mod_key
        if not (mdir / "manifest.json").exists():
            mdir.mkdir(parents=True, exist_ok=True)
            for src, nm in ((st.object(key), "k.o"), (st.objects / f"{key}.h", "k.h"),
                            (st.ptx(key), "k.ptx"), (st.shared(key), "k.so")):
                dst = mdir / nm
                t = dst.with_name(nm + "." + tag)
                _link_or_copy(src, t)
                _fsync_replace(t, dst)
            mj = mdir / "manifest.json"
            tm = mj.with_name("manifest.json." + tag)
            tm.write_text(json.dumps(manifest, indent=1, sort_keys=True))
            _fsync_replace(tm, mj)
    return entry


def _try_module_cache(st, program, key, meta, ident, mod_key, prog=None):
    """If `by_module/<mod_key>` holds a complete cached object for this exact emitted module, materialize it into `st`."""
    mdir = _module_cache_dir(st) / mod_key
    req = {"o": mdir / "k.o", "h": mdir / "k.h", "so": mdir / "k.so"}
    ptx = mdir / "k.ptx"
    mj = mdir / "manifest.json"
    if not (mj.exists() and ptx.exists() and all(p.exists() for p in req.values())):
        return None
    try:
        manifest = json.loads(mj.read_text())
    except (OSError, ValueError) as exc:
        print(f"sleek.hosted: ignoring unreadable module-cache manifest {mj}: {exc}", file=sys.stderr)
        return None
    if not isinstance(manifest, dict):
        print(f"sleek.hosted: ignoring malformed module-cache manifest {mj}: expected JSON object", file=sys.stderr)
        return None
    if prog is not None:
        need_ctrl = _needs_unfenced_control(prog)
        ctl_val = (manifest.get("lint") or {}).get("unfenced_control")
        if (need_ctrl and ctl_val == "not built") or (not need_ctrl and ctl_val not in (None, "not built")):
            return None
        from .dsl._device import manifest as _manifest
        obj = manifest.get("object", {})
        la = {a.get("name") for a in manifest.get("launch_arguments", ())}
        bmeta = {"obj": obj.get("file", ""), "header": obj.get("header", ""), "prefix": obj.get("symbol_prefix", "")}
        if "max_active_clusters" in la:
            bmeta["mac"] = "launch"
        if "raster_m" in la:
            bmeta["raster"] = "launch"
        fresh = _manifest.describe(prog, bmeta)
        for k_keep in ("ptx", "lint", "verified"):
            if k_keep in manifest:
                fresh[k_keep] = manifest[k_keep]
        manifest = fresh
    return _commit_built_files(
        st, program, key, meta, ident, req, ptx, manifest, mod_key=mod_key, link_sources=True, write_module_cache=False
    )


def _needs_unfenced_control(prog, plan=None):
    """True when ``prog`` requires an unfenced control PTX for fence-lint verification."""
    from sleek.dsl._core.graph.program import opaque_lowp_spec as _opaque_lowp_spec
    from .dsl._device import manifest as _manifest
    abi = _manifest.program_abi(prog)
    if abi.is_gemm or prog.acc is not None:
        return True
    if plan is None:
        from sleek.dsl._core.plan.core import make_plan
        plan = make_plan(prog)
    fam = plan.get("family", abi.family)
    if fam == "grouped_gemm" and int(plan.get("grouped_gemm.stages", 1)) > 1:
        return True
    if fam == "attention" and (plan.get("attn.op") == "prefill_tc" or _opaque_lowp_spec(prog) is not None):
        return True
    if fam == "windowed_pointer" and str(plan.get("mma_op", "")).startswith("tcgen05"):
        return True
    return False


def _build_into(st, program, key, meta, ident, catalog, *, mod_key=None, prog=None):
    """Build the program's exported object in a fresh process (the DSL reads its dump settings once, at import; GPU hidden)
    and store it: the object, its header, its kernel PTX, the object linked into a shared library, then the index entry
    (with the manifest and the program's identity), which commits them."""
    from sleek.dsl._core.catalog import load_catalog
    from .dsl._device import manifest as _manifest
    from .dsl._device.compile import compile_batch, fingerprint_and_lint

    tmp_root = Path(os.environ.get("SLEEK_HOSTED_TMP") or tempfile.gettempdir())
    tmp_root.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix=f"sleek-hosted-{program}-", dir=tmp_root))
    try:
        cat = load_catalog(catalog)
        tgt = str(ident.get("target") or getattr(prog, "target", "sm_120a"))
        if prog is None:
            prog = cat.program(program)
            prog.target = tgt
        tasks = [(program, cat.__file__, program, str(out), False, False, True, tgt)]
        if _needs_unfenced_control(prog):
            tasks.append((program + " control", cat.__file__, program, str(out), True, False, False, tgt))
        fails = compile_batch(tasks, jobs=1)
        if fails:
            raise RuntimeError(f"sleek.hosted: building {program} for {tgt} failed: {fails[0]}")
        mpath = out / f"{program}.meta.json"
        bmeta = json.loads(mpath.read_text())
        fp = fingerprint_and_lint(str(out), program)
        if fp is None:
            raise RuntimeError(f"sleek.hosted: building {program} produced no PTX")
        manifest = _manifest.write(prog, bmeta, fp, str(out))
        files = {"o": out / f"{program}.o", "h": out / f"{program}.h"}
        ptxs = sorted((out / f"{program}.ptx").glob("*.ptx"))
        if not all(p.exists() for p in files.values()) or not ptxs:
            raise RuntimeError(f"sleek.hosted: building {program} produced no object/header/PTX")
        return _commit_built_files(st, program, key, meta, ident, files, ptxs[0], manifest, mod_key=mod_key)
    finally:
        shutil.rmtree(out, ignore_errors=True)


_PRECOMPILED_IDX = {}  # str(st.root) -> {(program, program_hash, plan_hash, numeric_hash, target, fp_schema): [(mtime, key, entry), ...]}


def _precompiled_sig(ident):
    return (
        ident.get("program"),
        ident.get("program_hash"),
        ident.get("plan_hash"),
        ident.get("numeric_hash"),
        ident.get("target"),
        ident.get("fp_schema"),
    )


def _lookup_precompiled(st, ident, *, mod_key=None, prefer_mod_key=None):
    """Find a precompiled store entry matching ``ident`` by content hashes (zero cutlass/tvm_ffi).

    When ``mod_key`` is provided, only entries whose recorded ``module_cache_key`` equals
    ``mod_key`` are accepted so emitter edits can never be shadowed by stale cached objects.
    When ``mod_key`` is omitted (runtime-only / ``SLEEK_PRECOMPILED_ONLY=1``), prefers an
    entry matching ``prefer_mod_key`` if present and otherwise selects the newest entry by
    modification time.
    """
    root_key = str(st.root.resolve())
    with _lock:
        idx = _PRECOMPILED_IDX.get(root_key)
    if idx is None:
        idx = {}
        if st.index.is_dir():
            for p in sorted(st.index.glob("*.json")):
                try:
                    ent = json.loads(p.read_text())
                    mtime = p.stat().st_mtime
                except (OSError, ValueError):
                    continue
                if not isinstance(ent, dict):
                    continue
                eid = ent.get("identity")
                ekey = ent.get("key") or p.stem
                if not isinstance(eid, dict) or not isinstance(ekey, str) or not ekey:
                    continue
                man = ent.get("manifest")
                if not isinstance(man, dict) or man.get("manifest_schema") not in MANIFEST_SCHEMAS:
                    continue
                if not (st.shared(ekey).exists() and st.ptx(ekey).exists() and (st.objects / f"{ekey}.h").exists()):
                    continue
                idx.setdefault(_precompiled_sig(eid), []).append((mtime, ekey, ent))
        for cands in idx.values():
            cands.sort(key=lambda item: (item[0], item[1]), reverse=True)
        with _lock:
            _PRECOMPILED_IDX[root_key] = idx
    cands = idx.get(_precompiled_sig(ident))
    if not cands:
        return None
    if mod_key is not None:
        for _mt, ekey, ent in cands:
            if ent.get("module_cache_key") == mod_key:
                return ekey, ent
        return None
    if prefer_mod_key is not None:
        for _mt, ekey, ent in cands:
            if ent.get("module_cache_key") == prefer_mod_key:
                return ekey, ent
    _mt, ekey, ent = cands[0]
    return ekey, ent


def _best_effort_module_key(prog, catalog, ident):
    """Compute ``_module_cache_key`` in pure Python without importing ``cutlass``, or ``None``."""
    try:
        from sleek.dsl._core.artefacts import artefacts
        from sleek.dsl._core.catalog import load_catalog
        from sleek.dsl._core.paths import locks_of
        cat = load_catalog(catalog)
        art = artefacts(prog, lock_dir=locks_of(cat), check_lock=False)
        return _module_cache_key(prog, art, ident)
    except (ImportError, OSError, KeyError, RuntimeError, ValueError, TypeError):
        return None


def _ensure_impl(program, catalog=None, target=None):
    """The program's store entry, built and stored if it is absent (no GPU: the build hides it). Returns (store, key,
    entry, identity)."""
    from importlib.metadata import PackageNotFoundError
    from sleek.dsl._core.artefacts import artefacts
    from sleek.dsl._core.catalog import load_catalog
    from sleek.dsl._core.paths import locks_of
    from .dsl._verify import records as _rec
    from ._kernel_store import _link, key_of
    prog, ident = identity(program, catalog, target=target)
    st = store()
    precompiled_only = os.environ.get("SLEEK_PRECOMPILED_ONLY", "").strip() == "1"
    if precompiled_only:
        hit = _lookup_precompiled(st, ident, prefer_mod_key=_best_effort_module_key(prog, catalog, ident))
        if hit is None:
            raise RuntimeError(
                f"sleek.hosted: {program} ({ident['target']}) not found in precompiled store {st.root} "
                f"(plan={ident['plan_hash'][:12]}, numeric={ident['numeric_hash'][:12]}, SLEEK_PRECOMPILED_ONLY=1)"
            )
        key, entry = hit
        return st, key, entry, entry.get("identity") or ident
    try:
        key, meta = key_of(_dsl_object, (program,), {}, plan=_content_ident_json(ident))
    except PackageNotFoundError:
        hit = _lookup_precompiled(st, ident, prefer_mod_key=_best_effort_module_key(prog, catalog, ident))
        if hit is None:
            raise RuntimeError(
                f"sleek.hosted: {program} ({ident['target']}) not found in precompiled store {st.root} "
                "(runtime-only environment without nvidia-cutlass-dsl/apache-tvm-ffi)"
            ) from None
        key, entry = hit
        return st, key, entry, entry.get("identity") or ident
    with st.lock(key):
        entry = st.entry(key)
        stale_schema = (entry is not None and entry.get("manifest", {}).get("manifest_schema") not in MANIFEST_SCHEMAS)
        valid_entry = entry is not None and not stale_schema and st.object(key).exists() and st.ptx(key).exists()
        cur_ptxas = _rec.active_compiler_toolchain().get("ptxas", "")
        same_ptxas = (not cur_ptxas) or (entry.get("ptxas") == cur_ptxas if entry is not None else False)
        same_src = (
            valid_entry
            and same_ptxas
            and (entry.get("identity") or {}).get("source_hash") == ident.get("source_hash")
        )
        if not same_src:
            cat = load_catalog(catalog)
            art = artefacts(prog, lock_dir=locks_of(cat), check_lock=False)
            mk = _module_cache_key(prog, art, ident)
            if not (valid_entry and entry.get("module_cache_key") == mk):
                # Reuse an existing store entry ONLY when its emitted module matches ``mk``.
                pre_hit = _lookup_precompiled(st, ident, mod_key=mk)
                if pre_hit is not None:
                    ekey, eent = pre_hit
                    eid = eent.get("identity") or {}
                    if eid.get("dsl_version") == ident.get("dsl_version") and st.object(ekey).exists() and st.ptx(ekey).exists():
                        if not st.shared(ekey).exists() and not _link(st.object(ekey), st.shared(ekey)):
                            raise RuntimeError(f"sleek.hosted: {program}: could not link the object (a C compiler driver: $CC or cc)")
                        return st, ekey, eent, ident
                entry = _try_module_cache(st, program, key, meta, ident, mk, prog=prog)
                if entry is None:
                    if _capture.depth > 0:
                        from ._errors import CaptureError
                        raise CaptureError(
                            f"sleek.hosted: cannot compile uncached kernel {program!r} during CUDA graph capture; "
                            "call sleek.hosted.kernel(...) before sleek.cuda.graph(...)"
                        )
                    entry = _build_into(st, program, key, meta, ident, catalog, mod_key=mk, prog=prog)
        if not st.shared(key).exists() and not _link(st.object(key), st.shared(key)):
            raise RuntimeError(f"sleek.hosted: {program}: could not link the object (a C compiler driver: $CC or cc)")
    return st, key, entry, ident


ensure = _ensure_impl


def ensure_many(programs, catalog=None, jobs=None, target=None):
    """Ensure every program in ``programs`` is built and stored, up to ``jobs`` in parallel (capped by
    ``sleek.kernels.worker_limit()`` so CPU budgets are always respected; GPU hidden). Uses the content-addressed
    ``by_module`` cache first, then compiles all remaining misses in one persistent ``cutlass`` worker pool
    ordered longest-module-first (LPT) so CPU cores stay saturated with zero straggler tail."""
    from concurrent.futures import ThreadPoolExecutor
    from importlib.metadata import PackageNotFoundError

    from ._cpu_budget import worker_limit
    from ._kernel_store import _link, key_of
    names = list(dict.fromkeys(programs))
    if not names:
        return {}
    lim = worker_limit()[0]
    n = max(1, min(jobs or lim, lim, len(names)))
    precompiled_only = os.environ.get("SLEEK_PRECOMPILED_ONLY", "").strip() == "1"
    # Preserve monkeypatch compatibility for tests that patch `hosted.ensure` and honor precompiled-only mode.
    if ensure is not _ensure_impl or precompiled_only:
        def _call_ensure(p):
            return ensure(p, catalog) if target is None else ensure(p, catalog, target=target)
        if n == 1:
            return {p: _call_ensure(p) for p in names}
        with ThreadPoolExecutor(max_workers=n) as ex:
            res = list(ex.map(_call_ensure, names))
        return dict(zip(names, res))

    from sleek.dsl._core.artefacts import artefacts
    from sleek.dsl._core.catalog import load_catalog
    from sleek.dsl._core.paths import locks_of
    from .dsl._device import manifest as _manifest
    from .dsl._device.compile import compile_batch, fingerprint_and_lint
    from .dsl._verify import records as _rec

    cat = load_catalog(catalog)
    ld = locks_of(cat)
    st = store()
    cur_ptxas = _rec.active_compiler_toolchain().get("ptxas", "")
    out_map = {}
    misses = []  # (weight, program, prog, key, meta, ident, mod_key)
    for p in names:
        prog, ident = identity(p, catalog, target=target)
        try:
            key, meta = key_of(_dsl_object, (p,), {}, plan=_content_ident_json(ident))
        except PackageNotFoundError:
            out_map[p] = _ensure_impl(p, catalog, target=target)
            continue
        entry = st.entry(key)
        stale_schema = (entry is not None and entry.get("manifest", {}).get("manifest_schema") not in MANIFEST_SCHEMAS)
        valid_entry = entry is not None and not stale_schema and st.object(key).exists() and st.ptx(key).exists()
        same_ptxas = (not cur_ptxas) or (entry.get("ptxas") == cur_ptxas if entry is not None else False)
        same_src = (
            valid_entry
            and same_ptxas
            and (entry.get("identity") or {}).get("source_hash") == ident.get("source_hash")
        )
        if same_src:
            if not st.shared(key).exists() and not _link(st.object(key), st.shared(key)):
                raise RuntimeError(f"sleek.hosted: {p}: could not link the object")
            out_map[p] = (st, key, entry, ident)
            continue
        art = artefacts(prog, lock_dir=ld, check_lock=False)
        mk = _module_cache_key(prog, art, ident)
        if valid_entry and entry.get("module_cache_key") == mk:
            if not st.shared(key).exists() and not _link(st.object(key), st.shared(key)):
                raise RuntimeError(f"sleek.hosted: {p}: could not link the object")
            out_map[p] = (st, key, entry, ident)
            continue
        pre_hit = _lookup_precompiled(st, ident, mod_key=mk)
        if pre_hit is not None:
            ekey, eent = pre_hit
            eid = eent.get("identity") or {}
            if eid.get("dsl_version") == ident.get("dsl_version") and st.object(ekey).exists() and st.ptx(ekey).exists():
                if not st.shared(ekey).exists() and not _link(st.object(ekey), st.shared(ekey)):
                    raise RuntimeError(f"sleek.hosted: {p}: could not link the object")
                out_map[p] = (st, ekey, eent, ident)
                continue
        with st.lock(key):
            entry = st.entry(key)
            stale_schema = (entry is not None and entry.get("manifest", {}).get("manifest_schema") not in MANIFEST_SCHEMAS)
            if (
                entry is None
                or stale_schema
                or entry.get("module_cache_key") != mk
                or not st.object(key).exists()
                or not st.ptx(key).exists()
            ):
                entry = _try_module_cache(st, p, key, meta, ident, mk, prog=prog)
        if entry is not None:
            out_map[p] = (st, key, entry, ident)
            continue
        weight = len(art.module) + (20000 if prog.acc is not None else 0)
        misses.append((-weight, p, prog, key, meta, ident, mk))

    if misses:
        if _capture.depth > 0:
            from ._errors import CaptureError
            raise CaptureError(
                f"sleek.hosted: cannot compile {len(misses)} uncached kernel(s) during CUDA graph capture; "
                "warm up kernels before sleek.cuda.graph(...)"
            )
        misses.sort(key=lambda x: x[0])
        tmp_root = Path(os.environ.get("SLEEK_HOSTED_TMP") or tempfile.gettempdir())
        tmp_root.mkdir(parents=True, exist_ok=True)
        batch_dir = Path(tempfile.mkdtemp(prefix="sleek-hosted-batch-", dir=tmp_root))
        try:
            tasks = []
            for _, p, prog, _key, _meta, ident, _mk in misses:
                pdir = str(batch_dir / p)
                tgt = str(ident.get("target") or getattr(prog, "target", "sm_120a"))
                tasks.append((p, cat.__file__, p, pdir, False, False, True, tgt))
                if _needs_unfenced_control(prog):
                    tasks.append((p + " control", cat.__file__, p, pdir, True, False, False, tgt))
            fails = compile_batch(tasks, jobs=n)
            if fails:
                raise RuntimeError(f"sleek.hosted: batch build failed for {len(fails)} task(s): {fails[:5]}")
            for _, p, prog, key, meta, ident, mk in misses:
                pdir = batch_dir / p
                mpath = pdir / f"{p}.meta.json"
                bmeta = json.loads(mpath.read_text())
                fp = fingerprint_and_lint(str(pdir), p)
                if fp is None:
                    raise RuntimeError(f"sleek.hosted: building {p} produced no PTX")
                man = _manifest.write(prog, bmeta, fp, str(pdir))
                files = {"o": pdir / f"{p}.o", "h": pdir / f"{p}.h"}
                ptxs = sorted((pdir / f"{p}.ptx").glob("*.ptx"))
                if not ptxs:
                    raise RuntimeError(f"sleek.hosted: building {p} produced no PTX")
                with st.lock(key):
                    entry = _commit_built_files(st, p, key, meta, ident, files, ptxs[0], man, mod_key=mk)
                out_map[p] = (st, key, entry, ident)
        finally:
            shutil.rmtree(batch_dir, ignore_errors=True)
    return {p: out_map[p] for p in names}


def main(argv=None):
    """python -m sleek.hosted build [NAME ...] [--jobs N] [--catalog PATH]: build and store the programs' objects (every
    program of the catalog by default), N at a time (at most `sleek.kernels.worker_limit()` outside a cpu hold), GPU
    hidden; then print each one's key and whether it is the verified object.
    python -m sleek.hosted status [NAME ...]: the same without building (a program not stored is listed as such)."""
    import argparse
    from concurrent.futures import ThreadPoolExecutor

    from sleek.dsl._core.catalog import load_catalog
    from ._cpu_budget import worker_limit
    ap = argparse.ArgumentParser(prog="python -m sleek.hosted")
    ap.add_argument("cmd", choices=("build", "status"))
    ap.add_argument("names", nargs="*")
    ap.add_argument("--jobs", type=int, default=None)
    ap.add_argument("--catalog")
    ap.add_argument("--target", default=None)
    a = ap.parse_args(argv)
    names = a.names or sorted(load_catalog(a.catalog).PROGRAMS)
    lim = worker_limit()[0]
    jobs = max(1, min(a.jobs or lim, lim))

    if a.cmd == "build":
        try:
            built_map = ensure_many(names, a.catalog, jobs=jobs, target=a.target)
        except Exception as batch_exc:  # noqa: BLE001 — surface batch failure, then report per-program errors
            print(f"sleek.hosted build: batch failed ({type(batch_exc).__name__}: {batch_exc}); falling back to per-program diagnostics", file=sys.stderr)
            built_map = {}
        bad = 0
        for n in names:
            if n in built_map:
                st, key, entry, _ = built_map[n]
                status, detail = _verdict(n, st.ptx(key), entry["manifest"], a.catalog)
            else:
                try:
                    st, key, entry, _ = ensure(n, a.catalog, target=a.target)
                    status, detail = _verdict(n, st.ptx(key), entry["manifest"], a.catalog)
                except Exception as e:  # noqa: BLE001
                    key, status, detail = None, "failed", f"{type(e).__name__}: {e}"[:600]
            bad += status != "equal"
            print(f"{n}: {status} {(key or '')[:16]} {detail[:200]}")
        print(f"sleek.hosted {a.cmd}: {len(names) - bad} of {len(names)} verified")
        return 1 if bad else 0

    def one(n):
        try:
            from ._kernel_store import key_of
            _, ident = identity(n, a.catalog, target=a.target)
            key, _ = key_of(_dsl_object, (n,), {}, plan=_content_ident_json(ident))
            st, entry = store(), store().entry(key)
            if entry is None:
                return n, key, "not stored", ""
            status, detail = _verdict(n, st.ptx(key), entry["manifest"], a.catalog)
            return n, key, status, detail
        except Exception as e:  # noqa: BLE001
            return n, None, "failed", f"{type(e).__name__}: {e}"[:600]
    bad = 0
    with ThreadPoolExecutor(jobs) as ex:
        for n, key, status, detail in ex.map(one, names):
            bad += status != "equal"
            print(f"{n}: {status} {(key or '')[:16]} {detail[:200]}")
    print(f"sleek.hosted {a.cmd}: {len(names) - bad} of {len(names)} verified")
    return 1 if bad else 0


# -------------------------------------------------------------------------------------- native extension & runtime libs
def native_extension_path() -> Path:
    """Locate Sleek's compiled native extension (``sleek/_native*.so``) without external probing."""
    spec = importlib.util.find_spec("sleek._native")
    if spec is not None and spec.origin and spec.origin not in ("built-in", "frozen"):
        p = Path(spec.origin).resolve()
        if p.is_file():
            return p
    pkg_dir = Path(__file__).resolve().parent
    candidates = sorted(pkg_dir.glob("_native*.so"))
    if candidates:
        return candidates[0].resolve()
    raise FileNotFoundError(f"sleek.hosted.native_extension_path: compiled _native extension not found in {pkg_dir}")


def preload_runtime_lib(path: str | os.PathLike[str]) -> ctypes.CDLL:
    """Load a runtime shared library with ``RTLD_GLOBAL`` and register it in ``sleek.hosted``'s process cache.

    Idempotent for repeated calls targeting the same library path or symlink; ensures subsequent
    ``sleek.hosted.kernel()`` loads see the preloaded runtime library.
    """
    p_str = os.fspath(path)
    if not isinstance(p_str, str):
        p_str = os.fsdecode(p_str)
    resolved = str(Path(p_str).resolve())
    with _hosted_launch._libs_lock:
        for existing in _hosted_launch._LIBS:
            ex_name = getattr(existing, "_name", None)
            if not isinstance(ex_name, str):
                continue
            if ex_name == p_str or ex_name == resolved:
                return existing
            try:
                if str(Path(ex_name).resolve()) == resolved:
                    return existing
            except OSError:
                pass
        handle = ctypes.CDLL(p_str, mode=ctypes.RTLD_GLOBAL)
        _hosted_launch._LIBS.append(handle)
        return handle


# ------------------------------------------------------------------------------------------------- kernel cache
def is_cached(program, *, catalog=None, target=None):
    """Return the already-loaded ``Kernel`` for ``(program, catalog, target)`` if cached in this process, else None."""
    k = (program, str(catalog) if catalog else None, resolve_target(target))
    with _lock:
        return _KERNELS.get(k)


def kernel(program, *, catalog=None, target=None):
    """The program's verified stored object (built and stored on first use), loaded once per process."""
    cat_key = str(catalog) if catalog else None
    if _capture.depth > 0:
        with _lock:
            if target is not None:
                got = _KERNELS.get((program, cat_key, str(target)))
            else:
                hits = [v for (pn, ck, _), v in _KERNELS.items() if pn == program and ck == cat_key]
                got = hits[0] if len(hits) == 1 else None
        if got is not None:
            return got
        from ._errors import CaptureError
        raise CaptureError(
            f"sleek.hosted: cannot resolve or load uncached kernel {program!r} during CUDA Graph capture; "
            "call sleek.hosted.kernel(...) outside sleek.cuda.graph(...)"
        )
    eff_target = resolve_target(target)
    k = (program, cat_key, eff_target)
    with _lock:
        got = _KERNELS.get(k)
    if got is None:
        got = Kernel(program, catalog=catalog, target=target)
        with _lock:
            got = _KERNELS.setdefault(k, got)
    return got


if __name__ == "__main__":
    sys.exit(main())
