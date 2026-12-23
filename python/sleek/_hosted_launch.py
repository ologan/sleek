# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Launch and runtime argument validation for ``sleek.hosted``.

Provides C object loading (``_header``, ``_CObject``), manifest schema and argument checks
(``ManifestError``, ``known_manifest``, ``extent_refusal``, ``alias_refusal``, ``check_arguments``),
and prepared kernel launch objects (``Launch``, ``LaunchCache``, ``Kernel``).

Pure host runtime: zero ``torch`` or ``cutlass`` imports at module load time.
"""
import ctypes
import re
import sys
import threading
import weakref
from collections import OrderedDict

from . import _capture, _native

_libs_lock = threading.Lock()
_LIBS = []             # the DSL runtime's libraries, loaded globally once


class ArgumentError(ValueError):
    """A launch argument the manifest does not allow; raised before any launch, naming the argument."""


class ExtentError(ArgumentError):
    """An extent the object was not built for (the manifest's `extents`); raised before any launch, naming the dim."""


class AliasError(ArgumentError):
    """Two arguments share memory where the manifest's `in_place` rule does not allow it; raised before any launch."""


class UnverifiedError(RuntimeError):
    """The stored object is not the verified one (its PTX is not the baseline's, or the lint does not pass it)."""


# ---------------------------------------------------------------------------------------------------- the C object
_C_TYPES = {"void *": ctypes.c_void_p, "int32_t": ctypes.c_int32, "uint32_t": ctypes.c_uint32, "int64_t": ctypes.c_int64}


def _header(text):
    """From an exported object's generated header: the entry point, the init and load functions, each tensor argument's
    struct fields (name -> [(type, field, count)]) and the wrapper's parameters after the module."""
    entry = re.search(r"void (_mlir_\w+?__mlir_ciface_\w+)\(void \*\*args, int32_t num_args\);", text)
    init = re.search(r"void (_mlir_\w+_cuda_init)\(void \*\*\);", text)
    load = re.search(r"void (_mlir_\w+_cuda_load_to_device)\(void \*\*\);", text)
    wrapper = re.search(r"static inline int32_t cute_dsl_\w+_wrapper\(([^)]*)\)", text)
    if not (entry and init and load and wrapper):
        raise RuntimeError("sleek.hosted: the header has no entry point, init, load or wrapper this host knows "
                           "(a DSL version whose export_to_c header differs)")
    structs = {}
    for body, tname in re.findall(r"typedef struct \{([^}]*)\} (\w+_Tensor_\w+_t);", text):
        fields = []
        for ln in body.strip().splitlines():
            m = re.match(r"\s*(void \*|int32_t |int64_t )(\w+)(?:\[(\d+)\])?;", ln)
            if not m:
                raise RuntimeError(f"sleek.hosted: an argument struct field this host does not know: {ln.strip()!r}")
            fields.append((m.group(1).strip(), m.group(2), int(m.group(3) or 0)))
        structs[tname] = fields
    params = [p.strip() for p in wrapper.group(1).split(",")][1:]
    return entry.group(1), init.group(1), load.group(1), structs, params


_STRUCT_TYPE_CACHE: dict[tuple[tuple[str, str, int], ...], type] = {}


def _struct_type(fields):
    key = tuple(fields)
    cls = _STRUCT_TYPE_CACHE.get(key)
    if cls is None:
        cls = type("ArgStruct", (ctypes.Structure,),
                   {"_fields_": [(n, _C_TYPES[t] * c if c else _C_TYPES[t]) for t, n, c in key]})
        _STRUCT_TYPE_CACHE[key] = cls
    return cls


class _CObject:
    """An exported object loaded: its shared library, its kernel library loaded on every device, its entry point."""

    def __init__(self, so, header_text):
        from .kernels import _runtime_libraries
        with _libs_lock:
            if not _LIBS:
                libs = _runtime_libraries()
                if not libs:
                    raise RuntimeError("sleek.hosted: the DSL runtime's libraries are not recorded with the toolchain")
                _LIBS.extend(ctypes.CDLL(p, mode=ctypes.RTLD_GLOBAL) for p in libs)
        self.lib = ctypes.CDLL(str(so))
        name, init, load, self.structs, self.params = _header(header_text)
        self.entry = getattr(self.lib, name)
        self.entry.argtypes, self.entry.restype = [ctypes.c_void_p, ctypes.c_int32], None
        self.library = ctypes.c_void_p()
        libptr = ctypes.pointer(self.library)
        pp = ctypes.pointer(libptr)
        ret = ctypes.c_int32(0)
        voidp = ctypes.c_void_p

        class InitArgs(ctypes.Structure):
            _fields_ = [("library", voidp), ("ret", voidp)]

        class LoadArgs(ctypes.Structure):
            _fields_ = [("library", voidp), ("device_id", voidp), ("ret", voidp)]
        getattr(self.lib, init)(ctypes.byref(InitArgs(ctypes.cast(pp, voidp), ctypes.cast(ctypes.pointer(ret), voidp))))
        if ret.value:
            raise RuntimeError(f"sleek.hosted: loading the kernel library failed (cudaError {ret.value})")
        dev = ctypes.c_int32(int(_native.primary_device_ordinal()) if hasattr(_native, "primary_device_ordinal") else 0)
        getattr(self.lib, load)(ctypes.byref(LoadArgs(ctypes.cast(pp, voidp), ctypes.cast(ctypes.pointer(dev), voidp),
                                                      ctypes.cast(ctypes.pointer(ret), voidp))))
        if ret.value:
            raise RuntimeError(
                f"sleek.hosted: loading the kernel library on device {dev.value} failed (cudaError {ret.value})"
            )
        self._keep = (libptr, pp)


# ------------------------------------------------------------------------------------------------------- the checks
_CODE_BYTES = {"float8_e4m3fn", "float8_e5m2", "float4_e2m1fn", "float8_e8m0fnu"}       # may also come as uint8 (the DSL harness's way)


def _dtype_name(t) -> str:
    """Return canonical Sleek dtype name for a tensor or dtype object (zero ``import torch``)."""
    dt_obj = getattr(t, "dtype", t)
    nm = getattr(dt_obj, "name", None)
    if nm is not None:
        return str(nm)
    s = str(dt_obj)
    if s.startswith("torch."):
        return s[6:]
    return s


def _dtype_itemsize(t) -> int:
    """Return element byte size for either ``sleek.Tensor`` or foreign CUDA tensors."""
    dt_obj = getattr(t, "dtype", None)
    sz = getattr(dt_obj, "itemsize", None)
    if sz is not None:
        return int(sz)
    es = getattr(t, "element_size", None)
    if callable(es):
        return int(es())
    raise TypeError(f"cannot determine element size of {type(t).__name__}")


def _is_foreign_cuda_tensor(t) -> bool:
    """True when ``t`` is a non-Sleek CUDA tensor (e.g. ``torch.Tensor``), detected without importing ``torch``."""
    return hasattr(t, "data_ptr") and not type(t).__module__.startswith("sleek")


_CU_MEMSET_D32_ASYNC = None


def _get_cu_memset_d32_async():
    global _CU_MEMSET_D32_ASYNC
    if _CU_MEMSET_D32_ASYNC is None:
        lib = ctypes.CDLL("libcuda.so.1")
        fn = lib.cuMemsetD32Async
        fn.argtypes = [ctypes.c_uint64, ctypes.c_uint32, ctypes.c_size_t, ctypes.c_void_p]
        fn.restype = ctypes.c_int
        _CU_MEMSET_D32_ASYNC = fn
    return _CU_MEMSET_D32_ASYNC


def _stream_handle_or_none(stream) -> int | None:
    if stream is None:
        return None
    if isinstance(stream, int) and not isinstance(stream, bool):
        return int(stream)
    cs = getattr(stream, "cuda_stream", None)
    if cs is not None:
        return int(cs)
    h = getattr(stream, "handle", None)
    if h is not None:
        return int(h)
    raise TypeError(f"Unsupported stream type: {type(stream).__name__}")


def _torch_current_stream_handle() -> int | None:
    """Return the active PyTorch CUDA stream handle if ``torch`` is already loaded, else ``None``."""
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return None
    cuda_mod = getattr(torch_mod, "cuda", None)
    if cuda_mod is None or not cuda_mod.is_available():
        return None
    return int(cuda_mod.current_stream().cuda_stream)


def _dtype_ok(want, t):
    got = _dtype_name(t)
    return got == want or (want in _CODE_BYTES and got == "uint8") or (want == "uint8" and got == "bool")


MANIFEST_SCHEMAS = (8,)  # single canonical manifest schema (docs/dsl/MANIFEST.md)
                                 # 5 the `blocks` kind (L2), 6 a product's 1-D vector (L2), 7 `device_scalar` (W1), 8 typed integer `number` (CUB 2c)


class ManifestError(RuntimeError):
    """A manifest this host does not know: launching from it could ignore a rule (an extent's `equal`, `stride_bytes`)."""


def known_manifest(manifest):
    """Refuse a manifest whose schema this host does not know."""
    s = manifest.get("manifest_schema")
    if s not in MANIFEST_SCHEMAS:
        raise ManifestError(f"{manifest.get('program', '?')}: manifest schema {s!r}; this host enforces schema(s) "
                            f"{', '.join(map(str, MANIFEST_SCHEMAS))} only (a rule it does not know could be ignored): "
                            f"rebuild the object, or update the host")
    return manifest


def extent_refusal(manifest, dims):
    """The manifest's first extent rule that program dims (name -> extent) break, as the ExtentError's text; None when the
    object takes them. Pure: a caller can choose a kernel by shape before it holds any tensor."""
    known_manifest(manifest)
    gemm = manifest.get("family", "gemm") == "gemm"
    for e in manifest.get("extents") or ():
        d, m = e["dim"], int(e["multiple"])
        name = f"{d} (the GEMM's {e['gemm_dim']})" if gemm else d
        if d in dims and "equal" in e and int(dims[d]) != int(e["equal"]):     # a length compiled in
            return f"{name} = {dims[d]}, the object takes exactly {e['equal']}: {e['why']}"     # (first: the stronger rule)
        if d in dims and "ceil_of" in e and e["ceil_of"] in dims and int(dims[d]) != -(-int(dims[e["ceil_of"]]) // int(e["by"])):
            return f"{name} = {dims[d]}, the object's partials number ceil({e['ceil_of']} / {e['by']}) = " \
                   f"{-(-int(dims[e['ceil_of']]) // int(e['by']))}: {e['why']}"            # W1: the column sum's partials
        if d in dims and int(dims[d]) % m:
            return f"{name} = {dims[d]} is not a multiple of {m}: {e['why']}"
        if d in dims and "same_as" in e and e["same_as"] in dims and int(dims[d]) != int(dims[e["same_as"]]):
            return f"{name} = {dims[d]}, {e['same_as']} = {dims[e['same_as']]}: {e['why']}; the symmetric schedule mirrors the lower triangle, so {d} = {e['same_as']}"
    return None


def alias_refusal(manifest, tensors):
    """The manifest's `in_place` rule as the AliasError's text, None when `tensors` obey it: see
    `sleek.dsl._device.launch.alias_refusal` (one implementation, the host's and the DSL harness's)."""
    known_manifest(manifest)
    from .dsl._device.launch import alias_refusal as rule
    return rule(manifest, tensors)


def check_arguments(manifest, tensors):
    """Check `tensors` (name -> tensor) against the manifest, before any launch. Returns (dims, per argument in call order
    (name, kind, tensor, lead index or None)). Raises ArgumentError / ExtentError naming the argument or dim and the rule.
    Order: the names; each argument's device, dtype and rank; the extents (so a violated extent rule is reported as that
    rule, with the manifest's `why`, whatever else it breaks); then each argument's layout (contiguity, alignment, strides)
    and the scale buffers' sizes."""
    known_manifest(manifest)
    args = manifest["arguments"]
    names = [a["name"] for a in args]
    missing = [n for n in names if n not in tensors]
    extra = sorted(set(tensors) - set(names))
    if missing or extra:
        raise ArgumentError(f"{manifest['program']}: {len(tensors)} arguments given, {len(names)} taken ({', '.join(names)})"
                            + (f"; missing: {', '.join(missing)}" if missing else "")
                            + (f"; not taken: {', '.join(extra)}" if extra else ""))
    dims, seen = {}, {}
    for a in args:
        n, t = a["name"], tensors[a["name"]]
        if a["kind"] == "number":                            # CUB 2c / W2: a run-time scalar, by value
            if a["dtype"] in ("int32", "uint32", "int64"):
                if isinstance(t, bool) or not isinstance(t, int):
                    raise ArgumentError(f"{n}: a {a['dtype']} run-time scalar is a Python int; got {type(t).__name__}")
            elif isinstance(t, bool) or not isinstance(t, (int, float)):
                raise ArgumentError(f"{n}: a run-time scalar is a Python number; got {type(t).__name__}")
            continue
        if not getattr(t, "is_cuda", False):
            raise ArgumentError(f"{n}: not a device tensor ({getattr(t, 'device', type(t).__name__)})")
        if a.get("role") not in ("input", "scalar_in") and getattr(t, "is_readonly", False):
            raise ArgumentError(f"{n}: cannot bind a read-only tensor to a kernel output ({a.get('role')})")
        if a["kind"] in ("scalar", "device_scalar"):
            want_dt = a.get("dtype", "float32")
            got_dt = _dtype_name(t)
            if got_dt != want_dt or t.numel() != 1:
                raise ArgumentError(f"{n}: a {'tap target' if a['kind'] == 'scalar' else 'device scalar'} is one {want_dt}; "
                                    f"got {got_dt} with {t.numel()} elements")
            continue
        if not _dtype_ok(a["dtype"], t):
            raise ArgumentError(f"{n}: dtype {_dtype_name(t)}; the object takes {a['dtype']}"
                                + (" (or uint8 bytes)" if a["dtype"] in _CODE_BYTES else ""))
        if a["kind"] == "scales":
            if a.get("layout") == "flat_2d":
                if t.dim() not in (1, 2):
                    raise ArgumentError(f"{n}: flat_2d scales are 1-D or 2-D contiguous bytes; got shape {tuple(t.shape)}")
            elif t.dim() != 1:
                raise ArgumentError(f"{n}: scales are one 1-D byte buffer; got shape {tuple(t.shape)}")
            continue
        if a["kind"] in ("blocks", "col_blocks"):            # schema 5 (L2) & col_blocks: extents checked once dims are bound
            shape = tuple(int(x) for x in t.shape)
            if not (len(shape) == 2 or (len(shape) == 3 and shape[2] == 1)):
                raise ArgumentError(f"{n}: {a['shape']} as (rows, cols) or (rows, cols, 1); got shape {shape}")
            continue
        shape = tuple(int(x) for x in t.shape)
        if a.get("batch"):                                   # (L, rows, cols), the batch slowest
            if len(shape) != (3 if manifest.get("family", "gemm") == "gemm" else 1 + len(a["dims"])):
                raise ArgumentError(f"{n}: dims [{a['batch']}, {', '.join(a['dims'])}] as a "
                                    f"{3 if manifest.get('family', 'gemm') == 'gemm' else 1 + len(a['dims'])}-D tensor "
                                    f"({a['batch']}, {', '.join(a['dims'])}); got shape {shape}")
            if dims.setdefault(a["batch"], shape[0]) != shape[0]:
                raise ExtentError(f"{a['batch']}: {n} has {shape[0]}, {seen[a['batch']]} has {dims[a['batch']]}")
            seen.setdefault(a["batch"], n)
            shape = shape[1:]
        elif len(a["dims"]) == 1:                            # a row operand or a column vector
            if len(shape) != 1:
                raise ArgumentError(f"{n}: dims {a['dims']} as a 1-D tensor; got shape {shape}")
        elif len(a["dims"]) > 2:                             # N-D external / attention tensor
            if len(shape) != len(a["dims"]):
                raise ArgumentError(f"{n}: dims {a['dims']} as a {len(a['dims'])}-D tensor; got shape {shape}")
        elif not (len(shape) == 2 or (len(shape) == 3 and shape[2] == 1)):
            raise ArgumentError(f"{n}: dims {a['dims']} as (rows, cols) or (rows, cols, 1); got shape {shape}")
        pm = a.get("pair_mode", "")
        for idx_d, (d, x) in enumerate(zip(a["dims"], shape[:len(a["dims"])], strict=False)):
            eff = x
            if idx_d == 1 and pm == "compact":
                eff = x * 2
            elif idx_d == 1 and pm == "expand":
                if x % 2 != 0:
                    raise ExtentError(f"{d}: paired tensor {n} has odd col extent {x}")
                eff = x // 2
            if isinstance(d, int):
                if eff != d:
                    raise ExtentError(f"{n}: dim {idx_d} has {eff}; the object takes fixed extent {d}")
                continue
            if dims.setdefault(d, eff) != eff:
                raise ExtentError(f"{d}: {n} has {eff}, {seen[d]} has {dims[d]}")
            seen.setdefault(d, n)
    why = extent_refusal(manifest, dims)
    if why:
        raise ExtentError(why)
    plan = []
    for a in args:
        n, t = a["name"], tensors[a["name"]]
        if a["kind"] == "number":
            val = int(t) if a["dtype"] in ("int32", "uint32", "int64") else float(t)
            plan.append((n, "number", val, a["dtype"]))
            continue
        if a["kind"] in ("scalar", "device_scalar"):
            if t.data_ptr() % 4:
                raise ArgumentError(f"{n}: not 4-byte aligned (address {t.data_ptr():#x})")
            plan.append((n, "scalar" if a["kind"] == "scalar" else "dscalar", t, None))
            continue
        align = int(a.get("align", 16))
        if align > 1 and t.data_ptr() % align:
            raise ArgumentError(f"{n}: not {align}-byte aligned (address {t.data_ptr():#x})")
        if a["kind"] == "blocks":
            r, c = a["dims"]
            want = (dims[r], -(-dims[c] // int(a["block"])))
            shape = tuple(int(x) for x in t.shape)[:2]
            if shape != want:
                raise ArgumentError(f"{n}: shape {shape}; {a['shape']} = {want} at {r} = {dims[r]}, {c} = {dims[c]}")
            st = tuple(int(x) for x in t.stride())
            if shape[1] > 1 and st[1] != 1:
                raise ArgumentError(f"{n}: contiguous along the blocks (stride 1 there); got strides {st}")
            plan.append((n, "data", t, 1))
            continue
        if a["kind"] == "col_blocks":
            r, c = a["dims"]
            want = (-(-dims[r] // int(a["block"])), dims[c])
            shape = tuple(int(x) for x in t.shape)[:2]
            if shape != want:
                raise ArgumentError(f"{n}: shape {shape}; {a['shape']} = {want} at {r} = {dims[r]}, {c} = {dims[c]}")
            st = tuple(int(x) for x in t.stride())
            if shape[1] > 1 and st[1] != 1:
                raise ArgumentError(f"{n}: contiguous along {c} (stride 1 there); got strides {st}")
            plan.append((n, "data", t, 1))
            continue
        if a["kind"] == "scales":
            st = tuple(int(x) for x in t.stride())
            exp_st = (int(t.shape[1]), 1) if len(t.shape) == 2 else (1,)
            if t.numel() > 1 and st != exp_st:
                raise ArgumentError(f"{n}: scales must be contiguous; got strides {st}")
            codes = next(x for x in args if x["name"] == a["scales"])
            along = a["along"]
            rows = next(d for d in codes["dims"] if d != along)
            pm = a.get("pair_mode") or codes.get("pair_mode", "")
            along_n = dims[along] // 2 if pm == "compact" else (dims[along] * 2 if pm == "expand" else dims[along])
            if a.get("layout") == "flat_2d":
                want = dims[rows] * (along_n // int(a["vec"]))
            else:
                want = -(-dims[rows] // 128) * -(-along_n // (4 * int(a["vec"]))) * 512
            if a.get("batch"):
                want *= dims[a["batch"]]
            if t.numel() * _dtype_itemsize(t) != want:
                raise ArgumentError(f"{n}: {t.numel() * _dtype_itemsize(t)} bytes; {a['bytes']} = {want} at {rows} = "
                                    f"{dims[rows]}, {along} = {along_n}")
            plan.append((n, "scales", t.reshape((t.numel(),)) if t.dim() != 1 else t, None))
            continue
        gemm = manifest.get("family", "gemm") == "gemm" and manifest.get("kind") != "external"
        if a.get("batch") and gemm:      # the kernel's (rows, cols, L) view of the host's (L, rows, cols)
            t = t.permute(1, 2, 0)
        shape = tuple(int(x) for x in t.shape)
        contig = a.get("contiguous")
        if contig is None:
            lead = len(shape) - 1
        elif a.get("batch") and not gemm:       # a family's batch tensor is (L, rows[, cols]) as it is: the batch first
            lead = 0 if contig == a["batch"] else a["dims"].index(contig) + 1
        else:
            lead = a["dims"].index(contig)
        st = tuple(int(x) for x in t.stride())
        if lead is not None and shape[lead] > 1 and st[lead] != 1:
            raise ArgumentError(f"{n}: contiguous along {contig if contig is not None else lead} (stride 1 there); got strides {st}")
        per = a.get("element_bits", 8 * _dtype_itemsize(t)) / 8          # bytes per element in the kernel's view (FP4: 0.5)
        need = 16 if gemm else int(a.get("stride_bytes", 0))     # a family's, as its compile declared
        names3 = ([a["batch"]] + list(a["dims"])) if a.get("batch") and not gemm else list(a["dims"]) + ([a["batch"]] if a.get("batch") else [])
        for i in range(len(names3) if need else 0):
            if i != lead and shape[i] > 1 and (st[i] * per) % need:
                raise ArgumentError(f"{n}: the stride along {names3[i]} is {st[i]} elements ({st[i] * per:g} bytes), "
                                    f"not a multiple of {need} bytes "
                                    + ("(TMA)" if gemm else "(the vector copies: the object was compiled for it)"))
        plan.append((n, "data", t, lead))
    why = alias_refusal(manifest, tensors)
    if why:
        raise AliasError(why)
    return dims, plan


# ------------------------------------------------------------------------------------------------- kernel and launch
class Launch:
    """One prepared launch: the argument structs and array built, the checks done. `launch()` (or call it) launches on the
    current stream; it allocates nothing and reads nothing from the device (a graph capture takes it). Keep the tensors
    as they were at prepare time (same memory, shapes and strides); the object keeps them alive, unless `hold_weakly()`
    says otherwise."""
    __slots__ = ("kernel", "_keep", "_entry", "_addr", "_n", "_stream", "_ret", "_taps", "_native_call", "launches",
                 "_weak", "_has_foreign", "__weakref__")

    def __init__(self, kernel, plan, extra):
        self.kernel, self.launches, self._weak = kernel, 0, ()
        self._has_foreign = any(_is_foreign_cuda_tensor(t) for _, k, t, _ in plan if k != "number")
        obj, keep, ptrs, taps = kernel._obj, [], [], []
        _num_ct = {"float32": ctypes.c_float, "int32": ctypes.c_int32, "uint32": ctypes.c_uint32, "int64": ctypes.c_int64}
        by_name = {x[0]: x for x in plan}
        hparams = obj.params[:len(plan)]
        if len(hparams) != len(plan):
            raise RuntimeError(f"sleek.hosted: {kernel.name}: the header takes {len(hparams)} arguments, the manifest "
                               f"{len(plan)}")
        for p in hparams:
            tname, pname = p.split()[0], p.split()[-1].lstrip("*")
            if pname not in by_name:
                raise RuntimeError(f"sleek.hosted: {kernel.name}: the header's argument {pname!r} is not in the manifest")
            name, kind, t, lead = by_name.pop(pname)
            if kind == "number":
                if "_Tensor_" in p:
                    raise RuntimeError(f"sleek.hosted: {kernel.name}: the header has tensor {pname!r} where the manifest has a number")
                v = _num_ct[lead or "float32"](t)
                keep.append(v)
                ptrs.append(ctypes.addressof(v))
                continue
            if "_Tensor_" not in p:
                raise RuntimeError(f"sleek.hosted: {kernel.name}: the header has scalar {pname!r} where the manifest has a tensor")
            s = _struct_type(obj.structs[tname])()
            s.data = t.data_ptr()
            fields = {f[1] for f in obj.structs[tname]}
            if "dynamic_shapes" in fields:
                shp = [int(x) for x in t.shape] + [1] * (3 - t.dim()) if kind == "data" else [t.numel()]
                for i in range(len(s.dynamic_shapes)):
                    s.dynamic_shapes[i] = shp[i]
            if "dynamic_strides" in fields:
                st = [int(x) for x in t.stride()]
                if kind == "data" and len(st) == 1 and len(s.dynamic_strides) == 1:     # schema 6: a GEMM's vector, (n, 1)
                    st.append(int(t.shape[0]))
                elif kind == "data" and len(st) == 2:
                    st.append(int(t.shape[0]) * int(t.shape[1]))
                dyn = [x for i, x in enumerate(st) if i != lead]
                for i in range(len(s.dynamic_strides)):
                    s.dynamic_strides[i] = dyn[i]
            keep += [s, t]
            ptrs.append(ctypes.addressof(s))
            if kind == "scalar":
                taps.append(t.data_ptr())
        if by_name:
            raise RuntimeError(f"sleek.hosted: {kernel.name}: manifest arguments missing from header: {', '.join(by_name)}")
        for x in extra:
            v = ctypes.c_int32(x)
            keep.append(v)
            ptrs.append(ctypes.addressof(v))
        self._stream, self._ret = ctypes.c_void_p(0), ctypes.c_int32(0)
        keep += [self._stream, self._ret]
        ptrs += [ctypes.addressof(self._stream), ctypes.addressof(self._ret)]
        arr = (ctypes.c_void_p * len(ptrs))(*ptrs)
        keep.append(arr)
        self._keep, self._entry, self._addr, self._n, self._taps = keep, obj.entry, ctypes.addressof(arr), len(ptrs), tuple(taps)
        # the native call (Sleek's module): the stream slot written, the taps zeroed and the entry point called
        # in one call from Python; `ctypes` otherwise (a native module without it), about 0.5 us more per launch
        ce = getattr(_native, "CEntry", None)
        self._native_call = None if ce is None else ce(ctypes.cast(obj.entry, ctypes.c_void_p).value, self._addr, self._n,
                                                       ctypes.addressof(self._stream), ctypes.addressof(self._ret),
                                                       list(self._taps))

    def hold_weakly(self, on_release=None):
        """Stop keeping the tensors' memory alive (a launch cache must not hold every buffer it has seen). Each tensor is
        replaced by a weak reference to its allocation (the `_Base` its views share, so a view made for the call does not end the
        launch while the memory lives); when any allocation is freed, `on_release()` runs once, at once (before the address can be
        reused). A launch whose memory is gone raises instead of launching. A launch inside a graph capture keeps its allocations
        alive with the graph, as a strongly held launch does. Returns self."""
        fired = []

        def gone(_ref):
            if not fired:
                fired.append(True)
                if on_release is not None:
                    on_release()
        keep, weak = [], []
        for x in self._keep:
            b = getattr(x, "_base", None) if hasattr(x, "data_ptr") else None
            if b is not None:
                weak.append(weakref.ref(b, gone))
            else:
                keep.append(x)
        self._keep, self._weak = keep, tuple(weak)
        return self

    @property
    def alive(self):
        """False when the memory of a weakly held tensor has been freed (`hold_weakly`)."""
        return all(r() is not None for r in self._weak)

    def launch(self, stream=None):
        if self._weak and not self.alive:
            raise RuntimeError(f"sleek.hosted: {self.kernel.name}: a tensor of this launch has been freed (hold_weakly): "
                               "prepare it again")
        self.launches += 1
        if _capture.depth:
            _capture.keep(self, *(r() for r in self._weak))     # the graph replays these addresses: it keeps the memory
        nc = self._native_call
        has_foreign = getattr(self, "_has_foreign", False)
        if nc is not None and stream is None and not has_foreign:
            r = nc()
        else:
            st_handle = _stream_handle_or_none(stream) if stream is not None else (
                _torch_current_stream_handle() if has_foreign else None
            )
            if st_handle is None:
                st_handle = _native.current_stream_handle()
            for p in self._taps:
                if has_foreign and st_handle:
                    # Zero tap on the foreign CUDA stream via libcuda to preserve stream/graph ordering.
                    _get_cu_memset_d32_async()(int(p), 0, 1, ctypes.c_void_p(st_handle))
                else:
                    _native.memset(p, 0, 4, 1)
            self._stream.value = st_handle
            self._entry(self._addr, self._n)
            r = self._ret.value
        if r:
            raise RuntimeError(f"sleek.hosted: {self.kernel.name}: the launch returned {r}")

    __call__ = launch


class LaunchCache:
    """Prepared launches by key, for a caller that launches the same kernel on the same buffers many times (the key is
    the kernel and each buffer's address, shape, strides and dtype). At most `limit` entries (least recently used out).
    Entries hold their tensors weakly (`Launch.hold_weakly`): when a buffer's memory is freed its entries leave the cache at once,
    so the cache keeps no memory alive and a new buffer at a reused address never finds a stale launch."""

    def __init__(self, limit=256):
        self.limit = limit
        self._d = OrderedDict()

    def __len__(self):
        return len(self._d)

    def __contains__(self, key):
        return key in self._d

    def clear(self):
        self._d.clear()

    def _release(self, key, launch_ref):
        if self._d.get(key) is launch_ref():
            del self._d[key]

    def run(self, key, prepare):
        """Launch the entry for `key`, preparing it with `prepare()` (a Launch) on a miss."""
        run = self._d.get(key)
        if run is None or not run.alive:
            run = prepare()
            lr = weakref.ref(run)
            run.hold_weakly(lambda k=key, lr=lr: self._release(k, lr))
            self._d[key] = run
            while len(self._d) > self.limit:
                self._d.popitem(last=False)
        else:
            self._d.move_to_end(key)
        run()


class Kernel:
    """A DSL program's stored, verified exported object (`kernel()` makes one per program and process)."""

    def __init__(self, program, *, catalog=None, target=None):
        from . import hosted as _hosted
        self.name = program
        st, key, entry, self.identity = _hosted.ensure(program, catalog) if target is None else _hosted.ensure(program, catalog, target=target)
        self.key, self.entry, self.manifest = key, entry, known_manifest(entry["manifest"])
        self.status, self.detail, self.record = _hosted._verdict_full(program, st.ptx(key), self.manifest, catalog)
        self.target = self.manifest.get("target")
        self.deterministic = bool((self.record or {}).get("deterministic", True))
        self.verified = self.status in ("equal", "local")
        self.verified_source = "committed" if self.status == "equal" else ("local" if self.status == "local" else "unverified")
        if not self.verified:
            raise UnverifiedError(
                f"sleek.hosted: {program} ({key[:16]}) is not verified ({self.status}: {self.detail}); "
                "commit a baseline or run verify_local_kernel() with a GPU oracle"
            )
        from .dsl._verify import records as _rec
        rec_cls = (self.record or {}).get("class") or _rec.infer_record_class(
            ((self.record or {}).get("verified") or {}).get("oracle")
            or ((self.record or {}).get("verified") or {}).get("check")
            or ""
        )
        self.record_class = rec_cls
        _hosted.record_class_launch(program, rec_cls, source=self.verified_source, count_source=True)
        self._obj = _CObject(st.shared(key), (st.objects / f"{key}.h").read_text())
        self._raster = any(a["name"] == "raster_m" for a in self.manifest["launch_arguments"])
        self._mac = any(a["name"] == "max_active_clusters" for a in self.manifest["launch_arguments"])

    def refusal(self, **dims):
        """Why a launch at these program dims would be refused (the ExtentError's text), or None: `extent_refusal`."""
        return extent_refusal(self.manifest, dims)

    def prepare(self, raster="N", **tensors):
        """Check every argument against the manifest (ArgumentError / ExtentError before any launch) and bind them: a Launch."""
        _, plan = check_arguments(self.manifest, tensors)
        extra = ([_launch_mac(self.manifest)] if self._mac else []) + ([1 if raster == "M" else 0] if self._raster else [])
        return Launch(self, plan, extra)

    def __call__(self, raster="N", *, stream: int | None = None, **tensors):
        self.prepare(raster, **tensors)(stream=stream)

    def __repr__(self):
        return f"sleek.hosted.Kernel({self.name!r}, key={self.key[:16]}, {'verified' if self.verified else self.status})"


_SM = []


def _sm_count():
    if not _SM:
        _SM.append(_native.device_attribute(16))      # CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT
    return _SM[0]


def _launch_mac(manifest) -> int:
    """Compute the ``max_active_clusters`` launch argument for ``manifest``.

    For clustered persistent kernels (``cluster_shape = [cm, cn]`` with ``cm * cn > 1``), queries
    hardware GPC-binned occupancy via ``_native.max_active_clusters(cm, cn, threads, None)`` and
    returns ``active_clusters * cm * cn`` so the kernel's ``max_active_clusters // CLUSTER_CTAS``
    launches exactly one resident wave without Wave-2 tail serialization. Falls back to SM count.
    """
    for la in manifest.get("launch_arguments", ()):
        if la.get("name") == "max_active_clusters":
            cshape = la.get("cluster_shape")
            if isinstance(cshape, (list, tuple)) and len(cshape) == 2:
                cm, cn = int(cshape[0]), int(cshape[1])
                if cm * cn > 1:
                    threads = int(manifest.get("threads", 192) or 192)
                    try:
                        n_cl = int(_native.max_active_clusters(cm, cn, threads, None))
                    except Exception:
                        n_cl = 0
                    if n_cl > 0:
                        return n_cl * cm * cn
            break
    return _sm_count()
