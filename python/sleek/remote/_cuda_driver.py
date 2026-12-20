# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Standalone ctypes CUDA Driver wrapper and Verdict dataclasses for ``sleek.remote.runner``.

Pure Python stdlib + ``ctypes`` + ``numpy`` (zero ``sleek`` / ``torch`` / ``cutlass`` imports)
so this module ships cleanly beside ``runner.py`` inside bare Modal B200/B300 containers.
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import os
import re
import socket
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

_C_TYPES = {
    "void *": ctypes.c_void_p,
    "int32_t": ctypes.c_int32,
    "uint32_t": ctypes.c_uint32,
    "int64_t": ctypes.c_int64,
}
_NUM_CT = {
    "float32": ctypes.c_float,
    "int32": ctypes.c_int32,
    "uint32": ctypes.c_uint32,
    "int64": ctypes.c_int64,
}

CU_STREAM_NON_BLOCKING = 1
CU_STREAM_CAPTURE_MODE_RELAXED = 2


@dataclass(frozen=True)
class HardwareInfo:
    device_name: str
    cc_major: int
    cc_minor: int
    num_sms: int
    l2_bytes: int
    driver_version: str
    nvidia_smi: str = ""
    gpu_uuid: str = ""
    container_id: str = ""
    numpy_version: str = ""
    modal_version: str = ""

    @property
    def sm_arch(self) -> str:
        return f"sm_{self.cc_major}{self.cc_minor}"


@dataclass(frozen=True)
class KernelVerdict:
    name: str
    status: str                  # "ok" | "mismatch" | "input_drift" | "nonfinite" | "error" | "timeout" | "hardware_mismatch"
    plan_hash: str
    digest: str
    all_finite: bool
    median_us: float | None
    iqr_us: float | None
    noise_pct: float | None      # interleaved A/A delta % when measure_noise=True
    regs: int
    lmem_bytes: int
    smem_bytes: int
    error: str = ""
    oracle_checked: bool = False
    oracle_pass: bool | None = None
    max_abs_err: float | None = None
    rel_l2_err: float | None = None
    mismatched_elems: int = 0
    deterministic: bool = True
    input_digest: str = ""
    ratio_to_ref: float | None = None
    ci95_low_us: float | None = None
    ci95_high_us: float | None = None
    timing_mode: str = "direct"
    stage_metrics: dict[str, Any] | None = None


@dataclass(frozen=True)
class Verdict:
    bundle_id: str
    target: str
    status: str                  # "ok" | "failed" | "hardware_mismatch" | "timeout"
    hardware: HardwareInfo | None
    stages_s: dict[str, float]
    kernels: tuple[KernelVerdict, ...]
    error: str = ""
    ref_kernel: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "sleek.remote.verdict.v2",
            "bundle_id": self.bundle_id,
            "target": self.target,
            "status": self.status,
            "hardware": asdict(self.hardware) if self.hardware else None,
            "stages_s": dict(self.stages_s),
            "kernels": [asdict(k) for k in self.kernels],
            "error": self.error,
            "ref_kernel": self.ref_kernel,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Verdict":
        hw_d = d.get("hardware")
        hw = HardwareInfo(**{k: v for k, v in hw_d.items() if k in HardwareInfo.__dataclass_fields__}) if hw_d else None
        kfields = set(KernelVerdict.__dataclass_fields__)
        ks = tuple(KernelVerdict(**{k: v for k, v in kd.items() if k in kfields}) for kd in d.get("kernels", []))
        return cls(
            bundle_id=d["bundle_id"],
            target=d["target"],
            status=d["status"],
            hardware=hw,
            stages_s=dict(d.get("stages_s", {})),
            kernels=ks,
            error=d.get("error", ""),
            ref_kernel=d.get("ref_kernel", ""),
        )


def _parse_header(text: str):
    entry = re.search(r"void (_mlir_\w+?__mlir_ciface_\w+)\(void \*\*args, int32_t num_args\);", text)
    init = re.search(r"void (_mlir_\w+_cuda_init)\(void \*\*\);", text)
    load = re.search(r"void (_mlir_\w+_cuda_load_to_device)\(void \*\*\);", text)
    wrapper = re.search(r"static inline int32_t cute_dsl_\w+_wrapper\(([^)]*)\)", text)
    if not (entry and init and load and wrapper):
        raise RuntimeError("runner: unrecognized CuTe DSL export_to_c header")
    structs = {}
    for body, tname in re.findall(r"typedef struct \{([^}]*)\} (\w+_Tensor_\w+_t);", text):
        fields = []
        for ln in body.strip().splitlines():
            m = re.match(r"\s*(void \*|int32_t |int64_t )(\w+)(?:\[(\d+)\])?;", ln)
            if not m:
                raise RuntimeError(f"runner: unrecognized struct field {ln.strip()!r}")
            fields.append((m.group(1).strip(), m.group(2), int(m.group(3) or 0)))
        structs[tname] = fields
    params = [p.strip() for p in wrapper.group(1).split(",")][1:]
    return entry.group(1), init.group(1), load.group(1), structs, params


def _struct_type(fields):
    return type("ArgStruct", (ctypes.Structure,), {
        "_fields_": [(n, _C_TYPES[t] * c if c else _C_TYPES[t]) for t, n, c in fields]
    })


class _CUclusterDim(ctypes.Structure):
    _fields_ = [("x", ctypes.c_uint), ("y", ctypes.c_uint), ("z", ctypes.c_uint)]


class _CUlaunchAttrValue(ctypes.Union):
    _fields_ = [("pad", ctypes.c_char * 64), ("clusterDim", _CUclusterDim)]


class _CUlaunchAttr(ctypes.Structure):
    _fields_ = [("id", ctypes.c_uint), ("pad", ctypes.c_uint), ("value", _CUlaunchAttrValue)]


class _CUlaunchConfig(ctypes.Structure):
    _fields_ = [
        ("gridDimX", ctypes.c_uint), ("gridDimY", ctypes.c_uint), ("gridDimZ", ctypes.c_uint),
        ("blockDimX", ctypes.c_uint), ("blockDimY", ctypes.c_uint), ("blockDimZ", ctypes.c_uint),
        ("sharedMemBytes", ctypes.c_uint), ("hStream", ctypes.c_void_p),
        ("attrs", ctypes.POINTER(_CUlaunchAttr)), ("numAttrs", ctypes.c_uint),
    ]


def _configure_graph_driver_api(cu: Any) -> None:
    cu.cuStreamCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint]
    cu.cuStreamCreate.restype = ctypes.c_int
    cu.cuStreamDestroy_v2.argtypes = [ctypes.c_void_p]
    cu.cuStreamDestroy_v2.restype = ctypes.c_int
    cu.cuStreamSynchronize.argtypes = [ctypes.c_void_p]
    cu.cuStreamSynchronize.restype = ctypes.c_int
    cu.cuStreamBeginCapture_v2.argtypes = [ctypes.c_void_p, ctypes.c_int]
    cu.cuStreamBeginCapture_v2.restype = ctypes.c_int
    cu.cuStreamEndCapture.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
    cu.cuStreamEndCapture.restype = ctypes.c_int
    if hasattr(cu, "cuGraphInstantiateWithFlags"):
        cu.cuGraphInstantiateWithFlags.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_uint64]
        cu.cuGraphInstantiateWithFlags.restype = ctypes.c_int
    if hasattr(cu, "cuGraphInstantiate_v2"):
        cu.cuGraphInstantiate_v2.argtypes = [
            ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p, ctypes.c_size_t,
        ]
        cu.cuGraphInstantiate_v2.restype = ctypes.c_int
    cu.cuGraphLaunch.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    cu.cuGraphLaunch.restype = ctypes.c_int
    cu.cuGraphExecDestroy.argtypes = [ctypes.c_void_p]
    cu.cuGraphExecDestroy.restype = ctypes.c_int
    cu.cuGraphDestroy.argtypes = [ctypes.c_void_p]
    cu.cuGraphDestroy.restype = ctypes.c_int
    cu.cuEventCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint]
    cu.cuEventCreate.restype = ctypes.c_int
    cu.cuEventRecord.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    cu.cuEventRecord.restype = ctypes.c_int
    cu.cuEventSynchronize.argtypes = [ctypes.c_void_p]
    cu.cuEventSynchronize.restype = ctypes.c_int
    cu.cuEventElapsedTime.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_void_p, ctypes.c_void_p]
    cu.cuEventElapsedTime.restype = ctypes.c_int
    cu.cuEventDestroy_v2.argtypes = [ctypes.c_void_p]
    cu.cuEventDestroy_v2.restype = ctypes.c_int


def _instantiate_graph(drv: "_CudaDriver", graph: ctypes.c_void_p) -> ctypes.c_void_p:
    cu = drv.cu
    gexec = ctypes.c_void_p()
    if hasattr(cu, "cuGraphInstantiateWithFlags"):
        drv._chk(cu.cuGraphInstantiateWithFlags(ctypes.byref(gexec), graph, ctypes.c_uint64(0)), "cuGraphInstantiateWithFlags")
    else:
        err_node = ctypes.c_void_p()
        drv._chk(
            cu.cuGraphInstantiate_v2(ctypes.byref(gexec), graph, ctypes.byref(err_node), None, ctypes.c_size_t(0)),
            "cuGraphInstantiate_v2",
        )
    return gexec


class _CudaDriver:
    def __init__(self):
        self.cu = ctypes.CDLL("libcuda.so.1")
        self._chk(self.cu.cuInit(0), "cuInit")
        self.dev = ctypes.c_int(0)
        self._chk(self.cu.cuDeviceGet(ctypes.byref(self.dev), 0), "cuDeviceGet")
        self.ctx = ctypes.c_void_p()
        self._chk(self.cu.cuDevicePrimaryCtxRetain(ctypes.byref(self.ctx), self.dev), "cuDevicePrimaryCtxRetain")
        self._chk(self.cu.cuCtxSetCurrent(self.ctx), "cuCtxSetCurrent")
        _configure_graph_driver_api(self.cu)
        self._cluster_probe_mod: ctypes.c_void_p | None = None
        self._cluster_probe_fn: ctypes.c_void_p | None = None
        self._cluster_cache: dict[tuple[int, int, int, int], int] = {}

    def max_active_clusters(
        self,
        cluster_m: int,
        cluster_n: int,
        *,
        threads: int = 192,
        smem_bytes: int | None = None,
    ) -> int:
        """Hardware GPC-aware concurrent cluster capacity via ``cuOccupancyMaxActiveClusters``."""
        cm, cn, thr = int(cluster_m), int(cluster_n), int(threads)
        if cm < 1 or cn < 1 or cm * cn > 16 or thr < 1 or thr > 1024:
            raise ValueError(f"invalid cluster query: cluster=({cm}, {cn}), threads={thr}")
        if cm == 1 and cn == 1 and smem_bytes is None:
            return max(1, self.attr(16))
        key = (cm, cn, thr, -1 if smem_bytes is None else int(smem_bytes))
        if key in self._cluster_cache:
            return self._cluster_cache[key]
        if self._cluster_probe_fn is None:
            ptx = b".version 8.0\n.target sm_90\n.address_size 64\n.visible .entry _sleek_cluster_probe() { ret; }\n\0"
            mod = ctypes.c_void_p()
            fn = ctypes.c_void_p()
            self._chk(self.cu.cuModuleLoadData(ctypes.byref(mod), ptx), "cuModuleLoadData")
            self._chk(self.cu.cuModuleGetFunction(ctypes.byref(fn), mod, b"_sleek_cluster_probe"), "cuModuleGetFunction")
            self._cluster_probe_mod = mod
            self._cluster_probe_fn = fn
        fn = self._cluster_probe_fn
        max_optin = max(0, self.attr(97))
        dyn_smem = min((max_optin // 2) + 1024, max_optin) if smem_bytes is None else int(smem_bytes)
        if dyn_smem > 48 * 1024:
            self._chk(self.cu.cuFuncSetAttribute(fn, 8, ctypes.c_int(dyn_smem)), "cuFuncSetAttribute(MAX_DYNAMIC_SMEM)")
        self._chk(
            self.cu.cuFuncSetAttribute(fn, 12, ctypes.c_int(1 if cm * cn > 8 else 0)),
            "cuFuncSetAttribute(NON_PORTABLE_CLUSTER_SIZE)",
        )
        attr = _CUlaunchAttr()
        attr.id = 4  # CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
        attr.value.clusterDim = _CUclusterDim(cm, cn, 1)
        cfg = _CUlaunchConfig(cm, cn, 1, thr, 1, 1, dyn_smem, None, ctypes.pointer(attr), 1)
        out = ctypes.c_int(0)
        self._chk(self.cu.cuOccupancyMaxActiveClusters(ctypes.byref(out), fn, ctypes.byref(cfg)), "cuOccupancyMaxActiveClusters")
        val = max(0, int(out.value))
        self._cluster_cache[key] = val
        return val

    @staticmethod
    def _chk(rc: int, name: str) -> None:
        if rc != 0:
            raise RuntimeError(f"{name} failed with CUresult={rc}")

    def attr(self, code: int) -> int:
        val = ctypes.c_int(0)
        self._chk(self.cu.cuDeviceGetAttribute(ctypes.byref(val), code, self.dev), f"cuDeviceGetAttribute({code})")
        return int(val.value)

    def hardware_info(self) -> HardwareInfo:
        buf = ctypes.create_string_buffer(256)
        self._chk(self.cu.cuDeviceGetName(buf, 256, self.dev), "cuDeviceGetName")
        ver = ctypes.c_int(0)
        self._chk(self.cu.cuDriverGetVersion(ctypes.byref(ver)), "cuDriverGetVersion")
        smi = ""
        gpu_uuid = ""
        try:
            smi = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
                text=True, timeout=5,
            ).strip()
        except Exception:
            pass
        try:
            gpu_uuid = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"],
                text=True, timeout=5,
            ).strip().splitlines()[0].strip()
        except Exception:
            pass
        cid = os.environ.get("MODAL_TASK_ID") or os.environ.get("HOSTNAME") or socket.gethostname()
        return HardwareInfo(
            device_name=buf.value.decode("utf-8", errors="replace"),
            cc_major=self.attr(75),
            cc_minor=self.attr(76),
            num_sms=self.attr(16),
            l2_bytes=self.attr(38),
            driver_version=f"{ver.value // 1000}.{(ver.value % 1000) // 10}",
            nvidia_smi=smi,
            gpu_uuid=gpu_uuid,
            container_id=cid,
            numpy_version=np.__version__,
        )

    def malloc(self, nbytes: int) -> int:
        ptr = ctypes.c_uint64(0)
        self._chk(self.cu.cuMemAlloc_v2(ctypes.byref(ptr), ctypes.c_size_t(max(16, nbytes))), "cuMemAlloc_v2")
        return int(ptr.value)

    def free(self, ptr: int) -> None:
        if ptr:
            self.cu.cuMemFree_v2(ctypes.c_uint64(ptr))

    def htod(self, dst: int, arr: np.ndarray) -> None:
        raw = np.ascontiguousarray(arr)
        self._chk(self.cu.cuMemcpyHtoD_v2(ctypes.c_uint64(dst), raw.ctypes.data_as(ctypes.c_void_p), ctypes.c_size_t(raw.nbytes)), "cuMemcpyHtoD_v2")

    def dtoh(self, dst: np.ndarray, src: int) -> None:
        self._chk(self.cu.cuMemcpyDtoH_v2(dst.ctypes.data_as(ctypes.c_void_p), ctypes.c_uint64(src), ctypes.c_size_t(dst.nbytes)), "cuMemcpyDtoH_v2")

    def sync(self) -> None:
        self._chk(self.cu.cuCtxSynchronize(), "cuCtxSynchronize")

    def stream_create(self) -> ctypes.c_void_p:
        st = ctypes.c_void_p()
        self._chk(self.cu.cuStreamCreate(ctypes.byref(st), ctypes.c_uint(CU_STREAM_NON_BLOCKING)), "cuStreamCreate")
        return st

    def stream_sync(self, stream: ctypes.c_void_p) -> None:
        self._chk(self.cu.cuStreamSynchronize(stream), "cuStreamSynchronize")

    def stream_destroy(self, stream: ctypes.c_void_p | None) -> None:
        if stream is not None and stream.value:
            self.cu.cuStreamDestroy_v2(stream)

    def capture_graph(self, stream: ctypes.c_void_p, launch_fn, graph_iters: int) -> tuple[ctypes.c_void_p, ctypes.c_void_p]:
        self._chk(self.cu.cuStreamBeginCapture_v2(stream, CU_STREAM_CAPTURE_MODE_RELAXED), "cuStreamBeginCapture_v2")
        graph = ctypes.c_void_p()
        try:
            for _ in range(max(1, int(graph_iters))):
                launch_fn()
        except Exception:
            self.cu.cuStreamEndCapture(stream, ctypes.byref(graph))
            if graph.value:
                self.cu.cuGraphDestroy(graph)
            raise
        self._chk(self.cu.cuStreamEndCapture(stream, ctypes.byref(graph)), "cuStreamEndCapture")
        try:
            gexec = _instantiate_graph(self, graph)
        except Exception:
            if graph.value:
                self.cu.cuGraphDestroy(graph)
            raise
        return graph, gexec

    def graph_launch(self, gexec: ctypes.c_void_p, stream: ctypes.c_void_p) -> None:
        self._chk(self.cu.cuGraphLaunch(gexec, stream), "cuGraphLaunch")

    def graph_destroy(self, graph: ctypes.c_void_p | None, gexec: ctypes.c_void_p | None) -> None:
        if gexec is not None and gexec.value:
            self.cu.cuGraphExecDestroy(gexec)
        if graph is not None and graph.value:
            self.cu.cuGraphDestroy(graph)

    def event_create(self) -> ctypes.c_void_p:
        ev = ctypes.c_void_p()
        self._chk(self.cu.cuEventCreate(ctypes.byref(ev), 0), "cuEventCreate")
        return ev

    def event_record(self, ev: ctypes.c_void_p, stream: ctypes.c_void_p | int = 0) -> None:
        st = stream if isinstance(stream, ctypes.c_void_p) else ctypes.c_void_p(stream)
        self._chk(self.cu.cuEventRecord(ev, st), "cuEventRecord")

    def event_sync(self, ev: ctypes.c_void_p) -> None:
        self._chk(self.cu.cuEventSynchronize(ev), "cuEventSynchronize")

    def event_elapsed_ms(self, e0: ctypes.c_void_p, e1: ctypes.c_void_p) -> float:
        ms = ctypes.c_float(0.0)
        self._chk(self.cu.cuEventElapsedTime(ctypes.byref(ms), e0, e1), "cuEventElapsedTime")
        return float(ms.value)

    def event_destroy(self, ev: ctypes.c_void_p) -> None:
        self.cu.cuEventDestroy_v2(ev)

    def kernel_attrs(self, library: ctypes.c_void_p) -> tuple[int, int, int]:
        self.cu.cuLibraryGetKernelCount.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        self.cu.cuLibraryEnumerateKernels.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.c_void_p]
        self.cu.cuKernelGetAttribute.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int]
        cnt = ctypes.c_uint(0)
        if self.cu.cuLibraryGetKernelCount(ctypes.byref(cnt), library) != 0 or cnt.value == 0:
            return (0, 0, 0)
        ks = (ctypes.c_void_p * cnt.value)()
        if self.cu.cuLibraryEnumerateKernels(ks, cnt.value, library) != 0:
            return (0, 0, 0)
        max_r = max_l = max_s = 0
        val = ctypes.c_int(0)
        for i in range(cnt.value):
            kptr = ctypes.c_void_p(ks[i])
            if self.cu.cuKernelGetAttribute(ctypes.byref(val), 4, kptr, self.dev) == 0:
                max_r = max(max_r, int(val.value))
            if self.cu.cuKernelGetAttribute(ctypes.byref(val), 3, kptr, self.dev) == 0:
                max_l = max(max_l, int(val.value))
            if self.cu.cuKernelGetAttribute(ctypes.byref(val), 1, kptr, self.dev) == 0:
                max_s = max(max_s, int(val.value))
        return (max_r, max_l, max_s)


def _load_so_module(drv: _CudaDriver, so_path: Path, hdr_path: Path) -> dict[str, Any]:
    """Load one CuTe DSL exported ``.so`` + ``.h`` onto device 0 and query its kernel attributes."""
    hdr_txt = hdr_path.read_text(encoding="utf-8")
    entry_nm, init_nm, load_nm, structs, params = _parse_header(hdr_txt)
    lib = ctypes.CDLL(str(so_path))
    entry = getattr(lib, entry_nm)
    entry.argtypes, entry.restype = [ctypes.c_void_p, ctypes.c_int32], None
    library = ctypes.c_void_p()
    libptr = ctypes.pointer(library)
    pp = ctypes.pointer(libptr)
    ret = ctypes.c_int32(0)

    class _InitArgs(ctypes.Structure):
        _fields_ = [("library", ctypes.c_void_p), ("ret", ctypes.c_void_p)]

    class _LoadArgs(ctypes.Structure):
        _fields_ = [("library", ctypes.c_void_p), ("device_id", ctypes.c_void_p), ("ret", ctypes.c_void_p)]

    getattr(lib, init_nm)(ctypes.byref(_InitArgs(ctypes.cast(pp, ctypes.c_void_p), ctypes.cast(ctypes.pointer(ret), ctypes.c_void_p))))
    if ret.value != 0:
        raise RuntimeError(f"cuda_init failed for {so_path.name}: {ret.value}")
    dev_id = ctypes.c_int32(0)
    getattr(lib, load_nm)(ctypes.byref(_LoadArgs(ctypes.cast(pp, ctypes.c_void_p), ctypes.cast(ctypes.pointer(dev_id), ctypes.c_void_p), ctypes.cast(ctypes.pointer(ret), ctypes.c_void_p))))
    if ret.value != 0:
        raise RuntimeError(f"cuda_load_to_device failed for {so_path.name}: {ret.value}")
    regs, lmem, smem = drv.kernel_attrs(library)
    return {
        "lib": lib,
        "library": library,
        "libptr": libptr,
        "pp": pp,
        "structs": structs,
        "params": params,
        "entry": entry,
        "regs": regs,
        "lmem": lmem,
        "smem": smem,
    }


def _f32_to_bf16_u16(x: np.ndarray) -> np.ndarray:
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    is_nan = (u & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    rb = np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))
    bf16 = ((u + rb) >> np.uint32(16)).astype(np.uint16)
    if np.any(is_nan):
        bf16 = np.where(is_nan, ((u >> np.uint32(16)) | np.uint32(0x0040)).astype(np.uint16), bf16)
    return bf16


def _bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (np.ascontiguousarray(u16, dtype=np.uint16).astype(np.uint32) << np.uint32(16)).view(np.float32)


def _compute_input_digest(inputs: dict[str, np.ndarray], scalars: dict[str, int | float]) -> str:
    h = hashlib.sha256()
    for k in sorted(inputs):
        arr = np.ascontiguousarray(inputs[k])
        h.update(k.encode())
        h.update(str(arr.dtype).encode())
        h.update(str(arr.shape).encode())
        h.update(arr.tobytes())
    h.update(json.dumps({k: scalars[k] for k in sorted(scalars)}, sort_keys=True).encode())
    return h.hexdigest()[:24]


def _make_host_array(arg: dict[str, Any], dims: dict[str, int], rng: np.random.Generator) -> np.ndarray:
    kind = arg["kind"]
    dt = arg["dtype"]
    if kind in ("scalar", "device_scalar"):
        shape = (1,)
    elif kind == "scales":
        is_b = (arg.get("scales") == "b") or str(arg.get("name", "")).startswith("b_")
        m = dims.get("N" if is_b else "M", dims.get("R", 128))
        k = dims.get("K", dims.get("C", 128))
        vec = int(arg.get("vec", 32) or 32)
        k_blk = max(4, (k + vec - 1) // vec)
        k_pad = ((k_blk + 3) // 4) * 4
        shape = (((m + 127) // 128) * 128 * k_pad,)
    else:
        shape = tuple(int(dims[d]) for d in arg["dims"])
        if arg.get("batch"):
            shape = (int(dims[arg["batch"]]),) + shape
        if dt == "float4_e2m1fn" and shape:
            shape = (*shape[:-1], shape[-1] // 2)
    is_in = arg.get("role") == "input"
    if dt == "bfloat16":
        if is_in:
            return _f32_to_bf16_u16((rng.standard_normal(shape) * 0.25).astype(np.float32))
        return np.zeros(shape, dtype=np.uint16)
    np_dt = {
        "float32": np.float32, "float16": np.float16, "int32": np.int32, "uint32": np.uint32,
        "int64": np.int64, "uint16": np.uint16, "uint8": np.uint8,
        "float4_e2m1fn": np.uint8, "float8_e4m3fn": np.uint8, "float8_e5m2": np.uint8, "float8_e8m0fnu": np.uint8,
    }[dt]
    if not is_in:
        return np.zeros(shape, dtype=np_dt)
    if np_dt in (np.float32, np.float16):
        return (rng.standard_normal(shape) * 0.25).astype(np_dt)
    if arg.get("name") == "offsets" and np_dt in (np.int32, np.int64) and len(shape) == 1 and shape[0] >= 2:
        total = int(dims.get("TK", dims.get("R", dims.get("M", shape[0] - 1))))
        return np.linspace(0, total, shape[0], dtype=np_dt)
    if np_dt == np.uint8:
        return rng.integers(0, 64, size=shape, dtype=np.uint8)
    return rng.integers(0, 64, size=shape, dtype=np_dt)


def _load_runtime_libs(extra_libs: list[str] | None = None) -> list[Any]:
    loaded = []
    candidates: list[str] = []
    if extra_libs:
        candidates.extend(extra_libs)
    if os.environ.get("SLEEK_REMOTE_RUNTIME_LIB"):
        candidates.append(os.environ["SLEEK_REMOTE_RUNTIME_LIB"])
    if os.environ.get("CUTE_DSL_LIBS"):
        candidates.extend(p for p in os.environ["CUTE_DSL_LIBS"].split(":") if p)
    if os.path.exists("/opt/sleek/lib/libcute_dsl_runtime.so"):
        candidates.append("/opt/sleek/lib/libcute_dsl_runtime.so")
    seen = set()
    for p in candidates:
        if p and p not in seen and os.path.exists(p):
            seen.add(p)
            loaded.append(ctypes.CDLL(p, mode=ctypes.RTLD_GLOBAL))
    if not loaded:
        raise RuntimeError("runner: libcute_dsl_runtime.so not found (set SLEEK_REMOTE_RUNTIME_LIB or CUTE_DSL_LIBS)")
    return loaded


def _compare_outputs_vs_oracle(
    outputs: list[tuple[str, str, int, np.ndarray]],
    expected_npz: dict[str, np.ndarray],
    oracle_checks: dict[str, dict[str, Any]],
) -> tuple[bool, float, float, int, str]:
    """Compare output arrays against shipped ``expected.npz`` according to ``oracle_checks``."""
    max_abs = 0.0
    max_rel_l2 = 0.0
    total_bad = 0
    bad_msgs: list[str] = []
    for pname, dt, _, host_arr in outputs:
        if pname not in oracle_checks or pname not in expected_npz:
            continue
        spec = oracle_checks[pname]
        ref = expected_npz[pname]
        mode = spec.get("mode", "tol")
        if mode == "exact":
            if host_arr.shape != ref.shape or host_arr.dtype != ref.dtype:
                bad = int(host_arr.size)
                bad_msgs.append(f"{pname}: shape/dtype mismatch {host_arr.shape}/{host_arr.dtype} vs {ref.shape}/{ref.dtype}")
            else:
                bad = int(np.sum(host_arr != ref))
                if bad > 0:
                    bad_msgs.append(f"{pname}: {bad} bitwise mismatches")
            total_bad += bad
            if bad > 0:
                got64 = _bf16_u16_to_f32(host_arr).astype(np.float64) if dt == "bfloat16" else host_arr.astype(np.float64)
                ref64 = _bf16_u16_to_f32(ref).astype(np.float64) if dt == "bfloat16" else ref.astype(np.float64)
                max_abs = max(max_abs, float(np.max(np.abs(got64 - ref64))))
        elif mode == "rel_l2":
            got64 = _bf16_u16_to_f32(host_arr).astype(np.float64) if dt == "bfloat16" else host_arr.astype(np.float64)
            ref64 = ref.astype(np.float64)
            rel_tol = float(spec.get("rel_l2", 3e-2))
            abs_tol = spec.get("max_abs")
            diff = np.abs(got64 - ref64)
            finite_bad = int(np.sum(~np.isfinite(got64) & np.isfinite(ref64)))
            cur_max = float(np.nanmax(diff)) if (diff.size and np.any(np.isfinite(diff))) else float("inf")
            denom = max(1e-12, float(np.linalg.norm(ref64)))
            cur_rel = float(np.linalg.norm(got64 - ref64) / denom) if diff.size else 0.0
            max_abs = max(max_abs, cur_max)
            max_rel_l2 = max(max_rel_l2, cur_rel)
            fail_rel = cur_rel > rel_tol
            fail_abs = (abs_tol is not None) and (cur_max > float(abs_tol))
            bad = finite_bad + (1 if (fail_rel or fail_abs) else 0)
            total_bad += bad
            if bad > 0:
                bad_msgs.append(
                    f"{pname}: rel_l2={cur_rel:.4e} (tol={rel_tol}), max_abs={cur_max:.4e}, nonfinite={finite_bad}"
                )
        else:
            got64 = _bf16_u16_to_f32(host_arr).astype(np.float64) if dt == "bfloat16" else host_arr.astype(np.float64)
            ref64 = ref.astype(np.float64)
            rtol = float(spec.get("rtol", 2e-2))
            atol = float(spec.get("atol", 2e-2))
            diff = np.abs(got64 - ref64)
            finite_bad = int(np.sum(~np.isfinite(got64) & np.isfinite(ref64)))
            tol_bound = np.maximum(atol, rtol * np.maximum(1.0, np.abs(ref64)))
            val_bad = int(np.sum(diff > tol_bound))
            bad = finite_bad + val_bad
            total_bad += bad
            if diff.size:
                cur_max = float(np.nanmax(diff)) if np.any(np.isfinite(diff)) else float("inf")
                max_abs = max(max_abs, cur_max)
                denom = max(1e-12, float(np.linalg.norm(ref64)))
                cur_rel = float(np.linalg.norm(got64 - ref64) / denom)
                max_rel_l2 = max(max_rel_l2, cur_rel)
            if bad > 0:
                bad_msgs.append(f"{pname}: {bad} elems > tol(rtol={rtol}, atol={atol}), max_abs={max_abs:.4e}")
    return (total_bad == 0, max_abs, max_rel_l2, total_bad, "; ".join(bad_msgs))
