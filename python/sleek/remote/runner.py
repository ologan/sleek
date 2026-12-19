# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Standalone zero-PyTorch, zero-CuTe-DSL GPU runner for ``sleek.remote`` bundles (Verdict v2).

Uses ONLY Python stdlib + ``ctypes`` + ``numpy`` + ``libcuda.so.1`` + ``libcute_dsl_runtime.so``.
Runs identically locally (``LocalBackend``) and inside Modal B200/B300 containers (``ModalBackend``).

Key guarantees:
  - Loads shipped ``inputs.npz`` and checks SHA-256 ``input_digest`` (``"input_drift"`` on mismatch).
  - Verifies first-pass outputs against shipped ``expected.npz`` (bitwise-exact or tol per spec),
    reporting ``oracle_checked``, ``oracle_pass``, ``max_abs_err``, ``rel_l2_err``, ``mismatched_elems``.
  - Runs kernels through a persistent worker subprocess with a per-kernel watchdog timeout; respawns
    on timeout, crash, OR any CUDA error (sticky-error protection, capped at 3 respawns per bundle)
    while streaming verdicts kernel-by-kernel so one hang never loses earlier or later results.
  - Records ``gpu_uuid``, ``container_id``, and ``numpy_version`` in ``HardwareInfo``.
  - Supports family targets ending in ``f`` (e.g. ``sm_100f`` matches any 10.x compute capability).
"""
from __future__ import annotations

import ctypes
import hashlib
import io
import json
import os
import re
import select
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import tarfile
import tempfile
import time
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


def _parse_target_cc(target: str) -> tuple[int, int, str]:
    """Return ``(cc_major, cc_minor, suffix)`` where suffix is ``'a'``, ``'f'``, or ``''``."""
    m = re.match(r"sm_(\d+)(\d)([af]?)$", target)
    if not m:
        raise ValueError(f"unrecognized target {target!r}")
    return (int(m.group(1)), int(m.group(2)), m.group(3))


def target_matches_cc(target: str, cc: tuple[int, int]) -> bool:
    """Proposal 1.7: ``a``/plain targets require exact CC match; ``f`` family targets match same major and minor >= target."""
    want_maj, want_min, suffix = _parse_target_cc(target)
    if suffix == "f":
        return cc[0] == want_maj and cc[1] >= want_min
    return cc == (want_maj, want_min)


CU_STREAM_NON_BLOCKING = 1
CU_STREAM_CAPTURE_MODE_RELAXED = 2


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


def _bootstrap_ci95(samples: list[float], *, n_boot: int = 400, seed: int = 17401) -> tuple[float, float]:
    """Standalone non-parametric bootstrap 95% CI for the median (zero Sleek imports)."""
    if not samples:
        return (0.0, 0.0)
    arr = np.asarray(samples, dtype=np.float64)
    if arr.size == 1:
        v = round(float(arr[0]), 3)
        return (v, v)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    meds = np.median(arr[idx], axis=1)
    lo, hi = np.percentile(meds, [2.5, 97.5])
    return (round(float(lo), 3), round(float(hi), 3))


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


def _f32_to_bf16_u16(x: np.ndarray) -> np.ndarray:
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    rb = np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))
    return ((u + rb) >> np.uint32(16)).astype(np.uint16)


def _bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)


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


def _is_cuda_error_msg(msg: str) -> bool:
    return any(tok in msg for tok in (
        "CUresult=", "cuda_init failed", "cuda_load_to_device failed", "kernel launch returned error",
    ))


def _f32_to_bf16_u16(x: np.ndarray) -> np.ndarray:
    u32 = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    u32 = u32 + np.uint32(0x7FFF) + lsb
    return (u32 >> np.uint32(16)).astype(np.uint16)


def _compact_strides(shape: tuple[int, ...]) -> tuple[int, ...]:
    st = [1] * len(shape)
    for i in range(len(shape) - 2, -1, -1):
        st[i] = st[i + 1] * shape[i + 1]
    return tuple(st)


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


def _prepare_kernel_handle(
    drv: _CudaDriver,
    hw: HardwareInfo,
    work: Path,
    kspec: dict[str, Any],
    stream: ctypes.c_void_p,
) -> dict[str, Any]:
    """Load one kernel's ``.so``, allocate/upload its arguments, and bind its ctypes launch array to ``stream``."""
    dims = {k: int(v) for k, v in kspec["dims"].items()}
    allocs: list[int] = []
    timings = {"load_s": 0.0, "alloc_s": 0.0}
    try:
        t_l = time.perf_counter()
        manifest = json.loads((work / kspec["manifest_rel"]).read_text())
        loaded = _load_so_module(drv, work / kspec["so_rel"], work / kspec["header_rel"])
        entry = loaded["entry"]
        structs = loaded["structs"]
        params = loaded["params"]
        regs, lmem, smem = loaded["regs"], loaded["lmem"], loaded["smem"]
        timings["load_s"] = time.perf_counter() - t_l

        t_a = time.perf_counter()
        scalars = dict(kspec.get("scalars") or {})
        shipped_inputs: dict[str, np.ndarray] | None = None
        if kspec.get("inputs_rel"):
            in_path = work / kspec["inputs_rel"]
            if in_path.exists():
                with np.load(in_path, allow_pickle=False) as z:
                    shipped_inputs = {k: z[k] for k in z.files}
        rng = np.random.default_rng(int(kspec.get("seed", 17401)))
        arg_by_name = {a["name"]: a for a in manifest["arguments"]}
        keep: list[Any] = [loaded["lib"], loaded["library"], loaded["libptr"], loaded["pp"]]
        ptrs: list[int] = []
        outputs: list[tuple[str, str, int, np.ndarray]] = []
        used_inputs: dict[str, np.ndarray] = {}
        hparams = params[:len(manifest["arguments"])]

        for p in hparams:
            tname, pname = p.split()[0], p.split()[-1].lstrip("*")
            a = arg_by_name[pname]
            if a["kind"] == "number":
                val = scalars[pname] if pname in scalars else (1 if a["dtype"] in ("int32", "uint32", "int64") else 1.0)
                v = _NUM_CT[a["dtype"]](val)
                keep.append(v)
                ptrs.append(ctypes.addressof(v))
                continue
            arr = shipped_inputs[pname] if (shipped_inputs is not None and pname in shipped_inputs) else _make_host_array(a, dims, rng)
            used_inputs[pname] = arr
            dptr = drv.malloc(arr.nbytes)
            allocs.append(dptr)
            drv.htod(dptr, arr)
            if a.get("role") not in ("input", "scalar_in"):
                outputs.append((pname, a["dtype"], dptr, np.empty_like(arr)))
            s = _struct_type(structs[tname])()
            s.data = dptr
            fnames = {f[1] for f in structs[tname]}
            is_subbyte_fp4 = (a["dtype"] == "float4_e2m1fn" and arr.dtype == np.uint8 and arr.ndim >= 1)
            eff_shape = (*arr.shape[:-1], arr.shape[-1] * 2) if is_subbyte_fp4 else arr.shape
            if "dynamic_shapes" in fnames:
                shp = list(eff_shape) + [1] * (3 - arr.ndim) if a["kind"] == "data" else [arr.size]
                for i in range(len(s.dynamic_shapes)):
                    s.dynamic_shapes[i] = shp[i]
            if "dynamic_strides" in fnames:
                elem_st = [st // arr.itemsize for st in arr.strides]
                if is_subbyte_fp4:
                    elem_st = [st * 2 for st in elem_st[:-1]] + [1]
                if a["kind"] == "data" and len(elem_st) == 1 and len(s.dynamic_strides) == 1:
                    elem_st.append(int(eff_shape[0]))
                elif a["kind"] == "data" and len(elem_st) == 2:
                    elem_st.append(int(eff_shape[0]) * int(eff_shape[1]))
                lead = arr.ndim - 1
                dyn = [x for i, x in enumerate(elem_st) if i != lead]
                for i in range(len(s.dynamic_strides)):
                    s.dynamic_strides[i] = dyn[i]
            keep.append(s)
            ptrs.append(ctypes.addressof(s))

        actual_in_dig = _compute_input_digest(used_inputs, scalars)
        for la in manifest.get("launch_arguments", []):
            if la.get("name") == "stream":
                continue
            if la.get("name") == "max_active_clusters" or la.get("source") == "device_sm_count":
                mac_val = hw.num_sms
                cshape = la.get("cluster_shape")
                if isinstance(cshape, (list, tuple)) and len(cshape) == 2:
                    cm, cn = int(cshape[0]), int(cshape[1])
                    if cm * cn > 1:
                        try:
                            threads = int(manifest.get("threads", 192) or 192)
                            n_cl = drv.max_active_clusters(cm, cn, threads=threads)
                            if n_cl > 0:
                                mac_val = n_cl * cm * cn
                        except Exception:
                            mac_val = hw.num_sms
                v = ctypes.c_int32(mac_val)
            else:
                v = ctypes.c_int32(int(la.get("value", 0)))
            keep.append(v)
            ptrs.append(ctypes.addressof(v))

        stream_v = ctypes.c_void_p(int(stream.value or 0))
        ret_v = ctypes.c_int32(0)
        keep += [stream_v, ret_v]
        ptrs += [ctypes.addressof(stream_v), ctypes.addressof(ret_v)]
        c_arr = (ctypes.c_void_p * len(ptrs))(*ptrs)
        keep.append(c_arr)
        c_arr_addr = ctypes.addressof(c_arr)
        n_ptrs = len(ptrs)
        timings["alloc_s"] = time.perf_counter() - t_a
        return {
            "launch": lambda e=entry, a=c_arr_addr, n=n_ptrs: e(a, n),
            "ret_vs": [ret_v],
            "keep": keep,
            "allocs": allocs,
            "outputs": outputs,
            "actual_in_dig": actual_in_dig,
            "regs": regs,
            "lmem": lmem,
            "smem": smem,
            "timings": timings,
            "stage_meta": None,
        }
    except Exception:
        for p in allocs:
            drv.free(p)
        raise


def _prepare_pipeline_handle(
    drv: _CudaDriver,
    hw: HardwareInfo,
    work: Path,
    kspec: dict[str, Any],
    stream: ctypes.c_void_p,
    *,
    for_bench: bool = False,
    loaded_stages: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Load a multi-stage pipeline's ``.so`` stages, allocate shared device buffers, and bind launch closures."""
    _ = hw
    pinfo = kspec["pipeline"]
    stage_specs = pinfo["stages"]
    use_bench = bool(for_bench and pinfo.get("bench_buffers"))
    buf_specs = pinfo["bench_buffers"] if use_bench else pinfo["buffers"]
    base_scalars = dict(pinfo.get("bench_scalars") if (use_bench and pinfo.get("bench_scalars") is not None) else (kspec.get("scalars") or {}))
    out_names = set(pinfo.get("outputs") or [])

    allocs: list[int] = []
    timings = {"load_s": 0.0, "alloc_s": 0.0}
    try:
        t_l = time.perf_counter()
        if loaded_stages is None:
            loaded_stages = [_load_so_module(drv, work / st["so_rel"], work / st["header_rel"]) for st in stage_specs]
        timings["load_s"] = time.perf_counter() - t_l

        t_a = time.perf_counter()
        shipped_inputs: dict[str, np.ndarray] | None = None
        if kspec.get("inputs_rel"):
            in_path = work / kspec["inputs_rel"]
            if in_path.exists():
                with np.load(in_path, allow_pickle=False) as z:
                    shipped_inputs = {k: z[k] for k in z.files}
        rng = np.random.default_rng(int(kspec.get("seed", 17401)) + (1000 if use_bench else 0))

        dt_map = {
            "bfloat16": np.uint16,
            "float32": np.float32,
            "float16": np.float16,
            "int32": np.int32,
            "uint32": np.uint32,
            "int64": np.int64,
            "uint16": np.uint16,
            "uint8": np.uint8,
        }
        buf_map: dict[str, tuple[int, tuple[int, ...], tuple[int, ...]]] = {}
        outputs: list[tuple[str, str, int, np.ndarray]] = []
        used_inputs: dict[str, np.ndarray] = {}

        for bspec in buf_specs:
            bname = bspec["name"]
            bdt = bspec["dtype"]
            shp = tuple(int(x) for x in bspec["shape"])
            if bspec.get("alias_of"):
                src_ptr = buf_map[bspec["alias_of"]][0]
                buf_map[bname] = (src_ptr, shp, _compact_strides(shp))
                if bname in out_names:
                    outputs.append((bname, bdt, src_ptr, np.empty(shp, dtype=dt_map[bdt])))
                continue
            init = bspec.get("init", "zeros")
            np_dt = dt_map[bdt]
            ikey = bspec.get("input_key") or bname
            if (shipped_inputs is not None) and (init == "input" or not use_bench) and (ikey in shipped_inputs):
                arr = np.ascontiguousarray(shipped_inputs[ikey])
                used_inputs[bname] = arr
            elif init == "bf16_rand":
                arr = _f32_to_bf16_u16((rng.standard_normal(shp) * 0.2).astype(np.float32))
            elif init == "f32_rand":
                arr = (rng.standard_normal(shp) * 0.2).astype(np.float32)
            else:
                arr = np.zeros(shp, dtype=np_dt)
            dptr = drv.malloc(arr.nbytes)
            allocs.append(dptr)
            drv.htod(dptr, arr)
            buf_map[bname] = (dptr, arr.shape, _compact_strides(arr.shape))
            if bname in out_names:
                outputs.append((bname, bdt, dptr, np.empty_like(arr)))

        actual_in_dig = _compute_input_digest(used_inputs, base_scalars) if used_inputs else ""

        keep: list[Any] = []
        stage_calls: list[tuple[Any, int, int]] = []
        phase_calls: dict[str, list[tuple[Any, int, int]]] = {}
        ret_vs: list[ctypes.c_int32] = []
        stage_meta: dict[str, dict[str, int]] = {}
        max_regs = 0
        max_lmem = 0
        max_smem = 0

        for st_spec, loaded in zip(stage_specs, loaded_stages, strict=True):
            keep += [loaded["lib"], loaded["library"], loaded["libptr"], loaded["pp"]]
            max_regs = max(max_regs, int(loaded["regs"]))
            max_lmem = max(max_lmem, int(loaded["lmem"]))
            max_smem = max(max_smem, int(loaded["smem"]))
            stage_meta[st_spec["name"]] = {
                "regs": int(loaded["regs"]),
                "lmem_bytes": int(loaded["lmem"]),
                "smem_bytes": int(loaded["smem"]),
            }
            sc_map = dict(base_scalars)
            if st_spec.get("scalars"):
                sc_map.update(st_spec["scalars"])
            arg_map = dict(st_spec.get("arg_map") or {})
            ptrs: list[int] = []
            structs = loaded["structs"]
            for p in loaded["params"]:
                tname, pname = p.split()[0], p.split()[-1].lstrip("*")
                if pname == "stream" or "CUstream" in p or tname == "CUstream":
                    continue
                bkey = arg_map.get(pname, pname)
                if bkey in buf_map:
                    dptr, shp, strides = buf_map[bkey]
                    s = _struct_type(structs[tname])()
                    s.data = dptr
                    fnames = {f[1] for f in structs[tname]}
                    if "dynamic_shapes" in fnames:
                        for i in range(len(s.dynamic_shapes)):
                            s.dynamic_shapes[i] = int(shp[i])
                    if "dynamic_strides" in fnames:
                        lead = len(shp) - 1
                        dyn = [int(strides[i]) for i in range(len(strides)) if i != lead]
                        for i in range(len(s.dynamic_strides)):
                            s.dynamic_strides[i] = dyn[i]
                    keep.append(s)
                    ptrs.append(ctypes.addressof(s))
                elif bkey in sc_map:
                    val = sc_map[bkey]
                    c = ctypes.c_float(float(val)) if (isinstance(val, float) or "float" in tname) else ctypes.c_int32(int(val))
                    keep.append(c)
                    ptrs.append(ctypes.addressof(c))
                else:
                    raise KeyError(f"pipeline stage {st_spec['name']!r}: unbound parameter {pname!r} (mapped={bkey!r})")
            stream_v = ctypes.c_void_p(int(stream.value or 0))
            ret_v = ctypes.c_int32(0)
            keep += [stream_v, ret_v]
            ptrs += [ctypes.addressof(stream_v), ctypes.addressof(ret_v)]
            c_arr = (ctypes.c_void_p * len(ptrs))(*ptrs)
            keep.append(c_arr)
            ret_vs.append(ret_v)
            call_tup = (loaded["entry"], ctypes.addressof(c_arr), len(ptrs))
            stage_calls.append(call_tup)
            ph = str(st_spec.get("phase") or "")
            if ph:
                phase_calls.setdefault(ph, []).append(call_tup)

        def _launch_pipeline() -> None:
            for e_fn, c_addr, n_p in stage_calls:
                e_fn(c_addr, n_p)

        phase_launches: dict[str, Any] = {}
        if len(phase_calls) >= 2:
            for ph_name, ph_list in phase_calls.items():
                def _make_ph(calls=ph_list):
                    def _run() -> None:
                        for e_fn, c_addr, n_p in calls:
                            e_fn(c_addr, n_p)
                    return _run
                phase_launches[ph_name] = _make_ph()

        timings["alloc_s"] = time.perf_counter() - t_a
        return {
            "launch": _launch_pipeline,
            "phase_launches": phase_launches,
            "ret_vs": ret_vs,
            "keep": keep,
            "allocs": allocs,
            "outputs": outputs,
            "actual_in_dig": actual_in_dig,
            "regs": max_regs,
            "lmem": max_lmem,
            "smem": max_smem,
            "timings": timings,
            "stage_meta": stage_meta,
            "loaded_stages": loaded_stages,
        }
    except Exception:
        for p in allocs:
            drv.free(p)
        raise


def _summarize_times(times_us: list[float], *, measure_noise: bool) -> tuple[float, float, float, float, float | None]:
    med = round(statistics.median(times_us), 3)
    q25, q75 = np.percentile(times_us, [25, 75])
    iqr = round(float(q75 - q25), 3)
    ci_lo, ci_hi = _bootstrap_ci95(times_us)
    noise_pct = None
    if measure_noise and len(times_us) >= 6:
        a_med = statistics.median(times_us[0::2])
        b_med = statistics.median(times_us[1::2])
        noise_pct = round(abs(a_med - b_med) / max(1e-6, min(a_med, b_med)) * 100.0, 3)
    return med, iqr, ci_lo, ci_hi, noise_pct


def _execute_one_kernel(
    drv: _CudaDriver,
    hw: HardwareInfo,
    work: Path,
    kspec: dict[str, Any],
    *,
    bundle_target: str = "",
    skip_timing: bool = False,
    capture_outputs: dict[str, np.ndarray] | None = None,
) -> tuple[KernelVerdict, dict[str, float]]:
    """Run one kernel from an unpacked bundle directory, checking CC, input digest, oracle, and CUDA-graphed timing."""
    kname = kspec["name"]
    deterministic = bool(kspec.get("deterministic", True))
    k_target = str(kspec.get("target") or bundle_target or "")
    timings = {"load_s": 0.0, "alloc_s": 0.0, "run_s": 0.0, "digest_s": 0.0}
    if k_target and not target_matches_cc(k_target, (hw.cc_major, hw.cc_minor)):
        return KernelVerdict(
            name=kname, status="hardware_mismatch", plan_hash=kspec["plan_hash"], digest="",
            all_finite=False, median_us=None, iqr_us=None, noise_pct=None,
            regs=0, lmem_bytes=0, smem_bytes=0,
            error=f"kernel targets {k_target} but host GPU is {hw.device_name} (CC {hw.cc_major}.{hw.cc_minor})",
            deterministic=deterministic,
        ), timings

    stream: ctypes.c_void_p | None = None
    hnd: dict[str, Any] | None = None
    bench_hnd: dict[str, Any] | None = None
    graph: ctypes.c_void_p | None = None
    gexec: ctypes.c_void_p | None = None
    is_pipeline = (kspec.get("kind") == "pipeline")
    try:
        stream = drv.stream_create()
        hnd = (
            _prepare_pipeline_handle(drv, hw, work, kspec, stream, for_bench=False)
            if is_pipeline
            else _prepare_kernel_handle(drv, hw, work, kspec, stream)
        )
        timings["load_s"] = hnd["timings"]["load_s"]
        timings["alloc_s"] = hnd["timings"]["alloc_s"]
        regs, lmem, smem = hnd["regs"], hnd["lmem"], hnd["smem"]
        actual_in_dig = hnd["actual_in_dig"]

        want_in_dig = kspec.get("input_digest") or ""
        if want_in_dig and actual_in_dig != want_in_dig:
            return KernelVerdict(
                name=kname, status="input_drift", plan_hash=kspec["plan_hash"], digest="",
                all_finite=False, median_us=None, iqr_us=None, noise_pct=None,
                regs=regs, lmem_bytes=lmem, smem_bytes=smem,
                error=f"input digest mismatch: got {actual_in_dig}, expected {want_in_dig}",
                deterministic=deterministic, input_digest=actual_in_dig,
            ), timings

        launch = hnd["launch"]
        ret_vs = hnd["ret_vs"]
        outputs = hnd["outputs"]

        # Pass 1: single correctness launch & immediate readback (safe for stateful kernels like argmax_step!)
        t_r = time.perf_counter()
        launch()
        drv.stream_sync(stream)
        for rv in ret_vs:
            if rv.value != 0:
                raise RuntimeError(f"kernel launch returned error {rv.value}")

        t_d = time.perf_counter()
        h = hashlib.sha256()
        all_fin = True
        per_out_metrics: dict[str, dict[str, Any]] = {}
        for pname, dt, dptr, host_arr in outputs:
            drv.dtoh(host_arr, dptr)
            if capture_outputs is not None:
                capture_outputs[pname] = host_arr.copy()
            out_bytes = np.ascontiguousarray(host_arr).tobytes()
            h.update(pname.encode())
            h.update(out_bytes)
            if dt == "bfloat16":
                fin_i = bool(np.all(np.isfinite(_bf16_u16_to_f32(host_arr))))
            elif dt in ("float32", "float16"):
                fin_i = bool(np.all(np.isfinite(host_arr)))
            else:
                fin_i = True
            all_fin = all_fin and fin_i
            if is_pipeline:
                per_out_metrics[pname] = {
                    "finite": fin_i,
                    "digest": hashlib.sha256(out_bytes).hexdigest()[:16],
                }

        oracle_checked = False
        oracle_pass: bool | None = None
        max_abs_err: float | None = None
        rel_l2_err: float | None = None
        mismatched_elems = 0
        oracle_err_msg = ""
        if kspec.get("expected_rel") and kspec.get("oracle_checks"):
            exp_path = work / kspec["expected_rel"]
            if exp_path.exists():
                with np.load(exp_path, allow_pickle=False) as z:
                    exp_dict = {k: z[k] for k in z.files}
                oracle_checked = True
                oracle_pass, max_abs_err, rel_l2_err, mismatched_elems, oracle_err_msg = _compare_outputs_vs_oracle(
                    outputs, exp_dict, kspec["oracle_checks"],
                )
                if is_pipeline:
                    for pname, dt, _, host_arr in outputs:
                        if pname in exp_dict and pname in per_out_metrics:
                            got64 = _bf16_u16_to_f32(host_arr).astype(np.float64) if dt == "bfloat16" else host_arr.astype(np.float64)
                            ref64 = exp_dict[pname].astype(np.float64)
                            diff = np.abs(got64 - ref64)
                            denom = max(1e-12, float(np.linalg.norm(ref64)))
                            per_out_metrics[pname]["max_abs"] = round(float(np.max(diff)) if diff.size else 0.0, 6)
                            per_out_metrics[pname]["rel_l2"] = round(float(np.linalg.norm(got64 - ref64) / denom) if diff.size else 0.0, 6)
        timings["digest_s"] = time.perf_counter() - t_d

        med = iqr = ci_lo = ci_hi = noise_pct = None
        timing_mode = "deferred" if skip_timing else "direct"
        if not skip_timing:
            bench_launch = launch
            if is_pipeline and (kspec.get("pipeline") or {}).get("bench_buffers"):
                loaded_stages = hnd.get("loaded_stages")
                for p in hnd["allocs"]:
                    drv.free(p)
                hnd["allocs"] = []
                bench_hnd = _prepare_pipeline_handle(
                    drv, hw, work, kspec, stream, for_bench=True, loaded_stages=loaded_stages,
                )
                timings["alloc_s"] += bench_hnd["timings"]["alloc_s"]
                bench_launch = bench_hnd["launch"]

            warmup = int(kspec.get("warmup", 5))
            reps = int(kspec.get("reps", 20))
            use_graph = bool(kspec.get("cuda_graph", True)) and reps > 0
            g_iters = max(1, int(kspec.get("graph_iters", 5)))
            for _ in range(warmup):
                bench_launch()
            drv.stream_sync(stream)

            if use_graph:
                try:
                    graph, gexec = drv.capture_graph(stream, bench_launch, g_iters)
                    drv.stream_sync(stream)
                    timing_mode = "cuda_graph"
                except Exception:
                    drv.graph_destroy(graph, gexec)
                    graph = gexec = None
                    timing_mode = "direct"

            e0, e1 = drv.event_create(), drv.event_create()
            times_us: list[float] = []
            try:
                for _ in range(reps):
                    drv.event_record(e0, stream)
                    if gexec is not None:
                        drv.graph_launch(gexec, stream)
                    else:
                        bench_launch()
                    drv.event_record(e1, stream)
                    drv.event_sync(e1)
                    div = float(g_iters) if gexec is not None else 1.0
                    times_us.append(drv.event_elapsed_ms(e0, e1) * 1000.0 / div)
            finally:
                drv.event_destroy(e0)
                drv.event_destroy(e1)
            if times_us:
                med, iqr, ci_lo, ci_hi, noise_pct = _summarize_times(
                    times_us, measure_noise=bool(kspec.get("measure_noise")),
                )
        phase_times: dict[str, float] = {}
        if is_pipeline and not skip_timing and reps > 0:
            ph_map = (bench_hnd or hnd).get("phase_launches") or {}
            if len(ph_map) >= 2:
                ph_reps = max(5, min(15, reps))
                e0, e1 = drv.event_create(), drv.event_create()
                try:
                    for ph_name, ph_fn in ph_map.items():
                        for _ in range(min(3, warmup)):
                            ph_fn()
                        drv.stream_sync(stream)
                        ptimes: list[float] = []
                        for _ in range(ph_reps):
                            drv.event_record(e0, stream)
                            ph_fn()
                            drv.event_record(e1, stream)
                            drv.event_sync(e1)
                            ptimes.append(drv.event_elapsed_ms(e0, e1) * 1000.0)
                        if ptimes:
                            phase_times[ph_name] = round(statistics.median(ptimes), 3)
                finally:
                    drv.event_destroy(e0)
                    drv.event_destroy(e1)
        timings["run_s"] = (time.perf_counter() - t_r) - timings["digest_s"]

        if not all_fin:
            status = "nonfinite"
        elif oracle_checked and not oracle_pass:
            status = "mismatch"
        else:
            status = "ok"
        stage_metrics = (
            {
                "stages": hnd.get("stage_meta") or {},
                "outputs": per_out_metrics,
                **({"phases_us": phase_times} if phase_times else {}),
            }
            if is_pipeline
            else None
        )
        return KernelVerdict(
            name=kname,
            status=status,
            plan_hash=kspec["plan_hash"],
            digest=h.hexdigest()[:16],
            all_finite=all_fin,
            median_us=med,
            iqr_us=iqr,
            noise_pct=noise_pct,
            regs=regs,
            lmem_bytes=lmem,
            smem_bytes=smem,
            error=oracle_err_msg,
            oracle_checked=oracle_checked,
            oracle_pass=oracle_pass,
            max_abs_err=round(max_abs_err, 6) if max_abs_err is not None else None,
            rel_l2_err=round(rel_l2_err, 6) if rel_l2_err is not None else None,
            mismatched_elems=mismatched_elems,
            deterministic=deterministic,
            input_digest=actual_in_dig,
            ci95_low_us=ci_lo,
            ci95_high_us=ci_hi,
            timing_mode=timing_mode,
            stage_metrics=stage_metrics,
        ), timings
    except Exception as exc:
        return KernelVerdict(
            name=kname, status="error", plan_hash=kspec["plan_hash"], digest="",
            all_finite=False, median_us=None, iqr_us=None, noise_pct=None,
            regs=0, lmem_bytes=0, smem_bytes=0,
            error=f"{type(exc).__name__}: {exc}",
            deterministic=deterministic,
        ), timings
    finally:
        drv.graph_destroy(graph, gexec)
        if bench_hnd is not None:
            for p in bench_hnd["allocs"]:
                drv.free(p)
        if hnd is not None:
            for p in hnd["allocs"]:
                drv.free(p)
        drv.stream_destroy(stream)


def _execute_interleaved_group(
    drv: _CudaDriver,
    hw: HardwareInfo,
    work: Path,
    kspecs: list[tuple[int, dict[str, Any]]],
) -> tuple[dict[int, dict[str, Any]], float]:
    """Time a group of kernels or multi-stage pipelines in alternating A/B/C/C/B/A CUDA-graphed rounds."""
    t_r = time.perf_counter()
    stream: ctypes.c_void_p | None = None
    handles: list[dict[str, Any]] = []
    e0 = e1 = None
    try:
        stream = drv.stream_create()
        for idx, kspec in kspecs:
            hnd = (
                _prepare_pipeline_handle(drv, hw, work, kspec, stream, for_bench=True)
                if kspec.get("kind") == "pipeline"
                else _prepare_kernel_handle(drv, hw, work, kspec, stream)
            )
            launch = hnd["launch"]
            warmup = int(kspec.get("warmup", 5))
            for _ in range(warmup):
                launch()
            drv.stream_sync(stream)
            use_graph = bool(kspec.get("cuda_graph", True))
            g_iters = max(1, int(kspec.get("graph_iters", 5)))
            graph = gexec = None
            mode = "interleaved_direct"
            if use_graph:
                try:
                    graph, gexec = drv.capture_graph(stream, launch, g_iters)
                    drv.stream_sync(stream)
                    mode = "interleaved_graph"
                except Exception:
                    drv.graph_destroy(graph, gexec)
                    graph = gexec = None
                    mode = "interleaved_direct"
            handles.append({
                "idx": idx,
                "kspec": kspec,
                "hnd": hnd,
                "launch": launch,
                "graph": graph,
                "gexec": gexec,
                "g_iters": g_iters if gexec is not None else 1,
                "mode": mode,
                "samples": [],
            })

        reps = max(1, max(int(ks.get("reps", 20)) for _, ks in kspecs))
        e0, e1 = drv.event_create(), drv.event_create()
        for rep in range(reps):
            order = handles if (rep % 2 == 0) else list(reversed(handles))
            for item in order:
                drv.event_record(e0, stream)
                if item["gexec"] is not None:
                    drv.graph_launch(item["gexec"], stream)
                else:
                    item["launch"]()
                drv.event_record(e1, stream)
                drv.event_sync(e1)
                item["samples"].append(drv.event_elapsed_ms(e0, e1) * 1000.0 / float(item["g_iters"]))

        out: dict[int, dict[str, Any]] = {}
        for item in handles:
            med, iqr, ci_lo, ci_hi, noise_pct = _summarize_times(
                item["samples"], measure_noise=bool(item["kspec"].get("measure_noise")),
            )
            out[item["idx"]] = {
                "median_us": med,
                "iqr_us": iqr,
                "ci95_low_us": ci_lo,
                "ci95_high_us": ci_hi,
                "noise_pct": noise_pct,
                "timing_mode": item["mode"],
            }
        return out, (time.perf_counter() - t_r)
    finally:
        if e0 is not None:
            drv.event_destroy(e0)
        if e1 is not None:
            drv.event_destroy(e1)
        for item in handles:
            drv.graph_destroy(item["graph"], item["gexec"])
            for p in item["hnd"]["allocs"]:
                drv.free(p)
        drv.stream_destroy(stream)


def _bundle_interleave_groups(meta: dict[str, Any], verdicts: list[KernelVerdict]) -> dict[str, list[int]]:
    """Group passing kernel indices by ``interleave_group`` when interleaved benchmarking is requested."""
    default_inter = bool(meta.get("interleaved", False))
    groups: dict[str, list[int]] = {}
    for idx, (kspec, kv) in enumerate(zip(meta["kernels"], verdicts, strict=True)):
        if kv.status != "ok":
            continue
        grp = str(kspec.get("interleave_group") or ("default" if default_inter else ""))
        if grp:
            groups.setdefault(grp, []).append(idx)
    return groups


def _kernel_targets_ok(meta: dict[str, Any], cc: tuple[int, int]) -> bool:
    """True if every kernel's target (or bundle target fallback) is compatible with ``cc``."""
    b_tgt = str(meta.get("target") or "")
    ks = meta.get("kernels") or []
    if not ks:
        return target_matches_cc(b_tgt, cc) if b_tgt else True
    return all(target_matches_cc(str(k.get("target") or b_tgt), cc) for k in ks)


def execute_bundle_inprocess(bundle_bytes: bytes, *, runtime_libs: list[str] | None = None) -> Verdict:
    """Unpack a bundle, verify hardware CC, run all kernels via ctypes + libcuda, and return ``Verdict``."""
    stages: dict[str, float] = {}
    t_s = time.perf_counter()
    bid = hashlib.sha256(bundle_bytes).hexdigest()
    work = Path(tempfile.mkdtemp(prefix="sleek-run-"))
    try:
        with tarfile.open(fileobj=io.BytesIO(bundle_bytes), mode="r:gz") as tf:
            tf.extractall(work, filter="data")
        meta = json.loads((work / "bundle.json").read_text())
        target = meta["target"]
        stages["unpack_s"] = round(time.perf_counter() - t_s, 4)

        t_s = time.perf_counter()
        _rt = _load_runtime_libs(runtime_libs)
        drv = _CudaDriver()
        hw = drv.hardware_info()
        stages["driver_init_s"] = round(time.perf_counter() - t_s, 4)

        t_s = time.perf_counter()
        ok_cc = _kernel_targets_ok(meta, (hw.cc_major, hw.cc_minor))
        stages["guard_s"] = round(time.perf_counter() - t_s, 4)
        if not ok_cc:
            ks = tuple(
                KernelVerdict(
                    k["name"], "hardware_mismatch", k["plan_hash"], "", False, None, None, None, 0, 0, 0,
                    f"bundle targets {k.get('target') or target} but host GPU is {hw.device_name} (CC {hw.cc_major}.{hw.cc_minor})",
                    deterministic=bool(k.get("deterministic", True)),
                )
                for k in meta["kernels"]
            )
            return Verdict(bid, target, "hardware_mismatch", hw, stages, ks,
                           f"hardware mismatch: expected {target}, found {hw.sm_arch} ({hw.device_name})")

        has_inter = bool(meta.get("interleaved")) or any(k.get("interleave_group") for k in meta["kernels"])
        load_total = alloc_total = run_total = dig_total = 0.0
        verdicts: list[KernelVerdict] = []
        for kspec in meta["kernels"]:
            skip_t = has_inter and bool(kspec.get("interleave_group") or meta.get("interleaved"))
            kv, tm = _execute_one_kernel(drv, hw, work, kspec, bundle_target=target, skip_timing=skip_t)
            load_total += tm["load_s"]
            alloc_total += tm["alloc_s"]
            run_total += tm["run_s"]
            dig_total += tm["digest_s"]
            verdicts.append(kv)
        if has_inter:
            from dataclasses import replace as _dc_replace

            for _grp, idxs in _bundle_interleave_groups(meta, verdicts).items():
                if len(idxs) >= 2:
                    updated, dt_s = _execute_interleaved_group(drv, hw, work, [(i, meta["kernels"][i]) for i in idxs])
                    run_total += dt_s
                    for i, upd in updated.items():
                        verdicts[i] = _dc_replace(verdicts[i], **upd)
                elif len(idxs) == 1:
                    i = idxs[0]
                    kv_t, tm_t = _execute_one_kernel(drv, hw, work, meta["kernels"][i], bundle_target=target, skip_timing=False)
                    run_total += tm_t["run_s"]
                    verdicts[i] = kv_t
        stages["load_s"] = round(load_total, 4)
        stages["alloc_s"] = round(alloc_total, 4)
        stages["run_s"] = round(run_total, 4)
        stages["digest_s"] = round(dig_total, 4)
        ref_k = str(meta.get("ref_kernel", "") or "")
        if ref_k:
            from dataclasses import replace as _dc_replace
            ref_us = next((v.median_us for v in verdicts if v.name == ref_k and v.median_us and v.median_us > 0), None)
            if ref_us is not None:
                verdicts = [
                    _dc_replace(v, ratio_to_ref=round(v.median_us / ref_us, 4)) if v.median_us is not None else v
                    for v in verdicts
                ]
        overall = "ok" if all(v.status == "ok" for v in verdicts) else "failed"
        return Verdict(bid, target, overall, hw, stages, tuple(verdicts), ref_kernel=ref_k)
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _worker_loop(work_dir: str) -> int:
    """Persistent GPU worker loop reading kernel indices on stdin and writing JSON-line verdicts on stdout."""
    work = Path(work_dir)
    meta = json.loads((work / "bundle.json").read_text())
    target = meta["target"]
    try:
        _rt = _load_runtime_libs()
        drv = _CudaDriver()
        hw = drv.hardware_info()
    except Exception as exc:
        sys.stdout.write(json.dumps({"event": "init_error", "error": f"{type(exc).__name__}: {exc}"}) + "\n")
        sys.stdout.flush()
        return 1
    ok_cc = _kernel_targets_ok(meta, (hw.cc_major, hw.cc_minor))
    sys.stdout.write(json.dumps({"event": "ready", "hardware": asdict(hw), "cc_ok": ok_cc}) + "\n")
    sys.stdout.flush()
    if not ok_cc:
        return 0
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        req = json.loads(line)
        cmd = req.get("cmd")
        if cmd == "quit":
            break
        if cmd == "interleaved_bench":
            idxs = [int(i) for i in req["indices"]]
            try:
                updated, dt_s = _execute_interleaved_group(drv, hw, work, [(i, meta["kernels"][i]) for i in idxs])
                sys.stdout.write(json.dumps({"event": "interleaved", "results": {str(k): v for k, v in updated.items()}, "run_s": dt_s}) + "\n")
            except Exception as exc:
                sys.stdout.write(json.dumps({"event": "interleaved_error", "error": f"{type(exc).__name__}: {exc}"}) + "\n")
            sys.stdout.flush()
            continue
        idx = int(req["index"])
        skip_t = bool(req.get("skip_timing", False))
        kspec = meta["kernels"][idx]
        kv, tm = _execute_one_kernel(drv, hw, work, kspec, bundle_target=target, skip_timing=skip_t)
        sys.stdout.write(json.dumps({"event": "verdict", "index": idx, "verdict": asdict(kv), "timings": tm}) + "\n")
        sys.stdout.flush()
    return 0


def _read_json_line_ex(proc: subprocess.Popen, timeout_s: float) -> tuple[bool, dict[str, Any] | None]:
    """Read one JSON line from ``proc.stdout`` within ``timeout_s`` seconds.

    Returns ``(timed_out, parsed_dict_or_None)``. On clean EOF, returns ``(False, None)``
    so callers never confuse an immediate worker crash with a timeout.
    """
    if proc.stdout is None:
        return False, None
    fd = proc.stdout.fileno()
    r, _, _ = select.select([fd], [], [], timeout_s)
    if not r:
        return True, None
    line = proc.stdout.readline()
    if not line:
        return False, None
    return False, json.loads(line)


def _read_json_line(proc: subprocess.Popen, timeout_s: float) -> dict[str, Any] | None:
    """Read one JSON line from ``proc.stdout`` within ``timeout_s`` seconds; returns ``None`` on timeout/EOF."""
    _, msg = _read_json_line_ex(proc, timeout_s)
    return msg


def _kill_process_group(p: subprocess.Popen | None, wait_s: float = 15.0) -> None:
    """Kill a child worker and its entire process group from outside (SIGKILL), even if blocked in CUDA."""
    if p is None:
        return
    if p.poll() is None:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError, OSError):
            try:
                p.kill()
            except OSError:
                pass
        try:
            p.wait(timeout=wait_s)
        except subprocess.TimeoutExpired:
            pass


class WatchedWorker:
    """Parent-managed external watchdog for GPU worker subprocesses.

    Unlike in-process ``signal.alarm()`` (whose Python handler cannot fire while blocked inside
    a CUDA driver call such as ``cuStreamSynchronize``), ``WatchedWorker`` runs the GPU kernel
    inside a child process in its own session (``start_new_session=True``), waits with
    ``select.select`` on the child's JSON stdout pipe, and sends ``SIGKILL`` to the child's
    process group from outside if ``timeout_s`` expires.
    """

    def __init__(
        self,
        cmd: list[str],
        *,
        env: dict[str, str] | None = None,
        init_timeout_s: float = 30.0,
        max_respawns: int = 3,
    ) -> None:
        self.cmd = list(cmd)
        self.env = dict(env) if env is not None else dict(os.environ)
        self.init_timeout_s = float(init_timeout_s)
        self.max_respawns = int(max_respawns)
        self.proc: subprocess.Popen | None = None
        self._stderr_file = None
        self.respawns = 0
        self.init_msg: dict[str, Any] | None = None

    def _close_stderr(self) -> str:
        tail = ""
        if self._stderr_file is not None:
            try:
                self._stderr_file.flush()
                self._stderr_file.seek(0)
                tail = self._stderr_file.read().strip()[-400:]
            except Exception:
                pass
            try:
                self._stderr_file.close()
            except Exception:
                pass
            self._stderr_file = None
        return tail

    def start(self) -> dict[str, Any]:
        self._close_stderr()
        # Drain worker stderr to an unbuffered temp file so chatty output never blocks on an undrained PIPE.
        self._stderr_file = tempfile.TemporaryFile(mode="w+", encoding="utf-8", errors="replace")
        p = subprocess.Popen(
            self.cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._stderr_file,
            text=True,
            env=self.env,
            start_new_session=True,
        )
        msg = _read_json_line(p, self.init_timeout_s)
        if msg is None:
            _kill_process_group(p)
            tail = self._close_stderr()
            raise RuntimeError(
                f"watched worker failed to initialize within {self.init_timeout_s:.1f}s"
                + (f": {tail}" if tail else "")
            )
        self.proc = p
        self.init_msg = msg
        return msg

    def request(self, payload: dict[str, Any], *, timeout_s: float) -> tuple[str, dict[str, Any] | None, str]:
        """Send one JSON request and wait up to ``timeout_s`` seconds.

        Returns ``(state, msg, error_str)`` where ``state`` is ``"ok"``, ``"timeout"``,
        ``"crash"``, or ``"respawn_exhausted"``.
        """
        if self.proc is None or self.proc.poll() is not None:
            if self.respawns >= self.max_respawns:
                return "respawn_exhausted", None, f"worker respawn cap ({self.max_respawns}) exhausted"
            self.respawns += 1
            self.start()

        assert self.proc is not None and self.proc.stdin is not None
        timed_out = False
        try:
            self.proc.stdin.write(json.dumps(payload) + "\n")
            self.proc.stdin.flush()
        except BrokenPipeError:
            msg = None
        else:
            timed_out, msg = _read_json_line_ex(self.proc, float(timeout_s))

        if msg is None:
            err_tail = ""
            if not timed_out:
                try:
                    self.proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    pass
            rc = self.proc.poll()
            _kill_process_group(self.proc)
            self.proc = None
            err_tail = self._close_stderr()
            if timed_out:
                return "timeout", None, f"external watchdog SIGKILLed hung worker after {timeout_s:.1f}s" + (
                    f": {err_tail}" if err_tail else ""
                )
            return "crash", None, f"worker crashed with rc={rc}" + (f": {err_tail}" if err_tail else "")
        return "ok", msg, ""

    def reset(self) -> None:
        """Terminate current worker so the next request respawns a clean CUDA context."""
        _kill_process_group(self.proc)
        self.proc = None
        self._close_stderr()

    def close(self) -> None:
        if self.proc is not None and self.proc.poll() is None and self.proc.stdin is not None:
            try:
                self.proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                self.proc.stdin.flush()
                self.proc.wait(timeout=5)
            except Exception:
                _kill_process_group(self.proc)
        else:
            _kill_process_group(self.proc)
        self.proc = None
        self._close_stderr()


def run_bundle_watched(
    bundle_bytes: bytes,
    *,
    timeout_s: float = 30.0,
    runtime_libs: list[str] | None = None,
    max_respawns: int = 3,
    on_verdict=None,
) -> Verdict:
    """Execute a bundle through a persistent GPU worker with per-kernel watchdog & sticky-CUDA-error respawn (Proposal 1.3).

    Streams verdicts per kernel (via optional ``on_verdict(KernelVerdict)`` callback) so a single hang or
    sticky CUDA error never loses earlier or later kernels. Respawns are capped at ``max_respawns``.
    """
    bid = hashlib.sha256(bundle_bytes).hexdigest()
    stages: dict[str, float] = {}
    t_u = time.perf_counter()
    work = Path(tempfile.mkdtemp(prefix="sleek-watch-"))
    proc: subprocess.Popen | None = None
    try:
        with tarfile.open(fileobj=io.BytesIO(bundle_bytes), mode="r:gz") as tf:
            tf.extractall(work, filter="data")
        meta = json.loads((work / "bundle.json").read_text())
        target = meta["target"]
        kernels = meta["kernels"]
        stages["unpack_s"] = round(time.perf_counter() - t_u, 4)

        env = dict(os.environ)
        if runtime_libs:
            env["SLEEK_REMOTE_RUNTIME_LIB"] = runtime_libs[0]

        hw: HardwareInfo | None = None
        respawns = 0

        def _spawn() -> tuple[subprocess.Popen, dict[str, Any]]:
            stderr_fh = open(work / f"worker_stderr_{respawns}.log", "w+", encoding="utf-8", errors="replace")
            p = subprocess.Popen(
                [sys.executable, "-u", str(Path(__file__).resolve()), "--worker", str(work)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=stderr_fh,
                text=True,
                env=env,
                start_new_session=True,
            )
            p._sleek_stderr_fh = stderr_fh  # type: ignore[attr-defined]
            msg = _read_json_line(p, max(15.0, float(timeout_s)))
            if msg is None:
                _kill_process_group(p)
                stderr_fh.close()
                raise RuntimeError("worker failed to initialize before timeout")
            return p, msg

        def _kill(p: subprocess.Popen | None) -> None:
            _kill_process_group(p)
            fh = getattr(p, "_sleek_stderr_fh", None) if p is not None else None
            if fh is not None:
                try:
                    fh.close()
                except Exception:
                    pass

        t_i = time.perf_counter()
        proc, init_msg = _spawn()
        stages["driver_init_s"] = round(time.perf_counter() - t_i, 4)
        if init_msg.get("event") == "init_error":
            _kill(proc)
            return Verdict(bid, target, "failed", None, stages, (), init_msg.get("error", "worker init error"))

        hw = HardwareInfo(**init_msg["hardware"])
        if not init_msg.get("cc_ok", False):
            _kill(proc)
            ks = tuple(
                KernelVerdict(
                    k["name"], "hardware_mismatch", k["plan_hash"], "", False, None, None, None, 0, 0, 0,
                    f"bundle targets {target} but host GPU is {hw.device_name} (CC {hw.cc_major}.{hw.cc_minor})",
                    deterministic=bool(k.get("deterministic", True)),
                )
                for k in kernels
            )
            return Verdict(bid, target, "hardware_mismatch", hw, stages, ks,
                           f"hardware mismatch: expected {target}, found {hw.sm_arch} ({hw.device_name})")

        has_inter = bool(meta.get("interleaved")) or any(k.get("interleave_group") for k in kernels)
        load_total = alloc_total = run_total = dig_total = 0.0
        verdicts: list[KernelVerdict] = []
        kfields = set(KernelVerdict.__dataclass_fields__)

        for idx, kspec in enumerate(kernels):
            if proc is None or proc.poll() is not None:
                if respawns >= max_respawns:
                    kv = KernelVerdict(
                        kspec["name"], "error", kspec["plan_hash"], "", False, None, None, None, 0, 0, 0,
                        f"worker respawn cap ({max_respawns}) exhausted",
                        deterministic=bool(kspec.get("deterministic", True)),
                    )
                    verdicts.append(kv)
                    if on_verdict:
                        on_verdict(kv)
                    continue
                respawns += 1
                proc, _ = _spawn()

            k_timeout = float(kspec["watchdog_s"]) if kspec.get("watchdog_s") is not None else float(timeout_s)
            skip_t = has_inter and bool(kspec.get("interleave_group") or meta.get("interleaved"))
            assert proc.stdin is not None
            timed_out = False
            try:
                proc.stdin.write(json.dumps({"cmd": "run", "index": idx, "skip_timing": skip_t}) + "\n")
                proc.stdin.flush()
            except BrokenPipeError:
                msg = None
            else:
                timed_out, msg = _read_json_line_ex(proc, k_timeout)

            if msg is None:
                # Timeout or unexpected worker crash: kill hung/dead worker and record per-kernel verdict!
                if not timed_out:
                    try:
                        proc.wait(timeout=2.0)
                    except subprocess.TimeoutExpired:
                        pass
                rc = proc.poll()
                _kill(proc)
                proc = None
                if timed_out:
                    kv = KernelVerdict(
                        kspec["name"], "timeout", kspec["plan_hash"], "", False, None, None, None, 0, 0, 0,
                        f"per-kernel watchdog SIGKILLed hung worker after {k_timeout:.1f}s",
                        deterministic=bool(kspec.get("deterministic", True)),
                    )
                else:
                    kv = KernelVerdict(
                        kspec["name"], "error", kspec["plan_hash"], "", False, None, None, None, 0, 0, 0,
                        f"worker crashed with rc={rc}",
                        deterministic=bool(kspec.get("deterministic", True)),
                    )
                verdicts.append(kv)
                if on_verdict:
                    on_verdict(kv)
                continue

            kd = msg["verdict"]
            kv = KernelVerdict(**{k: v for k, v in kd.items() if k in kfields})
            tm = msg.get("timings") or {}
            load_total += float(tm.get("load_s", 0.0))
            alloc_total += float(tm.get("alloc_s", 0.0))
            run_total += float(tm.get("run_s", 0.0))
            dig_total += float(tm.get("digest_s", 0.0))
            verdicts.append(kv)
            if on_verdict and not skip_t:
                on_verdict(kv)

            # Proposal 1.3: respawn persistent worker on ANY CUDA error so sticky errors don't poison later kernels!
            if kv.status == "error" and _is_cuda_error_msg(kv.error):
                _kill(proc)
                proc = None

        # Pass 2 (interleaved mode): time each passing interleave_group in alternating A/B/C/C/B/A CUDA graphs!
        if has_inter:
            from dataclasses import replace as _dc_replace

            p2_spawned = False
            for _grp, idxs in _bundle_interleave_groups(meta, verdicts).items():
                if proc is None or proc.poll() is not None:
                    if respawns < max_respawns or not p2_spawned:
                        if respawns < max_respawns:
                            respawns += 1
                        p2_spawned = True
                        proc, _ = _spawn()
                if proc is None or proc.stdin is None:
                    continue
                if len(idxs) >= 2:
                    grp_timeout = sum(
                        float(kernels[i]["watchdog_s"]) if kernels[i].get("watchdog_s") is not None else float(timeout_s)
                        for i in idxs
                    )
                    try:
                        proc.stdin.write(json.dumps({"cmd": "interleaved_bench", "indices": idxs}) + "\n")
                        proc.stdin.flush()
                        t_out, imsg = _read_json_line_ex(proc, grp_timeout)
                    except BrokenPipeError:
                        t_out, imsg = False, None
                    if imsg is not None and imsg.get("event") == "interleaved":
                        run_total += float(imsg.get("run_s", 0.0))
                        res_map = imsg.get("results") or {}
                        for i in idxs:
                            upd = res_map.get(str(i))
                            if upd:
                                verdicts[i] = _dc_replace(verdicts[i], **upd)
                            if on_verdict:
                                on_verdict(verdicts[i])
                    else:
                        if t_out or imsg is None:
                            _kill(proc)
                            proc = None
                        # Fallback to sequential single-kernel timing for this group if interleaved failed
                        for i in idxs:
                            if proc is None or proc.poll() is not None:
                                if respawns >= max_respawns:
                                    break
                                respawns += 1
                                proc, _ = _spawn()
                            assert proc.stdin is not None
                            k_to = float(kernels[i]["watchdog_s"]) if kernels[i].get("watchdog_s") is not None else float(timeout_s)
                            proc.stdin.write(json.dumps({"cmd": "run", "index": i, "skip_timing": False}) + "\n")
                            proc.stdin.flush()
                            _, rmsg = _read_json_line_ex(proc, k_to)
                            if rmsg and rmsg.get("event") == "verdict":
                                verdicts[i] = KernelVerdict(**{k: v for k, v in rmsg["verdict"].items() if k in kfields})
                                run_total += float((rmsg.get("timings") or {}).get("run_s", 0.0))
                            if on_verdict:
                                on_verdict(verdicts[i])
                elif len(idxs) == 1:
                    i = idxs[0]
                    k_to = float(kernels[i]["watchdog_s"]) if kernels[i].get("watchdog_s") is not None else float(timeout_s)
                    proc.stdin.write(json.dumps({"cmd": "run", "index": i, "skip_timing": False}) + "\n")
                    proc.stdin.flush()
                    _, rmsg = _read_json_line_ex(proc, k_to)
                    if rmsg and rmsg.get("event") == "verdict":
                        verdicts[i] = KernelVerdict(**{k: v for k, v in rmsg["verdict"].items() if k in kfields})
                        run_total += float((rmsg.get("timings") or {}).get("run_s", 0.0))
                    if on_verdict:
                        on_verdict(verdicts[i])

        if proc is not None and proc.poll() is None and proc.stdin is not None:
            try:
                proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                proc.stdin.flush()
                proc.wait(timeout=5)
            except Exception:
                _kill(proc)

        stages["load_s"] = round(load_total, 4)
        stages["alloc_s"] = round(alloc_total, 4)
        stages["run_s"] = round(run_total, 4)
        stages["digest_s"] = round(dig_total, 4)
        stages["worker_respawns"] = float(respawns)
        # Normalize per-kernel timings against container reference kernel when specified
        ref_k = str(meta.get("ref_kernel", "") or "")
        if ref_k:
            from dataclasses import replace as _dc_replace
            ref_us = next((v.median_us for v in verdicts if v.name == ref_k and v.median_us and v.median_us > 0), None)
            if ref_us is not None:
                verdicts = [
                    _dc_replace(v, ratio_to_ref=round(v.median_us / ref_us, 4)) if v.median_us is not None else v
                    for v in verdicts
                ]
        overall = "ok" if all(v.status == "ok" for v in verdicts) else (
            "timeout" if any(v.status == "timeout" for v in verdicts) and all(v.status in ("ok", "timeout") for v in verdicts) else "failed"
        )
        return Verdict(bid, target, overall, hw, stages, tuple(verdicts), ref_kernel=ref_k)
    finally:
        _kill(proc)
        shutil.rmtree(work, ignore_errors=True)


def _cli() -> int:
    if len(sys.argv) == 3 and sys.argv[1] == "--worker":
        return _worker_loop(sys.argv[2])
    if len(sys.argv) != 3:
        raise SystemExit("usage: runner.py <bundle.tar.gz> <verdict.json> | runner.py --worker <work_dir>")
    bbytes = Path(sys.argv[1]).read_bytes()
    v = execute_bundle_inprocess(bbytes)
    Path(sys.argv[2]).write_text(json.dumps(v.to_dict(), indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
