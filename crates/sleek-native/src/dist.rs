// SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//! Multi-GPU Blackwell distributed foundations (`sleek._native` PyO3 bindings).
//!
//! Zero `unsafe` in this module: all dynamic CUDA/NCCL FFI lives behind safe wrappers in
//! `crate::driver::multicast` and `crate::driver::nccl`. Blocking initialization and synchronization
//! calls release the Python GIL via `py.detach(...)`.

use crate::driver::{self, MulticastGroupHandle, MulticastRankHandle, NcclCommHandle, NcclError};
use crate::graph_ops::lock_mutex;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyByteArray, PyBytes, PyDict, PyList, PyTuple};
use std::ffi::CString;
use std::sync::Mutex;

fn nccl_err(e: NcclError) -> PyErr {
    PyRuntimeError::new_err(e.to_string())
}

fn extract_nccl_dtype(obj: &Bound<'_, PyAny>) -> PyResult<i32> {
    if obj.is_instance_of::<PyBool>() {
        return Err(PyValueError::new_err("NCCL dtype must not be a bool"));
    }
    if let Ok(s) = obj.extract::<String>() {
        return driver::parse_nccl_dtype(&s).map_err(|e| PyValueError::new_err(e.to_string()));
    }
    if let Ok(code) = obj.extract::<i32>() {
        if (0..=11).contains(&code) {
            return Ok(code);
        }
        return Err(PyValueError::new_err(format!("invalid ncclDataType_t enum {code}")));
    }
    Err(PyValueError::new_err(
        "NCCL dtype must be a dtype name string (e.g. 'bfloat16', 'float32') or ncclDataType_t int",
    ))
}

fn extract_nccl_redop(obj: &Bound<'_, PyAny>) -> PyResult<i32> {
    if obj.is_instance_of::<PyBool>() {
        return Err(PyValueError::new_err("NCCL op must not be a bool"));
    }
    if let Ok(s) = obj.extract::<String>() {
        return driver::parse_nccl_redop(&s).map_err(|e| PyValueError::new_err(e.to_string()));
    }
    if let Ok(code) = obj.extract::<i32>() {
        if (0..=4).contains(&code) {
            return Ok(code);
        }
        return Err(PyValueError::new_err(format!("invalid ncclRedOp_t enum {code}")));
    }
    Err(PyValueError::new_err(
        "NCCL op must be a string ('sum'|'prod'|'max'|'min'|'avg') or ncclRedOp_t int",
    ))
}

/// Pure module-image validator backing `prepare_module_image` (unit-testable without linking `libpython`).
fn finalize_module_image(mut raw: Vec<u8>) -> Result<Vec<u8>, &'static str> {
    if raw.is_empty() {
        return Err("module image must not be empty");
    }
    if raw.starts_with(b"\x7fELF") {
        if raw.len() < 64 {
            return Err("truncated ELF cubin image (expected at least 64-byte ELF header)");
        }
        return Ok(raw);
    }
    if raw.last().copied() != Some(0) {
        raw.push(0);
    }
    Ok(raw)
}

fn prepare_module_image(image: &Bound<'_, PyAny>) -> PyResult<Vec<u8>> {
    let raw: Vec<u8> = if let Ok(s) = image.extract::<String>() {
        s.into_bytes()
    } else if let Ok(b) = image.cast::<PyBytes>() {
        b.as_bytes().to_vec()
    } else if let Ok(ba) = image.cast::<PyByteArray>() {
        ba.to_vec()
    } else {
        return Err(PyValueError::new_err(
            "module image must be bytes, bytearray, or str (cubin/PTX)",
        ));
    };
    finalize_module_image(raw).map_err(PyValueError::new_err)
}

/// Pure bounds check backing `validate_bounds` (unit-testable without linking `libpython`).
fn check_bounds(offset: usize, len: usize, limit: usize, what: &str) -> Result<(), String> {
    let end = offset
        .checked_add(len)
        .ok_or_else(|| format!("{what}: offset + nbytes overflow"))?;
    if end > limit {
        return Err(format!("{what}: range [{offset}, {end}) exceeds aligned_size {limit}"));
    }
    Ok(())
}

fn validate_bounds(offset: usize, len: usize, limit: usize, what: &str) -> PyResult<()> {
    check_bounds(offset, len, limit, what).map_err(PyValueError::new_err)
}

// ------------------------------------------------------------------------------------------- Topology & NCCL functions

/// Inspect multi-GPU topology: device count, names, NVSwitch multicast support, P2P access matrix, and NCCL status.
#[pyfunction]
pub fn dist_topology<'py>(py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
    let n = driver::device_count().max(0);
    let mut names = Vec::with_capacity(n as usize);
    let mut multicast_supported = Vec::with_capacity(n as usize);
    let mut unified_addressing = Vec::with_capacity(n as usize);
    let mut peer_access = Vec::with_capacity(n as usize);

    for i in 0..n {
        names.push(driver::device_name_for(i).unwrap_or_else(|_| format!("cuda:{i}")));
        multicast_supported.push(driver::device_multicast_supported(i));
        unified_addressing.push(driver::device_unified_addressing(i));
        let mut row = Vec::with_capacity(n as usize);
        for j in 0..n {
            row.push(driver::device_can_access_peer(i, j).unwrap_or(i == j));
        }
        peer_access.push(row);
    }

    let d = PyDict::new(py);
    d.set_item("device_count", n)?;
    d.set_item("device_names", names)?;
    d.set_item("multicast_supported", multicast_supported)?;
    d.set_item("unified_addressing", unified_addressing)?;
    d.set_item("peer_access", peer_access)?;
    d.set_item("multicast_symbols_available", driver::multicast_symbols_available())?;
    d.set_item("nccl_available", driver::nccl_available())?;
    d.set_item("nccl_version", driver::nccl_version())?;
    Ok(d)
}

/// Whether `libnccl.so.2` (or `libnccl.so`) is dynamically available on this machine.
#[pyfunction]
pub fn nccl_available() -> bool {
    driver::nccl_available()
}

/// Installed NCCL version code (`ncclGetVersion`), or `None` if NCCL is unavailable.
#[pyfunction]
pub fn nccl_version() -> Option<i32> {
    driver::nccl_version()
}

/// Generate a 128-byte `ncclUniqueId` for multi-process `NcclComm.init_rank` rendezvous.
#[pyfunction]
pub fn nccl_get_unique_id<'py>(py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
    let uid = driver::nccl_get_unique_id().map_err(nccl_err)?;
    Ok(PyBytes::new(py, &uid))
}

/// Query CUDA multicast granularity (`cuMulticastGetGranularity`) for `num_devices` and `size`.
#[pyfunction]
#[pyo3(signature = (num_devices, size, handle_types = 0, recommended = true))]
pub fn multicast_granularity(num_devices: u32, size: usize, handle_types: u64, recommended: bool) -> PyResult<usize> {
    driver::multicast_granularity(num_devices, size, handle_types, recommended).map_err(crate::err)
}

/// Begin an NCCL group block (`ncclGroupStart`).
#[pyfunction]
pub fn nccl_group_start() -> PyResult<()> {
    driver::nccl_group_start().map_err(nccl_err)
}

/// End an NCCL group block (`ncclGroupEnd`), releasing the GIL while NCCL synchronizes/enqueues.
#[pyfunction]
pub fn nccl_group_end(py: Python<'_>) -> PyResult<()> {
    py.detach(driver::nccl_group_end).map_err(nccl_err)
}

// ------------------------------------------------------------------------------------------- NcclComm

/// Dynamic NCCL communicator (`dlopen("libnccl.so.2")`), RAII-owned and `CUDAGraph`-capturable.
#[pyclass(frozen, module = "sleek._native")]
pub struct NcclComm {
    inner: Mutex<Option<NcclCommHandle>>,
    rank: i32,
    world_size: i32,
    device: i32,
}

impl NcclComm {
    fn from_handle(h: NcclCommHandle) -> Self {
        let rank = h.rank;
        let world_size = h.world_size;
        let device = h.device;
        Self {
            inner: Mutex::new(Some(h)),
            rank,
            world_size,
            device,
        }
    }

    fn with_handle_detached<F, R>(&self, py: Python<'_>, f: F) -> PyResult<R>
    where
        F: FnOnce(&NcclCommHandle) -> Result<R, NcclError> + Send,
        R: Send,
    {
        enum CallErr {
            Poisoned,
            Closed,
            Nccl(NcclError),
        }
        let res = py.detach(|| {
            let guard = self.inner.lock().map_err(|_| CallErr::Poisoned)?;
            let h = guard.as_ref().ok_or(CallErr::Closed)?;
            f(h).map_err(CallErr::Nccl)
        });
        match res {
            Ok(v) => Ok(v),
            Err(CallErr::Poisoned) => Err(PyRuntimeError::new_err("mutex poisoned")),
            Err(CallErr::Closed) => Err(PyRuntimeError::new_err("NcclComm has been closed")),
            Err(CallErr::Nccl(e)) => Err(nccl_err(e)),
        }
    }
}

#[pymethods]
impl NcclComm {
    /// Initialize a single-process multi-GPU clique (`ncclCommInitAll`).
    ///
    /// When `devices` is `None`, initializes all visible CUDA devices `0..device_count()`.
    #[staticmethod]
    #[pyo3(signature = (devices = None))]
    fn init_all(py: Python<'_>, devices: Option<Vec<i32>>) -> PyResult<Vec<NcclComm>> {
        let devs = match devices {
            Some(d) => d,
            None => {
                let n = driver::device_count();
                if n <= 0 {
                    return Err(PyValueError::new_err("no CUDA devices available for NcclComm.init_all"));
                }
                (0..n).collect()
            }
        };
        let handles = py.detach(move || NcclCommHandle::init_all(&devs)).map_err(nccl_err)?;
        Ok(handles.into_iter().map(NcclComm::from_handle).collect())
    }

    /// Initialize one rank in a multi-process / multi-thread clique (`ncclCommInitRank`).
    ///
    /// When `device` is provided, sets the calling thread's current CUDA context to `device` first.
    #[staticmethod]
    #[pyo3(signature = (nranks, unique_id, rank, device = None))]
    fn init_rank(py: Python<'_>, nranks: i32, unique_id: &[u8], rank: i32, device: Option<i32>) -> PyResult<NcclComm> {
        let eff_dev = device.unwrap_or_else(driver::primary_device_ordinal);
        driver::device_set_current(eff_dev).map_err(crate::err)?;
        let uid = unique_id.to_vec();
        let h = py
            .detach(move || NcclCommHandle::init_rank(nranks, &uid, rank, eff_dev))
            .map_err(nccl_err)?;
        Ok(NcclComm::from_handle(h))
    }

    #[getter]
    fn rank(&self) -> i32 {
        self.rank
    }

    #[getter]
    fn world_size(&self) -> i32 {
        self.world_size
    }

    #[getter]
    fn device(&self) -> i32 {
        self.device
    }

    #[getter]
    fn handle(&self) -> PyResult<u64> {
        let guard = lock_mutex(&self.inner)?;
        Ok(guard.as_ref().map(|h| h.raw_handle()).unwrap_or(0))
    }

    /// Enqueue `ncclAllReduce` on `stream` (raw device pointers + `CUstream`; captures into `CUDAGraph`).
    #[pyo3(signature = (sendbuff, recvbuff, count, dtype, op = None, stream = 0))]
    #[allow(clippy::too_many_arguments)]
    fn all_reduce(
        &self,
        py: Python<'_>,
        sendbuff: u64,
        recvbuff: u64,
        count: usize,
        dtype: &Bound<'_, PyAny>,
        op: Option<&Bound<'_, PyAny>>,
        stream: u64,
    ) -> PyResult<()> {
        let dt = extract_nccl_dtype(dtype)?;
        let rop = match op {
            Some(o) => extract_nccl_redop(o)?,
            None => driver::parse_nccl_redop("sum").map_err(nccl_err)?,
        };
        self.with_handle_detached(py, |h| h.all_reduce(sendbuff, recvbuff, count, dt, rop, stream))
    }

    /// Enqueue `ncclReduceScatter` on `stream`.
    #[pyo3(signature = (sendbuff, recvbuff, recvcount, dtype, op = None, stream = 0))]
    #[allow(clippy::too_many_arguments)]
    fn reduce_scatter(
        &self,
        py: Python<'_>,
        sendbuff: u64,
        recvbuff: u64,
        recvcount: usize,
        dtype: &Bound<'_, PyAny>,
        op: Option<&Bound<'_, PyAny>>,
        stream: u64,
    ) -> PyResult<()> {
        let dt = extract_nccl_dtype(dtype)?;
        let rop = match op {
            Some(o) => extract_nccl_redop(o)?,
            None => driver::parse_nccl_redop("sum").map_err(nccl_err)?,
        };
        self.with_handle_detached(py, |h| h.reduce_scatter(sendbuff, recvbuff, recvcount, dt, rop, stream))
    }

    /// Enqueue `ncclAllGather` on `stream`.
    #[pyo3(signature = (sendbuff, recvbuff, sendcount, dtype, stream = 0))]
    fn all_gather(
        &self,
        py: Python<'_>,
        sendbuff: u64,
        recvbuff: u64,
        sendcount: usize,
        dtype: &Bound<'_, PyAny>,
        stream: u64,
    ) -> PyResult<()> {
        let dt = extract_nccl_dtype(dtype)?;
        self.with_handle_detached(py, |h| h.all_gather(sendbuff, recvbuff, sendcount, dt, stream))
    }

    /// Enqueue `ncclBroadcast` from `root` rank on `stream`.
    #[pyo3(signature = (sendbuff, recvbuff, count, dtype, root = 0, stream = 0))]
    #[allow(clippy::too_many_arguments)]
    fn broadcast(
        &self,
        py: Python<'_>,
        sendbuff: u64,
        recvbuff: u64,
        count: usize,
        dtype: &Bound<'_, PyAny>,
        root: i32,
        stream: u64,
    ) -> PyResult<()> {
        let dt = extract_nccl_dtype(dtype)?;
        self.with_handle_detached(py, |h| h.broadcast(sendbuff, recvbuff, count, dt, root, stream))
    }

    /// Enqueue point-to-point `ncclSend` to `peer` rank on `stream`.
    #[pyo3(signature = (sendbuff, count, dtype, peer, stream = 0))]
    fn send(
        &self,
        py: Python<'_>,
        sendbuff: u64,
        count: usize,
        dtype: &Bound<'_, PyAny>,
        peer: i32,
        stream: u64,
    ) -> PyResult<()> {
        let dt = extract_nccl_dtype(dtype)?;
        self.with_handle_detached(py, |h| h.send(sendbuff, count, dt, peer, stream))
    }

    /// Enqueue point-to-point `ncclRecv` from `peer` rank on `stream`.
    #[pyo3(signature = (recvbuff, count, dtype, peer, stream = 0))]
    fn recv(
        &self,
        py: Python<'_>,
        recvbuff: u64,
        count: usize,
        dtype: &Bound<'_, PyAny>,
        peer: i32,
        stream: u64,
    ) -> PyResult<()> {
        let dt = extract_nccl_dtype(dtype)?;
        self.with_handle_detached(py, |h| h.recv(recvbuff, count, dt, peer, stream))
    }

    /// Destroy the underlying NCCL communicator immediately (idempotent; also runs on GC).
    fn close(&self, py: Python<'_>) -> PyResult<()> {
        enum CloseErr {
            Poisoned,
            Nccl(NcclError),
        }
        let res = py.detach(|| {
            let mut guard = self.inner.lock().map_err(|_| CloseErr::Poisoned)?;
            if let Some(mut h) = guard.take() {
                h.destroy().map_err(CloseErr::Nccl)?;
            }
            Ok(())
        });
        match res {
            Ok(()) => Ok(()),
            Err(CloseErr::Poisoned) => Err(PyRuntimeError::new_err("mutex poisoned")),
            Err(CloseErr::Nccl(e)) => Err(nccl_err(e)),
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "NcclComm(rank={}, world_size={}, device={})",
            self.rank, self.world_size, self.device
        )
    }
}

// ------------------------------------------------------------------------------------------- MulticastGroup

/// RAII CUDA VMM Multicast team (`cuMulticast*` + physical VMM allocations + local & multicast VAs).
#[pyclass(frozen, module = "sleek._native")]
pub struct MulticastGroup {
    inner: Mutex<Option<MulticastGroupHandle>>,
    devices: Vec<i32>,
    requested_size: usize,
    aligned_size: usize,
    granularity: usize,
}

impl MulticastGroup {
    fn from_handle(h: MulticastGroupHandle) -> Self {
        let devices = h.bindings.iter().map(|b| b.device).collect();
        let requested_size = h.requested_size;
        let aligned_size = h.aligned_size;
        let granularity = h.granularity;
        Self {
            inner: Mutex::new(Some(h)),
            devices,
            requested_size,
            aligned_size,
            granularity,
        }
    }

    fn find_local_ptr(&self, dev: i32) -> PyResult<u64> {
        let guard = lock_mutex(&self.inner)?;
        let h = guard
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("MulticastGroup has been closed"))?;
        h.bindings
            .iter()
            .find(|b| b.device == dev)
            .map(|b| b.local_va)
            .ok_or_else(|| PyValueError::new_err(format!("device {dev} is not a member of this MulticastGroup")))
    }

    fn find_mc_ptr(&self, dev: i32) -> PyResult<u64> {
        let guard = lock_mutex(&self.inner)?;
        let h = guard
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("MulticastGroup has been closed"))?;
        h.bindings
            .iter()
            .find(|b| b.device == dev)
            .map(|b| b.mc_va)
            .ok_or_else(|| PyValueError::new_err(format!("device {dev} is not a member of this MulticastGroup")))
    }
}

#[pymethods]
impl MulticastGroup {
    #[new]
    #[pyo3(signature = (devices, size, handle_types = driver::CU_MEM_HANDLE_TYPE_NONE))]
    fn new(devices: Vec<i32>, size: usize, handle_types: u64) -> PyResult<Self> {
        Self::create(devices, size, handle_types)
    }

    /// Create a multicast group across `devices`, allocating `size` bytes (rounded up to granularity) per device.
    #[staticmethod]
    #[pyo3(signature = (devices, size, handle_types = driver::CU_MEM_HANDLE_TYPE_NONE))]
    fn create(devices: Vec<i32>, size: usize, handle_types: u64) -> PyResult<Self> {
        let h = MulticastGroupHandle::create(&devices, size, handle_types).map_err(crate::err)?;
        Ok(Self::from_handle(h))
    }

    #[getter]
    fn devices(&self) -> Vec<i32> {
        self.devices.clone()
    }

    #[getter]
    fn requested_size(&self) -> usize {
        self.requested_size
    }

    #[getter]
    fn aligned_size(&self) -> usize {
        self.aligned_size
    }

    #[getter]
    fn granularity(&self) -> usize {
        self.granularity
    }

    #[getter]
    fn mc_handle(&self) -> PyResult<u64> {
        let guard = lock_mutex(&self.inner)?;
        Ok(guard.as_ref().map(|h| h.mc_handle).unwrap_or(0))
    }

    /// Local mapped virtual addresses (one per device, in `self.devices` order).
    #[getter]
    fn local_ptrs(&self) -> PyResult<Vec<u64>> {
        let guard = lock_mutex(&self.inner)?;
        let h = guard
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("MulticastGroup has been closed"))?;
        Ok(h.bindings.iter().map(|b| b.local_va).collect())
    }

    /// Multicast mapped virtual addresses (one per device, in `self.devices` order; targets for `multimem.*`).
    #[getter]
    fn mc_ptrs(&self) -> PyResult<Vec<u64>> {
        let guard = lock_mutex(&self.inner)?;
        let h = guard
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("MulticastGroup has been closed"))?;
        Ok(h.bindings.iter().map(|b| b.mc_va).collect())
    }

    /// Underlying physical VMM `CUmemGenericAllocationHandle` values (one per device).
    #[getter]
    fn mem_handles(&self) -> PyResult<Vec<u64>> {
        let guard = lock_mutex(&self.inner)?;
        let h = guard
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("MulticastGroup has been closed"))?;
        Ok(h.bindings.iter().map(|b| b.mem_handle).collect())
    }

    /// Local VA for a specific device ordinal.
    fn local_ptr(&self, dev: i32) -> PyResult<u64> {
        self.find_local_ptr(dev)
    }

    /// Multicast VA for a specific device ordinal.
    fn mc_ptr(&self, dev: i32) -> PyResult<u64> {
        self.find_mc_ptr(dev)
    }

    /// Copy host `bytes` into `dev`'s local backing buffer at `offset`.
    #[pyo3(signature = (dev, data, offset = 0))]
    fn copy_htod(&self, py: Python<'_>, dev: i32, data: &[u8], offset: usize) -> PyResult<()> {
        validate_bounds(offset, data.len(), self.aligned_size, "MulticastGroup.copy_htod")?;
        let off_u64 =
            u64::try_from(offset).map_err(|_| PyValueError::new_err("MulticastGroup.copy_htod: offset overflow"))?;
        enum CopyErr {
            Poisoned,
            Closed,
            NotMember,
            Overflow,
            Cuda(driver::CuError),
        }
        let res = py.detach(|| {
            let guard = self.inner.lock().map_err(|_| CopyErr::Poisoned)?;
            let h = guard.as_ref().ok_or(CopyErr::Closed)?;
            let base = h
                .bindings
                .iter()
                .find(|b| b.device == dev)
                .map(|b| b.local_va)
                .ok_or(CopyErr::NotMember)?;
            let dst = base.checked_add(off_u64).ok_or(CopyErr::Overflow)?;
            driver::memcpy_htod_on_device(dev, dst, data).map_err(CopyErr::Cuda)
        });
        match res {
            Ok(()) => Ok(()),
            Err(CopyErr::Poisoned) => Err(PyRuntimeError::new_err("mutex poisoned")),
            Err(CopyErr::Closed) => Err(PyRuntimeError::new_err("MulticastGroup has been closed")),
            Err(CopyErr::NotMember) => Err(PyValueError::new_err(format!(
                "device {dev} is not a member of this MulticastGroup"
            ))),
            Err(CopyErr::Overflow) => Err(PyValueError::new_err("MulticastGroup.copy_htod: address overflow")),
            Err(CopyErr::Cuda(e)) => Err(crate::err(e)),
        }
    }

    /// Copy `nbytes` from `dev`'s local backing buffer at `offset` to host `bytes`.
    #[pyo3(signature = (dev, nbytes, offset = 0))]
    fn copy_dtoh<'py>(&self, py: Python<'py>, dev: i32, nbytes: usize, offset: usize) -> PyResult<Bound<'py, PyBytes>> {
        validate_bounds(offset, nbytes, self.aligned_size, "MulticastGroup.copy_dtoh")?;
        let off_u64 =
            u64::try_from(offset).map_err(|_| PyValueError::new_err("MulticastGroup.copy_dtoh: offset overflow"))?;
        enum CopyErr {
            Poisoned,
            Closed,
            NotMember,
            Overflow,
            Cuda(driver::CuError),
        }
        let res = py.detach(|| {
            let guard = self.inner.lock().map_err(|_| CopyErr::Poisoned)?;
            let h = guard.as_ref().ok_or(CopyErr::Closed)?;
            let base = h
                .bindings
                .iter()
                .find(|b| b.device == dev)
                .map(|b| b.local_va)
                .ok_or(CopyErr::NotMember)?;
            let src = base.checked_add(off_u64).ok_or(CopyErr::Overflow)?;
            driver::memcpy_dtoh_on_device(dev, src, nbytes).map_err(CopyErr::Cuda)
        });
        let buf = match res {
            Ok(b) => b,
            Err(CopyErr::Poisoned) => return Err(PyRuntimeError::new_err("mutex poisoned")),
            Err(CopyErr::Closed) => return Err(PyRuntimeError::new_err("MulticastGroup has been closed")),
            Err(CopyErr::NotMember) => {
                return Err(PyValueError::new_err(format!(
                    "device {dev} is not a member of this MulticastGroup"
                )));
            }
            Err(CopyErr::Overflow) => return Err(PyValueError::new_err("MulticastGroup.copy_dtoh: address overflow")),
            Err(CopyErr::Cuda(e)) => return Err(crate::err(e)),
        };
        Ok(PyBytes::new(py, &buf))
    }

    /// Unmap, unbind, and release all multicast and physical VMM resources (idempotent; deferred during capture).
    fn close(&self, py: Python<'_>) -> PyResult<()> {
        let handle = {
            let mut guard = lock_mutex(&self.inner)?;
            guard.take()
        };
        if let Some(mut h) = handle {
            py.detach(move || {
                crate::memory::run_or_defer(move || {
                    h.cleanup();
                });
            });
        }
        Ok(())
    }

    fn __repr__(&self) -> String {
        format!(
            "MulticastGroup(devices={:?}, aligned_size={}, granularity={})",
            self.devices, self.aligned_size, self.granularity
        )
    }
}

// ------------------------------------------------------------------------------------------- MulticastRank (Cross-Process POSIX-FD VMM)

/// RAII single-rank cross-process POSIX-FD CUDA VMM Multicast handle.
///
/// Teardown runs via `memory::run_or_defer` so dropping or closing during an active CUDA graph
/// capture safely defers synchronizing VMM unmap/unbind calls until capture finishes.
#[pyclass(frozen, module = "sleek._native")]
pub struct MulticastRank {
    inner: Mutex<Option<MulticastRankHandle>>,
    device: i32,
    world_size: u32,
    requested_size: usize,
    aligned_size: usize,
    granularity: usize,
}

impl MulticastRank {
    fn from_handle(h: MulticastRankHandle) -> Self {
        let device = h.device;
        let world_size = h.world_size;
        let requested_size = h.requested_size;
        let aligned_size = h.aligned_size;
        let granularity = h.granularity;
        Self {
            inner: Mutex::new(Some(h)),
            device,
            world_size,
            requested_size,
            aligned_size,
            granularity,
        }
    }
}

impl Drop for MulticastRank {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.inner.lock()
            && let Some(mut h) = guard.take()
        {
            crate::memory::run_or_defer(move || {
                h.cleanup();
            });
        }
    }
}

#[pymethods]
impl MulticastRank {
    /// Root rank: create a POSIX-FD shareable multicast object for `world_size` devices and add `device`.
    #[staticmethod]
    #[pyo3(signature = (world_size, nbytes, device = None))]
    fn create_root(py: Python<'_>, world_size: u32, nbytes: usize, device: Option<i32>) -> PyResult<Self> {
        let dev = device.unwrap_or_else(driver::primary_device_ordinal);
        let h = py
            .detach(move || MulticastRankHandle::create_root(world_size, nbytes, dev))
            .map_err(crate::err)?;
        Ok(Self::from_handle(h))
    }

    /// Peer rank: import a multicast object from POSIX `fd` and add `device`.
    ///
    /// Does NOT close `fd`; caller retains ownership and should close `fd` once `import_peer` returns.
    #[staticmethod]
    #[pyo3(signature = (fd, world_size, aligned_size, granularity, device = None))]
    fn import_peer(
        py: Python<'_>,
        fd: i32,
        world_size: u32,
        aligned_size: usize,
        granularity: usize,
        device: Option<i32>,
    ) -> PyResult<Self> {
        let dev = device.unwrap_or_else(driver::primary_device_ordinal);
        let h = py
            .detach(move || MulticastRankHandle::import_peer(fd, world_size, aligned_size, granularity, dev))
            .map_err(crate::err)?;
        Ok(Self::from_handle(h))
    }

    /// Return a freshly duplicated caller-owned POSIX FD (`int`) for sharing over Unix domain sockets (`SCM_RIGHTS`).
    fn export_fd(&self) -> PyResult<i32> {
        let guard = lock_mutex(&self.inner)?;
        let h = guard
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("MulticastRank has been closed"))?;
        h.export_fd().map_err(crate::err)
    }

    /// Allocate shareable local VMM backing memory, map `local_ptr`, bind to `mc_handle`, and map `mc_ptr`.
    ///
    /// Must be called after ALL `world_size` ranks have finished `create_root`/`import_peer` + host barrier.
    fn bind_and_map(&self, py: Python<'_>) -> PyResult<()> {
        enum BindErr {
            Poisoned,
            Closed,
            Cuda(driver::CuError),
        }
        let res = py.detach(|| {
            let mut guard = self.inner.lock().map_err(|_| BindErr::Poisoned)?;
            let h = guard.as_mut().ok_or(BindErr::Closed)?;
            h.bind_and_map().map_err(BindErr::Cuda)
        });
        match res {
            Ok(()) => Ok(()),
            Err(BindErr::Poisoned) => Err(PyRuntimeError::new_err("mutex poisoned")),
            Err(BindErr::Closed) => Err(PyRuntimeError::new_err("MulticastRank has been closed")),
            Err(BindErr::Cuda(e)) => Err(crate::err(e)),
        }
    }

    #[getter]
    fn device(&self) -> i32 {
        self.device
    }

    #[getter]
    fn world_size(&self) -> u32 {
        self.world_size
    }

    #[getter]
    fn requested_size(&self) -> usize {
        self.requested_size
    }

    #[getter]
    fn aligned_size(&self) -> usize {
        self.aligned_size
    }

    #[getter]
    fn granularity(&self) -> usize {
        self.granularity
    }

    #[getter]
    fn mc_handle(&self) -> PyResult<u64> {
        let guard = lock_mutex(&self.inner)?;
        Ok(guard.as_ref().map(|h| h.mc_handle).unwrap_or(0))
    }

    #[getter]
    fn local_ptr(&self) -> PyResult<u64> {
        let guard = lock_mutex(&self.inner)?;
        let h = guard
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("MulticastRank has been closed"))?;
        Ok(h.local_va)
    }

    #[getter]
    fn mc_ptr(&self) -> PyResult<u64> {
        let guard = lock_mutex(&self.inner)?;
        let h = guard
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("MulticastRank has been closed"))?;
        Ok(h.mc_va)
    }

    #[getter]
    fn is_bound(&self) -> PyResult<bool> {
        let guard = lock_mutex(&self.inner)?;
        Ok(guard.as_ref().map(|h| h.bound).unwrap_or(false))
    }

    /// Copy host `bytes` into this rank's local VMM buffer at `offset` (requires `bind_and_map()` first).
    #[pyo3(signature = (data, offset = 0))]
    fn copy_htod(&self, py: Python<'_>, data: &[u8], offset: usize) -> PyResult<()> {
        validate_bounds(offset, data.len(), self.aligned_size, "MulticastRank.copy_htod")?;
        let off_u64 =
            u64::try_from(offset).map_err(|_| PyValueError::new_err("MulticastRank.copy_htod: offset overflow"))?;
        enum CopyErr {
            Poisoned,
            Closed,
            NotBound,
            Overflow,
            Cuda(driver::CuError),
        }
        let dev = self.device;
        let res = py.detach(|| {
            let guard = self.inner.lock().map_err(|_| CopyErr::Poisoned)?;
            let h = guard.as_ref().ok_or(CopyErr::Closed)?;
            if !h.bound || h.local_va == 0 {
                return Err(CopyErr::NotBound);
            }
            let dst = h.local_va.checked_add(off_u64).ok_or(CopyErr::Overflow)?;
            driver::memcpy_htod_on_device(dev, dst, data).map_err(CopyErr::Cuda)
        });
        match res {
            Ok(()) => Ok(()),
            Err(CopyErr::Poisoned) => Err(PyRuntimeError::new_err("mutex poisoned")),
            Err(CopyErr::Closed) => Err(PyRuntimeError::new_err("MulticastRank has been closed")),
            Err(CopyErr::NotBound) => Err(PyRuntimeError::new_err(
                "MulticastRank has not been bound yet; call bind_and_map() first",
            )),
            Err(CopyErr::Overflow) => Err(PyValueError::new_err("MulticastRank.copy_htod: address overflow")),
            Err(CopyErr::Cuda(e)) => Err(crate::err(e)),
        }
    }

    /// Copy `nbytes` from this rank's local VMM buffer at `offset` to host `bytes` (requires `bind_and_map()` first).
    #[pyo3(signature = (nbytes, offset = 0))]
    fn copy_dtoh<'py>(&self, py: Python<'py>, nbytes: usize, offset: usize) -> PyResult<Bound<'py, PyBytes>> {
        validate_bounds(offset, nbytes, self.aligned_size, "MulticastRank.copy_dtoh")?;
        let off_u64 =
            u64::try_from(offset).map_err(|_| PyValueError::new_err("MulticastRank.copy_dtoh: offset overflow"))?;
        enum CopyErr {
            Poisoned,
            Closed,
            NotBound,
            Overflow,
            Cuda(driver::CuError),
        }
        let dev = self.device;
        let res = py.detach(|| {
            let guard = self.inner.lock().map_err(|_| CopyErr::Poisoned)?;
            let h = guard.as_ref().ok_or(CopyErr::Closed)?;
            if !h.bound || h.local_va == 0 {
                return Err(CopyErr::NotBound);
            }
            let src = h.local_va.checked_add(off_u64).ok_or(CopyErr::Overflow)?;
            driver::memcpy_dtoh_on_device(dev, src, nbytes).map_err(CopyErr::Cuda)
        });
        let buf = match res {
            Ok(b) => b,
            Err(CopyErr::Poisoned) => return Err(PyRuntimeError::new_err("mutex poisoned")),
            Err(CopyErr::Closed) => return Err(PyRuntimeError::new_err("MulticastRank has been closed")),
            Err(CopyErr::NotBound) => {
                return Err(PyRuntimeError::new_err(
                    "MulticastRank has not been bound yet; call bind_and_map() first",
                ));
            }
            Err(CopyErr::Overflow) => return Err(PyValueError::new_err("MulticastRank.copy_dtoh: address overflow")),
            Err(CopyErr::Cuda(e)) => return Err(crate::err(e)),
        };
        Ok(PyBytes::new(py, &buf))
    }

    /// Idempotent 4-phase safe teardown (deferred via `memory::run_or_defer` if called during graph capture).
    fn close(&self, py: Python<'_>) -> PyResult<()> {
        let handle = {
            let mut guard = lock_mutex(&self.inner)?;
            guard.take()
        };
        if let Some(mut h) = handle {
            py.detach(move || {
                crate::memory::run_or_defer(move || {
                    h.cleanup();
                });
            });
        }
        Ok(())
    }

    fn __repr__(&self) -> String {
        let bound = self
            .inner
            .lock()
            .ok()
            .and_then(|g| g.as_ref().map(|h| h.bound))
            .unwrap_or(false);
        format!(
            "MulticastRank(device={}, world_size={}, aligned_size={}, granularity={}, bound={})",
            self.device, self.world_size, self.aligned_size, self.granularity, bound
        )
    }
}

// ------------------------------------------------------------------------------------------- Multi-device helpers

/// Set the calling thread's current CUDA context to `dev`'s primary context.
#[pyfunction]
pub fn device_set_current(dev: i32) -> PyResult<()> {
    driver::device_set_current(dev).map_err(crate::err)
}

/// Enable direct P2P access from `dev` to `peer` (returns `True` if enabled or already enabled).
#[pyfunction]
pub fn device_enable_peer_access(dev: i32, peer: i32) -> PyResult<bool> {
    driver::device_enable_peer_access(dev, peer).map_err(crate::err)
}

/// Create a non-blocking CUDA stream on `dev` (restoring the caller's CUDA context afterward).
#[pyfunction]
#[pyo3(signature = (dev, priority = 0))]
pub fn device_stream_create(dev: i32, priority: i32) -> PyResult<u64> {
    driver::stream_create_on_device(dev, priority).map_err(crate::err)
}

/// Destroy a CUDA stream created on `dev`.
#[pyfunction]
pub fn device_stream_destroy(dev: i32, stream: u64) -> PyResult<()> {
    driver::stream_destroy_on_device(dev, stream).map_err(crate::err)
}

/// Synchronize `stream` on `dev`, releasing the GIL while waiting.
#[pyfunction]
pub fn device_stream_sync(py: Python<'_>, dev: i32, stream: u64) -> PyResult<()> {
    py.detach(move || driver::stream_synchronize_on_device(dev, stream))
        .map_err(crate::err)
}

/// Synchronize `dev`'s primary context, releasing the GIL while waiting.
#[pyfunction]
pub fn device_synchronize(py: Python<'_>, dev: i32) -> PyResult<()> {
    py.detach(move || driver::device_synchronize_on(dev))
        .map_err(crate::err)
}

/// Load a cubin (`bytes`) or PTX (`str`/`bytes`) module on `dev` and return its `CUmodule` handle.
#[pyfunction]
pub fn device_module_load(dev: i32, image: &Bound<'_, PyAny>) -> PyResult<u64> {
    let raw = prepare_module_image(image)?;
    driver::module_load_on_device(dev, &raw).map_err(crate::err)
}

/// Unload a `CUmodule` loaded on `dev`.
#[pyfunction]
pub fn device_module_unload(dev: i32, module: u64) -> PyResult<()> {
    driver::module_unload_on_device(dev, module).map_err(crate::err)
}

/// Resolve entry function `name` from `module` on `dev` and return its `CUfunction` handle.
#[pyfunction]
pub fn device_module_get_function(dev: i32, module: u64, name: String) -> PyResult<u64> {
    let cname = CString::new(name.as_str()).map_err(|_| PyValueError::new_err("kernel name contains NUL byte"))?;
    driver::module_get_function_on_device(dev, module, &cname).map_err(crate::err)
}

/// Launch `func` on `dev` using either a packed `bytes` argument buffer (`CU_LAUNCH_PARAM_BUFFER_POINTER`)
/// or a sequence of per-parameter `bytes` / `(kind, value)` entries (`kernelParams`).
#[pyfunction]
#[pyo3(signature = (dev, func, grid, block, smem, stream, arg_bytes))]
pub fn device_launch_kernel(
    dev: i32,
    func: u64,
    grid: (u32, u32, u32),
    block: (u32, u32, u32),
    smem: u32,
    stream: u64,
    arg_bytes: &Bound<'_, PyAny>,
) -> PyResult<()> {
    let g = [grid.0, grid.1, grid.2];
    let b = [block.0, block.1, block.2];
    if let Ok(buf) = arg_bytes.cast::<PyBytes>() {
        return driver::launch_on_device_packed(dev, func, g, b, smem, stream, buf.as_bytes()).map_err(crate::err);
    }
    if let Ok(ba) = arg_bytes.cast::<PyByteArray>() {
        let owned = ba.to_vec();
        return driver::launch_on_device_packed(dev, func, g, b, smem, stream, &owned).map_err(crate::err);
    }
    let items: Vec<Bound<'_, PyAny>> = if let Ok(lst) = arg_bytes.cast::<PyList>() {
        lst.iter().collect()
    } else if let Ok(tup) = arg_bytes.cast::<PyTuple>() {
        tup.iter().collect()
    } else {
        return Err(PyValueError::new_err(
            "arg_bytes must be bytes/bytearray (packed buffer) or list/tuple of parameter bytes or (kind, val) specs",
        ));
    };
    let mut params = Vec::with_capacity(items.len());
    for item in items {
        if let Ok(pb) = item.cast::<PyBytes>() {
            params.push(pb.as_bytes().to_vec());
        } else if let Ok(pba) = item.cast::<PyByteArray>() {
            params.push(pba.to_vec());
        } else if let Ok((kind, val)) = item.extract::<(String, Bound<'_, PyAny>)>() {
            let enc = match kind.as_str() {
                "u64" => val.extract::<u64>()?.to_le_bytes().to_vec(),
                "i64" => val.extract::<i64>()?.to_le_bytes().to_vec(),
                "u32" => val.extract::<u32>()?.to_le_bytes().to_vec(),
                "i32" => val.extract::<i32>()?.to_le_bytes().to_vec(),
                "f32" => val.extract::<f32>()?.to_le_bytes().to_vec(),
                "f64" => val.extract::<f64>()?.to_le_bytes().to_vec(),
                "bytes" => val.cast::<PyBytes>()?.as_bytes().to_vec(),
                _ => return Err(PyValueError::new_err(format!("unknown kernel arg kind {kind:?}"))),
            };
            params.push(enc);
        } else {
            return Err(PyValueError::new_err(
                "each parameter entry must be bytes, bytearray, or (kind, value)",
            ));
        }
    }
    driver::launch_on_device_params(dev, func, g, b, smem, stream, &params).map_err(crate::err)
}

/// Allocate `nbytes` of linear device memory on `dev` (`cuMemAlloc_v2`).
#[pyfunction]
pub fn device_alloc(dev: i32, nbytes: usize) -> PyResult<u64> {
    driver::alloc_on_device(dev, nbytes).map_err(crate::err)
}

/// Free linear device memory previously allocated on `dev` (`cuMemFree_v2`).
#[pyfunction]
pub fn device_free(dev: i32, ptr: u64) -> PyResult<()> {
    driver::free_on_device(dev, ptr).map_err(crate::err)
}

/// Asynchronous unified-address copy on `dev` (`cuMemcpyAsync`).
#[pyfunction]
#[pyo3(signature = (dev, dst, src, nbytes, stream = 0))]
pub fn device_memcpy(dev: i32, dst: u64, src: u64, nbytes: usize, stream: u64) -> PyResult<()> {
    driver::memcpy_on_device(dev, dst, src, nbytes, stream).map_err(crate::err)
}

/// Copy host `bytes` to device pointer `dst` on `dev`.
#[pyfunction]
pub fn device_memcpy_htod(dev: i32, dst: u64, data: &[u8]) -> PyResult<()> {
    driver::memcpy_htod_on_device(dev, dst, data).map_err(crate::err)
}

/// Copy `nbytes` from device pointer `src` on `dev` to host `bytes`.
#[pyfunction]
pub fn device_memcpy_dtoh<'py>(py: Python<'py>, dev: i32, src: u64, nbytes: usize) -> PyResult<Bound<'py, PyBytes>> {
    let buf = driver::memcpy_dtoh_on_device(dev, src, nbytes).map_err(crate::err)?;
    Ok(PyBytes::new(py, &buf))
}

#[cfg(test)]
mod tests {
    use super::{check_bounds, finalize_module_image};

    #[test]
    fn multicast_copy_bounds_check() {
        assert!(check_bounds(0, 64, 128, "test").is_ok());
        assert!(check_bounds(64, 64, 128, "test").is_ok());
        assert!(check_bounds(64, 65, 128, "test").is_err());
        assert!(check_bounds(usize::MAX, 1, 128, "test").is_err());
    }

    #[test]
    fn module_image_elf_min_size_and_ptx_nul() {
        assert!(finalize_module_image(Vec::new()).is_err());
        assert!(finalize_module_image(b"\x7fELF".to_vec()).is_err());
        assert!(finalize_module_image(b"\x7fELFshort".to_vec()).is_err());
        let mut elf64 = vec![0u8; 64];
        elf64[0..4].copy_from_slice(b"\x7fELF");
        let out_elf = finalize_module_image(elf64.clone()).unwrap();
        assert_eq!(out_elf.len(), 64);
        assert_eq!(out_elf, elf64);

        let out_ptx = finalize_module_image(b".version 8.8".to_vec()).unwrap();
        assert_eq!(out_ptx.last().copied(), Some(0));
    }
}
