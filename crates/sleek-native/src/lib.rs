// SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//! `sleek._native`: Sleek's native runtime. It moves bytes and manages CUDA objects; shapes, strides and
//! dtypes live in Python (`python/sleek`). Modules:
//!
//! - `centry`: `CEntry` & `CEntryBatch` direct C entry-point launch wrappers (FFI);
//! - `dist`: Multi-GPU topology, CUDA VMM Multicast (`MulticastGroup`), dynamic NCCL (`NcclComm`), and multi-device launch helpers;
//! - `driver`: the CUDA driver (FFI; primary context, memory/pools, VMM, multicast, dynamic NCCL, streams, events, modules, graphs, locality);
//! - `ffi`: DLPack capsules and the DLPack C exchange table (FFI);
//! - `files`: file reads and overlapped host-to-device staging into device memory (FFI to the OS);
//! - `graph_ops`: symbolic expressions/guards, `NativeKernel`, graph introspection/diffing, `NativePatchExecutor`,
//!   `GraphBuilder`, and `BuiltGraph`;
//! - `locality`: CUDA 13.4/13.5 locality domains, `GreenContext` SM partitioning, and localized `MemoryPool`s;
//! - `memory`: `Storage` (device, pinned, foreign), tracked raw allocations, capture-deferred frees, and counters;
//! - `streams`: `Stream`, `Event`, `Graph`, and each thread's current stream;
//! - `vmm`: `VmmArena` driver VMM virtual-address regions.
//!
//! `unsafe` appears only in `centry`, `driver`, `ffi`, and `files`. Errors from the driver raise `CudaError`
//! (or its subclass `OutOfMemoryError`) with the driver's error name; no Rust panic crosses into Python
//! (PyO3 turns a panic into `PanicException`) or into C (`ffi` catches unwinding).
//!
//! Every function here may be called from any thread; blocking waits release the GIL.

mod centry;
mod dist;
mod driver;
mod ffi;
mod files;
mod graph_ops;
mod locality;
mod memory;
mod streams;
mod vmm;

use memory::{AllocError, Storage};
use pyo3::create_exception;
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::sync::atomic::Ordering;

create_exception!(
    _native,
    CudaError,
    PyRuntimeError,
    "A CUDA driver call failed; args: (message, error name, code)."
);
create_exception!(
    _native,
    OutOfMemoryError,
    CudaError,
    "The device (or pinned host memory) is out of memory."
);
create_exception!(
    _native,
    CaptureError,
    PyRuntimeError,
    "Something not allowed while a CUDA graph is being captured."
);

pub(crate) fn err(e: driver::CuError) -> PyErr {
    let msg = e.to_string();
    if e.code == driver::ERROR_OUT_OF_MEMORY {
        OutOfMemoryError::new_err((msg, e.name, e.code))
    } else {
        CudaError::new_err((msg, e.name, e.code))
    }
}

pub(crate) fn alloc_err(e: AllocError) -> PyErr {
    match e {
        AllocError::Capture => {
            CaptureError::new_err("device allocation during CUDA graph capture (allocate before capturing)")
        }
        AllocError::Cuda(e) => err(e),
    }
}

fn stream_or_current(stream: Option<u64>) -> u64 {
    stream.unwrap_or_else(streams::current_handle)
}

/// Device memory of `nbytes`, allocated on the current stream (freed on it when the last view goes).
/// Set `address_pinned=True` (`StaticAddress`) for NCCL/NVSHMEM/RDMA-registered buffers so parameterized
/// CUDA graphs never rewrite their device pointer.
#[pyfunction]
#[pyo3(signature = (nbytes, address_pinned = false))]
fn device_storage(nbytes: usize, address_pinned: bool) -> PyResult<Storage> {
    let (s, owner) = streams::current();
    Storage::device_with_pin(nbytes, s, owner, address_pinned).map_err(alloc_err)
}

/// Page-locked host memory of `nbytes` (portable).
#[pyfunction]
fn pinned_storage(nbytes: usize) -> PyResult<Storage> {
    Storage::pinned(nbytes).map_err(err)
}

/// Zero-copy foreign CUDA storage keeping `owner` alive until the last view drops.
#[pyfunction]
#[pyo3(signature = (ptr, nbytes, owner, address_pinned = true))]
pub fn foreign_device_storage(ptr: u64, nbytes: usize, owner: Py<PyAny>, address_pinned: bool) -> PyResult<Storage> {
    if nbytes > 0 && ptr == 0 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "foreign_device_storage: non-empty storage requires a non-null device pointer",
        ));
    }
    Ok(Storage::foreign_with_pin(
        ptr,
        nbytes,
        Box::new(memory::PyKeep::new(owner)),
        address_pinned,
    ))
}

/// Copy `nbytes` between two unified addresses on `stream` (default: current); `sync` waits for it.
#[pyfunction]
#[pyo3(signature = (dst, src, nbytes, sync, stream = None))]
fn memcpy(py: Python<'_>, dst: u64, src: u64, nbytes: usize, sync: bool, stream: Option<u64>) -> PyResult<()> {
    let s = stream_or_current(stream);
    driver::memcpy(dst, src, nbytes, s).map_err(err)?;
    if sync {
        py.detach(|| driver::stream_synchronize(s)).map_err(err)?;
    }
    Ok(())
}

/// CUDA 13.5 batched 1D copies (`cuMemcpyBatchAsync_v2`) on `stream` (default: current).
/// Captures natively into a `CU_GRAPH_NODE_TYPE_MEMCPY_BATCH` node inside stream capture.
#[pyfunction]
#[pyo3(signature = (dsts, srcs, sizes, stream = None))]
fn memcpy_batch(dsts: Vec<u64>, srcs: Vec<u64>, sizes: Vec<usize>, stream: Option<u64>) -> PyResult<()> {
    let s = stream_or_current(stream);
    driver::memcpy_batch_async(&dsts, &srcs, &sizes, s).map_err(err)
}

/// CUDA driver API version as `(major, minor)` (e.g., `(13, 5)`).
#[pyfunction]
fn driver_version() -> PyResult<(i32, i32)> {
    driver::driver_version_tuple().map_err(err)
}

/// Runtime capability map for CUDA 12.x/13.5 graph features dynamically resolved from `libcuda.so.1`.
#[pyfunction]
fn graph_capabilities(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    let d = PyDict::new(py);
    for (k, v) in driver::graph_capabilities() {
        d.set_item(k, v)?;
    }
    Ok(d)
}

/// 2-D copy: `height` rows of `width` bytes; pitches in bytes; `*_host`: pageable host memory.
#[pyfunction]
#[pyo3(signature = (dst, dpitch, dst_host, src, spitch, src_host, width, height, sync, stream = None))]
fn memcpy2d(
    py: Python<'_>,
    dst: u64,
    dpitch: usize,
    dst_host: bool,
    src: u64,
    spitch: usize,
    src_host: bool,
    width: usize,
    height: usize,
    sync: bool,
    stream: Option<u64>,
) -> PyResult<()> {
    let s = stream_or_current(stream);
    driver::memcpy2d(dst, dpitch, dst_host, src, spitch, src_host, width, height, s).map_err(err)?;
    if sync {
        py.detach(|| driver::stream_synchronize(s)).map_err(err)?;
    }
    Ok(())
}

/// Fill `count` elements of `elem` (1, 2, 4) bytes with the bit pattern `value`, on `stream` (default: current).
#[pyfunction]
#[pyo3(signature = (ptr, value, elem, count, stream = None))]
fn memset(ptr: u64, value: u32, elem: u8, count: usize, stream: Option<u64>) -> PyResult<()> {
    driver::memset(ptr, value, elem, count, stream_or_current(stream)).map_err(err)
}

#[pyfunction]
#[pyo3(signature = (ptr, pitch, value, elem, width, height, stream = None))]
fn memset2d(
    ptr: u64,
    pitch: usize,
    value: u32,
    elem: u8,
    width: usize,
    height: usize,
    stream: Option<u64>,
) -> PyResult<()> {
    driver::memset2d(ptr, pitch, value, elem, width, height, stream_or_current(stream)).map_err(err)
}

/// Set a stream-scoped L2 cache persistence window (`CU_LAUNCH_ATTRIBUTE_ACCESS_POLICY_WINDOW`).
/// `miss_prop`: `0` (`CU_ACCESS_PROPERTY_NORMAL`) or `1` (`CU_ACCESS_PROPERTY_STREAMING`).
#[pyfunction]
#[pyo3(signature = (ptr, num_bytes, hit_ratio = 1.0, stream = None, miss_prop = 0))]
fn set_l2_persist_window(
    ptr: u64,
    num_bytes: usize,
    hit_ratio: f32,
    stream: Option<u64>,
    miss_prop: u32,
) -> PyResult<()> {
    driver::stream_set_l2_window(stream_or_current(stream), ptr, num_bytes, hit_ratio, miss_prop).map_err(err)
}

/// Reset a stream's L2 cache persistence window back to normal.
#[pyfunction]
#[pyo3(signature = (stream = None))]
fn reset_l2_persist_window(stream: Option<u64>) -> PyResult<()> {
    driver::stream_reset_l2_window(stream_or_current(stream)).map_err(err)
}

/// Set the primary context's L2 persisting cache carve-out (`CU_LIMIT_PERSISTING_L2_CACHE_SIZE`), clamped to hardware max.
#[pyfunction]
fn set_persisting_l2_cache_size(nbytes: usize) -> PyResult<usize> {
    driver::set_persisting_l2_cache_size(nbytes).map_err(err)
}

/// Query the primary context's current L2 persisting cache carve-out (`CU_LIMIT_PERSISTING_L2_CACHE_SIZE`) in bytes.
#[pyfunction]
fn get_persisting_l2_cache_size() -> PyResult<usize> {
    driver::get_persisting_l2_cache_size().map_err(err)
}

/// Trim unused device memory reserved for CUDA graph memory nodes (`cuDeviceGraphMemTrim`).
/// Returns `True` if trimmed, or `False` gracefully on older drivers lacking `cuDeviceGraphMemTrim`.
#[pyfunction]
fn device_graph_mem_trim() -> PyResult<bool> {
    driver::device_graph_mem_trim().map_err(err)
}

/// The calling thread's current stream handle (an int; no object).
#[pyfunction]
fn current_stream_handle() -> u64 {
    streams::current_handle()
}

#[pyfunction]
fn synchronize(py: Python<'_>) -> PyResult<()> {
    py.detach(driver::synchronize).map_err(err)
}

#[pyfunction]
fn synchronize_current(py: Python<'_>) -> PyResult<()> {
    let h = streams::current_handle();
    py.detach(move || driver::stream_synchronize(h)).map_err(err)
}

#[pyfunction]
fn init() -> PyResult<()> {
    driver::bind().map_err(err)
}

#[pyfunction]
fn is_initialized() -> bool {
    driver::is_initialized()
}

#[pyfunction]
fn device_count() -> i32 {
    driver::device_count()
}

#[pyfunction]
fn primary_device_ordinal() -> i32 {
    driver::primary_device_ordinal()
}

#[pyfunction]
fn device_attribute(attr: i32) -> PyResult<i32> {
    driver::attribute(attr).map_err(err)
}

#[pyfunction]
#[pyo3(signature = (cluster_m, cluster_n, threads = 192, smem_bytes = None))]
fn max_active_clusters(cluster_m: u32, cluster_n: u32, threads: u32, smem_bytes: Option<usize>) -> PyResult<u32> {
    driver::max_active_clusters(cluster_m, cluster_n, threads, smem_bytes).map_err(err)
}

#[pyfunction]
fn device_name() -> PyResult<String> {
    driver::device_name().map_err(err)
}

#[pyfunction]
fn total_memory() -> PyResult<usize> {
    driver::total_memory().map_err(err)
}

#[pyfunction]
fn mem_get_info() -> PyResult<(usize, usize)> {
    driver::mem_get_info().map_err(err)
}

/// `CU_MEMORYTYPE_*` of a pointer (1 host, 2 device), or 0 if the driver does not know it (pageable).
#[pyfunction]
fn pointer_memory_type(ptr: u64) -> u32 {
    driver::pointer_memory_type(ptr)
}

/// Sleek's memory counters and the driver pool's.
#[pyfunction]
fn memory_stats(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("allocated", memory::LIVE_BYTES.load(Ordering::Relaxed))?;
    d.set_item("peak_allocated", memory::PEAK_BYTES.load(Ordering::Relaxed))?;
    d.set_item("allocations", memory::ALLOCS.load(Ordering::Relaxed))?;
    d.set_item("frees", memory::FREES.load(Ordering::Relaxed))?;
    d.set_item("pinned", memory::PINNED_BYTES.load(Ordering::Relaxed))?;
    d.set_item("captures_active", memory::CAPTURES.load(Ordering::SeqCst))?;
    d.set_item("deferred_frees", memory::deferred_count())?;
    if driver::is_initialized() {
        d.set_item(
            "reserved",
            driver::pool_attribute(driver::CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT).map_err(err)?,
        )?;
        d.set_item(
            "peak_reserved",
            driver::pool_attribute(driver::CU_MEMPOOL_ATTR_RESERVED_MEM_HIGH).map_err(err)?,
        )?;
        d.set_item(
            "pool_used",
            driver::pool_attribute(driver::CU_MEMPOOL_ATTR_USED_MEM_CURRENT).map_err(err)?,
        )?;
    }
    Ok(d)
}

#[pyfunction]
fn reset_peak_memory() -> PyResult<()> {
    memory::PEAK_BYTES.store(memory::LIVE_BYTES.load(Ordering::Relaxed), Ordering::Relaxed);
    if driver::is_initialized() {
        driver::pool_reset_high(driver::CU_MEMPOOL_ATTR_RESERVED_MEM_HIGH).map_err(err)?;
        driver::pool_reset_high(driver::CU_MEMPOOL_ATTR_USED_MEM_HIGH).map_err(err)?;
    }
    Ok(())
}

/// Return the pool's unused memory to the device (keeping `keep` bytes).
#[pyfunction]
#[pyo3(signature = (keep = 0))]
fn trim_pool(keep: usize) -> PyResult<()> {
    driver::pool_trim(keep).map_err(err)
}

fn file_err(e: files::FileError) -> PyErr {
    match e {
        files::FileError::Cuda(c) => err(c),
        files::FileError::Io(m) => pyo3::exceptions::PyOSError::new_err(m),
    }
}

/// Copy byte ranges of a file to device memory, `segments` = [(file offset, nbytes, device pointer), ...], by
/// `method` (read, mmap, pinned, direct); returns timings. The GIL is released throughout.
#[pyfunction]
#[pyo3(signature = (path, segments, method, chunk = 64 << 20, nbuf = 4, threads = 4, stream = None))]
fn file_load<'py>(
    py: Python<'py>,
    path: String,
    segments: Vec<(u64, usize, u64)>,
    method: String,
    chunk: usize,
    nbuf: usize,
    threads: usize,
    stream: Option<u64>,
) -> PyResult<Bound<'py, PyDict>> {
    let s = stream_or_current(stream);
    let segs: Vec<files::Segment> = segments
        .into_iter()
        .map(|(offset, nbytes, dst)| files::Segment { offset, nbytes, dst })
        .collect();
    let st = py
        .detach(|| files::load(&path, &segs, &method, chunk, nbuf, threads, s))
        .map_err(file_err)?;
    let d = PyDict::new(py);
    d.set_item("seconds", st.seconds)?;
    d.set_item("read_seconds", st.read_seconds)?;
    d.set_item("copy_seconds", st.copy_seconds)?;
    d.set_item("bytes", st.bytes)?;
    d.set_item("copies", st.copies)?;
    Ok(d)
}

/// Copy pageable host memory to device memory through a small page-locked staging pool (CPU copies by `threads`
/// workers overlapped with the DMA); returns timings. The GIL is released throughout.
#[pyfunction]
#[pyo3(signature = (src, dst, nbytes, chunk = 16 << 20, nbuf = 8, threads = 4, stream = None))]
fn host_to_device<'py>(
    py: Python<'py>,
    src: u64,
    dst: u64,
    nbytes: usize,
    chunk: usize,
    nbuf: usize,
    threads: usize,
    stream: Option<u64>,
) -> PyResult<Bound<'py, PyDict>> {
    let s = stream_or_current(stream);
    let st = py
        .detach(|| files::host_to_device(src, dst, nbytes, chunk, nbuf, threads, s))
        .map_err(file_err)?;
    let d = PyDict::new(py);
    d.set_item("seconds", st.seconds)?;
    d.set_item("copy_seconds", st.read_seconds)?;
    d.set_item("bytes", st.bytes)?;
    d.set_item("copies", st.copies)?;
    Ok(d)
}

/// Read a byte range of a file into host memory at `dst` (`nbytes` writable); returns the bytes read.
#[pyfunction]
fn file_read_into(py: Python<'_>, path: String, offset: u64, nbytes: usize, dst: u64) -> PyResult<usize> {
    py.detach(|| files::read_into(&path, offset, nbytes, dst))
        .map_err(file_err)
}

/// Drop the file's clean pages from the page cache (posix_fadvise DONTNEED).
#[pyfunction]
fn file_evict(path: String) -> PyResult<()> {
    files::evict(&path).map_err(file_err)
}

/// Fraction of the file's pages in the page cache (mincore).
#[pyfunction]
fn file_residency(path: String) -> PyResult<f64> {
    files::residency(&path).map_err(file_err)
}

#[pymethods]
impl Storage {
    #[getter]
    fn is_pinned(&self) -> bool {
        matches!(self.kind, memory::Kind::Pinned)
    }

    #[getter]
    fn on_device(&self) -> bool {
        self.is_device()
    }

    #[getter]
    fn address_pinned(&self) -> bool {
        self.is_address_pinned()
    }

    /// Permanently mark this storage `StaticAddress` / `AddressPinned` (excluded from graph pointer rewriting).
    fn pin_address(&self) {
        self.mark_address_pinned();
    }

    #[getter]
    fn base_alignment(&self) -> usize {
        if self.is_device() { memory::BASE_ALIGNMENT } else { 16 }
    }

    #[getter]
    fn locality_domain(&self) -> Option<u8> {
        self.requested_locality_domain()
    }

    /// Hardware locality domain ordinal (`CU_POINTER_ATTRIBUTE_LOCALITY_DOMAIN_ORDINAL`, `-1` if unlocalized/single-domain).
    fn driver_locality_domain(&self) -> i32 {
        if self.is_device() && self.ptr != 0 {
            driver::pointer_locality_domain(self.ptr)
        } else {
            -1
        }
    }

    fn __repr__(&self) -> String {
        let k = match self.kind {
            memory::Kind::Empty => "empty",
            memory::Kind::Device { .. } => "device",
            memory::Kind::Pinned => "pinned",
            memory::Kind::Foreign { .. } => "foreign",
        };
        format!("Storage({k}, ptr={:#x}, nbytes={})", self.ptr, self.nbytes)
    }
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = m.py();
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add("CudaError", py.get_type::<CudaError>())?;
    m.add("OutOfMemoryError", py.get_type::<OutOfMemoryError>())?;
    m.add("CaptureError", py.get_type::<CaptureError>())?;
    m.add_class::<Storage>()?;
    m.add_class::<streams::Stream>()?;
    m.add_class::<streams::Event>()?;
    m.add_class::<streams::Graph>()?;
    m.add_class::<graph_ops::NativeKernel>()?;
    m.add_class::<graph_ops::NativePatchExecutor>()?;
    m.add_class::<graph_ops::GraphBuilder>()?;
    m.add_class::<graph_ops::BuiltGraph>()?;
    m.add_class::<vmm::VmmArena>()?;
    m.add_class::<locality::GreenContext>()?;
    m.add_class::<locality::MemoryPool>()?;
    m.add_class::<dist::NcclComm>()?;
    m.add_class::<dist::MulticastGroup>()?;
    m.add_class::<dist::MulticastRank>()?;
    m.add_function(wrap_pyfunction!(dist::dist_topology, m)?)?;
    m.add_function(wrap_pyfunction!(dist::multicast_granularity, m)?)?;
    m.add_function(wrap_pyfunction!(dist::nccl_available, m)?)?;
    m.add_function(wrap_pyfunction!(dist::nccl_version, m)?)?;
    m.add_function(wrap_pyfunction!(dist::nccl_get_unique_id, m)?)?;
    m.add_function(wrap_pyfunction!(dist::nccl_group_start, m)?)?;
    m.add_function(wrap_pyfunction!(dist::nccl_group_end, m)?)?;
    m.add_function(wrap_pyfunction!(dist::device_set_current, m)?)?;
    m.add_function(wrap_pyfunction!(dist::device_enable_peer_access, m)?)?;
    m.add_function(wrap_pyfunction!(dist::device_stream_create, m)?)?;
    m.add_function(wrap_pyfunction!(dist::device_stream_destroy, m)?)?;
    m.add_function(wrap_pyfunction!(dist::device_stream_sync, m)?)?;
    m.add_function(wrap_pyfunction!(dist::device_synchronize, m)?)?;
    m.add_function(wrap_pyfunction!(dist::device_module_load, m)?)?;
    m.add_function(wrap_pyfunction!(dist::device_module_unload, m)?)?;
    m.add_function(wrap_pyfunction!(dist::device_module_get_function, m)?)?;
    m.add_function(wrap_pyfunction!(dist::device_launch_kernel, m)?)?;
    m.add_function(wrap_pyfunction!(dist::device_alloc, m)?)?;
    m.add_function(wrap_pyfunction!(dist::device_free, m)?)?;
    m.add_function(wrap_pyfunction!(dist::device_memcpy, m)?)?;
    m.add_function(wrap_pyfunction!(dist::device_memcpy_htod, m)?)?;
    m.add_function(wrap_pyfunction!(dist::device_memcpy_dtoh, m)?)?;
    m.add_function(wrap_pyfunction!(locality::locality_topology, m)?)?;
    m.add_function(wrap_pyfunction!(locality::discover_sm_split, m)?)?;
    m.add_function(wrap_pyfunction!(locality::split_sms, m)?)?;
    m.add_function(wrap_pyfunction!(locality::pointer_locality_domain, m)?)?;
    m.add_function(wrap_pyfunction!(locality::device_storage_in_pool, m)?)?;
    m.add_function(wrap_pyfunction!(graph_ops::inspect_graph_nodes, m)?)?;
    m.add_function(wrap_pyfunction!(graph_ops::dual_capture_diff, m)?)?;
    m.add_function(wrap_pyfunction!(streams::capture_keep, m)?)?;
    m.add_function(wrap_pyfunction!(streams::capturing_node_count, m)?)?;
    m.add_function(wrap_pyfunction!(streams::stream_capture_id, m)?)?;
    m.add_class::<centry::CEntry>()?;
    m.add_class::<centry::CEntryBatch>()?;
    m.add_class::<ffi::DLMeta>()?;
    m.add_function(wrap_pyfunction!(device_storage, m)?)?;
    m.add_function(wrap_pyfunction!(pinned_storage, m)?)?;
    m.add_function(wrap_pyfunction!(foreign_device_storage, m)?)?;
    m.add_function(wrap_pyfunction!(memcpy, m)?)?;
    m.add_function(wrap_pyfunction!(memcpy_batch, m)?)?;
    m.add_function(wrap_pyfunction!(driver_version, m)?)?;
    m.add_function(wrap_pyfunction!(graph_capabilities, m)?)?;
    m.add_function(wrap_pyfunction!(memcpy2d, m)?)?;
    m.add_function(wrap_pyfunction!(memset, m)?)?;
    m.add_function(wrap_pyfunction!(memset2d, m)?)?;
    m.add_function(wrap_pyfunction!(set_l2_persist_window, m)?)?;
    m.add_function(wrap_pyfunction!(reset_l2_persist_window, m)?)?;
    m.add_function(wrap_pyfunction!(set_persisting_l2_cache_size, m)?)?;
    m.add_function(wrap_pyfunction!(get_persisting_l2_cache_size, m)?)?;
    m.add_function(wrap_pyfunction!(device_graph_mem_trim, m)?)?;
    m.add("CU_ACCESS_PROPERTY_NORMAL", driver::CU_ACCESS_PROPERTY_NORMAL)?;
    m.add("CU_ACCESS_PROPERTY_STREAMING", driver::CU_ACCESS_PROPERTY_STREAMING)?;
    m.add("CU_ACCESS_PROPERTY_PERSISTING", driver::CU_ACCESS_PROPERTY_PERSISTING)?;
    m.add_function(wrap_pyfunction!(synchronize, m)?)?;
    m.add_function(wrap_pyfunction!(synchronize_current, m)?)?;
    m.add_function(wrap_pyfunction!(init, m)?)?;
    m.add_function(wrap_pyfunction!(is_initialized, m)?)?;
    m.add_function(wrap_pyfunction!(device_count, m)?)?;
    m.add_function(wrap_pyfunction!(primary_device_ordinal, m)?)?;
    m.add_function(wrap_pyfunction!(device_attribute, m)?)?;
    m.add_function(wrap_pyfunction!(max_active_clusters, m)?)?;
    m.add_function(wrap_pyfunction!(device_name, m)?)?;
    m.add_function(wrap_pyfunction!(total_memory, m)?)?;
    m.add_function(wrap_pyfunction!(mem_get_info, m)?)?;
    m.add_function(wrap_pyfunction!(pointer_memory_type, m)?)?;
    m.add_function(wrap_pyfunction!(memory_stats, m)?)?;
    m.add_function(wrap_pyfunction!(reset_peak_memory, m)?)?;
    m.add_function(wrap_pyfunction!(trim_pool, m)?)?;
    m.add_function(wrap_pyfunction!(streams::current_stream, m)?)?;
    m.add_function(wrap_pyfunction!(current_stream_handle, m)?)?;
    m.add_function(wrap_pyfunction!(ffi::export_capsule, m)?)?;
    m.add_function(wrap_pyfunction!(ffi::import_capsule, m)?)?;
    m.add_function(wrap_pyfunction!(ffi::exchange_api_capsule, m)?)?;
    m.add_function(wrap_pyfunction!(ffi::set_tensor_factory, m)?)?;
    m.add_function(wrap_pyfunction!(file_load, m)?)?;
    m.add_function(wrap_pyfunction!(file_read_into, m)?)?;
    m.add_function(wrap_pyfunction!(host_to_device, m)?)?;
    m.add_function(wrap_pyfunction!(file_evict, m)?)?;
    m.add_function(wrap_pyfunction!(file_residency, m)?)?;
    Ok(())
}
