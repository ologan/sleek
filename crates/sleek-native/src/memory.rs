// SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//! Device and pinned host storage.
//!
//! A `Storage` is one allocation shared by every view made from it (Python holds the references). Device
//! memory is stream-ordered (`cuMemAllocAsync` / `cuMemFreeAsync`) from the device's default pool, which keeps
//! freed memory (see `driver::pool`): the driver's pool plays the part of torch's caching allocator. A storage
//! is freed on the stream it was allocated on, so its frees are ordered after that stream's earlier work, the
//! rule torch's allocator follows too (work on other streams must be joined by events first).
//!
//! While any graph capture is active in the process, allocation raises (`CaptureError` in Python) and frees
//! are deferred until the last capture ends: a free would otherwise be captured into the graph or touch the
//! legacy stream mid-capture. Page-locked host blocks too: `cuMemFreeHost` synchronises the device, which
//! invalidates a capture (found with a garbage-collected pinned ring of an earlier step).
//!
//! Thread safety: `Storage` is immutable after creation (`frozen`); the counters are atomics and the deferred
//! list is behind a mutex. Any thread may create or drop storage.

use crate::driver::{self, Res, Stream};
use crate::locality::MemPoolOwner;
use crate::streams::StreamOwner;
use pyo3::prelude::*;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

pub static LIVE_BYTES: AtomicU64 = AtomicU64::new(0);
pub static PEAK_BYTES: AtomicU64 = AtomicU64::new(0);
pub static ALLOCS: AtomicU64 = AtomicU64::new(0);
pub static FREES: AtomicU64 = AtomicU64::new(0);
pub static PINNED_BYTES: AtomicU64 = AtomicU64::new(0);
pub static CAPTURES: AtomicUsize = AtomicUsize::new(0);

struct Deferred {
    ptr: u64,
    stream: Stream,
    _owner: Option<Arc<StreamOwner>>,
    _pool: Option<Arc<MemPoolOwner>>,
}
static DEFERRED: Mutex<Vec<Deferred>> = Mutex::new(Vec::new());
/// Page-locked host blocks dropped during a capture: `cuMemFreeHost` synchronises, which would invalidate it.
static DEFERRED_HOST: Mutex<Vec<u64>> = Mutex::new(Vec::new());
/// Synchronising CUDA teardowns (`cuModuleUnload`, `cuCtxSynchronize`, `cuGraphExecDestroy`, VMM unmap)
/// deferred while any CUDA graph capture is active so Python GC during capture never invalidates it.
static DEFERRED_CLEANUPS: Mutex<Vec<Box<dyn FnOnce() + Send>>> = Mutex::new(Vec::new());

/// Run `f` immediately when no graph capture is active, or defer it until `flush_deferred()` once
/// all captures have ended.
pub fn run_or_defer<F: FnOnce() + Send + 'static>(f: F) {
    if CAPTURES.load(Ordering::SeqCst) > 0
        && let Ok(mut q) = DEFERRED_CLEANUPS.lock()
    {
        q.push(Box::new(f));
        return;
    }
    f();
}

/// Keeps an arbitrary Python owner object alive for the lifetime of a foreign `Storage`,
/// safely attaching to the Python interpreter when dropped.
pub struct PyKeep(Option<Py<PyAny>>);

impl PyKeep {
    pub fn new(owner: Py<PyAny>) -> Self {
        Self(Some(owner))
    }
}

impl Drop for PyKeep {
    fn drop(&mut self) {
        if let Some(obj) = self.0.take() {
            Python::attach(|_py| drop(obj));
        }
    }
}

pub enum Kind {
    Empty,
    Device {
        stream: Stream,
        owner: Option<Arc<StreamOwner>>,
        pool: Option<Arc<MemPoolOwner>>,
        requested_locality_domain: Option<u8>,
    },
    Pinned,
    /// Memory owned by someone else (a DLPack producer or VMM multicast rank): dropping `keep` releases it.
    Foreign {
        keep: Box<dyn Send + Sync>,
        on_device: bool,
    },
}

#[pyclass(frozen, module = "sleek._native")]
pub struct Storage {
    #[pyo3(get)]
    pub ptr: u64,
    #[pyo3(get)]
    pub nbytes: usize,
    pub kind: Kind,
    /// When `true` (`StaticAddress` / `AddressPinned`), this buffer's device address is pinned for
    /// NCCL / NVSHMEM / RDMA registration and must never be rewritten by a parameterized CUDA graph.
    pub address_pinned: AtomicBool,
}

/// Minimum guaranteed base alignment in bytes for every Sleek device allocation (exceeds 16 B TMA
/// and 32 B Blackwell/Rubin vector requirements).
pub const BASE_ALIGNMENT: usize = 256;

pub enum AllocError {
    Capture,
    Cuda(driver::CuError),
}

impl From<driver::CuError> for AllocError {
    fn from(e: driver::CuError) -> Self {
        AllocError::Cuda(e)
    }
}

/// Round a non-zero device allocation request up to a 512-byte multiple (checked against overflow).
pub(crate) fn round_alloc_size(nbytes: usize) -> Option<usize> {
    nbytes.checked_next_multiple_of(512)
}

fn alloc_device_raw(nbytes: usize, stream: Stream, pool_handle: Option<u64>) -> Result<u64, AllocError> {
    if nbytes == 0 {
        return Ok(0);
    }
    if CAPTURES.load(Ordering::SeqCst) > 0 {
        return Err(AllocError::Capture);
    }
    // Round up so every allocation is >= 256-byte aligned and sized like torch's smallest block (512 B).
    let rounded = round_alloc_size(nbytes)
        .ok_or_else(|| AllocError::Cuda(driver::CuError::out_of_memory("allocation size overflow")))?;
    let ptr = match pool_handle {
        Some(h) => driver::alloc_from_pool_async(h, rounded, stream)?,
        None => driver::alloc_async(rounded, stream)?,
    };
    ALLOCS.fetch_add(1, Ordering::Relaxed);
    let live = LIVE_BYTES.fetch_add(nbytes as u64, Ordering::Relaxed) + nbytes as u64;
    PEAK_BYTES.fetch_max(live, Ordering::Relaxed);
    Ok(ptr)
}

/// Allocate stream-ordered raw device memory from the default pool with counter tracking and
/// capture-mode enforcement (`CAPTURES`). Returns `Ok(0)` for `nbytes == 0`.
pub(crate) fn alloc_raw_tracked(nbytes: usize, stream: Stream) -> Result<u64, AllocError> {
    alloc_device_raw(nbytes, stream, None)
}

/// Stream-ordered free of a tracked raw device allocation (respecting `CAPTURES` deferral).
pub(crate) fn free_raw_tracked(
    ptr: u64,
    nbytes: usize,
    stream: Stream,
    owner: Option<Arc<StreamOwner>>,
    pool: Option<Arc<MemPoolOwner>>,
) {
    if ptr == 0 {
        return;
    }
    LIVE_BYTES.fetch_sub(nbytes as u64, Ordering::Relaxed);
    FREES.fetch_add(1, Ordering::Relaxed);
    if CAPTURES.load(Ordering::SeqCst) > 0 {
        if let Ok(mut d) = DEFERRED.lock() {
            d.push(Deferred {
                ptr,
                stream,
                _owner: owner,
                _pool: pool,
            });
        }
        return;
    }
    // A failed free cannot be reported from a destructor; the memory stays in the pool.
    let _ = driver::free_async(ptr, stream);
    drop(owner);
    drop(pool);
}

impl Storage {
    pub fn device(nbytes: usize, stream: Stream, owner: Option<Arc<StreamOwner>>) -> Result<Storage, AllocError> {
        Self::device_with_pin(nbytes, stream, owner, false)
    }

    pub fn device_with_pin(
        nbytes: usize,
        stream: Stream,
        owner: Option<Arc<StreamOwner>>,
        address_pinned: bool,
    ) -> Result<Storage, AllocError> {
        Self::device_inner(nbytes, stream, owner, None, address_pinned)
    }

    pub fn device_in_pool(
        nbytes: usize,
        stream: Stream,
        owner: Option<Arc<StreamOwner>>,
        pool: Arc<MemPoolOwner>,
        address_pinned: bool,
    ) -> Result<Storage, AllocError> {
        Self::device_inner(nbytes, stream, owner, Some(pool), address_pinned)
    }

    fn device_inner(
        nbytes: usize,
        stream: Stream,
        owner: Option<Arc<StreamOwner>>,
        pool: Option<Arc<MemPoolOwner>>,
        address_pinned: bool,
    ) -> Result<Storage, AllocError> {
        if nbytes == 0 {
            return Ok(Storage {
                ptr: 0,
                nbytes: 0,
                kind: Kind::Empty,
                address_pinned: AtomicBool::new(address_pinned),
            });
        }
        let requested_locality_domain = pool.as_ref().and_then(|p| p.requested_locality_domain);
        let ptr = alloc_device_raw(nbytes, stream, pool.as_ref().map(|p| p.handle))?;
        Ok(Storage {
            ptr,
            nbytes,
            kind: Kind::Device {
                stream,
                owner,
                pool,
                requested_locality_domain,
            },
            address_pinned: AtomicBool::new(address_pinned),
        })
    }

    pub fn requested_locality_domain(&self) -> Option<u8> {
        match &self.kind {
            Kind::Device {
                requested_locality_domain,
                ..
            } => *requested_locality_domain,
            _ => None,
        }
    }

    pub fn pinned(nbytes: usize) -> Res<Storage> {
        let ptr = driver::host_alloc(nbytes)?;
        PINNED_BYTES.fetch_add(nbytes as u64, Ordering::Relaxed);
        Ok(Storage {
            ptr,
            nbytes,
            kind: Kind::Pinned,
            address_pinned: AtomicBool::new(true),
        })
    }

    pub fn foreign_with_pin(ptr: u64, nbytes: usize, keep: Box<dyn Send + Sync>, address_pinned: bool) -> Storage {
        Self::foreign_with_meta(ptr, nbytes, keep, address_pinned, true)
    }

    pub fn foreign_with_meta(
        ptr: u64,
        nbytes: usize,
        keep: Box<dyn Send + Sync>,
        address_pinned: bool,
        on_device: bool,
    ) -> Storage {
        Storage {
            ptr,
            nbytes,
            kind: Kind::Foreign { keep, on_device },
            address_pinned: AtomicBool::new(address_pinned),
        }
    }

    pub fn is_device(&self) -> bool {
        matches!(self.kind, Kind::Device { .. } | Kind::Foreign { on_device: true, .. })
    }

    pub fn is_address_pinned(&self) -> bool {
        self.address_pinned.load(Ordering::Acquire)
    }

    pub fn mark_address_pinned(&self) {
        self.address_pinned.store(true, Ordering::Release);
    }
}

impl Drop for Storage {
    fn drop(&mut self) {
        match std::mem::replace(&mut self.kind, Kind::Empty) {
            Kind::Device {
                stream, owner, pool, ..
            } => {
                free_raw_tracked(self.ptr, self.nbytes, stream, owner, pool);
            }
            Kind::Pinned => {
                PINNED_BYTES.fetch_sub(self.nbytes as u64, Ordering::Relaxed);
                if CAPTURES.load(Ordering::SeqCst) > 0 {
                    if let Ok(mut d) = DEFERRED_HOST.lock() {
                        d.push(self.ptr);
                    }
                    return;
                }
                let _ = driver::host_free(self.ptr);
            }
            Kind::Foreign { keep, .. } => drop(keep),
            Kind::Empty => {}
        }
    }
}

/// Called when a capture ends: free what was dropped during captures, once none is active.
pub fn flush_deferred() {
    if CAPTURES.load(Ordering::SeqCst) > 0 {
        return;
    }
    // Run deferred graph/module teardowns first (which may release Python keep-alive storage refs).
    loop {
        let cleanups: Vec<Box<dyn FnOnce() + Send>> = match DEFERRED_CLEANUPS.lock() {
            Ok(mut q) => std::mem::take(&mut *q),
            Err(_) => break,
        };
        if cleanups.is_empty() {
            break;
        }
        for f in cleanups {
            f();
        }
    }
    let items: Vec<Deferred> = match DEFERRED.lock() {
        Ok(mut d) => std::mem::take(&mut *d),
        Err(_) => return,
    };
    for it in items {
        let _ = driver::free_async(it.ptr, it.stream);
    }
    let host: Vec<u64> = match DEFERRED_HOST.lock() {
        Ok(mut d) => std::mem::take(&mut *d),
        Err(_) => return,
    };
    for p in host {
        let _ = driver::host_free(p);
    }
}

pub fn deferred_count() -> usize {
    DEFERRED.lock().map(|d| d.len()).unwrap_or(0) + DEFERRED_HOST.lock().map(|d| d.len()).unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::{AllocError, alloc_raw_tracked, round_alloc_size};
    use crate::driver::ERROR_OUT_OF_MEMORY;

    #[test]
    fn round_alloc_size_edges_and_overflow() {
        assert_eq!(round_alloc_size(0), Some(0));
        assert_eq!(round_alloc_size(1), Some(512));
        assert_eq!(round_alloc_size(512), Some(512));
        assert_eq!(round_alloc_size(513), Some(1024));
        assert_eq!(round_alloc_size(usize::MAX), None);
        assert_eq!(round_alloc_size(usize::MAX - 510), None);
    }

    #[test]
    fn alloc_raw_tracked_zero_and_overflow() {
        assert!(matches!(alloc_raw_tracked(0, 0), Ok(0)));
        assert!(matches!(
            alloc_raw_tracked(usize::MAX, 0),
            Err(AllocError::Cuda(e)) if e.code == ERROR_OUT_OF_MEMORY
        ));
    }
}
