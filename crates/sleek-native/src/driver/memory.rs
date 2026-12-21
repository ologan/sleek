// SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//! Stream-ordered device memory pools, host allocations, copies, fills, and pointer locality queries.

use super::context::{bind, primary};
use super::{CuError, Res, Stream, check, cu};
use std::ffi::c_void;
use std::sync::OnceLock;

/// The device's default memory pool, set once to keep freed memory (release threshold: all of it), so that
/// stream-ordered allocation behaves like a caching allocator. Only a success is remembered: a setup the driver
/// refuses (the process's first allocation made while another library captures a graph in global
/// mode, `CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED`) is tried again by the next allocation, instead of failing every
/// later one in the process. Two threads may both set the attribute: the same value, harmless.
fn pool() -> Res<cu::CUmemoryPool> {
    static POOL: OnceLock<usize> = OnceLock::new();
    if let Some(p) = POOL.get() {
        return Ok(*p as cu::CUmemoryPool);
    }
    let pr = primary()?;
    let mut pool: cu::CUmemoryPool = std::ptr::null_mut();
    unsafe {
        check(
            cu::cuDeviceGetDefaultMemPool(&mut pool, pr.dev),
            "cuDeviceGetDefaultMemPool",
        )?;
        let mut thr: u64 = u64::MAX;
        check(
            cu::cuMemPoolSetAttribute(
                pool,
                cu::CU_MEMPOOL_ATTR_RELEASE_THRESHOLD,
                &mut thr as *mut u64 as *mut c_void,
            ),
            "cuMemPoolSetAttribute",
        )?;
    }
    let _ = POOL.set(pool as usize);
    Ok(pool)
}

pub(super) fn make_mem_location(dev: cu::CUdevice, locality_domain: Option<u8>) -> cu::CUmemLocation {
    match locality_domain {
        Some(d) => cu::CUmemLocation::localized(dev, d),
        None => cu::CUmemLocation::device(dev),
    }
}

pub fn alloc_async(nbytes: usize, stream: Stream) -> Res<u64> {
    bind()?;
    pool()?;
    let mut ptr: cu::CUdeviceptr = 0;
    check(
        unsafe { cu::cuMemAllocAsync(&mut ptr, nbytes, stream as cu::CUstream) },
        "cuMemAllocAsync",
    )?;
    Ok(ptr)
}

pub fn free_async(ptr: u64, stream: Stream) -> Res<()> {
    bind()?;
    check(
        unsafe { cu::cuMemFreeAsync(ptr, stream as cu::CUstream) },
        "cuMemFreeAsync",
    )
}

pub fn pool_attribute(attr: i32) -> Res<u64> {
    let p = pool()?;
    mempool_get_u64_attr(p as u64, attr)
}

pub fn pool_reset_high(attr: i32) -> Res<()> {
    let pool = pool()?;
    let mut v: u64 = 0;
    check(
        unsafe { cu::cuMemPoolSetAttribute(pool, attr as cu::CUmemPool_attribute, &mut v as *mut u64 as *mut c_void) },
        "cuMemPoolSetAttribute",
    )
}

pub fn pool_trim(keep: usize) -> Res<()> {
    let p = pool()?;
    mempool_trim_handle(p as u64, keep)
}

pub fn host_alloc(nbytes: usize) -> Res<u64> {
    bind()?;
    let mut p: *mut c_void = std::ptr::null_mut();
    check(
        unsafe { cu::cuMemHostAlloc(&mut p, nbytes.max(1), cu::CU_MEMHOSTALLOC_PORTABLE) },
        "cuMemHostAlloc",
    )?;
    Ok(p as u64)
}

pub fn host_free(ptr: u64) -> Res<()> {
    bind()?;
    check(unsafe { cu::cuMemFreeHost(ptr as *mut c_void) }, "cuMemFreeHost")
}

/// `CU_MEMORYTYPE_*` of a pointer, or 0 for memory the driver does not know (pageable host memory).
pub fn pointer_memory_type(ptr: u64) -> u32 {
    if bind().is_err() {
        return 0;
    }
    let mut t: u32 = 0;
    let r = unsafe {
        cu::cuPointerGetAttribute(
            &mut t as *mut u32 as *mut c_void,
            cu::CU_POINTER_ATTRIBUTE_MEMORY_TYPE,
            ptr,
        )
    };
    if r == cu::CUDA_SUCCESS { t } else { 0 }
}

/// A byte copy between any two unified addresses (device, pinned or pageable host), ordered on `stream`.
pub fn memcpy(dst: u64, src: u64, nbytes: usize, stream: Stream) -> Res<()> {
    if nbytes == 0 {
        return Ok(());
    }
    bind()?;
    check(
        unsafe { cu::cuMemcpyAsync(dst, src, nbytes, stream as cu::CUstream) },
        "cuMemcpyAsync",
    )
}

/// Memory kinds for 2-D copies: 0 device or pinned (unified), 1 pageable host.
pub fn memcpy2d(
    dst: u64,
    dpitch: usize,
    dst_host: bool,
    src: u64,
    spitch: usize,
    src_host: bool,
    width: usize,
    height: usize,
    stream: Stream,
) -> Res<()> {
    if width == 0 || height == 0 {
        return Ok(());
    }
    bind()?;
    // SAFETY: a zeroed CUDA_MEMCPY2D is a valid starting point; every used field is set below.
    let mut p: cu::CUDA_MEMCPY2D = unsafe { std::mem::zeroed() };
    if src_host {
        p.srcMemoryType = cu::CU_MEMORYTYPE_HOST;
        p.srcHost = src as *const c_void;
    } else {
        p.srcMemoryType = cu::CU_MEMORYTYPE_UNIFIED;
        p.srcDevice = src;
    }
    if dst_host {
        p.dstMemoryType = cu::CU_MEMORYTYPE_HOST;
        p.dstHost = dst as *mut c_void;
    } else {
        p.dstMemoryType = cu::CU_MEMORYTYPE_UNIFIED;
        p.dstDevice = dst;
    }
    p.srcPitch = spitch;
    p.dstPitch = dpitch;
    p.WidthInBytes = width;
    p.Height = height;
    check(
        unsafe { cu::cuMemcpy2DAsync_v2(&p, stream as cu::CUstream) },
        "cuMemcpy2DAsync",
    )
}

/// Fill `count` elements of `elem` bytes (1, 2 or 4) with the bit pattern `value`.
pub fn memset(ptr: u64, value: u32, elem: u8, count: usize, stream: Stream) -> Res<()> {
    if count == 0 {
        return Ok(());
    }
    bind()?;
    let s = stream as cu::CUstream;
    let r = unsafe {
        match elem {
            1 => cu::cuMemsetD8Async(ptr, value as u8, count, s),
            2 => cu::cuMemsetD16Async(ptr, value as u16, count, s),
            4 => cu::cuMemsetD32Async(ptr, value, count, s),
            _ => return Err(CuError::invalid_value("memset element size")),
        }
    };
    check(r, "cuMemsetAsync")
}

/// 2-D fill: `height` rows of `width` elements, rows `pitch` bytes apart.
pub fn memset2d(ptr: u64, pitch: usize, value: u32, elem: u8, width: usize, height: usize, stream: Stream) -> Res<()> {
    if width == 0 || height == 0 {
        return Ok(());
    }
    bind()?;
    let s = stream as cu::CUstream;
    let r = unsafe {
        match elem {
            1 => cu::cuMemsetD2D8Async(ptr, pitch, value as u8, width, height, s),
            2 => cu::cuMemsetD2D16Async(ptr, pitch, value as u16, width, height, s),
            4 => cu::cuMemsetD2D32Async(ptr, pitch, value, width, height, s),
            _ => return Err(CuError::invalid_value("memset element size")),
        }
    };
    check(r, "cuMemsetD2DAsync")
}

/// Lazily created blocking stream (`CU_STREAM_DEFAULT = 0`) that implicitly synchronizes with
/// the legacy NULL stream (`0`), used by APIs like CUDA 13.5 `cuMemcpyBatchAsync_v2` which forbid
/// passing legacy NULL `hStream == 0`.
static DEFAULT_BLOCKING_STREAM: OnceLock<Res<Stream>> = OnceLock::new();

fn default_blocking_stream() -> Res<Stream> {
    DEFAULT_BLOCKING_STREAM
        .get_or_init(|| {
            bind()?;
            let mut s: cu::CUstream = std::ptr::null_mut();
            check(
                unsafe { cu::cuStreamCreateWithPriority(&mut s, cu::CU_STREAM_DEFAULT, 0) },
                "cuStreamCreateWithPriority(CU_STREAM_DEFAULT)",
            )?;
            Ok(s as u64)
        })
        .clone()
}

/// Stream-ordered batched 1D copies via CUDA 13.5 `cuMemcpyBatchAsync_v2` (captures natively into a
/// `CU_GRAPH_NODE_TYPE_MEMCPY_BATCH` node inside stream capture).
pub fn memcpy_batch_async(dsts: &[u64], srcs: &[u64], sizes: &[usize], stream: Stream) -> Res<()> {
    if dsts.len() != srcs.len() || dsts.len() != sizes.len() {
        return Err(CuError::invalid_value("memcpy_batch_async(mismatched array lengths)"));
    }
    if dsts.is_empty() {
        return Ok(());
    }
    bind()?;
    let eff_stream = if stream == 0 {
        default_blocking_stream()?
    } else {
        stream
    };
    let mut d: Vec<cu::CUdeviceptr> = dsts.to_vec();
    let mut s: Vec<cu::CUdeviceptr> = srcs.to_vec();
    let mut sz: Vec<usize> = sizes.to_vec();
    let mut attr = cu::CUmemcpyAttributes {
        srcAccessOrder: cu::CU_MEMCPY_SRC_ACCESS_ORDER_STREAM,
        srcLocHint: cu::CUmemLocation::none(),
        dstLocHint: cu::CUmemLocation::none(),
        flags: 0,
    };
    let mut attr_idx: usize = 0;
    check(
        unsafe {
            cu::cuMemcpyBatchAsync_v2(
                d.as_mut_ptr(),
                s.as_mut_ptr(),
                sz.as_mut_ptr(),
                d.len(),
                &mut attr,
                &mut attr_idx,
                1,
                eff_stream as cu::CUstream,
            )
        },
        "cuMemcpyBatchAsync_v2",
    )
}

/// Create a stream-ordered `CUmemoryPool` pinned to device 0 or a specific CUDA 13.5 locality domain,
/// configured with `RELEASE_THRESHOLD = u64::MAX` to behave like Sleek's caching allocator.
pub fn mempool_create_localized(locality_domain: Option<u8>) -> Res<u64> {
    let pr = primary()?;
    bind()?;
    let props = cu::CUmemPoolProps {
        allocType: cu::CU_MEM_ALLOCATION_TYPE_PINNED,
        handleTypes: 0,
        location: make_mem_location(pr.dev, locality_domain),
        win32SecurityAttributes: std::ptr::null_mut(),
        maxSize: 0,
        usage: 0,
        gpuDirectRDMACapable: 0,
        reserved: [0; 53],
    };
    let mut pool: cu::CUmemoryPool = std::ptr::null_mut();
    check(unsafe { cu::cuMemPoolCreate(&mut pool, &props) }, "cuMemPoolCreate")?;
    let mut thr: u64 = u64::MAX;
    let _ = unsafe {
        cu::cuMemPoolSetAttribute(
            pool,
            cu::CU_MEMPOOL_ATTR_RELEASE_THRESHOLD,
            &mut thr as *mut u64 as *mut c_void,
        )
    };
    Ok(pool as u64)
}

pub fn mempool_destroy(pool: u64) -> Res<()> {
    if pool == 0 {
        return Ok(());
    }
    check(
        unsafe { cu::cuMemPoolDestroy(pool as cu::CUmemoryPool) },
        "cuMemPoolDestroy",
    )
}

pub fn alloc_from_pool_async(pool: u64, nbytes: usize, stream: Stream) -> Res<u64> {
    bind()?;
    let mut ptr: cu::CUdeviceptr = 0;
    check(
        unsafe { cu::cuMemAllocFromPoolAsync(&mut ptr, nbytes, pool as cu::CUmemoryPool, stream as cu::CUstream) },
        "cuMemAllocFromPoolAsync",
    )?;
    Ok(ptr)
}

pub fn mempool_get_u64_attr(pool: u64, attr: i32) -> Res<u64> {
    let mut v: u64 = 0;
    check(
        unsafe {
            cu::cuMemPoolGetAttribute(
                pool as cu::CUmemoryPool,
                attr as cu::CUmemPool_attribute,
                &mut v as *mut u64 as *mut c_void,
            )
        },
        "cuMemPoolGetAttribute",
    )?;
    Ok(v)
}

pub fn mempool_get_locality_domain(pool: u64) -> i32 {
    let mut v: std::ffi::c_int = -1;
    let r = unsafe {
        cu::cuMemPoolGetAttribute(
            pool as cu::CUmemoryPool,
            cu::CU_MEMPOOL_ATTR_LOCALITY_DOMAIN_ID,
            &mut v as *mut std::ffi::c_int as *mut c_void,
        )
    };
    if r == cu::CUDA_SUCCESS { v } else { -1 }
}

pub fn mempool_trim_handle(pool: u64, keep: usize) -> Res<()> {
    check(
        unsafe { cu::cuMemPoolTrimTo(pool as cu::CUmemoryPool, keep) },
        "cuMemPoolTrimTo",
    )
}

/// Hardware locality domain ordinal of a device pointer (`CU_POINTER_ATTRIBUTE_LOCALITY_DOMAIN_ORDINAL = 22`),
/// or `-1` if unlocalized or on a single-locality-domain GPU.
pub fn pointer_locality_domain(ptr: u64) -> i32 {
    if ptr == 0 || bind().is_err() {
        return -1;
    }
    let mut ord: std::ffi::c_int = -1;
    let r = unsafe {
        cu::cuPointerGetAttribute(
            &mut ord as *mut std::ffi::c_int as *mut c_void,
            cu::CU_POINTER_ATTRIBUTE_LOCALITY_DOMAIN_ORDINAL,
            ptr,
        )
    };
    if r == cu::CUDA_SUCCESS { ord } else { -1 }
}
