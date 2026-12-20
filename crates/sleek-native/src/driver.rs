// SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//! The CUDA driver, wrapped. This is one of the FFI modules (with `ffi.rs` and `files.rs`): every `unsafe` call
//! to the driver lives here, behind a safe function that checks the result and returns a `CuError` carrying the
//! driver's error name.
//!
//! The driver is loaded at run time (`dlopen("libcuda.so.1")`, once). The entry points Sleek calls are declared
//! below, in `mod cu`, by hand: their C signatures and the few constants they take, as the CUDA driver API
//! documents them (`cuda.h`, CUDA 13), with the versioned symbol each name resolves to there (for example
//! `cuMemGetInfo` is `cuMemGetInfo_v2`). No CUDA header or toolkit is needed to build.
//!
//! Context: the process-wide **primary context** of device 0 (`cuDevicePrimaryCtxRetain`), the one the CUDA
//! runtime (and so torch) uses, made current on each thread that calls in. It is retained once and never
//! released.
//!
//! Thread safety: every function here may be called from any thread; the driver serialises what it must.

use std::cell::Cell;
use std::collections::HashMap;
use std::ffi::{CStr, c_char, c_void};
use std::sync::{Mutex, OnceLock};

/// The driver API Sleek uses: types, constants and entry points, resolved once from `libcuda.so.1`.
#[allow(non_snake_case, non_camel_case_types, non_upper_case_globals, dead_code)]
mod cu {
    use std::ffi::{CStr, c_char, c_int, c_uint, c_void};
    use std::sync::OnceLock;

    pub type CUresult = c_uint;
    pub type CUdevice = c_int;
    pub type CUdeviceptr = u64;
    pub type CUcontext = *mut c_void;
    pub type CUstream = *mut c_void;
    pub type CUevent = *mut c_void;
    pub type CUgraph = *mut c_void;
    pub type CUgraphExec = *mut c_void;
    pub type CUgraphNode = *mut c_void;
    pub type CUmodule = *mut c_void;
    pub type CUfunction = *mut c_void;
    pub type CUmemoryPool = *mut c_void;
    pub type CUdevice_attribute = c_int;
    pub type CUmemPool_attribute = c_int;
    pub type CUpointer_attribute = c_int;
    pub type CUstreamCaptureMode = c_uint;
    pub type CUstreamCaptureStatus = c_uint;
    pub type CUmemorytype = c_uint;

    pub const CUDA_SUCCESS: CUresult = 0;
    pub const CUDA_ERROR_INVALID_VALUE: CUresult = 1;
    pub const CUDA_ERROR_OUT_OF_MEMORY: CUresult = 2;
    pub const CUDA_ERROR_NOT_INITIALIZED: CUresult = 3;
    pub const CUDA_ERROR_NOT_READY: CUresult = 600;
    pub const CU_EVENT_DEFAULT: c_uint = 0x0;
    pub const CU_EVENT_DISABLE_TIMING: c_uint = 0x2;
    pub const CU_STREAM_NON_BLOCKING: c_uint = 0x1;
    pub const CU_MEMHOSTALLOC_PORTABLE: c_uint = 0x1;
    pub const CU_MEMORYTYPE_HOST: CUmemorytype = 0x1;
    pub const CU_MEMORYTYPE_UNIFIED: CUmemorytype = 0x4;
    pub const CU_POINTER_ATTRIBUTE_MEMORY_TYPE: CUpointer_attribute = 2;
    pub const CU_MEMPOOL_ATTR_RELEASE_THRESHOLD: CUmemPool_attribute = 4;
    pub const CU_LAUNCH_ATTRIBUTE_ACCESS_POLICY_WINDOW: c_uint = 1;
    pub const CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION: c_uint = 4;
    pub const CU_ACCESS_PROPERTY_NORMAL: c_uint = 0;
    pub const CU_ACCESS_PROPERTY_PERSISTING: c_uint = 2;
    pub const CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES: c_int = 8;
    pub const CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED: c_int = 12;

    /// `CUaccessPolicyWindow` (CUDA 11+/13 driver ABI).
    #[repr(C)]
    #[derive(Copy, Clone)]
    pub struct CUaccessPolicyWindow {
        pub base_ptr: *mut c_void,
        pub num_bytes: usize,
        pub hitRatio: f32,
        pub hitProp: c_uint,
        pub missProp: c_uint,
    }

    /// `clusterDim` variant of `CUlaunchAttributeValue`.
    #[repr(C)]
    #[derive(Copy, Clone)]
    pub struct CUclusterDim {
        pub x: c_uint,
        pub y: c_uint,
        pub z: c_uint,
    }

    /// `CUstreamAttrValue` / `CUlaunchAttributeValue` (64-byte union, 8-byte aligned).
    #[repr(C)]
    #[derive(Copy, Clone)]
    pub union CUstreamAttrValue {
        pub pad: [u8; 64],
        pub accessPolicyWindow: CUaccessPolicyWindow,
        pub clusterDim: CUclusterDim,
    }

    /// `CUlaunchAttribute` (CUDA 12+/13 driver ABI: 4B id + 4B pad + 64B value = 72B).
    #[repr(C)]
    #[derive(Copy, Clone)]
    pub struct CUlaunchAttribute {
        pub id: c_uint,
        pub pad: [u8; 4],
        pub value: CUstreamAttrValue,
    }

    /// `CUlaunchConfig` (CUDA 12+/13 driver ABI).
    #[repr(C)]
    pub struct CUlaunchConfig {
        pub gridDimX: c_uint,
        pub gridDimY: c_uint,
        pub gridDimZ: c_uint,
        pub blockDimX: c_uint,
        pub blockDimY: c_uint,
        pub blockDimZ: c_uint,
        pub sharedMemBytes: c_uint,
        pub hStream: CUstream,
        pub attrs: *mut CUlaunchAttribute,
        pub numAttrs: c_uint,
    }

    /// `CUDA_MEMCPY2D` (the `_v2` layout: `size_t` offsets and sizes).
    #[repr(C)]
    pub struct CUDA_MEMCPY2D {
        pub srcXInBytes: usize,
        pub srcY: usize,
        pub srcMemoryType: CUmemorytype,
        pub srcHost: *const c_void,
        pub srcDevice: CUdeviceptr,
        pub srcArray: *mut c_void,
        pub srcPitch: usize,
        pub dstXInBytes: usize,
        pub dstY: usize,
        pub dstMemoryType: CUmemorytype,
        pub dstHost: *mut c_void,
        pub dstDevice: CUdeviceptr,
        pub dstArray: *mut c_void,
        pub dstPitch: usize,
        pub WidthInBytes: usize,
        pub Height: usize,
    }

    /// Declares the entry points: a table of function pointers filled by `dlsym`, and one `unsafe fn` per entry
    /// with the API's name that calls through it (or returns `CUDA_ERROR_NOT_INITIALIZED` if the driver could
    /// not be loaded; `load_error` says why).
    macro_rules! entry_points {
        ($( $name:ident = $sym:literal ( $($arg:ident : $ty:ty),* ); )*) => {
            struct Api { $( $name: unsafe extern "C" fn($($ty),*) -> CUresult, )* }

            fn load() -> Result<Api, String> {
                // SAFETY: dlopen/dlsym with NUL-terminated names; each symbol is the C function of that name in
                // the driver, whose signature is declared here as the driver API documents it.
                unsafe {
                    let lib = libc::dlopen(c"libcuda.so.1".as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL);
                    if lib.is_null() {
                        let e = libc::dlerror();
                        let why = if e.is_null() { "unknown".into() } else { CStr::from_ptr(e).to_string_lossy().into_owned() };
                        return Err(format!("libcuda.so.1 could not be loaded: {why}"));
                    }
                    Ok(Api { $( $name: {
                        let p = libc::dlsym(lib, concat!($sym, "\0").as_ptr() as *const c_char);
                        if p.is_null() {
                            return Err(concat!("libcuda.so.1 has no ", $sym, " (driver too old?)").into());
                        }
                        std::mem::transmute::<*mut c_void, unsafe extern "C" fn($($ty),*) -> CUresult>(p)
                    }, )* })
                }
            }

            $(
                #[inline]
                pub unsafe fn $name($($arg: $ty),*) -> CUresult {
                    match api() {
                        // SAFETY: the caller upholds the entry point's contract (valid pointers and handles).
                        Some(a) => unsafe { (a.$name)($($arg),*) },
                        None => CUDA_ERROR_NOT_INITIALIZED,
                    }
                }
            )*
        };
    }

    static API: OnceLock<Result<Api, String>> = OnceLock::new();

    #[inline]
    fn api() -> Option<&'static Api> {
        API.get_or_init(load).as_ref().ok()
    }

    /// Why the driver could not be loaded, if it could not.
    pub fn load_error() -> Option<&'static str> {
        API.get_or_init(load).as_ref().err().map(|s| s.as_str())
    }

    entry_points! {
        cuGetErrorName = "cuGetErrorName" (r: CUresult, s: *mut *const c_char);
        cuInit = "cuInit" (flags: c_uint);
        cuDeviceGet = "cuDeviceGet" (d: *mut CUdevice, ordinal: c_int);
        cuDeviceGetCount = "cuDeviceGetCount" (n: *mut c_int);
        cuDeviceGetAttribute = "cuDeviceGetAttribute" (v: *mut c_int, a: CUdevice_attribute, d: CUdevice);
        cuDeviceGetName = "cuDeviceGetName" (name: *mut c_char, len: c_int, d: CUdevice);
        cuDeviceTotalMem_v2 = "cuDeviceTotalMem_v2" (bytes: *mut usize, d: CUdevice);
        cuDevicePrimaryCtxRetain = "cuDevicePrimaryCtxRetain" (ctx: *mut CUcontext, d: CUdevice);
        cuCtxSetCurrent = "cuCtxSetCurrent" (ctx: CUcontext);
        cuCtxSynchronize = "cuCtxSynchronize" ();
        cuMemGetInfo_v2 = "cuMemGetInfo_v2" (free: *mut usize, total: *mut usize);
        cuDeviceGetDefaultMemPool = "cuDeviceGetDefaultMemPool" (pool: *mut CUmemoryPool, d: CUdevice);
        cuMemPoolSetAttribute = "cuMemPoolSetAttribute" (pool: CUmemoryPool, a: CUmemPool_attribute, v: *mut c_void);
        cuMemPoolGetAttribute = "cuMemPoolGetAttribute" (pool: CUmemoryPool, a: CUmemPool_attribute, v: *mut c_void);
        cuMemPoolTrimTo = "cuMemPoolTrimTo" (pool: CUmemoryPool, keep: usize);
        cuMemAllocAsync = "cuMemAllocAsync" (p: *mut CUdeviceptr, n: usize, s: CUstream);
        cuMemFreeAsync = "cuMemFreeAsync" (p: CUdeviceptr, s: CUstream);
        cuMemHostAlloc = "cuMemHostAlloc" (p: *mut *mut c_void, n: usize, flags: c_uint);
        cuMemFreeHost = "cuMemFreeHost" (p: *mut c_void);
        cuPointerGetAttribute = "cuPointerGetAttribute" (v: *mut c_void, a: CUpointer_attribute, p: CUdeviceptr);
        cuMemcpyAsync = "cuMemcpyAsync" (dst: CUdeviceptr, src: CUdeviceptr, n: usize, s: CUstream);
        cuMemcpy2DAsync_v2 = "cuMemcpy2DAsync_v2" (p: *const CUDA_MEMCPY2D, s: CUstream);
        cuMemsetD8Async = "cuMemsetD8Async" (p: CUdeviceptr, v: u8, n: usize, s: CUstream);
        cuMemsetD16Async = "cuMemsetD16Async" (p: CUdeviceptr, v: u16, n: usize, s: CUstream);
        cuMemsetD32Async = "cuMemsetD32Async" (p: CUdeviceptr, v: c_uint, n: usize, s: CUstream);
        cuMemsetD2D8Async = "cuMemsetD2D8Async" (p: CUdeviceptr, pitch: usize, v: u8, w: usize, h: usize, s: CUstream);
        cuMemsetD2D16Async = "cuMemsetD2D16Async" (p: CUdeviceptr, pitch: usize, v: u16, w: usize, h: usize, s: CUstream);
        cuMemsetD2D32Async = "cuMemsetD2D32Async" (p: CUdeviceptr, pitch: usize, v: c_uint, w: usize, h: usize, s: CUstream);
        cuStreamCreateWithPriority = "cuStreamCreateWithPriority" (s: *mut CUstream, flags: c_uint, priority: c_int);
        cuStreamDestroy_v2 = "cuStreamDestroy_v2" (s: CUstream);
        cuStreamSynchronize = "cuStreamSynchronize" (s: CUstream);
        cuStreamQuery = "cuStreamQuery" (s: CUstream);
        cuStreamWaitEvent = "cuStreamWaitEvent" (s: CUstream, e: CUevent, flags: c_uint);
        cuStreamSetAttribute = "cuStreamSetAttribute" (s: CUstream, attr: c_uint, value: *const CUstreamAttrValue);
        cuStreamIsCapturing = "cuStreamIsCapturing" (s: CUstream, st: *mut CUstreamCaptureStatus);
        cuStreamGetCaptureInfo_v2 = "cuStreamGetCaptureInfo_v2" (
            s: CUstream,
            st: *mut CUstreamCaptureStatus,
            id: *mut u64,
            g: *mut CUgraph,
            deps: *mut *const CUgraphNode,
            num_deps: *mut usize
        );
        cuStreamBeginCapture_v2 = "cuStreamBeginCapture_v2" (s: CUstream, mode: CUstreamCaptureMode);
        cuStreamEndCapture = "cuStreamEndCapture" (s: CUstream, g: *mut CUgraph);
        cuEventCreate = "cuEventCreate" (e: *mut CUevent, flags: c_uint);
        cuEventDestroy_v2 = "cuEventDestroy_v2" (e: CUevent);
        cuEventRecord = "cuEventRecord" (e: CUevent, s: CUstream);
        cuEventSynchronize = "cuEventSynchronize" (e: CUevent);
        cuEventQuery = "cuEventQuery" (e: CUevent);
        cuEventElapsedTime_v2 = "cuEventElapsedTime_v2" (ms: *mut f32, a: CUevent, b: CUevent);
        cuGraphGetNodes = "cuGraphGetNodes" (g: CUgraph, nodes: *mut CUgraphNode, n: *mut usize);
        cuGraphDebugDotPrint = "cuGraphDebugDotPrint" (g: CUgraph, path: *const c_char, flags: c_uint);
        cuGraphInstantiateWithFlags = "cuGraphInstantiateWithFlags" (e: *mut CUgraphExec, g: CUgraph, flags: u64);
        cuGraphUpload = "cuGraphUpload" (e: CUgraphExec, s: CUstream);
        cuGraphLaunch = "cuGraphLaunch" (e: CUgraphExec, s: CUstream);
        cuGraphDestroy = "cuGraphDestroy" (g: CUgraph);
        cuGraphExecDestroy = "cuGraphExecDestroy" (e: CUgraphExec);
        cuModuleLoadData = "cuModuleLoadData" (m: *mut CUmodule, image: *const c_void);
        cuModuleGetFunction = "cuModuleGetFunction" (f: *mut CUfunction, m: CUmodule, name: *const c_char);
        cuFuncSetAttribute = "cuFuncSetAttribute" (f: CUfunction, a: c_int, v: c_int);
        cuOccupancyMaxActiveClusters = "cuOccupancyMaxActiveClusters" (n: *mut c_int, f: CUfunction, cfg: *const CUlaunchConfig);
    }
}

pub type Stream = u64; // a CUstream handle as an integer (0: the legacy default stream)
pub type Event = u64;

#[derive(Debug, Clone)]
pub struct CuError {
    pub code: u32,
    pub name: String,
    pub what: &'static str,
}

impl std::fmt::Display for CuError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {} ({})", self.what, self.name, self.code)
    }
}

pub type Res<T> = Result<T, CuError>;

fn error_name(r: cu::CUresult) -> String {
    if let Some(why) = cu::load_error() {
        return format!("CUDA_ERROR_NOT_INITIALIZED ({why})");
    }
    let mut p: *const c_char = std::ptr::null();
    // SAFETY: cuGetErrorName writes a static string pointer (or leaves it null for unknown codes).
    unsafe { cu::cuGetErrorName(r, &mut p) };
    if p.is_null() {
        format!("CUresult {r}")
    } else {
        // SAFETY: the driver returns a NUL-terminated static string.
        unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
    }
}

#[inline]
fn check(r: cu::CUresult, what: &'static str) -> Res<()> {
    if r == cu::CUDA_SUCCESS {
        Ok(())
    } else {
        Err(CuError {
            code: r,
            name: error_name(r),
            what,
        })
    }
}

pub const ERROR_OUT_OF_MEMORY: u32 = cu::CUDA_ERROR_OUT_OF_MEMORY;
pub const ERROR_NOT_READY: u32 = cu::CUDA_ERROR_NOT_READY;

// ------------------------------------------------------------------------------------------- context

struct Primary {
    ctx: usize, // CUcontext as an integer (a raw pointer is not Sync)
    dev: cu::CUdevice,
}

static PRIMARY: OnceLock<Result<Primary, CuError>> = OnceLock::new();
thread_local! { static BOUND: Cell<bool> = const { Cell::new(false) }; }

fn primary() -> Res<&'static Primary> {
    let p = PRIMARY.get_or_init(|| {
        // SAFETY: plain driver calls with valid out-pointers.
        unsafe {
            check(cu::cuInit(0), "cuInit")?;
            let mut dev: cu::CUdevice = 0;
            check(cu::cuDeviceGet(&mut dev, 0), "cuDeviceGet")?;
            let mut ctx: cu::CUcontext = std::ptr::null_mut();
            check(cu::cuDevicePrimaryCtxRetain(&mut ctx, dev), "cuDevicePrimaryCtxRetain")?;
            Ok(Primary { ctx: ctx as usize, dev })
        }
    });
    p.as_ref().map_err(|e| e.clone())
}

/// Make the primary context current on this thread (once per thread).
#[inline]
pub fn bind() -> Res<()> {
    if BOUND.with(|b| b.get()) {
        return Ok(());
    }
    let p = primary()?;
    // SAFETY: the context is retained for the life of the process.
    check(
        unsafe { cu::cuCtxSetCurrent(p.ctx as cu::CUcontext) },
        "cuCtxSetCurrent",
    )?;
    BOUND.with(|b| b.set(true));
    Ok(())
}

pub fn is_initialized() -> bool {
    matches!(PRIMARY.get(), Some(Ok(_)))
}

pub fn device_count() -> i32 {
    let mut n = 0;
    // SAFETY: out-pointer; cuInit may be repeated.
    unsafe {
        if cu::cuInit(0) != cu::CUDA_SUCCESS || cu::cuDeviceGetCount(&mut n) != cu::CUDA_SUCCESS {
            return 0;
        }
    }
    n
}

pub fn synchronize() -> Res<()> {
    bind()?;
    check(unsafe { cu::cuCtxSynchronize() }, "cuCtxSynchronize")
}

// ------------------------------------------------------------------------------------------- device

pub fn attribute(attr: i32) -> Res<i32> {
    let p = primary()?;
    let mut v = 0;
    check(
        unsafe { cu::cuDeviceGetAttribute(&mut v, attr as cu::CUdevice_attribute, p.dev) },
        "cuDeviceGetAttribute",
    )?;
    Ok(v)
}

pub fn device_name() -> Res<String> {
    let p = primary()?;
    let mut buf = [0 as c_char; 256];
    check(
        unsafe { cu::cuDeviceGetName(buf.as_mut_ptr(), 256, p.dev) },
        "cuDeviceGetName",
    )?;
    Ok(unsafe { CStr::from_ptr(buf.as_ptr()) }.to_string_lossy().into_owned())
}

pub fn total_memory() -> Res<usize> {
    let p = primary()?;
    let mut n = 0usize;
    check(unsafe { cu::cuDeviceTotalMem_v2(&mut n, p.dev) }, "cuDeviceTotalMem")?;
    Ok(n)
}

pub fn mem_get_info() -> Res<(usize, usize)> {
    bind()?;
    let (mut free, mut total) = (0usize, 0usize);
    check(unsafe { cu::cuMemGetInfo_v2(&mut free, &mut total) }, "cuMemGetInfo")?;
    Ok((free, total))
}

// ------------------------------------------------------------------------------------------- memory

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
    let pool = pool()?;
    let mut v: u64 = 0;
    check(
        unsafe { cu::cuMemPoolGetAttribute(pool, attr as cu::CUmemPool_attribute, &mut v as *mut u64 as *mut c_void) },
        "cuMemPoolGetAttribute",
    )?;
    Ok(v)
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
    let pool = pool()?;
    check(unsafe { cu::cuMemPoolTrimTo(pool, keep) }, "cuMemPoolTrimTo")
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

// ------------------------------------------------------------------------------------------- copies and fills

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
            _ => {
                return Err(CuError {
                    code: 1,
                    name: "CUDA_ERROR_INVALID_VALUE".into(),
                    what: "memset element size",
                });
            }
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
            _ => {
                return Err(CuError {
                    code: 1,
                    name: "CUDA_ERROR_INVALID_VALUE".into(),
                    what: "memset element size",
                });
            }
        }
    };
    check(r, "cuMemsetD2DAsync")
}

// ------------------------------------------------------------------------------------------- streams and events

pub fn stream_create(priority: i32) -> Res<Stream> {
    bind()?;
    let mut s: cu::CUstream = std::ptr::null_mut();
    check(
        unsafe { cu::cuStreamCreateWithPriority(&mut s, cu::CU_STREAM_NON_BLOCKING, priority) },
        "cuStreamCreateWithPriority",
    )?;
    Ok(s as u64)
}

pub fn stream_destroy(s: Stream) -> Res<()> {
    check(unsafe { cu::cuStreamDestroy_v2(s as cu::CUstream) }, "cuStreamDestroy")
}

pub fn stream_synchronize(s: Stream) -> Res<()> {
    bind()?;
    check(
        unsafe { cu::cuStreamSynchronize(s as cu::CUstream) },
        "cuStreamSynchronize",
    )
}

pub fn stream_query(s: Stream) -> Res<bool> {
    bind()?;
    let r = unsafe { cu::cuStreamQuery(s as cu::CUstream) };
    if r == ERROR_NOT_READY {
        Ok(false)
    } else {
        check(r, "cuStreamQuery").map(|_| true)
    }
}

pub fn stream_wait_event(s: Stream, e: Event) -> Res<()> {
    bind()?;
    check(
        unsafe { cu::cuStreamWaitEvent(s as cu::CUstream, e as cu::CUevent, 0) },
        "cuStreamWaitEvent",
    )
}

/// Set a stream-scoped L2 cache persistence window (`CU_LAUNCH_ATTRIBUTE_ACCESS_POLICY_WINDOW`).
pub fn stream_set_l2_window(s: Stream, ptr: u64, num_bytes: usize, hit_ratio: f32) -> Res<()> {
    if !hit_ratio.is_finite() {
        return Err(CuError {
            code: cu::CUDA_ERROR_INVALID_VALUE,
            name: "CUDA_ERROR_INVALID_VALUE".into(),
            what: "l2_persist_window hit_ratio",
        });
    }
    bind()?;
    let mut val = cu::CUstreamAttrValue { pad: [0u8; 64] };
    val.accessPolicyWindow = cu::CUaccessPolicyWindow {
        base_ptr: ptr as *mut c_void,
        num_bytes,
        hitRatio: hit_ratio.clamp(0.0, 1.0),
        hitProp: cu::CU_ACCESS_PROPERTY_PERSISTING,
        missProp: cu::CU_ACCESS_PROPERTY_NORMAL,
    };
    check(
        unsafe { cu::cuStreamSetAttribute(s as cu::CUstream, cu::CU_LAUNCH_ATTRIBUTE_ACCESS_POLICY_WINDOW, &val) },
        "cuStreamSetAttribute",
    )
}

/// Reset a stream's L2 cache persistence window back to normal.
pub fn stream_reset_l2_window(s: Stream) -> Res<()> {
    bind()?;
    let mut val = cu::CUstreamAttrValue { pad: [0u8; 64] };
    val.accessPolicyWindow = cu::CUaccessPolicyWindow {
        base_ptr: std::ptr::null_mut(),
        num_bytes: 0,
        hitRatio: 0.0,
        hitProp: cu::CU_ACCESS_PROPERTY_NORMAL,
        missProp: cu::CU_ACCESS_PROPERTY_NORMAL,
    };
    check(
        unsafe { cu::cuStreamSetAttribute(s as cu::CUstream, cu::CU_LAUNCH_ATTRIBUTE_ACCESS_POLICY_WINDOW, &val) },
        "cuStreamSetAttribute",
    )
}

/// 0: not capturing, 1: capturing, 2: capture invalidated.
pub fn stream_capture_status(s: Stream) -> Res<u32> {
    bind()?;
    let mut st: cu::CUstreamCaptureStatus = 0;
    check(
        unsafe { cu::cuStreamIsCapturing(s as cu::CUstream, &mut st) },
        "cuStreamIsCapturing",
    )?;
    Ok(st as u32)
}

pub fn event_create(timing: bool) -> Res<Event> {
    bind()?;
    let flags = if timing {
        cu::CU_EVENT_DEFAULT
    } else {
        cu::CU_EVENT_DISABLE_TIMING
    };
    let mut e: cu::CUevent = std::ptr::null_mut();
    check(unsafe { cu::cuEventCreate(&mut e, flags) }, "cuEventCreate")?;
    Ok(e as u64)
}

pub fn event_destroy(e: Event) -> Res<()> {
    check(unsafe { cu::cuEventDestroy_v2(e as cu::CUevent) }, "cuEventDestroy")
}

pub fn event_record(e: Event, s: Stream) -> Res<()> {
    bind()?;
    check(
        unsafe { cu::cuEventRecord(e as cu::CUevent, s as cu::CUstream) },
        "cuEventRecord",
    )
}

pub fn event_synchronize(e: Event) -> Res<()> {
    bind()?;
    check(
        unsafe { cu::cuEventSynchronize(e as cu::CUevent) },
        "cuEventSynchronize",
    )
}

pub fn event_query(e: Event) -> Res<bool> {
    bind()?;
    let r = unsafe { cu::cuEventQuery(e as cu::CUevent) };
    if r == ERROR_NOT_READY {
        Ok(false)
    } else {
        check(r, "cuEventQuery").map(|_| true)
    }
}

pub fn event_elapsed_ms(start: Event, end: Event) -> Res<f32> {
    bind()?;
    let mut ms = 0f32;
    check(
        unsafe { cu::cuEventElapsedTime_v2(&mut ms, start as cu::CUevent, end as cu::CUevent) },
        "cuEventElapsedTime",
    )?;
    Ok(ms)
}

// ------------------------------------------------------------------------------------------- graphs

pub fn begin_capture(s: Stream, mode: u32) -> Res<()> {
    bind()?;
    check(
        unsafe { cu::cuStreamBeginCapture_v2(s as cu::CUstream, mode as cu::CUstreamCaptureMode) },
        "cuStreamBeginCapture",
    )
}

pub fn end_capture(s: Stream) -> Res<u64> {
    bind()?;
    let mut g: cu::CUgraph = std::ptr::null_mut();
    check(
        unsafe { cu::cuStreamEndCapture(s as cu::CUstream, &mut g) },
        "cuStreamEndCapture",
    )?;
    Ok(g as u64)
}

pub fn graph_node_count(g: u64) -> Res<usize> {
    let mut n = 0usize;
    check(
        unsafe { cu::cuGraphGetNodes(g as cu::CUgraph, std::ptr::null_mut(), &mut n) },
        "cuGraphGetNodes",
    )?;
    Ok(n)
}

/// Export a captured `CUgraph` topology to a Graphviz `.dot` file (`cuGraphDebugDotPrint`).
pub fn graph_debug_dot_print(g: u64, path: &std::ffi::CStr, flags: u32) -> Res<()> {
    bind()?;
    check(
        unsafe { cu::cuGraphDebugDotPrint(g as cu::CUgraph, path.as_ptr(), flags) },
        "cuGraphDebugDotPrint",
    )
}

/// If `s` is actively capturing a CUDA graph, return its current node count; otherwise `None`.
pub fn stream_capturing_node_count(s: Stream) -> Res<Option<usize>> {
    bind()?;
    let mut status: cu::CUstreamCaptureStatus = 0;
    let mut graph: cu::CUgraph = std::ptr::null_mut();
    check(
        unsafe {
            cu::cuStreamGetCaptureInfo_v2(
                s as cu::CUstream,
                &mut status,
                std::ptr::null_mut(),
                &mut graph,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            )
        },
        "cuStreamGetCaptureInfo_v2",
    )?;
    if status == 1 && !graph.is_null() {
        Ok(Some(graph_node_count(graph as u64)?))
    } else {
        Ok(None)
    }
}

pub fn graph_instantiate(g: u64) -> Res<u64> {
    bind()?;
    let mut e: cu::CUgraphExec = std::ptr::null_mut();
    check(
        unsafe { cu::cuGraphInstantiateWithFlags(&mut e, g as cu::CUgraph, 0) },
        "cuGraphInstantiate",
    )?;
    Ok(e as u64)
}

pub fn graph_upload(exec: u64, s: Stream) -> Res<()> {
    bind()?;
    check(
        unsafe { cu::cuGraphUpload(exec as cu::CUgraphExec, s as cu::CUstream) },
        "cuGraphUpload",
    )
}

pub fn graph_launch(exec: u64, s: Stream) -> Res<()> {
    bind()?;
    check(
        unsafe { cu::cuGraphLaunch(exec as cu::CUgraphExec, s as cu::CUstream) },
        "cuGraphLaunch",
    )
}

pub fn graph_destroy(g: u64) -> Res<()> {
    check(unsafe { cu::cuGraphDestroy(g as cu::CUgraph) }, "cuGraphDestroy")
}

pub fn graph_exec_destroy(e: u64) -> Res<()> {
    check(
        unsafe { cu::cuGraphExecDestroy(e as cu::CUgraphExec) },
        "cuGraphExecDestroy",
    )
}

// ------------------------------------------------------------------------------------------- cluster occupancy

/// Validate arguments for `max_active_clusters` (pure helper for unit tests).
pub(crate) fn validate_cluster_query(cluster_m: u32, cluster_n: u32, threads: u32) -> Result<u32, &'static str> {
    if cluster_m == 0 || cluster_n == 0 {
        return Err("cluster_m and cluster_n must be >= 1");
    }
    let ctas = cluster_m.saturating_mul(cluster_n);
    if ctas > 16 {
        return Err("cluster_m * cluster_n must be <= 16");
    }
    if threads == 0 || threads > 1024 {
        return Err("threads must be in 1..=1024");
    }
    Ok(ctas)
}

struct ClusterProbe {
    _module: usize,
    func: usize,
}

type ClusterQueryKey = (u32, u32, u32, usize);

static CLUSTER_PROBE: OnceLock<Result<ClusterProbe, CuError>> = OnceLock::new();
static CLUSTER_CACHE: OnceLock<Mutex<HashMap<ClusterQueryKey, u32>>> = OnceLock::new();

fn cluster_probe() -> Res<&'static ClusterProbe> {
    bind()?;
    let p = CLUSTER_PROBE.get_or_init(|| {
        const PTX: &[u8] =
            b".version 8.0\n.target sm_90\n.address_size 64\n.visible .entry _sleek_cluster_probe() { ret; }\n\0";
        let mut module: cu::CUmodule = std::ptr::null_mut();
        let mut func: cu::CUfunction = std::ptr::null_mut();
        // SAFETY: NUL-terminated PTX text and symbol name; module is retained for process lifetime.
        unsafe {
            check(
                cu::cuModuleLoadData(&mut module, PTX.as_ptr() as *const c_void),
                "cuModuleLoadData",
            )?;
            check(
                cu::cuModuleGetFunction(&mut func, module, c"_sleek_cluster_probe".as_ptr()),
                "cuModuleGetFunction",
            )?;
        }
        Ok(ClusterProbe {
            _module: module as usize,
            func: func as usize,
        })
    });
    p.as_ref().map_err(|e| e.clone())
}

/// Hardware GPC-aware maximum concurrent active clusters via `cuOccupancyMaxActiveClusters`.
///
/// When `smem_bytes` is `None`, probes at 1 CTA/SM (`max_smem_optin / 2 + 1024` dynamic SMEM) so the
/// result reflects true hardware GPC-binned cluster capacity for persistent warp-specialized kernels
/// (whose register/TMEM footprint limits occupancy to 1 CTA/SM) regardless of the probe stub's register count.
pub fn max_active_clusters(cluster_m: u32, cluster_n: u32, threads: u32, smem_bytes: Option<usize>) -> Res<u32> {
    let ctas = validate_cluster_query(cluster_m, cluster_n, threads).map_err(|_| CuError {
        code: cu::CUDA_ERROR_INVALID_VALUE,
        name: "CUDA_ERROR_INVALID_VALUE".into(),
        what: "max_active_clusters",
    })?;
    if cluster_m == 1 && cluster_n == 1 && smem_bytes.is_none() {
        return Ok(attribute(16)?.max(1) as u32);
    }
    let key = (cluster_m, cluster_n, threads, smem_bytes.unwrap_or(usize::MAX));
    let cache = CLUSTER_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(&cached) = guard.get(&key) {
        return Ok(cached);
    }

    let probe = cluster_probe()?;
    let func = probe.func as cu::CUfunction;
    let max_optin = attribute(97)?.max(0) as usize; // CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN
    let dyn_smem = match smem_bytes {
        Some(b) => b,
        None => ((max_optin / 2) + 1024).min(max_optin),
    };
    let non_portable: i32 = if ctas > 8 { 1 } else { 0 };
    let mut attr = cu::CUlaunchAttribute {
        id: cu::CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION,
        pad: [0; 4],
        value: cu::CUstreamAttrValue { pad: [0; 64] },
    };
    attr.value.clusterDim = cu::CUclusterDim {
        x: cluster_m,
        y: cluster_n,
        z: 1,
    };
    let cfg = cu::CUlaunchConfig {
        gridDimX: cluster_m,
        gridDimY: cluster_n,
        gridDimZ: 1,
        blockDimX: threads,
        blockDimY: 1,
        blockDimZ: 1,
        sharedMemBytes: dyn_smem as u32,
        hStream: std::ptr::null_mut(),
        attrs: &mut attr,
        numAttrs: 1,
    };
    let mut num_clusters: i32 = 0;
    // SAFETY: serialized under `guard`; `func` is a valid retained CUfunction; `cfg` & `attr` live across the call.
    unsafe {
        if dyn_smem > 48 * 1024 {
            check(
                cu::cuFuncSetAttribute(
                    func,
                    cu::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                    dyn_smem as i32,
                ),
                "cuFuncSetAttribute(MAX_DYNAMIC_SHARED_SIZE_BYTES)",
            )?;
        }
        check(
            cu::cuFuncSetAttribute(
                func,
                cu::CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED,
                non_portable,
            ),
            "cuFuncSetAttribute(NON_PORTABLE_CLUSTER_SIZE_ALLOWED)",
        )?;
        check(
            cu::cuOccupancyMaxActiveClusters(&mut num_clusters, func, &cfg),
            "cuOccupancyMaxActiveClusters",
        )?;
    }
    let out = num_clusters.max(0) as u32;
    guard.insert(key, out);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::{cu, validate_cluster_query};
    use std::mem::{align_of, offset_of, size_of};

    #[test]
    fn l2_policy_window_abi_layout() {
        assert_eq!(size_of::<cu::CUstreamAttrValue>(), 64);
        assert_eq!(align_of::<cu::CUstreamAttrValue>(), align_of::<*mut std::ffi::c_void>());
        assert_eq!(offset_of!(cu::CUaccessPolicyWindow, base_ptr), 0);
        assert_eq!(offset_of!(cu::CUaccessPolicyWindow, num_bytes), 8);
        assert_eq!(offset_of!(cu::CUaccessPolicyWindow, hitRatio), 16);
        assert_eq!(offset_of!(cu::CUaccessPolicyWindow, hitProp), 20);
        assert_eq!(offset_of!(cu::CUaccessPolicyWindow, missProp), 24);
        assert_eq!(size_of::<cu::CUaccessPolicyWindow>(), 32);
    }

    #[test]
    fn launch_config_and_cluster_attr_abi_layout() {
        assert_eq!(offset_of!(cu::CUlaunchAttribute, id), 0);
        assert_eq!(offset_of!(cu::CUlaunchAttribute, value), 8);
        assert_eq!(size_of::<cu::CUlaunchAttribute>(), 72);
        assert_eq!(offset_of!(cu::CUlaunchConfig, gridDimX), 0);
        assert_eq!(offset_of!(cu::CUlaunchConfig, blockDimX), 12);
        assert_eq!(offset_of!(cu::CUlaunchConfig, sharedMemBytes), 24);
        assert_eq!(offset_of!(cu::CUlaunchConfig, hStream), 32);
        assert_eq!(offset_of!(cu::CUlaunchConfig, attrs), 40);
        assert_eq!(offset_of!(cu::CUlaunchConfig, numAttrs), 48);
        assert_eq!(size_of::<cu::CUlaunchConfig>(), 56);
    }

    #[test]
    fn validate_cluster_query_bounds() {
        assert_eq!(validate_cluster_query(1, 1, 192), Ok(1));
        assert_eq!(validate_cluster_query(2, 2, 192), Ok(4));
        assert_eq!(validate_cluster_query(2, 4, 192), Ok(8));
        assert_eq!(validate_cluster_query(4, 4, 256), Ok(16));
        assert!(validate_cluster_query(0, 2, 192).is_err());
        assert!(validate_cluster_query(2, 0, 192).is_err());
        assert!(validate_cluster_query(4, 8, 192).is_err());
        assert!(validate_cluster_query(2, 2, 0).is_err());
        assert!(validate_cluster_query(2, 2, 2048).is_err());
    }
}
