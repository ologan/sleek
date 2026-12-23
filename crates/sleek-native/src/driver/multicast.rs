// SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//! CUDA VMM Multicast (`cuMulticast*`), peer-access, and multi-device driver bindings.
//!
//! Every optional entry point is resolved once via `dlsym` from the already-loaded `libcuda.so.1`
//! handle (graceful `None` -> `CUDA_ERROR_NOT_SUPPORTED` on older drivers or single-GPU hosts).
//! Scoped multi-device operations push/pop the target device's primary context via `cuCtxPushCurrent_v2`
//! / `cuCtxPopCurrent_v2` so device 0's thread-local context binding is never clobbered.

use super::{CuError, Res, Stream, check, cu};
use std::collections::HashMap;
use std::ffi::{CStr, c_char, c_int, c_uint, c_void};
use std::sync::{Mutex, OnceLock};

/// `CU_DEVICE_ATTRIBUTE_UNIFIED_ADDRESSING` (CUDA driver ABI, `cuda.h`).
pub const CU_DEVICE_ATTRIBUTE_UNIFIED_ADDRESSING: cu::CUdevice_attribute = 41;
/// `CU_DEVICE_ATTRIBUTE_MULTICAST_SUPPORTED` (CUDA 12.1+/13.5 driver ABI, `cuda.h`).
pub const CU_DEVICE_ATTRIBUTE_MULTICAST_SUPPORTED: cu::CUdevice_attribute = 132;
/// `CU_MULTICAST_GRANULARITY_MINIMUM` (`CUmulticastGranularity_flags`, `cuda.h`).
pub const CU_MULTICAST_GRANULARITY_MINIMUM: c_uint = 0x0;
/// `CU_MULTICAST_GRANULARITY_RECOMMENDED` (`CUmulticastGranularity_flags`, `cuda.h`).
pub const CU_MULTICAST_GRANULARITY_RECOMMENDED: c_uint = 0x1;
/// `CU_MEM_ALLOC_GRANULARITY_RECOMMENDED` (`CUmemAllocationGranularity_flags`, `cuda.h`).
pub const CU_MEM_ALLOC_GRANULARITY_RECOMMENDED: c_uint = 0x1;
/// `CU_MEM_HANDLE_TYPE_NONE` (`CUmemAllocationHandleType`, `cuda.h`).
pub const CU_MEM_HANDLE_TYPE_NONE: u64 = 0x0;
/// `CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR` (`CUmemAllocationHandleType`, `cuda.h`).
pub const CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR: u64 = 0x1;
/// `CU_MEM_HANDLE_TYPE_FABRIC` (`CUmemAllocationHandleType`, `cuda.h`).
#[allow(dead_code)]
pub const CU_MEM_HANDLE_TYPE_FABRIC: u64 = 0x8;
/// `CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED` (`cuda.h`).
pub const CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED: cu::CUresult = 704;

/// `CUmulticastObjectProp_v1` / `CUmulticastObjectProp` (32 B, align 8; verified against CUDA 13.5 `cuda.h`).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
#[allow(non_snake_case)]
pub struct CUmulticastObjectProp {
    pub numDevices: c_uint,
    pub size: usize,
    pub handleTypes: u64,
    pub flags: u64,
}

#[allow(non_snake_case)]
struct MulticastApi {
    cuDeviceCanAccessPeer: Option<unsafe extern "C" fn(*mut c_int, cu::CUdevice, cu::CUdevice) -> cu::CUresult>,
    cuCtxEnablePeerAccess: Option<unsafe extern "C" fn(cu::CUcontext, c_uint) -> cu::CUresult>,
    cuCtxGetCurrent: Option<unsafe extern "C" fn(*mut cu::CUcontext) -> cu::CUresult>,
    cuCtxPushCurrent_v2: Option<unsafe extern "C" fn(cu::CUcontext) -> cu::CUresult>,
    cuCtxPopCurrent_v2: Option<unsafe extern "C" fn(*mut cu::CUcontext) -> cu::CUresult>,
    cuMemAlloc_v2: Option<unsafe extern "C" fn(*mut cu::CUdeviceptr, usize) -> cu::CUresult>,
    cuMemFree_v2: Option<unsafe extern "C" fn(cu::CUdeviceptr) -> cu::CUresult>,
    cuMemcpyHtoD_v2: Option<unsafe extern "C" fn(cu::CUdeviceptr, *const c_void, usize) -> cu::CUresult>,
    cuMemcpyDtoH_v2: Option<unsafe extern "C" fn(*mut c_void, cu::CUdeviceptr, usize) -> cu::CUresult>,
    cuMulticastCreate: Option<
        unsafe extern "C" fn(*mut cu::CUmemGenericAllocationHandle, *const CUmulticastObjectProp) -> cu::CUresult,
    >,
    cuMulticastAddDevice: Option<unsafe extern "C" fn(cu::CUmemGenericAllocationHandle, cu::CUdevice) -> cu::CUresult>,
    cuMulticastBindMem: Option<
        unsafe extern "C" fn(
            cu::CUmemGenericAllocationHandle,
            usize,
            cu::CUmemGenericAllocationHandle,
            usize,
            usize,
            u64,
        ) -> cu::CUresult,
    >,
    cuMulticastUnbind:
        Option<unsafe extern "C" fn(cu::CUmemGenericAllocationHandle, cu::CUdevice, usize, usize) -> cu::CUresult>,
    cuMulticastGetGranularity:
        Option<unsafe extern "C" fn(*mut usize, *const CUmulticastObjectProp, c_uint) -> cu::CUresult>,
    cuMemExportToShareableHandle:
        Option<unsafe extern "C" fn(*mut c_void, cu::CUmemGenericAllocationHandle, c_uint, u64) -> cu::CUresult>,
    cuMemImportFromShareableHandle:
        Option<unsafe extern "C" fn(*mut cu::CUmemGenericAllocationHandle, *mut c_void, c_uint) -> cu::CUresult>,
}

static MC_API: OnceLock<MulticastApi> = OnceLock::new();
static PRIMARY_CTXS: OnceLock<Mutex<HashMap<i32, (cu::CUdevice, usize)>>> = OnceLock::new();

unsafe fn resolve_opt<T>(lib: *mut c_void, sym: &'static CStr) -> Option<T> {
    let p = unsafe { libc::dlsym(lib, sym.as_ptr()) };
    if p.is_null() {
        None
    } else {
        // SAFETY: caller ensures `T` is a function pointer matching the CUDA driver ABI for `sym`.
        Some(unsafe { std::mem::transmute_copy::<*mut c_void, T>(&p) })
    }
}

fn mc_api() -> &'static MulticastApi {
    MC_API.get_or_init(|| {
        let Some(lib) = cu::lib_handle() else {
            return MulticastApi {
                cuDeviceCanAccessPeer: None,
                cuCtxEnablePeerAccess: None,
                cuCtxGetCurrent: None,
                cuCtxPushCurrent_v2: None,
                cuCtxPopCurrent_v2: None,
                cuMemAlloc_v2: None,
                cuMemFree_v2: None,
                cuMemcpyHtoD_v2: None,
                cuMemcpyDtoH_v2: None,
                cuMulticastCreate: None,
                cuMulticastAddDevice: None,
                cuMulticastBindMem: None,
                cuMulticastUnbind: None,
                cuMulticastGetGranularity: None,
                cuMemExportToShareableHandle: None,
                cuMemImportFromShareableHandle: None,
            };
        };
        // SAFETY: `lib` is the valid `dlopen` handle for `libcuda.so.1`; each symbol signature matches `cuda.h`.
        unsafe {
            MulticastApi {
                cuDeviceCanAccessPeer: resolve_opt(lib, c"cuDeviceCanAccessPeer"),
                cuCtxEnablePeerAccess: resolve_opt(lib, c"cuCtxEnablePeerAccess"),
                cuCtxGetCurrent: resolve_opt(lib, c"cuCtxGetCurrent"),
                cuCtxPushCurrent_v2: resolve_opt(lib, c"cuCtxPushCurrent_v2"),
                cuCtxPopCurrent_v2: resolve_opt(lib, c"cuCtxPopCurrent_v2"),
                cuMemAlloc_v2: resolve_opt(lib, c"cuMemAlloc_v2"),
                cuMemFree_v2: resolve_opt(lib, c"cuMemFree_v2"),
                cuMemcpyHtoD_v2: resolve_opt(lib, c"cuMemcpyHtoD_v2"),
                cuMemcpyDtoH_v2: resolve_opt(lib, c"cuMemcpyDtoH_v2"),
                cuMulticastCreate: resolve_opt(lib, c"cuMulticastCreate"),
                cuMulticastAddDevice: resolve_opt(lib, c"cuMulticastAddDevice"),
                cuMulticastBindMem: resolve_opt(lib, c"cuMulticastBindMem"),
                cuMulticastUnbind: resolve_opt(lib, c"cuMulticastUnbind"),
                cuMulticastGetGranularity: resolve_opt(lib, c"cuMulticastGetGranularity"),
                cuMemExportToShareableHandle: resolve_opt(lib, c"cuMemExportToShareableHandle"),
                cuMemImportFromShareableHandle: resolve_opt(lib, c"cuMemImportFromShareableHandle"),
            }
        }
    })
}

/// Whether `libcuda.so.1` exposes both the VMM and `cuMulticast*` driver entry points.
pub fn multicast_symbols_available() -> bool {
    let a = mc_api();
    a.cuMulticastCreate.is_some()
        && a.cuMulticastAddDevice.is_some()
        && a.cuMulticastBindMem.is_some()
        && a.cuMulticastUnbind.is_some()
        && a.cuMulticastGetGranularity.is_some()
        && cu::has_symbol("cuMemCreate")
        && cu::has_symbol("cuMemAddressReserve")
        && cu::has_symbol("cuMemMap")
        && cu::has_symbol("cuMemSetAccess")
        && cu::has_symbol("cuMemUnmap")
        && cu::has_symbol("cuMemAddressFree")
        && cu::has_symbol("cuMemRelease")
        && cu::has_symbol("cuMemGetAllocationGranularity")
}

/// Whether `libcuda.so.1` exposes VMM, `cuMulticast*`, and shareable handle export/import entry points.
pub fn multicast_ipc_symbols_available() -> bool {
    let a = mc_api();
    multicast_symbols_available()
        && a.cuMemExportToShareableHandle.is_some()
        && a.cuMemImportFromShareableHandle.is_some()
}

/// Export a VMM or multicast handle to a caller-owned POSIX file descriptor (`CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR`).
pub fn mem_export_posix_fd(handle: u64) -> Res<c_int> {
    let f = mc_api().cuMemExportToShareableHandle.ok_or_else(|| {
        CuError::new(
            cu::CUDA_ERROR_NOT_SUPPORTED,
            "CUDA_ERROR_NOT_SUPPORTED",
            "cuMemExportToShareableHandle",
        )
    })?;
    let mut fd: c_int = -1;
    check(
        unsafe {
            f(
                &mut fd as *mut c_int as *mut c_void,
                handle,
                CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR as c_uint,
                0,
            )
        },
        "cuMemExportToShareableHandle",
    )?;
    if fd < 0 {
        return Err(CuError::invalid_value("cuMemExportToShareableHandle(negative fd)"));
    }
    // Ensure exported multicast FDs never leak across fork/exec into unrelated child processes.
    let flags = unsafe { libc::fcntl(fd, libc::F_GETFD) };
    if flags >= 0 {
        let _ = unsafe { libc::fcntl(fd, libc::F_SETFD, flags | libc::FD_CLOEXEC) };
    }
    Ok(fd)
}

/// Import a VMM or multicast handle from a POSIX file descriptor (`CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR`).
///
/// Per the CUDA Driver API ABI, `osHandle` receives `(void *)(uintptr_t)fd` (the descriptor value cast
/// directly to `void*`, NOT a pointer to `fd`). Does NOT close `fd`; caller retains ownership of `fd`.
pub fn mem_import_posix_fd(fd: c_int) -> Res<u64> {
    if fd < 0 {
        return Err(CuError::invalid_value("cuMemImportFromShareableHandle(negative fd)"));
    }
    let f = mc_api().cuMemImportFromShareableHandle.ok_or_else(|| {
        CuError::new(
            cu::CUDA_ERROR_NOT_SUPPORTED,
            "CUDA_ERROR_NOT_SUPPORTED",
            "cuMemImportFromShareableHandle",
        )
    })?;
    let mut handle: cu::CUmemGenericAllocationHandle = 0;
    check(
        unsafe {
            f(
                &mut handle,
                (fd as usize) as *mut c_void,
                CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR as c_uint,
            )
        },
        "cuMemImportFromShareableHandle",
    )?;
    Ok(handle)
}

/// Pure rounding helper: round `size` up to a multiple of `gran` (returns error on `gran == 0` or overflow).
pub fn align_up(size: usize, gran: usize) -> Res<usize> {
    if gran == 0 {
        return Err(CuError::invalid_value("align_up(gran == 0)"));
    }
    let rem = size % gran;
    if rem == 0 {
        Ok(size)
    } else {
        size.checked_add(gran - rem)
            .ok_or_else(|| CuError::invalid_value("align_up(overflow)"))
    }
}

/// Pure least-common-multiple helper for combining VMM and multicast granularities safely.
pub fn lcm_usize(a: usize, b: usize) -> Res<usize> {
    if a == 0 || b == 0 {
        return Err(CuError::invalid_value("lcm_usize(zero)"));
    }
    let mut x = a;
    let mut y = b;
    while y != 0 {
        let t = x % y;
        x = y;
        y = t;
    }
    (a / x)
        .checked_mul(b)
        .ok_or_else(|| CuError::invalid_value("lcm_usize(overflow)"))
}

fn ensure_init() -> Res<()> {
    check(unsafe { cu::cuInit(0) }, "cuInit")
}

fn device_handle(ordinal: i32) -> Res<cu::CUdevice> {
    if ordinal < 0 {
        return Err(CuError::invalid_value("device ordinal < 0"));
    }
    ensure_init()?;
    let mut dev: cu::CUdevice = 0;
    check(unsafe { cu::cuDeviceGet(&mut dev, ordinal as c_int) }, "cuDeviceGet")?;
    Ok(dev)
}

fn retain_primary_ctx(ordinal: i32) -> Res<(cu::CUdevice, cu::CUcontext)> {
    let map = PRIMARY_CTXS.get_or_init(|| Mutex::new(HashMap::new()));
    {
        let guard = map.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(&(dev, ctx)) = guard.get(&ordinal) {
            return Ok((dev, ctx as cu::CUcontext));
        }
    }
    let dev = device_handle(ordinal)?;
    let mut ctx: cu::CUcontext = std::ptr::null_mut();
    check(
        unsafe { cu::cuDevicePrimaryCtxRetain(&mut ctx, dev) },
        "cuDevicePrimaryCtxRetain",
    )?;
    let mut guard = map.lock().unwrap_or_else(|e| e.into_inner());
    guard.entry(ordinal).or_insert((dev, ctx as usize));
    Ok((dev, ctx))
}

enum CtxRestore {
    Pop,
    Set(cu::CUcontext),
    None,
}

/// Scoped RAII CUDA context push/pop guard so multi-device ops never clobber the caller's active context.
struct CtxGuard {
    restore: CtxRestore,
}

impl CtxGuard {
    fn push_device(ordinal: i32) -> Res<Self> {
        let (_, ctx) = retain_primary_ctx(ordinal)?;
        let api = mc_api();
        if let (Some(push), Some(_pop)) = (api.cuCtxPushCurrent_v2, api.cuCtxPopCurrent_v2) {
            check(unsafe { push(ctx) }, "cuCtxPushCurrent_v2")?;
            Ok(Self {
                restore: CtxRestore::Pop,
            })
        } else {
            let prev = if let Some(get_cur) = api.cuCtxGetCurrent {
                let mut cur: cu::CUcontext = std::ptr::null_mut();
                if unsafe { get_cur(&mut cur) } == cu::CUDA_SUCCESS {
                    Some(cur)
                } else {
                    None
                }
            } else {
                None
            };
            check(unsafe { cu::cuCtxSetCurrent(ctx) }, "cuCtxSetCurrent")?;
            super::context::invalidate_bound();
            Ok(Self {
                restore: match prev {
                    Some(c) => CtxRestore::Set(c),
                    None => CtxRestore::None,
                },
            })
        }
    }
}

impl Drop for CtxGuard {
    fn drop(&mut self) {
        match self.restore {
            CtxRestore::Pop => {
                if let Some(pop) = mc_api().cuCtxPopCurrent_v2 {
                    let mut prev: cu::CUcontext = std::ptr::null_mut();
                    let _ = unsafe { pop(&mut prev) };
                }
            }
            CtxRestore::Set(prev_ctx) => {
                let _ = unsafe { cu::cuCtxSetCurrent(prev_ctx) };
            }
            CtxRestore::None => {}
        }
    }
}

/// Explicitly set the current thread's CUDA context to device `ordinal`'s primary context.
pub fn device_set_current(ordinal: i32) -> Res<()> {
    let (_, ctx) = retain_primary_ctx(ordinal)?;
    check(unsafe { cu::cuCtxSetCurrent(ctx) }, "cuCtxSetCurrent")?;
    if ordinal != super::context::primary_device_ordinal() {
        super::context::invalidate_bound();
    }
    Ok(())
}

/// Query a `CUdevice_attribute` on a specific device ordinal.
pub fn device_attribute_for(ordinal: i32, attr: i32) -> Res<i32> {
    let dev = device_handle(ordinal)?;
    let mut v: c_int = 0;
    check(
        unsafe { cu::cuDeviceGetAttribute(&mut v, attr as cu::CUdevice_attribute, dev) },
        "cuDeviceGetAttribute",
    )?;
    Ok(v)
}

/// Query the device name string for a specific device ordinal.
pub fn device_name_for(ordinal: i32) -> Res<String> {
    let dev = device_handle(ordinal)?;
    let mut buf = [0 as c_char; 256];
    check(
        unsafe { cu::cuDeviceGetName(buf.as_mut_ptr(), 256, dev) },
        "cuDeviceGetName",
    )?;
    // SAFETY: `cuDeviceGetName` NUL-terminates `buf`.
    Ok(unsafe { CStr::from_ptr(buf.as_ptr()) }.to_string_lossy().into_owned())
}

/// Whether `ordinal` supports NVSwitch / hardware multicast (`CU_DEVICE_ATTRIBUTE_MULTICAST_SUPPORTED = 132`)
/// AND the driver exposes all required VMM + `cuMulticast*` symbols.
pub fn device_multicast_supported(ordinal: i32) -> bool {
    if !multicast_symbols_available() {
        return false;
    }
    device_attribute_for(ordinal, CU_DEVICE_ATTRIBUTE_MULTICAST_SUPPORTED).unwrap_or(0) != 0
}

/// Whether `ordinal` supports unified addressing (`CU_DEVICE_ATTRIBUTE_UNIFIED_ADDRESSING = 41`).
pub fn device_unified_addressing(ordinal: i32) -> bool {
    device_attribute_for(ordinal, CU_DEVICE_ATTRIBUTE_UNIFIED_ADDRESSING).unwrap_or(0) != 0
}

/// Query whether device `dev` can directly access memory on `peer` (`cuDeviceCanAccessPeer`).
pub fn device_can_access_peer(dev: i32, peer: i32) -> Res<bool> {
    if dev == peer {
        let _ = device_handle(dev)?;
        return Ok(true);
    }
    let d0 = device_handle(dev)?;
    let d1 = device_handle(peer)?;
    let f = mc_api().cuDeviceCanAccessPeer.ok_or_else(|| {
        CuError::new(
            cu::CUDA_ERROR_NOT_SUPPORTED,
            "CUDA_ERROR_NOT_SUPPORTED",
            "cuDeviceCanAccessPeer",
        )
    })?;
    let mut can: c_int = 0;
    check(unsafe { f(&mut can, d0, d1) }, "cuDeviceCanAccessPeer")?;
    Ok(can != 0)
}

/// Enable direct peer access from `dev`'s primary context to `peer`'s primary context (`cuCtxEnablePeerAccess`).
/// Returns `Ok(true)` if enabled (including when already enabled).
pub fn device_enable_peer_access(dev: i32, peer: i32) -> Res<bool> {
    if dev == peer {
        let _ = device_handle(dev)?;
        return Ok(true);
    }
    let (_, peer_ctx) = retain_primary_ctx(peer)?;
    let _guard = CtxGuard::push_device(dev)?;
    let f = mc_api().cuCtxEnablePeerAccess.ok_or_else(|| {
        CuError::new(
            cu::CUDA_ERROR_NOT_SUPPORTED,
            "CUDA_ERROR_NOT_SUPPORTED",
            "cuCtxEnablePeerAccess",
        )
    })?;
    let r = unsafe { f(peer_ctx, 0) };
    if r == cu::CUDA_SUCCESS || r == CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED {
        Ok(true)
    } else {
        check(r, "cuCtxEnablePeerAccess").map(|_| true)
    }
}

// ------------------------------------------------------------------------------------------- Multicast & VMM helpers

/// Query VMM allocation granularity on `ordinal` (recommended or minimum).
pub fn vmm_granularity_for_device(ordinal: i32, recommended: bool, handle_types: u32) -> Res<usize> {
    let dev = device_handle(ordinal)?;
    let prop = cu::CUmemAllocationProp {
        alloc_type: cu::CU_MEM_ALLOCATION_TYPE_PINNED,
        requestedHandleTypes: handle_types,
        location: cu::CUmemLocation::device(dev),
        win32HandleMetaData: std::ptr::null_mut(),
        allocFlags: [0; 8],
    };
    let opt = if recommended {
        CU_MEM_ALLOC_GRANULARITY_RECOMMENDED
    } else {
        cu::CU_MEM_ALLOC_GRANULARITY_MINIMUM
    };
    let mut gran: usize = 0;
    check(
        unsafe { cu::cuMemGetAllocationGranularity(&mut gran, &prop, opt) },
        "cuMemGetAllocationGranularity",
    )?;
    Ok(gran)
}

/// Query multicast granularity (`cuMulticastGetGranularity`) for a team of `num_devices` and target `size`.
pub fn multicast_granularity(num_devices: u32, size: usize, handle_types: u64, recommended: bool) -> Res<usize> {
    ensure_init()?;
    let f = mc_api().cuMulticastGetGranularity.ok_or_else(|| {
        CuError::new(
            cu::CUDA_ERROR_NOT_SUPPORTED,
            "CUDA_ERROR_NOT_SUPPORTED",
            "cuMulticastGetGranularity",
        )
    })?;
    let prop = CUmulticastObjectProp {
        numDevices: num_devices,
        size,
        handleTypes: handle_types,
        flags: 0,
    };
    let opt = if recommended {
        CU_MULTICAST_GRANULARITY_RECOMMENDED
    } else {
        CU_MULTICAST_GRANULARITY_MINIMUM
    };
    let mut gran: usize = 0;
    check(unsafe { f(&mut gran, &prop, opt) }, "cuMulticastGetGranularity")?;
    Ok(gran)
}

/// Create a raw CUDA multicast object (`cuMulticastCreate`) for an already-aligned `aligned_size`.
fn multicast_create_raw(num_devices: u32, aligned_size: usize, handle_types: u64) -> Res<u64> {
    if num_devices == 0 {
        return Err(CuError::invalid_value("multicast_create(num_devices == 0)"));
    }
    ensure_init()?;
    let f = mc_api().cuMulticastCreate.ok_or_else(|| {
        CuError::new(
            cu::CUDA_ERROR_NOT_SUPPORTED,
            "CUDA_ERROR_NOT_SUPPORTED",
            "cuMulticastCreate",
        )
    })?;
    let prop = CUmulticastObjectProp {
        numDevices: num_devices,
        size: aligned_size,
        handleTypes: handle_types,
        flags: 0,
    };
    let mut handle: cu::CUmemGenericAllocationHandle = 0;
    check(unsafe { f(&mut handle, &prop) }, "cuMulticastCreate")?;
    Ok(handle)
}

/// Associate `dev_ordinal` with a multicast handle (`cuMulticastAddDevice`).
pub fn multicast_add_device(mc_handle: u64, dev_ordinal: i32) -> Res<()> {
    let dev = device_handle(dev_ordinal)?;
    let f = mc_api().cuMulticastAddDevice.ok_or_else(|| {
        CuError::new(
            cu::CUDA_ERROR_NOT_SUPPORTED,
            "CUDA_ERROR_NOT_SUPPORTED",
            "cuMulticastAddDevice",
        )
    })?;
    check(unsafe { f(mc_handle, dev) }, "cuMulticastAddDevice")
}

/// Bind physical VMM `mem_handle` into `mc_handle` (`cuMulticastBindMem`).
pub fn multicast_bind_mem(
    mc_handle: u64,
    mc_offset: usize,
    mem_handle: u64,
    mem_offset: usize,
    size: usize,
) -> Res<()> {
    let f = mc_api().cuMulticastBindMem.ok_or_else(|| {
        CuError::new(
            cu::CUDA_ERROR_NOT_SUPPORTED,
            "CUDA_ERROR_NOT_SUPPORTED",
            "cuMulticastBindMem",
        )
    })?;
    check(
        unsafe { f(mc_handle, mc_offset, mem_handle, mem_offset, size, 0) },
        "cuMulticastBindMem",
    )
}

/// Unbind memory hosted on `dev_ordinal` from `mc_handle` (`cuMulticastUnbind`).
pub fn multicast_unbind(mc_handle: u64, dev_ordinal: i32, mc_offset: usize, size: usize) -> Res<()> {
    let dev = device_handle(dev_ordinal)?;
    let f = mc_api().cuMulticastUnbind.ok_or_else(|| {
        CuError::new(
            cu::CUDA_ERROR_NOT_SUPPORTED,
            "CUDA_ERROR_NOT_SUPPORTED",
            "cuMulticastUnbind",
        )
    })?;
    check(unsafe { f(mc_handle, dev, mc_offset, size) }, "cuMulticastUnbind")
}

/// Reserve a virtual address range and map `handle` (either local VMM or multicast handle) with RW access on `dev_ordinal`.
pub fn vmm_map_handle_on_device(handle: u64, dev_ordinal: i32, size: usize, align: usize) -> Res<u64> {
    let dev = device_handle(dev_ordinal)?;
    let _guard = CtxGuard::push_device(dev_ordinal)?;
    let mut va: cu::CUdeviceptr = 0;
    check(
        unsafe { cu::cuMemAddressReserve(&mut va, size, align, 0, 0) },
        "cuMemAddressReserve",
    )?;
    if let Err(e) = check(unsafe { cu::cuMemMap(va, size, 0, handle, 0) }, "cuMemMap") {
        let _ = unsafe { cu::cuMemAddressFree(va, size) };
        return Err(e);
    }
    let desc = cu::CUmemAccessDesc {
        location: cu::CUmemLocation::device(dev),
        flags: cu::CU_MEM_ACCESS_FLAGS_PROT_READWRITE,
    };
    if let Err(e) = check(unsafe { cu::cuMemSetAccess(va, size, &desc, 1) }, "cuMemSetAccess") {
        let _ = unsafe { cu::cuMemUnmap(va, size) };
        let _ = unsafe { cu::cuMemAddressFree(va, size) };
        return Err(e);
    }
    Ok(va)
}

/// Allocate physical VMM memory on `dev_ordinal`, map a local VA with RW access, and return `(mem_handle, local_va)`.
pub fn vmm_alloc_for_multicast(dev_ordinal: i32, size: usize, align: usize, handle_types: u32) -> Res<(u64, u64)> {
    let dev = device_handle(dev_ordinal)?;
    let _guard = CtxGuard::push_device(dev_ordinal)?;
    let prop = cu::CUmemAllocationProp {
        alloc_type: cu::CU_MEM_ALLOCATION_TYPE_PINNED,
        requestedHandleTypes: handle_types,
        location: cu::CUmemLocation::device(dev),
        win32HandleMetaData: std::ptr::null_mut(),
        allocFlags: [0; 8],
    };
    let mut mem_handle: cu::CUmemGenericAllocationHandle = 0;
    check(
        unsafe { cu::cuMemCreate(&mut mem_handle, size, &prop, 0) },
        "cuMemCreate",
    )?;
    match vmm_map_handle_on_device(mem_handle, dev_ordinal, size, align) {
        Ok(local_va) => Ok((mem_handle, local_va)),
        Err(e) => {
            let _ = unsafe { cu::cuMemRelease(mem_handle) };
            Err(e)
        }
    }
}

/// Per-device backing state inside a [`MulticastGroupHandle`].
#[derive(Clone, Debug)]
pub struct MulticastDeviceBinding {
    pub device: i32,
    pub mem_handle: u64,
    pub local_va: u64,
    pub mc_va: u64,
    pub bound: bool,
}

/// RAII CUDA VMM Multicast team holding physical VMM memory on every participating device,
/// local VAs, bound multicast object, and per-device multicast VAs (`multimem.*` target addresses).
#[derive(Debug)]
pub struct MulticastGroupHandle {
    pub mc_handle: u64,
    pub requested_size: usize,
    pub aligned_size: usize,
    pub granularity: usize,
    pub bindings: Vec<MulticastDeviceBinding>,
    closed: bool,
}

impl MulticastGroupHandle {
    /// Provision a full multicast team across `devices` with at least `size` bytes per device.
    ///
    /// Follows CUDA's strict ordering invariant:
    /// 1. Query combined multicast + per-device VMM granularity and round `size` up.
    /// 2. `cuMulticastCreate` -> `cuMulticastAddDevice` for ALL devices before any bind/map.
    /// 3. For each device: `cuMemCreate` + local `cuMemMap`/`cuMemSetAccess`, `cuMulticastBindMem`,
    ///    and multicast VA `cuMemAddressReserve`/`cuMemMap`/`cuMemSetAccess`.
    pub fn create(devices: &[i32], size: usize, handle_types: u64) -> Res<Self> {
        if devices.is_empty() {
            return Err(CuError::invalid_value("MulticastGroup::create(empty devices)"));
        }
        for (i, &d) in devices.iter().enumerate() {
            if d < 0 {
                return Err(CuError::invalid_value("MulticastGroup::create(negative device)"));
            }
            if devices[..i].contains(&d) {
                return Err(CuError::invalid_value("MulticastGroup::create(duplicate device)"));
            }
        }
        let handle_types_u32 = u32::try_from(handle_types)
            .map_err(|_| CuError::invalid_value("MulticastGroup::create(handle_types exceeds u32)"))?;
        let num_devices = u32::try_from(devices.len())
            .map_err(|_| CuError::invalid_value("MulticastGroup::create(too many devices)"))?;
        if !multicast_symbols_available() {
            return Err(CuError::new(
                cu::CUDA_ERROR_NOT_SUPPORTED,
                "CUDA_ERROR_NOT_SUPPORTED",
                "cuMulticastCreate",
            ));
        }

        let mc_gran = multicast_granularity(num_devices, size.max(1), handle_types, true)
            .or_else(|_| multicast_granularity(num_devices, size.max(1), handle_types, false))?;
        let mut gran = mc_gran;
        for &d in devices {
            let vmm_g = vmm_granularity_for_device(d, true, handle_types_u32)
                .or_else(|_| vmm_granularity_for_device(d, false, handle_types_u32))?;
            gran = lcm_usize(gran, vmm_g)?;
        }
        let aligned_size = align_up(size.max(1), gran)?;
        let mc_handle = multicast_create_raw(num_devices, aligned_size, handle_types)?;

        let mut group = Self {
            mc_handle,
            requested_size: size,
            aligned_size,
            granularity: gran,
            bindings: Vec::with_capacity(devices.len()),
            closed: false,
        };

        // Step 1: Add EVERY participating device before any bind or map call.
        for &d in devices {
            if let Err(e) = multicast_add_device(group.mc_handle, d) {
                group.cleanup();
                return Err(e);
            }
        }

        // Step 2: Allocate local VMM backing memory, bind to multicast handle, and map multicast VA on each device.
        // Record each partial binding immediately so `group.cleanup()` handles every error path in strict 4-phase order.
        for &d in devices {
            let (mem_handle, local_va) = match vmm_alloc_for_multicast(d, aligned_size, gran, handle_types_u32) {
                Ok(v) => v,
                Err(e) => {
                    group.cleanup();
                    return Err(e);
                }
            };
            group.bindings.push(MulticastDeviceBinding {
                device: d,
                mem_handle,
                local_va,
                mc_va: 0,
                bound: false,
            });
            if let Err(e) = multicast_bind_mem(group.mc_handle, 0, mem_handle, 0, aligned_size) {
                group.cleanup();
                return Err(e);
            }
            if let Some(last) = group.bindings.last_mut() {
                last.bound = true;
            }
            let mc_va = match vmm_map_handle_on_device(group.mc_handle, d, aligned_size, gran) {
                Ok(va) => va,
                Err(e) => {
                    group.cleanup();
                    return Err(e);
                }
            };
            if let Some(last) = group.bindings.last_mut() {
                last.mc_va = mc_va;
            }
        }

        Ok(group)
    }

    /// Tear down all multicast mappings, unbind physical memory, and release VMM/multicast handles (idempotent).
    ///
    /// Strict 4-phase CUDA VMM multicast teardown:
    ///   (a) Unmap + free all `mc_va` on all devices (under `CtxGuard`).
    ///   (b) `cuMulticastUnbind` all bound devices from `mc_handle`.
    ///   (c) Unmap + free all `local_va` and `cuMemRelease(mem_handle)` on all devices.
    ///   (d) `cuMemRelease(mc_handle)`.
    pub fn cleanup(&mut self) {
        if self.closed {
            return;
        }
        self.closed = true;
        let size = self.aligned_size;
        let mc_h = self.mc_handle;
        let bindings = std::mem::take(&mut self.bindings);

        // Phase (a): unmap + free all multicast VAs before unbinding any device.
        for b in &bindings {
            if b.mc_va != 0 {
                let _guard = CtxGuard::push_device(b.device);
                let _ = unsafe { cu::cuMemUnmap(b.mc_va, size) };
                let _ = unsafe { cu::cuMemAddressFree(b.mc_va, size) };
            }
        }

        // Phase (b): unbind all bound physical allocations from the multicast handle.
        if mc_h != 0 {
            for b in &bindings {
                if b.bound {
                    let _guard = CtxGuard::push_device(b.device);
                    let _ = multicast_unbind(mc_h, b.device, 0, size);
                }
            }
        }

        // Phase (c): unmap + free all local VAs and release physical VMM handles.
        for b in &bindings {
            if b.local_va != 0 || b.mem_handle != 0 {
                let _guard = CtxGuard::push_device(b.device);
                if b.local_va != 0 {
                    let _ = unsafe { cu::cuMemUnmap(b.local_va, size) };
                    let _ = unsafe { cu::cuMemAddressFree(b.local_va, size) };
                }
                if b.mem_handle != 0 {
                    let _ = unsafe { cu::cuMemRelease(b.mem_handle) };
                }
            }
        }

        // Phase (d): release the multicast object handle last.
        if mc_h != 0 {
            let _ = unsafe { cu::cuMemRelease(mc_h) };
            self.mc_handle = 0;
        }
    }
}

impl Drop for MulticastGroupHandle {
    fn drop(&mut self) {
        self.cleanup();
    }
}

/// RAII single-rank handle for cross-process POSIX-FD CUDA VMM Multicast.
///
/// Lifecycle across `world_size` processes:
/// 1. Root rank calls [`MulticastRankHandle::create_root`] (creates shareable multicast object,
///    adds root device, exports POSIX FD).
/// 2. Peer ranks receive the FD over a Unix socket (`SCM_RIGHTS`) and call
///    [`MulticastRankHandle::import_peer`] (imports multicast object, adds peer device).
/// 3. Host barrier ensures ALL `world_size` devices have been added to `mc_handle`.
/// 4. Every rank calls [`MulticastRankHandle::bind_and_map`] (allocates shareable local VMM
///    backing memory, maps `local_va`, binds to `mc_handle`, and maps `mc_va`).
/// 5. Teardown via [`MulticastRankHandle::cleanup`] (idempotent strict 4-phase VMM unmap/unbind/release
///    + closing any owned exported POSIX FD).
#[derive(Debug)]
pub struct MulticastRankHandle {
    pub device: i32,
    pub world_size: u32,
    pub requested_size: usize,
    pub aligned_size: usize,
    pub granularity: usize,
    pub mc_handle: u64,
    pub mem_handle: u64,
    pub local_va: u64,
    pub mc_va: u64,
    pub bound: bool,
    exported_fd: Option<c_int>,
    closed: bool,
}

impl MulticastRankHandle {
    /// Root rank: create a POSIX-FD shareable multicast object, add `device`, and export its POSIX FD.
    pub fn create_root(world_size: u32, nbytes: usize, device: i32) -> Res<Self> {
        if world_size == 0 {
            return Err(CuError::invalid_value("MulticastRank::create_root(world_size == 0)"));
        }
        if nbytes == 0 {
            return Err(CuError::invalid_value("MulticastRank::create_root(nbytes == 0)"));
        }
        if device < 0 {
            return Err(CuError::invalid_value("MulticastRank::create_root(negative device)"));
        }
        if !multicast_ipc_symbols_available() {
            return Err(CuError::new(
                cu::CUDA_ERROR_NOT_SUPPORTED,
                "CUDA_ERROR_NOT_SUPPORTED",
                "cuMulticastCreate / cuMemExportToShareableHandle",
            ));
        }

        let ht_u64 = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
        let ht_u32 = ht_u64 as u32;
        let mc_gran = multicast_granularity(world_size, nbytes, ht_u64, true)
            .or_else(|_| multicast_granularity(world_size, nbytes, ht_u64, false))?;
        let vmm_gran = vmm_granularity_for_device(device, true, ht_u32)
            .or_else(|_| vmm_granularity_for_device(device, false, ht_u32))?;
        let gran = lcm_usize(mc_gran, vmm_gran)?;
        let aligned_size = align_up(nbytes, gran)?;

        let mc_handle = multicast_create_raw(world_size, aligned_size, ht_u64)?;
        if let Err(e) = multicast_add_device(mc_handle, device) {
            let _ = unsafe { cu::cuMemRelease(mc_handle) };
            return Err(e);
        }
        let exported_fd = match mem_export_posix_fd(mc_handle) {
            Ok(fd) => fd,
            Err(e) => {
                let _ = unsafe { cu::cuMemRelease(mc_handle) };
                return Err(e);
            }
        };

        Ok(Self {
            device,
            world_size,
            requested_size: nbytes,
            aligned_size,
            granularity: gran,
            mc_handle,
            mem_handle: 0,
            local_va: 0,
            mc_va: 0,
            bound: false,
            exported_fd: Some(exported_fd),
            closed: false,
        })
    }

    /// Peer rank: import `mc_handle` from POSIX `fd` and add `device` to the multicast team.
    ///
    /// Does NOT close `fd` (`cuMemImportFromShareableHandle` leaves FD ownership with the caller).
    pub fn import_peer(fd: c_int, world_size: u32, aligned_size: usize, granularity: usize, device: i32) -> Res<Self> {
        if fd < 0 {
            return Err(CuError::invalid_value("MulticastRank::import_peer(negative fd)"));
        }
        if world_size == 0 {
            return Err(CuError::invalid_value("MulticastRank::import_peer(world_size == 0)"));
        }
        if aligned_size == 0 || granularity == 0 || aligned_size % granularity != 0 {
            return Err(CuError::invalid_value(
                "MulticastRank::import_peer(aligned_size must be a positive multiple of granularity)",
            ));
        }
        if device < 0 {
            return Err(CuError::invalid_value("MulticastRank::import_peer(negative device)"));
        }
        if !multicast_ipc_symbols_available() {
            return Err(CuError::new(
                cu::CUDA_ERROR_NOT_SUPPORTED,
                "CUDA_ERROR_NOT_SUPPORTED",
                "cuMemImportFromShareableHandle",
            ));
        }
        ensure_init()?;
        let mc_handle = mem_import_posix_fd(fd)?;
        if let Err(e) = multicast_add_device(mc_handle, device) {
            let _ = unsafe { cu::cuMemRelease(mc_handle) };
            return Err(e);
        }
        Ok(Self {
            device,
            world_size,
            requested_size: aligned_size,
            aligned_size,
            granularity,
            mc_handle,
            mem_handle: 0,
            local_va: 0,
            mc_va: 0,
            bound: false,
            exported_fd: None,
            closed: false,
        })
    }

    /// Return a freshly duplicated caller-owned POSIX FD representing this rank's `mc_handle`.
    ///
    /// Caller owns the returned FD and must close it (`os.close(fd)`); this handle's internal FD
    /// (if created by `create_root`) remains owned by `MulticastRankHandle` and is closed on drop.
    pub fn export_fd(&self) -> Res<c_int> {
        if self.closed || self.mc_handle == 0 {
            return Err(CuError::invalid_value("MulticastRank::export_fd(closed)"));
        }
        if let Some(fd) = self.exported_fd {
            // SAFETY: `fd` is a valid open descriptor owned by `self` until `cleanup()`.
            let dup_fd = unsafe { libc::fcntl(fd, libc::F_DUPFD_CLOEXEC, 0) };
            if dup_fd < 0 {
                return Err(CuError::invalid_value(
                    "MulticastRank::export_fd(fcntl F_DUPFD_CLOEXEC failed)",
                ));
            }
            Ok(dup_fd)
        } else {
            mem_export_posix_fd(self.mc_handle)
        }
    }

    /// Allocate shareable local VMM memory on `self.device`, map `local_va`, bind into `mc_handle`,
    /// and map `mc_va`. Must be called after ALL `world_size` ranks have completed `create_root`/`import_peer`.
    pub fn bind_and_map(&mut self) -> Res<()> {
        if self.closed || self.mc_handle == 0 {
            return Err(CuError::invalid_value("MulticastRank::bind_and_map(closed)"));
        }
        if self.bound {
            return Ok(());
        }
        // Per CUDA Driver API (`cuda.h`), externally shareable / imported multicast objects can only
        // bind externally shareable VMM allocations (`CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR`).
        let ht_u32 = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR as u32;
        let (mem_handle, local_va) = vmm_alloc_for_multicast(self.device, self.aligned_size, self.granularity, ht_u32)?;
        if let Err(e) = multicast_bind_mem(self.mc_handle, 0, mem_handle, 0, self.aligned_size) {
            let _guard = CtxGuard::push_device(self.device);
            let _ = unsafe { cu::cuMemUnmap(local_va, self.aligned_size) };
            let _ = unsafe { cu::cuMemAddressFree(local_va, self.aligned_size) };
            let _ = unsafe { cu::cuMemRelease(mem_handle) };
            return Err(e);
        }
        let mc_va = match vmm_map_handle_on_device(self.mc_handle, self.device, self.aligned_size, self.granularity) {
            Ok(va) => va,
            Err(e) => {
                let _guard = CtxGuard::push_device(self.device);
                let _ = multicast_unbind(self.mc_handle, self.device, 0, self.aligned_size);
                let _ = unsafe { cu::cuMemUnmap(local_va, self.aligned_size) };
                let _ = unsafe { cu::cuMemAddressFree(local_va, self.aligned_size) };
                let _ = unsafe { cu::cuMemRelease(mem_handle) };
                return Err(e);
            }
        };
        self.mem_handle = mem_handle;
        self.local_va = local_va;
        self.mc_va = mc_va;
        self.bound = true;
        Ok(())
    }

    /// Strict 4-phase CUDA VMM multicast teardown + closing any owned exported POSIX FD (idempotent).
    pub fn cleanup(&mut self) {
        if self.closed {
            return;
        }
        self.closed = true;
        let dev = self.device;
        let size = self.aligned_size;
        let mc_va = std::mem::replace(&mut self.mc_va, 0);
        let local_va = std::mem::replace(&mut self.local_va, 0);
        let mem_handle = std::mem::replace(&mut self.mem_handle, 0);
        let mc_h = std::mem::replace(&mut self.mc_handle, 0);
        let was_bound = std::mem::replace(&mut self.bound, false);
        let fd = self.exported_fd.take();

        // Phase (a): unmap + free multicast VA.
        if mc_va != 0 {
            let _guard = CtxGuard::push_device(dev);
            let _ = unsafe { cu::cuMemUnmap(mc_va, size) };
            let _ = unsafe { cu::cuMemAddressFree(mc_va, size) };
        }
        // Phase (b): unbind local VMM memory from multicast object.
        if mc_h != 0 && was_bound {
            let _guard = CtxGuard::push_device(dev);
            let _ = multicast_unbind(mc_h, dev, 0, size);
        }
        // Phase (c): unmap + free local VA and release physical VMM handle.
        if local_va != 0 || mem_handle != 0 {
            let _guard = CtxGuard::push_device(dev);
            if local_va != 0 {
                let _ = unsafe { cu::cuMemUnmap(local_va, size) };
                let _ = unsafe { cu::cuMemAddressFree(local_va, size) };
            }
            if mem_handle != 0 {
                let _ = unsafe { cu::cuMemRelease(mem_handle) };
            }
        }
        // Phase (d): release multicast object handle last.
        if mc_h != 0 {
            let _ = unsafe { cu::cuMemRelease(mc_h) };
        }
        // Phase (e): close owned exported POSIX FD (never double-closed due to `take()`).
        if let Some(raw_fd) = fd {
            // SAFETY: `raw_fd` was returned by `cuMemExportToShareableHandle` and exclusively owned here.
            unsafe {
                libc::close(raw_fd);
            }
        }
    }
}

impl Drop for MulticastRankHandle {
    fn drop(&mut self) {
        self.cleanup();
    }
}

// ------------------------------------------------------------------------------------------- Multi-device helpers

pub fn stream_create_on_device(dev: i32, priority: i32) -> Res<Stream> {
    let _guard = CtxGuard::push_device(dev)?;
    let mut s: cu::CUstream = std::ptr::null_mut();
    check(
        unsafe { cu::cuStreamCreateWithPriority(&mut s, cu::CU_STREAM_NON_BLOCKING, priority) },
        "cuStreamCreateWithPriority",
    )?;
    Ok(s as u64)
}

pub fn stream_destroy_on_device(dev: i32, stream: Stream) -> Res<()> {
    if stream == 0 {
        return Ok(());
    }
    let _guard = CtxGuard::push_device(dev)?;
    check(
        unsafe { cu::cuStreamDestroy_v2(stream as cu::CUstream) },
        "cuStreamDestroy_v2",
    )
}

pub fn stream_synchronize_on_device(dev: i32, stream: Stream) -> Res<()> {
    let _guard = CtxGuard::push_device(dev)?;
    check(
        unsafe { cu::cuStreamSynchronize(stream as cu::CUstream) },
        "cuStreamSynchronize",
    )
}

pub fn device_synchronize_on(dev: i32) -> Res<()> {
    let _guard = CtxGuard::push_device(dev)?;
    check(unsafe { cu::cuCtxSynchronize() }, "cuCtxSynchronize")
}

pub fn module_load_on_device(dev: i32, image: &[u8]) -> Res<u64> {
    if image.is_empty() {
        return Err(CuError::invalid_value("cuModuleLoadData(empty image)"));
    }
    let _guard = CtxGuard::push_device(dev)?;
    let mut m: cu::CUmodule = std::ptr::null_mut();
    check(
        unsafe { cu::cuModuleLoadData(&mut m, image.as_ptr() as *const c_void) },
        "cuModuleLoadData",
    )?;
    Ok(m as u64)
}

pub fn module_unload_on_device(dev: i32, module: u64) -> Res<()> {
    if module == 0 {
        return Ok(());
    }
    let _guard = CtxGuard::push_device(dev)?;
    check(unsafe { cu::cuModuleUnload(module as cu::CUmodule) }, "cuModuleUnload")
}

pub fn module_get_function_on_device(dev: i32, module: u64, name: &CStr) -> Res<u64> {
    if module == 0 {
        return Err(CuError::invalid_value("cuModuleGetFunction(null module)"));
    }
    let _guard = CtxGuard::push_device(dev)?;
    let mut f: cu::CUfunction = std::ptr::null_mut();
    check(
        unsafe { cu::cuModuleGetFunction(&mut f, module as cu::CUmodule, name.as_ptr()) },
        "cuModuleGetFunction",
    )?;
    Ok(f as u64)
}

/// Default per-block dynamic shared memory ceiling before opt-in (`48 KiB`).
const DEFAULT_MAX_DYNAMIC_SMEM_BYTES: u32 = 48 * 1024;

/// Pure validator for dynamic shared-memory opt-in requests (`> 48 KiB`).
fn validate_dynamic_smem_optin(smem: u32, max_optin: i32) -> Res<i32> {
    if smem <= DEFAULT_MAX_DYNAMIC_SMEM_BYTES {
        return Ok(0);
    }
    let smem_i32 = i32::try_from(smem)
        .map_err(|_| CuError::invalid_value("sharedMemBytes exceeds i32::MAX for cuFuncSetAttribute"))?;
    if max_optin <= 0 || smem_i32 > max_optin {
        return Err(CuError::invalid_value(
            "sharedMemBytes exceeds CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN",
        ));
    }
    Ok(smem_i32)
}

fn configure_dynamic_smem_on_device(dev: i32, func: cu::CUfunction, smem: u32) -> Res<()> {
    if smem <= DEFAULT_MAX_DYNAMIC_SMEM_BYTES {
        return Ok(());
    }
    let max_optin = device_attribute_for(dev, cu::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN)?;
    let smem_i32 = validate_dynamic_smem_optin(smem, max_optin)?;
    check(
        unsafe { cu::cuFuncSetAttribute(func, cu::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem_i32) },
        "cuFuncSetAttribute(MAX_DYNAMIC_SHARED_SIZE_BYTES)",
    )
}

/// Launch a kernel on `dev` with a pre-packed parameter buffer (`CU_LAUNCH_PARAM_BUFFER_POINTER`).
pub fn launch_on_device_packed(
    dev: i32,
    func: u64,
    grid: [u32; 3],
    block: [u32; 3],
    smem: u32,
    stream: Stream,
    packed_args: &[u8],
) -> Res<()> {
    if func == 0 {
        return Err(CuError::invalid_value("cuLaunchKernel(null func)"));
    }
    let _guard = CtxGuard::push_device(dev)?;
    configure_dynamic_smem_on_device(dev, func as cu::CUfunction, smem)?;
    let mut size: usize = packed_args.len();
    let mut extra: [*mut c_void; 5] = [
        cu::CU_LAUNCH_PARAM_BUFFER_POINTER,
        packed_args.as_ptr() as *mut c_void,
        cu::CU_LAUNCH_PARAM_BUFFER_SIZE,
        &mut size as *mut usize as *mut c_void,
        cu::CU_LAUNCH_PARAM_END,
    ];
    let extra_ptr = if packed_args.is_empty() {
        std::ptr::null_mut()
    } else {
        extra.as_mut_ptr()
    };
    check(
        unsafe {
            cu::cuLaunchKernel(
                func as cu::CUfunction,
                grid[0],
                grid[1],
                grid[2],
                block[0],
                block[1],
                block[2],
                smem,
                stream as cu::CUstream,
                std::ptr::null_mut(),
                extra_ptr,
            )
        },
        "cuLaunchKernel",
    )
}

/// Launch a kernel on `dev` with per-parameter byte buffers (`kernelParams`).
pub fn launch_on_device_params(
    dev: i32,
    func: u64,
    grid: [u32; 3],
    block: [u32; 3],
    smem: u32,
    stream: Stream,
    params: &[Vec<u8>],
) -> Res<()> {
    if func == 0 {
        return Err(CuError::invalid_value("cuLaunchKernel(null func)"));
    }
    let _guard = CtxGuard::push_device(dev)?;
    configure_dynamic_smem_on_device(dev, func as cu::CUfunction, smem)?;
    let mut ptrs: Vec<*mut c_void> = params.iter().map(|b| b.as_ptr() as *mut c_void).collect();
    let kp = if ptrs.is_empty() {
        std::ptr::null_mut()
    } else {
        ptrs.as_mut_ptr()
    };
    check(
        unsafe {
            cu::cuLaunchKernel(
                func as cu::CUfunction,
                grid[0],
                grid[1],
                grid[2],
                block[0],
                block[1],
                block[2],
                smem,
                stream as cu::CUstream,
                kp,
                std::ptr::null_mut(),
            )
        },
        "cuLaunchKernel",
    )
}

pub fn alloc_on_device(dev: i32, nbytes: usize) -> Res<u64> {
    let _guard = CtxGuard::push_device(dev)?;
    let f = mc_api().cuMemAlloc_v2.ok_or_else(|| {
        CuError::new(
            cu::CUDA_ERROR_NOT_SUPPORTED,
            "CUDA_ERROR_NOT_SUPPORTED",
            "cuMemAlloc_v2",
        )
    })?;
    let mut ptr: cu::CUdeviceptr = 0;
    check(unsafe { f(&mut ptr, nbytes.max(1)) }, "cuMemAlloc_v2")?;
    Ok(ptr)
}

pub fn free_on_device(dev: i32, ptr: u64) -> Res<()> {
    if ptr == 0 {
        return Ok(());
    }
    let _guard = CtxGuard::push_device(dev)?;
    let f = mc_api()
        .cuMemFree_v2
        .ok_or_else(|| CuError::new(cu::CUDA_ERROR_NOT_SUPPORTED, "CUDA_ERROR_NOT_SUPPORTED", "cuMemFree_v2"))?;
    check(unsafe { f(ptr) }, "cuMemFree_v2")
}

pub fn memcpy_on_device(dev: i32, dst: u64, src: u64, nbytes: usize, stream: Stream) -> Res<()> {
    if nbytes == 0 {
        return Ok(());
    }
    let _guard = CtxGuard::push_device(dev)?;
    check(
        unsafe { cu::cuMemcpyAsync(dst, src, nbytes, stream as cu::CUstream) },
        "cuMemcpyAsync",
    )
}

pub fn memcpy_htod_on_device(dev: i32, dst_dev: u64, data: &[u8]) -> Res<()> {
    if data.is_empty() {
        return Ok(());
    }
    let _guard = CtxGuard::push_device(dev)?;
    if let Some(f) = mc_api().cuMemcpyHtoD_v2 {
        check(
            unsafe { f(dst_dev, data.as_ptr() as *const c_void, data.len()) },
            "cuMemcpyHtoD_v2",
        )
    } else {
        check(
            unsafe { cu::cuMemcpyAsync(dst_dev, data.as_ptr() as u64, data.len(), std::ptr::null_mut()) },
            "cuMemcpyAsync",
        )?;
        check(unsafe { cu::cuCtxSynchronize() }, "cuCtxSynchronize")
    }
}

pub fn memcpy_dtoh_on_device(dev: i32, src_dev: u64, nbytes: usize) -> Res<Vec<u8>> {
    if nbytes == 0 {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    out.try_reserve_exact(nbytes)
        .map_err(|_| CuError::out_of_memory("memcpy_dtoh_on_device"))?;
    let _guard = CtxGuard::push_device(dev)?;
    out.resize(nbytes, 0u8);
    if let Some(f) = mc_api().cuMemcpyDtoH_v2 {
        check(
            unsafe { f(out.as_mut_ptr() as *mut c_void, src_dev, nbytes) },
            "cuMemcpyDtoH_v2",
        )?;
    } else {
        check(
            unsafe { cu::cuMemcpyAsync(out.as_mut_ptr() as u64, src_dev, nbytes, std::ptr::null_mut()) },
            "cuMemcpyAsync",
        )?;
        check(unsafe { cu::cuCtxSynchronize() }, "cuCtxSynchronize")?;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{align_of, offset_of, size_of};

    #[test]
    fn multicast_object_prop_abi_layout() {
        // Exact sizes & offsets verified via gcc against /usr/local/cuda/include/cuda.h (CUDA 13.5)
        assert_eq!(size_of::<CUmulticastObjectProp>(), 32);
        assert_eq!(align_of::<CUmulticastObjectProp>(), 8);
        assert_eq!(offset_of!(CUmulticastObjectProp, numDevices), 0);
        assert_eq!(offset_of!(CUmulticastObjectProp, size), 8);
        assert_eq!(offset_of!(CUmulticastObjectProp, handleTypes), 16);
        assert_eq!(offset_of!(CUmulticastObjectProp, flags), 24);
    }

    #[test]
    fn multicast_constants_match_cuda_headers() {
        assert_eq!(CU_DEVICE_ATTRIBUTE_UNIFIED_ADDRESSING, 41);
        assert_eq!(CU_DEVICE_ATTRIBUTE_MULTICAST_SUPPORTED, 132);
        assert_eq!(CU_MULTICAST_GRANULARITY_MINIMUM, 0);
        assert_eq!(CU_MULTICAST_GRANULARITY_RECOMMENDED, 1);
        assert_eq!(CU_MEM_ALLOC_GRANULARITY_RECOMMENDED, 1);
        assert_eq!(CU_MEM_HANDLE_TYPE_NONE, 0);
        assert_eq!(CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 1);
        assert_eq!(CU_MEM_HANDLE_TYPE_FABRIC, 8);
        assert_eq!(CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED, 704);
    }

    #[test]
    fn align_up_and_lcm_helpers() {
        assert_eq!(align_up(0, 2 << 20).unwrap(), 0);
        assert_eq!(align_up(1, 2 << 20).unwrap(), 2 << 20);
        assert_eq!(align_up(2 << 20, 2 << 20).unwrap(), 2 << 20);
        assert_eq!(align_up((2 << 20) + 1, 2 << 20).unwrap(), 4 << 20);
        assert!(align_up(16, 0).is_err());
        assert!(align_up(usize::MAX, 16).is_err());

        assert_eq!(lcm_usize(2 << 20, 2 << 20).unwrap(), 2 << 20);
        assert_eq!(lcm_usize(2 << 20, 512 << 20).unwrap(), 512 << 20);
        assert_eq!(lcm_usize(6, 8).unwrap(), 24);
        assert!(lcm_usize(0, 8).is_err());
    }

    #[test]
    fn multicast_create_rejects_invalid_device_lists() {
        assert!(MulticastGroupHandle::create(&[], 4096, 0).is_err());
        assert!(MulticastGroupHandle::create(&[-1], 4096, 0).is_err());
        assert!(MulticastGroupHandle::create(&[0, 0], 4096, 0).is_err());
        // Reject handle_types > u32::MAX without silent truncation (P1-3).
        let e = MulticastGroupHandle::create(&[0], 4096, (u32::MAX as u64) + 1).unwrap_err();
        assert_eq!(e.code, cu::CUDA_ERROR_INVALID_VALUE);
    }

    #[test]
    fn null_handles_dynamic_smem_and_dtoh_oom_guards() {
        assert_eq!(
            module_get_function_on_device(0, 0, c"k").unwrap_err().code,
            cu::CUDA_ERROR_INVALID_VALUE
        );
        assert_eq!(
            launch_on_device_packed(0, 0, [1, 1, 1], [1, 1, 1], 0, 0, &[])
                .unwrap_err()
                .code,
            cu::CUDA_ERROR_INVALID_VALUE
        );
        assert_eq!(
            launch_on_device_params(0, 0, [1, 1, 1], [1, 1, 1], 0, 0, &[])
                .unwrap_err()
                .code,
            cu::CUDA_ERROR_INVALID_VALUE
        );
        assert_eq!(
            module_load_on_device(0, &[]).unwrap_err().code,
            cu::CUDA_ERROR_INVALID_VALUE
        );
        // Oversized DtoH returns OutOfMemory cleanly via try_reserve_exact instead of aborting.
        assert_eq!(
            memcpy_dtoh_on_device(0, 0x1000, usize::MAX).unwrap_err().code,
            cu::CUDA_ERROR_OUT_OF_MEMORY
        );

        // Dynamic shared memory opt-in validation (> 48 KiB, P0-6).
        assert_eq!(cu::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 8);
        assert_eq!(validate_dynamic_smem_optin(48 * 1024, 227 * 1024).unwrap(), 0);
        assert_eq!(validate_dynamic_smem_optin(96 * 1024, 227 * 1024).unwrap(), 96 * 1024);
        assert_eq!(
            validate_dynamic_smem_optin(256 * 1024, 227 * 1024).unwrap_err().code,
            cu::CUDA_ERROR_INVALID_VALUE
        );
        assert_eq!(
            validate_dynamic_smem_optin(u32::MAX, 227 * 1024).unwrap_err().code,
            cu::CUDA_ERROR_INVALID_VALUE
        );
    }

    #[test]
    fn multicast_rank_abi_and_validation() {
        assert_eq!(size_of::<CUmemAllocationHandleTypeAbiCheck>(), 4);
        assert_eq!(CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 1);

        assert_eq!(
            MulticastRankHandle::create_root(0, 4096, 0).unwrap_err().code,
            cu::CUDA_ERROR_INVALID_VALUE
        );
        assert_eq!(
            MulticastRankHandle::create_root(2, 0, 0).unwrap_err().code,
            cu::CUDA_ERROR_INVALID_VALUE
        );
        assert_eq!(
            MulticastRankHandle::create_root(2, 4096, -1).unwrap_err().code,
            cu::CUDA_ERROR_INVALID_VALUE
        );
        assert_eq!(
            MulticastRankHandle::import_peer(-1, 2, 2 << 20, 2 << 20, 0)
                .unwrap_err()
                .code,
            cu::CUDA_ERROR_INVALID_VALUE
        );
        assert_eq!(
            MulticastRankHandle::import_peer(3, 0, 2 << 20, 2 << 20, 0)
                .unwrap_err()
                .code,
            cu::CUDA_ERROR_INVALID_VALUE
        );
        assert_eq!(
            MulticastRankHandle::import_peer(3, 2, (2 << 20) + 1, 2 << 20, 0)
                .unwrap_err()
                .code,
            cu::CUDA_ERROR_INVALID_VALUE
        );
        assert_eq!(
            MulticastRankHandle::import_peer(3, 2, 2 << 20, 0, 0).unwrap_err().code,
            cu::CUDA_ERROR_INVALID_VALUE
        );
        assert_eq!(
            MulticastRankHandle::import_peer(3, 2, 2 << 20, 2 << 20, -1)
                .unwrap_err()
                .code,
            cu::CUDA_ERROR_INVALID_VALUE
        );
        assert_eq!(mem_import_posix_fd(-1).unwrap_err().code, cu::CUDA_ERROR_INVALID_VALUE);
    }

    type CUmemAllocationHandleTypeAbiCheck = c_uint;
}
