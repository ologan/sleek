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
    pub type CUkernel = *mut c_void;
    pub type CUmemoryPool = *mut c_void;
    pub type CUgraphConditionalHandle = u64;
    pub type CUgraphDeviceNode = *mut c_void;
    pub type CUmemGenericAllocationHandle = u64;
    pub type CUdevice_attribute = c_int;
    pub type CUmemPool_attribute = c_int;
    pub type CUpointer_attribute = c_int;
    pub type CUstreamCaptureMode = c_uint;
    pub type CUstreamCaptureStatus = c_uint;
    pub type CUmemorytype = c_uint;
    pub type CUgraphNodeType = c_uint;
    pub type CUgraphConditionalNodeType = c_uint;

    pub const CUDA_SUCCESS: CUresult = 0;
    pub const CUDA_ERROR_INVALID_VALUE: CUresult = 1;
    pub const CUDA_ERROR_OUT_OF_MEMORY: CUresult = 2;
    pub const CUDA_ERROR_NOT_INITIALIZED: CUresult = 3;
    pub const CUDA_ERROR_NOT_READY: CUresult = 600;
    pub const CUDA_ERROR_NOT_SUPPORTED: CUresult = 801;
    pub const CU_EVENT_DEFAULT: c_uint = 0x0;
    pub const CU_EVENT_DISABLE_TIMING: c_uint = 0x2;
    pub const CU_STREAM_NON_BLOCKING: c_uint = 0x1;
    pub const CU_MEMHOSTALLOC_PORTABLE: c_uint = 0x1;
    pub const CU_MEMORYTYPE_HOST: CUmemorytype = 0x1;
    pub const CU_MEMORYTYPE_DEVICE: CUmemorytype = 0x2;
    pub const CU_MEMORYTYPE_UNIFIED: CUmemorytype = 0x4;
    pub const CU_POINTER_ATTRIBUTE_MEMORY_TYPE: CUpointer_attribute = 2;
    pub const CU_MEMPOOL_ATTR_RELEASE_THRESHOLD: CUmemPool_attribute = 4;
    pub const CU_LAUNCH_ATTRIBUTE_ACCESS_POLICY_WINDOW: c_uint = 1;
    pub const CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION: c_uint = 4;
    pub const CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION: c_uint = 6;
    pub const CU_LAUNCH_ATTRIBUTE_DEVICE_UPDATABLE_KERNEL_NODE: c_uint = 13;
    pub const CU_ACCESS_PROPERTY_NORMAL: c_uint = 0;
    pub const CU_ACCESS_PROPERTY_PERSISTING: c_uint = 2;
    pub const CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES: c_int = 8;
    pub const CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED: c_int = 12;

    // Graph node types (CUDA 13.5 `CUgraphNodeType_enum`)
    pub const CU_GRAPH_NODE_TYPE_KERNEL: CUgraphNodeType = 0;
    pub const CU_GRAPH_NODE_TYPE_MEMCPY: CUgraphNodeType = 1;
    pub const CU_GRAPH_NODE_TYPE_MEMSET: CUgraphNodeType = 2;
    pub const CU_GRAPH_NODE_TYPE_HOST: CUgraphNodeType = 3;
    pub const CU_GRAPH_NODE_TYPE_GRAPH: CUgraphNodeType = 4;
    pub const CU_GRAPH_NODE_TYPE_EMPTY: CUgraphNodeType = 5;
    pub const CU_GRAPH_NODE_TYPE_WAIT_EVENT: CUgraphNodeType = 6;
    pub const CU_GRAPH_NODE_TYPE_EVENT_RECORD: CUgraphNodeType = 7;
    pub const CU_GRAPH_NODE_TYPE_MEM_ALLOC: CUgraphNodeType = 10;
    pub const CU_GRAPH_NODE_TYPE_MEM_FREE: CUgraphNodeType = 11;
    pub const CU_GRAPH_NODE_TYPE_BATCH_MEM_OP: CUgraphNodeType = 12;
    pub const CU_GRAPH_NODE_TYPE_CONDITIONAL: CUgraphNodeType = 13;
    pub const CU_GRAPH_NODE_TYPE_MEMCPY_BATCH: CUgraphNodeType = 14;

    // Conditional node types & flags
    pub const CU_GRAPH_COND_TYPE_IF: CUgraphConditionalNodeType = 0;
    pub const CU_GRAPH_COND_TYPE_WHILE: CUgraphConditionalNodeType = 1;
    pub const CU_GRAPH_COND_TYPE_SWITCH: CUgraphConditionalNodeType = 2;
    pub const CU_GRAPH_COND_ASSIGN_DEFAULT: c_uint = 1;

    // Graph edge data / PDL constants
    pub const CU_GRAPH_KERNEL_NODE_PORT_DEFAULT: u8 = 0;
    pub const CU_GRAPH_KERNEL_NODE_PORT_PROGRAMMATIC: u8 = 1;
    pub const CU_GRAPH_DEPENDENCY_TYPE_DEFAULT: u8 = 0;
    pub const CU_GRAPH_DEPENDENCY_TYPE_PROGRAMMATIC: u8 = 1;

    // Graph instantiate flags
    pub const CUDA_GRAPH_INSTANTIATE_FLAG_UPLOAD: u64 = 2;
    pub const CUDA_GRAPH_INSTANTIATE_FLAG_DEVICE_LAUNCH: u64 = 4;

    // Memcpy batch attributes
    pub const CU_MEMCPY_SRC_ACCESS_ORDER_STREAM: c_uint = 1;
    pub const CU_MEM_LOCATION_TYPE_NONE: c_uint = 0;
    pub const CU_MEM_LOCATION_TYPE_DEVICE: c_uint = 1;

    // Launch extra param sentinels
    pub const CU_LAUNCH_PARAM_END: *mut c_void = std::ptr::null_mut();
    #[allow(clippy::manual_dangling_ptr)]
    pub const CU_LAUNCH_PARAM_BUFFER_POINTER: *mut c_void = 1usize as *mut c_void;
    pub const CU_LAUNCH_PARAM_BUFFER_SIZE: *mut c_void = 2usize as *mut c_void;

    // VMM constants
    pub const CU_MEM_ALLOCATION_TYPE_PINNED: c_uint = 1;
    pub const CU_MEM_ALLOC_GRANULARITY_MINIMUM: c_uint = 0;
    pub const CU_MEM_ACCESS_FLAGS_PROT_READWRITE: c_uint = 3;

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

    /// `deviceUpdatableKernelNode` variant of `CUlaunchAttributeValue` (CUDA 12.x/13.5).
    #[repr(C)]
    #[derive(Copy, Clone)]
    pub struct CUdeviceUpdatableKernelNode {
        pub deviceUpdatable: c_int,
        pub pad: c_int,
        pub devNode: CUgraphDeviceNode,
    }

    /// `CUstreamAttrValue` / `CUlaunchAttributeValue` / `CUkernelNodeAttrValue` (64-byte union, 8-byte aligned).
    #[repr(C)]
    #[derive(Copy, Clone)]
    pub union CUstreamAttrValue {
        pub pad: [u8; 64],
        pub accessPolicyWindow: CUaccessPolicyWindow,
        pub clusterDim: CUclusterDim,
        pub programmaticStreamSerializationAllowed: c_int,
        pub deviceUpdatableKernelNode: CUdeviceUpdatableKernelNode,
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

    /// `CUDA_KERNEL_NODE_PARAMS_v2` / `_v3` (72 B, CUDA 12+/13.5 ABI).
    #[repr(C)]
    #[derive(Copy, Clone)]
    pub struct CUDA_KERNEL_NODE_PARAMS_v2 {
        pub func: CUfunction,
        pub gridDimX: c_uint,
        pub gridDimY: c_uint,
        pub gridDimZ: c_uint,
        pub blockDimX: c_uint,
        pub blockDimY: c_uint,
        pub blockDimZ: c_uint,
        pub sharedMemBytes: c_uint,
        pub kernelParams: *mut *mut c_void,
        pub extra: *mut *mut c_void,
        pub kern: CUkernel,
        pub ctx: CUcontext,
    }

    /// `CUDA_MEMSET_NODE_PARAMS_v1` (40 B).
    #[repr(C)]
    #[derive(Copy, Clone)]
    pub struct CUDA_MEMSET_NODE_PARAMS_v1 {
        pub dst: CUdeviceptr,
        pub pitch: usize,
        pub value: c_uint,
        pub elementSize: c_uint,
        pub width: usize,
        pub height: usize,
    }

    /// `CUDA_MEMSET_NODE_PARAMS_v2` (48 B).
    #[repr(C)]
    #[derive(Copy, Clone)]
    pub struct CUDA_MEMSET_NODE_PARAMS_v2 {
        pub dst: CUdeviceptr,
        pub pitch: usize,
        pub value: c_uint,
        pub elementSize: c_uint,
        pub width: usize,
        pub height: usize,
        pub ctx: CUcontext,
    }

    /// `CUDA_MEMCPY3D` (200 B, `_v2` ABI).
    #[repr(C)]
    #[derive(Copy, Clone)]
    pub struct CUDA_MEMCPY3D {
        pub srcXInBytes: usize,
        pub srcY: usize,
        pub srcZ: usize,
        pub srcLOD: usize,
        pub srcMemoryType: CUmemorytype,
        pub srcHost: *const c_void,
        pub srcDevice: CUdeviceptr,
        pub srcArray: *mut c_void,
        pub reserved0: *mut c_void,
        pub srcPitch: usize,
        pub srcHeight: usize,
        pub dstXInBytes: usize,
        pub dstY: usize,
        pub dstZ: usize,
        pub dstLOD: usize,
        pub dstMemoryType: CUmemorytype,
        pub dstHost: *mut c_void,
        pub dstDevice: CUdeviceptr,
        pub dstArray: *mut c_void,
        pub reserved1: *mut c_void,
        pub dstPitch: usize,
        pub dstHeight: usize,
        pub WidthInBytes: usize,
        pub Height: usize,
        pub Depth: usize,
    }

    /// `CUDA_MEMCPY_NODE_PARAMS` (216 B).
    #[repr(C)]
    #[derive(Copy, Clone)]
    pub struct CUDA_MEMCPY_NODE_PARAMS {
        pub flags: c_int,
        pub reserved: c_int,
        pub copyCtx: CUcontext,
        pub copyParams: CUDA_MEMCPY3D,
    }

    /// `CUmemLocation` (8 B).
    #[repr(C)]
    #[derive(Copy, Clone)]
    pub struct CUmemLocation {
        pub loc_type: c_uint,
        pub id: c_int,
    }

    /// `CUmemcpyAttributes` (24 B, CUDA 12.8+/13.5).
    #[repr(C)]
    #[derive(Copy, Clone)]
    pub struct CUmemcpyAttributes {
        pub srcAccessOrder: c_uint,
        pub srcLocHint: CUmemLocation,
        pub dstLocHint: CUmemLocation,
        pub flags: c_uint,
    }

    /// `CUDA_MEMCPY_BATCH_NODE_PARAMS` (64 B, CUDA 13.5 `CU_GRAPH_NODE_TYPE_MEMCPY_BATCH = 14`).
    #[repr(C)]
    #[derive(Copy, Clone)]
    pub struct CUDA_MEMCPY_BATCH_NODE_PARAMS {
        pub count: usize,
        pub dsts: *mut CUdeviceptr,
        pub srcs: *mut CUdeviceptr,
        pub sizes: *mut usize,
        pub attrs: *mut CUmemcpyAttributes,
        pub attrsIdxs: *mut usize,
        pub numAttrs: usize,
        pub ctx: CUcontext,
    }

    /// `CUDA_CONDITIONAL_NODE_PARAMS` (32 B, CUDA 12.4+/13.5 `CU_GRAPH_NODE_TYPE_CONDITIONAL = 13`).
    #[repr(C)]
    #[derive(Copy, Clone)]
    pub struct CUDA_CONDITIONAL_NODE_PARAMS {
        pub handle: CUgraphConditionalHandle,
        pub cond_type: CUgraphConditionalNodeType,
        pub size: c_uint,
        pub phGraph_out: *mut CUgraph,
        pub ctx: CUcontext,
    }

    /// Union payload of `CUgraphNodeParams` (232 B = `long long reserved1[29]`, plus 8 B tail pad -> total 256 B).
    #[repr(C)]
    #[derive(Copy, Clone)]
    pub union CUgraphNodeParamsUnion {
        pub reserved1: [i64; 29],
        pub kernel: CUDA_KERNEL_NODE_PARAMS_v2,
        pub memcpy: CUDA_MEMCPY_NODE_PARAMS,
        pub memset: CUDA_MEMSET_NODE_PARAMS_v2,
        pub conditional: CUDA_CONDITIONAL_NODE_PARAMS,
        pub memcpyBatch: CUDA_MEMCPY_BATCH_NODE_PARAMS,
    }

    /// `CUgraphNodeParams` (256 B, align 8, CUDA 12.4+/13.5 unified node parameter struct).
    #[repr(C)]
    #[derive(Copy, Clone)]
    pub struct CUgraphNodeParams {
        pub node_type: CUgraphNodeType,
        pub reserved0: [c_int; 3],
        pub payload: CUgraphNodeParamsUnion,
        pub reserved2: i64,
    }

    /// `CUgraphEdgeData` (8 B, CUDA 12.3+/13.5 PDL & port edge metadata).
    #[repr(C)]
    #[derive(Copy, Clone, Default, Debug, PartialEq, Eq)]
    pub struct CUgraphEdgeData {
        pub from_port: u8,
        pub to_port: u8,
        pub edge_type: u8,
        pub reserved: [u8; 5],
    }

    /// `CUDA_GRAPH_INSTANTIATE_PARAMS` (32 B).
    #[repr(C)]
    #[derive(Copy, Clone)]
    pub struct CUDA_GRAPH_INSTANTIATE_PARAMS {
        pub flags: u64,
        pub hUploadStream: CUstream,
        pub hErrNode_out: CUgraphNode,
        pub result_out: c_uint,
        pub pad: c_uint,
    }

    /// `CUgraphExecUpdateResultInfo` (24 B).
    #[repr(C)]
    #[derive(Copy, Clone)]
    pub struct CUgraphExecUpdateResultInfo {
        pub result: c_uint,
        pub pad: c_uint,
        pub errorNode: CUgraphNode,
        pub errorFromNode: CUgraphNode,
    }

    /// `CUtensorMap` (128 B, 128-byte aligned opaque Hopper/Blackwell/Rubin TMA descriptor).
    #[repr(C, align(128))]
    #[derive(Copy, Clone)]
    pub struct CUtensorMap {
        pub opaque: [u64; 16],
    }

    /// `CUmemAllocationProp` (32 B, VMM).
    #[repr(C)]
    #[derive(Copy, Clone)]
    pub struct CUmemAllocationProp {
        pub alloc_type: c_uint,
        pub requestedHandleTypes: c_uint,
        pub location: CUmemLocation,
        pub win32HandleMetaData: *mut c_void,
        pub allocFlags: [u8; 8],
    }

    /// `CUmemAccessDesc` (12 B, VMM).
    #[repr(C)]
    #[derive(Copy, Clone)]
    pub struct CUmemAccessDesc {
        pub location: CUmemLocation,
        pub flags: c_uint,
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

    /// Declares required driver entry points (loaded via `dlopen("libcuda.so.1")`) and optional CUDA 12.x/13.5
    /// entry points (resolved gracefully as `Option<fn>` so older drivers never fail `import sleek._native`).
    macro_rules! entry_points {
        (
            required { $( $name:ident = $sym:literal ( $($arg:ident : $ty:ty),* ); )* }
            optional { $( $oname:ident = $osym:literal ( $($oarg:ident : $oty:ty),* ); )* }
        ) => {
            struct Api {
                $( $name: unsafe extern "C" fn($($ty),*) -> CUresult, )*
                $( $oname: Option<unsafe extern "C" fn($($oty),*) -> CUresult>, )*
            }

            fn load() -> Result<Api, String> {
                // SAFETY: dlopen/dlsym with NUL-terminated names; each symbol matches its CUDA driver API signature.
                unsafe {
                    let lib = libc::dlopen(c"libcuda.so.1".as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL);
                    if lib.is_null() {
                        let e = libc::dlerror();
                        let why = if e.is_null() { "unknown".into() } else { CStr::from_ptr(e).to_string_lossy().into_owned() };
                        return Err(format!("libcuda.so.1 could not be loaded: {why}"));
                    }
                    Ok(Api {
                        $( $name: {
                            let p = libc::dlsym(lib, concat!($sym, "\0").as_ptr() as *const c_char);
                            if p.is_null() {
                                return Err(concat!("libcuda.so.1 has no ", $sym, " (driver too old?)").into());
                            }
                            std::mem::transmute::<*mut c_void, unsafe extern "C" fn($($ty),*) -> CUresult>(p)
                        }, )*
                        $( $oname: {
                            let p = libc::dlsym(lib, concat!($osym, "\0").as_ptr() as *const c_char);
                            if p.is_null() {
                                None
                            } else {
                                Some(std::mem::transmute::<*mut c_void, unsafe extern "C" fn($($oty),*) -> CUresult>(p))
                            }
                        }, )*
                    })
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

            $(
                #[inline]
                pub unsafe fn $oname($($oarg: $oty),*) -> CUresult {
                    match api() {
                        Some(a) => match a.$oname {
                            Some(f) => unsafe { f($($oarg),*) },
                            None => CUDA_ERROR_NOT_SUPPORTED,
                        },
                        None => CUDA_ERROR_NOT_INITIALIZED,
                    }
                }
            )*

            pub fn has_symbol(name: &str) -> bool {
                let Some(a) = api() else { return false };
                match name {
                    $( stringify!($oname) => a.$oname.is_some(), )*
                    _ => false,
                }
            }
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
        required {
            cuGetErrorName = "cuGetErrorName" (r: CUresult, s: *mut *const c_char);
            cuDriverGetVersion = "cuDriverGetVersion" (v: *mut c_int);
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
            cuModuleUnload = "cuModuleUnload" (m: CUmodule);
            cuModuleGetFunction = "cuModuleGetFunction" (f: *mut CUfunction, m: CUmodule, name: *const c_char);
            cuFuncSetAttribute = "cuFuncSetAttribute" (f: CUfunction, a: c_int, v: c_int);
            cuLaunchKernel = "cuLaunchKernel" (
                f: CUfunction,
                gx: c_uint, gy: c_uint, gz: c_uint,
                bx: c_uint, by: c_uint, bz: c_uint,
                smem: c_uint, s: CUstream,
                kernel_params: *mut *mut c_void,
                extra: *mut *mut c_void
            );
            cuLaunchKernelEx = "cuLaunchKernelEx" (
                cfg: *const CUlaunchConfig,
                f: CUfunction,
                kernel_params: *mut *mut c_void,
                extra: *mut *mut c_void
            );
            cuOccupancyMaxActiveClusters = "cuOccupancyMaxActiveClusters" (n: *mut c_int, f: CUfunction, cfg: *const CUlaunchConfig);
        }
        optional {
            cuGraphCreate = "cuGraphCreate" (g: *mut CUgraph, flags: c_uint);
            cuGraphNodeGetType = "cuGraphNodeGetType" (n: CUgraphNode, t: *mut CUgraphNodeType);
            cuGraphKernelNodeGetParams_v2 = "cuGraphKernelNodeGetParams_v2" (n: CUgraphNode, p: *mut CUDA_KERNEL_NODE_PARAMS_v2);
            cuGraphKernelNodeSetParams_v2 = "cuGraphKernelNodeSetParams_v2" (n: CUgraphNode, p: *const CUDA_KERNEL_NODE_PARAMS_v2);
            cuGraphExecKernelNodeSetParams_v2 = "cuGraphExecKernelNodeSetParams_v2" (e: CUgraphExec, n: CUgraphNode, p: *const CUDA_KERNEL_NODE_PARAMS_v2);
            cuGraphMemcpyNodeGetParams = "cuGraphMemcpyNodeGetParams" (n: CUgraphNode, p: *mut CUDA_MEMCPY3D);
            cuGraphExecMemcpyNodeSetParams = "cuGraphExecMemcpyNodeSetParams" (e: CUgraphExec, n: CUgraphNode, p: *const CUDA_MEMCPY3D, ctx: CUcontext);
            cuGraphMemsetNodeGetParams = "cuGraphMemsetNodeGetParams" (n: CUgraphNode, p: *mut CUDA_MEMSET_NODE_PARAMS_v1);
            cuGraphExecMemsetNodeSetParams = "cuGraphExecMemsetNodeSetParams" (e: CUgraphExec, n: CUgraphNode, p: *const CUDA_MEMSET_NODE_PARAMS_v1, ctx: CUcontext);
            cuGraphAddChildGraphNode = "cuGraphAddChildGraphNode" (
                out: *mut CUgraphNode, g: CUgraph, deps: *const CUgraphNode, num_deps: usize, child: CUgraph
            );
            cuGraphAddNode_v2 = "cuGraphAddNode_v2" (
                out: *mut CUgraphNode, g: CUgraph, deps: *const CUgraphNode, dep_data: *const CUgraphEdgeData,
                num_deps: usize, params: *mut CUgraphNodeParams
            );
            cuGraphNodeGetParams = "cuGraphNodeGetParams" (n: CUgraphNode, p: *mut CUgraphNodeParams);
            cuGraphNodeSetParams_v2 = "cuGraphNodeSetParams_v2" (n: CUgraphNode, p: *mut CUgraphNodeParams);
            cuGraphExecNodeSetParams = "cuGraphExecNodeSetParams" (e: CUgraphExec, n: CUgraphNode, p: *mut CUgraphNodeParams);
            cuGraphGetEdges_v2 = "cuGraphGetEdges_v2" (
                g: CUgraph, from: *mut CUgraphNode, to: *mut CUgraphNode, edge_data: *mut CUgraphEdgeData, num_edges: *mut usize
            );
            cuGraphAddDependencies_v2 = "cuGraphAddDependencies_v2" (
                g: CUgraph, from: *const CUgraphNode, to: *const CUgraphNode, edge_data: *const CUgraphEdgeData, num_deps: usize
            );
            cuGraphRemoveDependencies_v2 = "cuGraphRemoveDependencies_v2" (
                g: CUgraph, from: *const CUgraphNode, to: *const CUgraphNode, edge_data: *const CUgraphEdgeData, num_deps: usize
            );
            cuGraphExecUpdate_v2 = "cuGraphExecUpdate_v2" (e: CUgraphExec, g: CUgraph, info: *mut CUgraphExecUpdateResultInfo);
            cuGraphInstantiateWithParams = "cuGraphInstantiateWithParams" (e: *mut CUgraphExec, g: CUgraph, params: *mut CUDA_GRAPH_INSTANTIATE_PARAMS);
            cuGraphConditionalHandleCreate = "cuGraphConditionalHandleCreate" (
                h: *mut CUgraphConditionalHandle, g: CUgraph, ctx: CUcontext, default_val: c_uint, flags: c_uint
            );
            cuGraphKernelNodeSetAttribute = "cuGraphKernelNodeSetAttribute" (n: CUgraphNode, attr: c_uint, val: *const CUstreamAttrValue);
            cuGraphKernelNodeGetAttribute = "cuGraphKernelNodeGetAttribute" (n: CUgraphNode, attr: c_uint, val: *mut CUstreamAttrValue);
            cuFuncGetParamInfo = "cuFuncGetParamInfo" (f: CUfunction, idx: usize, offset: *mut usize, size: *mut usize);
            cuKernelGetParamInfo = "cuKernelGetParamInfo" (k: CUkernel, idx: usize, offset: *mut usize, size: *mut usize);
            cuKernelGetFunction = "cuKernelGetFunction" (f: *mut CUfunction, k: CUkernel);
            cuTensorMapReplaceAddress = "cuTensorMapReplaceAddress" (tmap: *mut CUtensorMap, addr: *mut c_void);
            cuMemcpyBatchAsync_v2 = "cuMemcpyBatchAsync_v2" (
                dsts: *mut CUdeviceptr, srcs: *mut CUdeviceptr, sizes: *mut usize, count: usize,
                attrs: *mut CUmemcpyAttributes, attrs_idxs: *mut usize, num_attrs: usize, s: CUstream
            );
            cuStreamGetCaptureInfo_v3 = "cuStreamGetCaptureInfo_v3" (
                s: CUstream, st: *mut CUstreamCaptureStatus, id: *mut u64, g: *mut CUgraph,
                deps: *mut *const CUgraphNode, edge_data: *mut *const CUgraphEdgeData, num_deps: *mut usize
            );
            cuStreamUpdateCaptureDependencies_v2 = "cuStreamUpdateCaptureDependencies_v2" (
                s: CUstream, deps: *mut CUgraphNode, dep_data: *const CUgraphEdgeData, num_deps: usize, flags: c_uint
            );
            cuMemGetAllocationGranularity = "cuMemGetAllocationGranularity" (gran: *mut usize, prop: *const CUmemAllocationProp, opt: c_uint);
            cuMemAddressReserve = "cuMemAddressReserve" (ptr: *mut CUdeviceptr, size: usize, align: usize, addr: CUdeviceptr, flags: u64);
            cuMemCreate = "cuMemCreate" (handle: *mut CUmemGenericAllocationHandle, size: usize, prop: *const CUmemAllocationProp, flags: u64);
            cuMemMap = "cuMemMap" (ptr: CUdeviceptr, size: usize, offset: usize, handle: CUmemGenericAllocationHandle, flags: u64);
            cuMemSetAccess = "cuMemSetAccess" (ptr: CUdeviceptr, size: usize, desc: *const CUmemAccessDesc, count: usize);
            cuMemUnmap = "cuMemUnmap" (ptr: CUdeviceptr, size: usize);
            cuMemRelease = "cuMemRelease" (handle: CUmemGenericAllocationHandle);
            cuMemAddressFree = "cuMemAddressFree" (ptr: CUdeviceptr, size: usize);
        }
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

/// CUDA driver API version integer (e.g., `13050` for CUDA 13.5).
pub fn driver_version() -> Res<i32> {
    let mut v: std::ffi::c_int = 0;
    check(unsafe { cu::cuDriverGetVersion(&mut v) }, "cuDriverGetVersion")?;
    Ok(v)
}

/// CUDA driver API version as `(major, minor)` (e.g., `(13, 5)`).
pub fn driver_version_tuple() -> Res<(i32, i32)> {
    let v = driver_version()?;
    Ok((v / 1000, (v % 1000) / 10))
}

/// Runtime capability report for CUDA 12.x/13.5 graph features resolved dynamically from `libcuda.so.1`.
pub fn graph_capabilities() -> Vec<(&'static str, bool)> {
    let ver = driver_version().unwrap_or(0);
    let has = cu::has_symbol;
    vec![
        (
            "flexible_node_params",
            has("cuGraphNodeGetParams") && has("cuGraphNodeSetParams_v2") && has("cuGraphExecNodeSetParams"),
        ),
        (
            "kernel_node_params",
            has("cuGraphKernelNodeGetParams_v2") && has("cuGraphExecKernelNodeSetParams_v2"),
        ),
        (
            "memcpy_batch",
            ver >= 13050 && has("cuMemcpyBatchAsync_v2") && has("cuGraphAddNode_v2") && has("cuGraphExecNodeSetParams"),
        ),
        (
            "conditional_nodes",
            ver >= 12040 && has("cuGraphConditionalHandleCreate") && has("cuGraphAddNode_v2"),
        ),
        (
            "pdl_edges",
            has("cuGraphGetEdges_v2") && has("cuGraphAddDependencies_v2") && has("cuGraphRemoveDependencies_v2"),
        ),
        (
            "device_updatable_nodes",
            has("cuGraphKernelNodeSetAttribute")
                && has("cuGraphKernelNodeGetAttribute")
                && has("cuGraphInstantiateWithParams"),
        ),
        ("param_info", has("cuFuncGetParamInfo") && has("cuKernelGetParamInfo")),
        ("tma_replace_addr", has("cuTensorMapReplaceAddress")),
        ("exec_update", has("cuGraphExecUpdate_v2")),
        ("child_graph_nodes", has("cuGraphAddChildGraphNode")),
        (
            "vmm",
            has("cuMemAddressReserve") && has("cuMemCreate") && has("cuMemMap") && has("cuMemSetAccess"),
        ),
    ]
}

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

// ------------------------------------------------------------------------------------------- CUDA 13.5 graph, kernel & VMM ops

/// Metadata for one directed graph edge (`CUgraphEdgeData`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GraphEdgeMeta {
    pub from_port: u8,
    pub to_port: u8,
    pub edge_type: u8,
}

impl GraphEdgeMeta {
    pub const DEFAULT: Self = Self {
        from_port: cu::CU_GRAPH_KERNEL_NODE_PORT_DEFAULT,
        to_port: 0,
        edge_type: cu::CU_GRAPH_DEPENDENCY_TYPE_DEFAULT,
    };
    pub const PDL: Self = Self {
        from_port: cu::CU_GRAPH_KERNEL_NODE_PORT_PROGRAMMATIC,
        to_port: 0,
        edge_type: cu::CU_GRAPH_DEPENDENCY_TYPE_PROGRAMMATIC,
    };

    pub fn is_pdl(self) -> bool {
        self.edge_type == cu::CU_GRAPH_DEPENDENCY_TYPE_PROGRAMMATIC
    }

    fn to_cu(self) -> cu::CUgraphEdgeData {
        cu::CUgraphEdgeData {
            from_port: self.from_port,
            to_port: self.to_port,
            edge_type: self.edge_type,
            reserved: [0; 5],
        }
    }

    fn from_cu(d: cu::CUgraphEdgeData) -> Self {
        Self {
            from_port: d.from_port,
            to_port: d.to_port,
            edge_type: d.edge_type,
        }
    }
}

/// Owned, safe snapshot of a captured CUDA kernel node's parameters and launch geometry.
#[derive(Clone, Debug)]
pub struct KernelNodeSnapshot {
    pub func: u64,
    pub kern: u64,
    pub ctx: u64,
    pub grid: [u32; 3],
    pub block: [u32; 3],
    pub smem: u32,
    pub use_extra: bool,
    pub param_layout: Vec<(usize, usize)>, // (offset, size) per param index
    pub param_bufs: Vec<Vec<u8>>,          // populated when !use_extra
    pub extra_buf: Vec<u8>,                // populated when use_extra
}

/// Owned snapshot of a 1D memcpy node.
#[derive(Clone, Debug)]
pub struct MemcpyNodeSnapshot {
    pub dst: u64,
    pub src: u64,
    pub width_bytes: usize,
    pub height: usize,
    pub depth: usize,
    pub is_1d_device: bool,
}

/// Owned snapshot of a 1D memset node.
#[derive(Clone, Debug)]
pub struct MemsetNodeSnapshot {
    pub dst: u64,
    pub value: u32,
    pub elem_size: u32,
    pub width: usize,
    pub height: usize,
}

pub fn graph_node_type_name(ty: u32) -> &'static str {
    match ty {
        cu::CU_GRAPH_NODE_TYPE_KERNEL => "kernel",
        cu::CU_GRAPH_NODE_TYPE_MEMCPY => "memcpy",
        cu::CU_GRAPH_NODE_TYPE_MEMSET => "memset",
        cu::CU_GRAPH_NODE_TYPE_HOST => "host",
        cu::CU_GRAPH_NODE_TYPE_GRAPH => "child_graph",
        cu::CU_GRAPH_NODE_TYPE_EMPTY => "empty",
        cu::CU_GRAPH_NODE_TYPE_WAIT_EVENT => "wait_event",
        cu::CU_GRAPH_NODE_TYPE_EVENT_RECORD => "event_record",
        cu::CU_GRAPH_NODE_TYPE_MEM_ALLOC => "mem_alloc",
        cu::CU_GRAPH_NODE_TYPE_MEM_FREE => "mem_free",
        cu::CU_GRAPH_NODE_TYPE_BATCH_MEM_OP => "batch_mem_op",
        cu::CU_GRAPH_NODE_TYPE_CONDITIONAL => "conditional",
        cu::CU_GRAPH_NODE_TYPE_MEMCPY_BATCH => "memcpy_batch",
        _ => "other",
    }
}

pub fn graph_create() -> Res<u64> {
    bind()?;
    let mut g: cu::CUgraph = std::ptr::null_mut();
    check(unsafe { cu::cuGraphCreate(&mut g, 0) }, "cuGraphCreate")?;
    Ok(g as u64)
}

pub fn graph_get_nodes(g: u64) -> Res<Vec<u64>> {
    let mut n = 0usize;
    check(
        unsafe { cu::cuGraphGetNodes(g as cu::CUgraph, std::ptr::null_mut(), &mut n) },
        "cuGraphGetNodes(count)",
    )?;
    if n == 0 {
        return Ok(Vec::new());
    }
    let mut nodes: Vec<cu::CUgraphNode> = vec![std::ptr::null_mut(); n];
    check(
        unsafe { cu::cuGraphGetNodes(g as cu::CUgraph, nodes.as_mut_ptr(), &mut n) },
        "cuGraphGetNodes",
    )?;
    nodes.truncate(n);
    Ok(nodes.into_iter().map(|p| p as u64).collect())
}

pub fn graph_node_type(node: u64) -> Res<u32> {
    let mut ty: cu::CUgraphNodeType = 0;
    check(
        unsafe { cu::cuGraphNodeGetType(node as cu::CUgraphNode, &mut ty) },
        "cuGraphNodeGetType",
    )?;
    Ok(ty)
}

pub fn graph_get_edges(g: u64) -> Res<Vec<(u64, u64, GraphEdgeMeta)>> {
    let mut n = 0usize;
    check(
        unsafe {
            cu::cuGraphGetEdges_v2(
                g as cu::CUgraph,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                &mut n,
            )
        },
        "cuGraphGetEdges_v2(count)",
    )?;
    if n == 0 {
        return Ok(Vec::new());
    }
    let mut from = vec![std::ptr::null_mut(); n];
    let mut to = vec![std::ptr::null_mut(); n];
    let mut data = vec![cu::CUgraphEdgeData::default(); n];
    check(
        unsafe {
            cu::cuGraphGetEdges_v2(
                g as cu::CUgraph,
                from.as_mut_ptr(),
                to.as_mut_ptr(),
                data.as_mut_ptr(),
                &mut n,
            )
        },
        "cuGraphGetEdges_v2",
    )?;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        out.push((from[i] as u64, to[i] as u64, GraphEdgeMeta::from_cu(data[i])));
    }
    Ok(out)
}

pub fn graph_add_dependencies(g: u64, from: &[u64], to: &[u64], edges: Option<&[GraphEdgeMeta]>) -> Res<()> {
    if from.len() != to.len() {
        return Err(CuError {
            code: cu::CUDA_ERROR_INVALID_VALUE,
            name: "CUDA_ERROR_INVALID_VALUE".into(),
            what: "graph_add_dependencies(length mismatch)",
        });
    }
    if from.is_empty() {
        return Ok(());
    }
    let f: Vec<cu::CUgraphNode> = from.iter().map(|&x| x as cu::CUgraphNode).collect();
    let t: Vec<cu::CUgraphNode> = to.iter().map(|&x| x as cu::CUgraphNode).collect();
    let e_vec: Vec<cu::CUgraphEdgeData>;
    let e_ptr = match edges {
        Some(slice) => {
            if slice.len() != from.len() {
                return Err(CuError {
                    code: cu::CUDA_ERROR_INVALID_VALUE,
                    name: "CUDA_ERROR_INVALID_VALUE".into(),
                    what: "graph_add_dependencies(edge_data length mismatch)",
                });
            }
            e_vec = slice.iter().map(|m| m.to_cu()).collect();
            e_vec.as_ptr()
        }
        None => std::ptr::null(),
    };
    check(
        unsafe { cu::cuGraphAddDependencies_v2(g as cu::CUgraph, f.as_ptr(), t.as_ptr(), e_ptr, f.len()) },
        "cuGraphAddDependencies_v2",
    )
}

pub fn graph_remove_dependencies(g: u64, from: &[u64], to: &[u64], edges: Option<&[GraphEdgeMeta]>) -> Res<()> {
    if from.len() != to.len() {
        return Err(CuError {
            code: cu::CUDA_ERROR_INVALID_VALUE,
            name: "CUDA_ERROR_INVALID_VALUE".into(),
            what: "graph_remove_dependencies(length mismatch)",
        });
    }
    if from.is_empty() {
        return Ok(());
    }
    let f: Vec<cu::CUgraphNode> = from.iter().map(|&x| x as cu::CUgraphNode).collect();
    let t: Vec<cu::CUgraphNode> = to.iter().map(|&x| x as cu::CUgraphNode).collect();
    let e_vec: Vec<cu::CUgraphEdgeData>;
    let e_ptr = match edges {
        Some(slice) => {
            e_vec = slice.iter().map(|m| m.to_cu()).collect();
            e_vec.as_ptr()
        }
        None => std::ptr::null(),
    };
    check(
        unsafe { cu::cuGraphRemoveDependencies_v2(g as cu::CUgraph, f.as_ptr(), t.as_ptr(), e_ptr, f.len()) },
        "cuGraphRemoveDependencies_v2",
    )
}

pub fn graph_exec_update(exec: u64, graph: u64) -> Res<u32> {
    bind()?;
    let mut info: cu::CUgraphExecUpdateResultInfo = unsafe { std::mem::zeroed() };
    check(
        unsafe { cu::cuGraphExecUpdate_v2(exec as cu::CUgraphExec, graph as cu::CUgraph, &mut info) },
        "cuGraphExecUpdate_v2",
    )?;
    Ok(info.result)
}

pub fn graph_instantiate_ex(g: u64, device_launch: bool, upload_stream: Option<Stream>) -> Res<u64> {
    bind()?;
    let mut flags: u64 = 0;
    if device_launch {
        flags |= cu::CUDA_GRAPH_INSTANTIATE_FLAG_DEVICE_LAUNCH;
    }
    if upload_stream.is_some() {
        flags |= cu::CUDA_GRAPH_INSTANTIATE_FLAG_UPLOAD;
    }
    if flags == 0 {
        return graph_instantiate(g);
    }
    let mut params = cu::CUDA_GRAPH_INSTANTIATE_PARAMS {
        flags,
        hUploadStream: upload_stream.unwrap_or(0) as cu::CUstream,
        hErrNode_out: std::ptr::null_mut(),
        result_out: 0,
        pad: 0,
    };
    let mut e: cu::CUgraphExec = std::ptr::null_mut();
    check(
        unsafe { cu::cuGraphInstantiateWithParams(&mut e, g as cu::CUgraph, &mut params) },
        "cuGraphInstantiateWithParams",
    )?;
    Ok(e as u64)
}

pub fn module_load_data(image: &[u8]) -> Res<u64> {
    bind()?;
    let mut m: cu::CUmodule = std::ptr::null_mut();
    check(
        unsafe { cu::cuModuleLoadData(&mut m, image.as_ptr() as *const c_void) },
        "cuModuleLoadData",
    )?;
    Ok(m as u64)
}

pub fn module_unload(module: u64) -> Res<()> {
    if module == 0 {
        return Ok(());
    }
    check(unsafe { cu::cuModuleUnload(module as cu::CUmodule) }, "cuModuleUnload")
}

pub fn module_get_function(module: u64, name: &CStr) -> Res<u64> {
    bind()?;
    let mut f: cu::CUfunction = std::ptr::null_mut();
    check(
        unsafe { cu::cuModuleGetFunction(&mut f, module as cu::CUmodule, name.as_ptr()) },
        "cuModuleGetFunction",
    )?;
    Ok(f as u64)
}

pub fn func_param_layout(func: u64) -> Res<Vec<(usize, usize)>> {
    bind()?;
    let mut out = Vec::new();
    let mut idx = 0usize;
    loop {
        let mut off = 0usize;
        let mut sz = 0usize;
        let r = unsafe { cu::cuFuncGetParamInfo(func as cu::CUfunction, idx, &mut off, &mut sz) };
        if r == cu::CUDA_ERROR_INVALID_VALUE {
            break;
        }
        check(r, "cuFuncGetParamInfo")?;
        out.push((off, sz));
        idx += 1;
    }
    Ok(out)
}

pub fn kernel_param_layout(kern: u64) -> Res<Vec<(usize, usize)>> {
    bind()?;
    let mut out = Vec::new();
    let mut idx = 0usize;
    loop {
        let mut off = 0usize;
        let mut sz = 0usize;
        let r = unsafe { cu::cuKernelGetParamInfo(kern as cu::CUkernel, idx, &mut off, &mut sz) };
        if r == cu::CUDA_ERROR_INVALID_VALUE {
            break;
        }
        check(r, "cuKernelGetParamInfo")?;
        out.push((off, sz));
        idx += 1;
    }
    Ok(out)
}

pub fn launch_kernel_bytes(
    func: u64,
    grid: [u32; 3],
    block: [u32; 3],
    smem: u32,
    stream: Stream,
    params: &[Vec<u8>],
    pdl: bool,
) -> Res<()> {
    bind()?;
    let mut ptrs: Vec<*mut c_void> = params.iter().map(|b| b.as_ptr() as *mut c_void).collect();
    let kp = if ptrs.is_empty() {
        std::ptr::null_mut()
    } else {
        ptrs.as_mut_ptr()
    };
    if pdl {
        let mut attr = cu::CUlaunchAttribute {
            id: cu::CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION,
            pad: [0; 4],
            value: cu::CUstreamAttrValue { pad: [0; 64] },
        };
        attr.value.programmaticStreamSerializationAllowed = 1;
        let cfg = cu::CUlaunchConfig {
            gridDimX: grid[0],
            gridDimY: grid[1],
            gridDimZ: grid[2],
            blockDimX: block[0],
            blockDimY: block[1],
            blockDimZ: block[2],
            sharedMemBytes: smem,
            hStream: stream as cu::CUstream,
            attrs: &mut attr,
            numAttrs: 1,
        };
        check(
            unsafe { cu::cuLaunchKernelEx(&cfg, func as cu::CUfunction, kp, std::ptr::null_mut()) },
            "cuLaunchKernelEx(PDL)",
        )
    } else {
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
}

pub fn graph_kernel_node_snapshot(node: u64) -> Res<KernelNodeSnapshot> {
    bind()?;
    let mut p: cu::CUDA_KERNEL_NODE_PARAMS_v2 = unsafe { std::mem::zeroed() };
    check(
        unsafe { cu::cuGraphKernelNodeGetParams_v2(node as cu::CUgraphNode, &mut p) },
        "cuGraphKernelNodeGetParams_v2",
    )?;
    let layout = if !p.func.is_null() {
        func_param_layout(p.func as u64)?
    } else if !p.kern.is_null() {
        kernel_param_layout(p.kern as u64)?
    } else {
        return Err(CuError {
            code: cu::CUDA_ERROR_INVALID_VALUE,
            name: "CUDA_ERROR_INVALID_VALUE".into(),
            what: "kernel node has null func and kern",
        });
    };

    let mut use_extra = false;
    let mut param_bufs = Vec::new();
    let mut extra_buf = Vec::new();

    if !p.extra.is_null() {
        use_extra = true;
        // Parse CU_LAUNCH_PARAM_BUFFER_POINTER / CU_LAUNCH_PARAM_BUFFER_SIZE pairs until CU_LAUNCH_PARAM_END.
        let mut buf_ptr: *const u8 = std::ptr::null();
        let mut buf_size: usize = 0;
        let mut i = 0usize;
        unsafe {
            loop {
                let tag = *p.extra.add(i);
                if tag == cu::CU_LAUNCH_PARAM_END {
                    break;
                }
                let val = *p.extra.add(i + 1);
                if tag == cu::CU_LAUNCH_PARAM_BUFFER_POINTER {
                    buf_ptr = val as *const u8;
                } else if tag == cu::CU_LAUNCH_PARAM_BUFFER_SIZE {
                    buf_size = *(val as *const usize);
                }
                i += 2;
                if i > 64 {
                    break;
                }
            }
            if !buf_ptr.is_null() && buf_size > 0 {
                extra_buf = std::slice::from_raw_parts(buf_ptr, buf_size).to_vec();
            }
        }
    } else if !p.kernelParams.is_null() {
        param_bufs.reserve(layout.len());
        for (idx, &(_off, sz)) in layout.iter().enumerate() {
            let mut buf = vec![0u8; sz];
            if sz > 0 {
                unsafe {
                    let src = *p.kernelParams.add(idx) as *const u8;
                    if !src.is_null() {
                        std::ptr::copy_nonoverlapping(src, buf.as_mut_ptr(), sz);
                    }
                }
            }
            param_bufs.push(buf);
        }
    }

    Ok(KernelNodeSnapshot {
        func: p.func as u64,
        kern: p.kern as u64,
        ctx: p.ctx as u64,
        grid: [p.gridDimX, p.gridDimY, p.gridDimZ],
        block: [p.blockDimX, p.blockDimY, p.blockDimZ],
        smem: p.sharedMemBytes,
        use_extra,
        param_layout: layout,
        param_bufs,
        extra_buf,
    })
}

pub fn graph_exec_kernel_node_set_params(exec: u64, node: u64, snap: &mut KernelNodeSnapshot) -> Res<()> {
    bind()?;
    let mut p = cu::CUDA_KERNEL_NODE_PARAMS_v2 {
        func: snap.func as cu::CUfunction,
        gridDimX: snap.grid[0],
        gridDimY: snap.grid[1],
        gridDimZ: snap.grid[2],
        blockDimX: snap.block[0],
        blockDimY: snap.block[1],
        blockDimZ: snap.block[2],
        sharedMemBytes: snap.smem,
        kernelParams: std::ptr::null_mut(),
        extra: std::ptr::null_mut(),
        kern: snap.kern as cu::CUkernel,
        ctx: snap.ctx as cu::CUcontext,
    };
    let mut kp: Vec<*mut c_void>;
    let mut buf_size = snap.extra_buf.len();
    let mut extra_arr: [*mut c_void; 5];
    if snap.use_extra {
        extra_arr = [
            cu::CU_LAUNCH_PARAM_BUFFER_POINTER,
            snap.extra_buf.as_mut_ptr() as *mut c_void,
            cu::CU_LAUNCH_PARAM_BUFFER_SIZE,
            &mut buf_size as *mut usize as *mut c_void,
            cu::CU_LAUNCH_PARAM_END,
        ];
        p.extra = extra_arr.as_mut_ptr();
    } else {
        kp = snap
            .param_bufs
            .iter_mut()
            .map(|b| b.as_mut_ptr() as *mut c_void)
            .collect();
        p.kernelParams = if kp.is_empty() {
            std::ptr::null_mut()
        } else {
            kp.as_mut_ptr()
        };
    }
    check(
        unsafe { cu::cuGraphExecKernelNodeSetParams_v2(exec as cu::CUgraphExec, node as cu::CUgraphNode, &p) },
        "cuGraphExecKernelNodeSetParams_v2",
    )
}

pub fn graph_memcpy_node_snapshot(node: u64) -> Res<MemcpyNodeSnapshot> {
    bind()?;
    let mut p: cu::CUDA_MEMCPY3D = unsafe { std::mem::zeroed() };
    check(
        unsafe { cu::cuGraphMemcpyNodeGetParams(node as cu::CUgraphNode, &mut p) },
        "cuGraphMemcpyNodeGetParams",
    )?;
    let is_1d_device = p.Height <= 1
        && p.Depth <= 1
        && p.srcXInBytes == 0
        && p.dstXInBytes == 0
        && (p.srcMemoryType == cu::CU_MEMORYTYPE_DEVICE || p.srcMemoryType == cu::CU_MEMORYTYPE_UNIFIED)
        && (p.dstMemoryType == cu::CU_MEMORYTYPE_DEVICE || p.dstMemoryType == cu::CU_MEMORYTYPE_UNIFIED);
    Ok(MemcpyNodeSnapshot {
        dst: p.dstDevice,
        src: p.srcDevice,
        width_bytes: p.WidthInBytes,
        height: p.Height,
        depth: p.Depth,
        is_1d_device,
    })
}

pub fn graph_exec_memcpy_node_set_1d(exec: u64, node: u64, dst: u64, src: u64, nbytes: usize) -> Res<()> {
    let pr = primary()?;
    bind()?;
    let mut p: cu::CUDA_MEMCPY3D = unsafe { std::mem::zeroed() };
    p.srcMemoryType = cu::CU_MEMORYTYPE_UNIFIED;
    p.srcDevice = src;
    p.dstMemoryType = cu::CU_MEMORYTYPE_UNIFIED;
    p.dstDevice = dst;
    p.WidthInBytes = nbytes;
    p.Height = 1;
    p.Depth = 1;
    check(
        unsafe {
            cu::cuGraphExecMemcpyNodeSetParams(
                exec as cu::CUgraphExec,
                node as cu::CUgraphNode,
                &p,
                pr.ctx as cu::CUcontext,
            )
        },
        "cuGraphExecMemcpyNodeSetParams",
    )
}

pub fn graph_memset_node_snapshot(node: u64) -> Res<MemsetNodeSnapshot> {
    bind()?;
    let mut p: cu::CUDA_MEMSET_NODE_PARAMS_v1 = unsafe { std::mem::zeroed() };
    check(
        unsafe { cu::cuGraphMemsetNodeGetParams(node as cu::CUgraphNode, &mut p) },
        "cuGraphMemsetNodeGetParams",
    )?;
    Ok(MemsetNodeSnapshot {
        dst: p.dst,
        value: p.value,
        elem_size: p.elementSize,
        width: p.width,
        height: p.height,
    })
}

pub fn graph_exec_memset_node_set_1d(
    exec: u64,
    node: u64,
    dst: u64,
    value: u32,
    elem_size: u32,
    width: usize,
) -> Res<()> {
    let pr = primary()?;
    bind()?;
    let p = cu::CUDA_MEMSET_NODE_PARAMS_v1 {
        dst,
        pitch: 0,
        value,
        elementSize: elem_size,
        width,
        height: 1,
    };
    check(
        unsafe {
            cu::cuGraphExecMemsetNodeSetParams(
                exec as cu::CUgraphExec,
                node as cu::CUgraphNode,
                &p,
                pr.ctx as cu::CUcontext,
            )
        },
        "cuGraphExecMemsetNodeSetParams",
    )
}

/// Patch the 64-bit global device address inside a 128-byte `CUtensorMap` TMA descriptor via NVIDIA's
/// official `cuTensorMapReplaceAddress` driver API (zero private bitfield manipulation).
pub fn tma_replace_address(tmap_bytes: &mut [u8], new_addr: u64) -> Res<()> {
    if tmap_bytes.len() != 128 {
        return Err(CuError {
            code: cu::CUDA_ERROR_INVALID_VALUE,
            name: "CUDA_ERROR_INVALID_VALUE".into(),
            what: "tma_replace_address(expected 128-byte CUtensorMap)",
        });
    }
    bind()?;
    let mut tmap = cu::CUtensorMap { opaque: [0u64; 16] };
    unsafe {
        std::ptr::copy_nonoverlapping(tmap_bytes.as_ptr(), tmap.opaque.as_mut_ptr() as *mut u8, 128);
        check(
            cu::cuTensorMapReplaceAddress(&mut tmap, new_addr as *mut c_void),
            "cuTensorMapReplaceAddress",
        )?;
        std::ptr::copy_nonoverlapping(tmap.opaque.as_ptr() as *const u8, tmap_bytes.as_mut_ptr(), 128);
    }
    Ok(())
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
                unsafe { cu::cuStreamCreateWithPriority(&mut s, 0, 0) },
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
        return Err(CuError {
            code: cu::CUDA_ERROR_INVALID_VALUE,
            name: "CUDA_ERROR_INVALID_VALUE".into(),
            what: "memcpy_batch_async(mismatched array lengths)",
        });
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
        srcLocHint: cu::CUmemLocation {
            loc_type: cu::CU_MEM_LOCATION_TYPE_NONE,
            id: 0,
        },
        dstLocHint: cu::CUmemLocation {
            loc_type: cu::CU_MEM_LOCATION_TYPE_NONE,
            id: 0,
        },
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

/// Add a CUDA 13.5 Batched 1D Copy Node (`CU_GRAPH_NODE_TYPE_MEMCPY_BATCH = 14`) to `g`.
pub fn graph_add_memcpy_batch_node(g: u64, deps: &[u64], dsts: &[u64], srcs: &[u64], sizes: &[usize]) -> Res<u64> {
    if dsts.len() != srcs.len() || dsts.len() != sizes.len() || dsts.is_empty() {
        return Err(CuError {
            code: cu::CUDA_ERROR_INVALID_VALUE,
            name: "CUDA_ERROR_INVALID_VALUE".into(),
            what: "graph_add_memcpy_batch_node(invalid counts)",
        });
    }
    let pr = primary()?;
    bind()?;
    let mut d: Vec<cu::CUdeviceptr> = dsts.to_vec();
    let mut s: Vec<cu::CUdeviceptr> = srcs.to_vec();
    let mut sz: Vec<usize> = sizes.to_vec();
    let mut attr = cu::CUmemcpyAttributes {
        srcAccessOrder: cu::CU_MEMCPY_SRC_ACCESS_ORDER_STREAM,
        srcLocHint: cu::CUmemLocation {
            loc_type: cu::CU_MEM_LOCATION_TYPE_NONE,
            id: 0,
        },
        dstLocHint: cu::CUmemLocation {
            loc_type: cu::CU_MEM_LOCATION_TYPE_NONE,
            id: 0,
        },
        flags: 0,
    };
    let mut attr_idx: usize = 0;
    let mut np: cu::CUgraphNodeParams = unsafe { std::mem::zeroed() };
    np.node_type = cu::CU_GRAPH_NODE_TYPE_MEMCPY_BATCH;
    np.payload.memcpyBatch = cu::CUDA_MEMCPY_BATCH_NODE_PARAMS {
        count: d.len(),
        dsts: d.as_mut_ptr(),
        srcs: s.as_mut_ptr(),
        sizes: sz.as_mut_ptr(),
        attrs: &mut attr,
        attrsIdxs: &mut attr_idx,
        numAttrs: 1,
        ctx: pr.ctx as cu::CUcontext,
    };
    let dep_nodes: Vec<cu::CUgraphNode> = deps.iter().map(|&x| x as cu::CUgraphNode).collect();
    let dep_ptr = if dep_nodes.is_empty() {
        std::ptr::null()
    } else {
        dep_nodes.as_ptr()
    };
    let mut out: cu::CUgraphNode = std::ptr::null_mut();
    check(
        unsafe {
            cu::cuGraphAddNode_v2(
                &mut out,
                g as cu::CUgraph,
                dep_ptr,
                std::ptr::null(),
                dep_nodes.len(),
                &mut np,
            )
        },
        "cuGraphAddNode_v2(MEMCPY_BATCH)",
    )?;
    Ok(out as u64)
}

/// Dynamically update `dsts`, `srcs`, and `sizes` (size `0` disables individual copy) on an instantiated
/// CUDA 13.5 `MEMCPY_BATCH` node in one `cuGraphExecNodeSetParams` call.
pub fn graph_exec_update_memcpy_batch_node(
    exec: u64,
    node: u64,
    dsts: &[u64],
    srcs: &[u64],
    sizes: &[usize],
) -> Res<()> {
    if dsts.len() != srcs.len() || dsts.len() != sizes.len() || dsts.is_empty() {
        return Err(CuError {
            code: cu::CUDA_ERROR_INVALID_VALUE,
            name: "CUDA_ERROR_INVALID_VALUE".into(),
            what: "graph_exec_update_memcpy_batch_node(invalid counts)",
        });
    }
    let pr = primary()?;
    bind()?;
    let mut d: Vec<cu::CUdeviceptr> = dsts.to_vec();
    let mut s: Vec<cu::CUdeviceptr> = srcs.to_vec();
    let mut sz: Vec<usize> = sizes.to_vec();
    let mut attr = cu::CUmemcpyAttributes {
        srcAccessOrder: cu::CU_MEMCPY_SRC_ACCESS_ORDER_STREAM,
        srcLocHint: cu::CUmemLocation {
            loc_type: cu::CU_MEM_LOCATION_TYPE_NONE,
            id: 0,
        },
        dstLocHint: cu::CUmemLocation {
            loc_type: cu::CU_MEM_LOCATION_TYPE_NONE,
            id: 0,
        },
        flags: 0,
    };
    let mut attr_idx: usize = 0;
    let mut np: cu::CUgraphNodeParams = unsafe { std::mem::zeroed() };
    np.node_type = cu::CU_GRAPH_NODE_TYPE_MEMCPY_BATCH;
    np.payload.memcpyBatch = cu::CUDA_MEMCPY_BATCH_NODE_PARAMS {
        count: d.len(),
        dsts: d.as_mut_ptr(),
        srcs: s.as_mut_ptr(),
        sizes: sz.as_mut_ptr(),
        attrs: &mut attr,
        attrsIdxs: &mut attr_idx,
        numAttrs: 1,
        ctx: pr.ctx as cu::CUcontext,
    };
    check(
        unsafe { cu::cuGraphExecNodeSetParams(exec as cu::CUgraphExec, node as cu::CUgraphNode, &mut np) },
        "cuGraphExecNodeSetParams(MEMCPY_BATCH)",
    )
}

/// Snapshot a `CU_GRAPH_NODE_TYPE_MEMCPY_BATCH` node's `(dsts, srcs, sizes)`.
pub fn graph_memcpy_batch_snapshot(node: u64) -> Res<(Vec<u64>, Vec<u64>, Vec<usize>)> {
    bind()?;
    let mut np: cu::CUgraphNodeParams = unsafe { std::mem::zeroed() };
    check(
        unsafe { cu::cuGraphNodeGetParams(node as cu::CUgraphNode, &mut np) },
        "cuGraphNodeGetParams(MEMCPY_BATCH)",
    )?;
    if np.node_type != cu::CU_GRAPH_NODE_TYPE_MEMCPY_BATCH {
        return Err(CuError {
            code: cu::CUDA_ERROR_INVALID_VALUE,
            name: "CUDA_ERROR_INVALID_VALUE".into(),
            what: "node is not CU_GRAPH_NODE_TYPE_MEMCPY_BATCH",
        });
    }
    unsafe {
        let mb = np.payload.memcpyBatch;
        let n = mb.count;
        let dsts = if n > 0 && !mb.dsts.is_null() {
            std::slice::from_raw_parts(mb.dsts, n).to_vec()
        } else {
            Vec::new()
        };
        let srcs = if n > 0 && !mb.srcs.is_null() {
            std::slice::from_raw_parts(mb.srcs, n).to_vec()
        } else {
            Vec::new()
        };
        let sizes = if n > 0 && !mb.sizes.is_null() {
            std::slice::from_raw_parts(mb.sizes, n).to_vec()
        } else {
            Vec::new()
        };
        Ok((dsts, srcs, sizes))
    }
}

/// Add a kernel node to `g` using `cuGraphAddNode_v2` (with optional PDL incoming dependency edges).
#[allow(clippy::too_many_arguments)]
pub fn graph_add_kernel_node(
    g: u64,
    deps: &[u64],
    dep_edges: Option<&[GraphEdgeMeta]>,
    func: u64,
    grid: [u32; 3],
    block: [u32; 3],
    smem: u32,
    params: &[Vec<u8>],
) -> Res<u64> {
    let pr = primary()?;
    bind()?;
    let mut ptrs: Vec<*mut c_void> = params.iter().map(|b| b.as_ptr() as *mut c_void).collect();
    let kp = if ptrs.is_empty() {
        std::ptr::null_mut()
    } else {
        ptrs.as_mut_ptr()
    };
    let mut np: cu::CUgraphNodeParams = unsafe { std::mem::zeroed() };
    np.node_type = cu::CU_GRAPH_NODE_TYPE_KERNEL;
    np.payload.kernel = cu::CUDA_KERNEL_NODE_PARAMS_v2 {
        func: func as cu::CUfunction,
        gridDimX: grid[0],
        gridDimY: grid[1],
        gridDimZ: grid[2],
        blockDimX: block[0],
        blockDimY: block[1],
        blockDimZ: block[2],
        sharedMemBytes: smem,
        kernelParams: kp,
        extra: std::ptr::null_mut(),
        kern: std::ptr::null_mut(),
        ctx: pr.ctx as cu::CUcontext,
    };
    let dep_nodes: Vec<cu::CUgraphNode> = deps.iter().map(|&x| x as cu::CUgraphNode).collect();
    let dep_ptr = if dep_nodes.is_empty() {
        std::ptr::null()
    } else {
        dep_nodes.as_ptr()
    };
    let e_vec: Vec<cu::CUgraphEdgeData>;
    let e_ptr = match dep_edges {
        Some(slice) if !slice.is_empty() => {
            e_vec = slice.iter().map(|m| m.to_cu()).collect();
            e_vec.as_ptr()
        }
        _ => std::ptr::null(),
    };
    let mut out: cu::CUgraphNode = std::ptr::null_mut();
    check(
        unsafe { cu::cuGraphAddNode_v2(&mut out, g as cu::CUgraph, dep_ptr, e_ptr, dep_nodes.len(), &mut np) },
        "cuGraphAddNode_v2(KERNEL)",
    )?;
    Ok(out as u64)
}

/// Mark a kernel node as device-updatable (`CU_LAUNCH_ATTRIBUTE_DEVICE_UPDATABLE_KERNEL_NODE`) and return
/// its opaque device node handle (`cudaGraphDeviceNode_t` as `u64`) for `cudaGraphKernelNodeUpdatesApply`.
pub fn graph_kernel_node_set_device_updatable(node: u64) -> Res<u64> {
    bind()?;
    let mut val = cu::CUstreamAttrValue { pad: [0u8; 64] };
    val.deviceUpdatableKernelNode = cu::CUdeviceUpdatableKernelNode {
        deviceUpdatable: 1,
        pad: 0,
        devNode: std::ptr::null_mut(),
    };
    check(
        unsafe {
            cu::cuGraphKernelNodeSetAttribute(
                node as cu::CUgraphNode,
                cu::CU_LAUNCH_ATTRIBUTE_DEVICE_UPDATABLE_KERNEL_NODE,
                &val,
            )
        },
        "cuGraphKernelNodeSetAttribute(DEVICE_UPDATABLE)",
    )?;
    let mut out = cu::CUstreamAttrValue { pad: [0u8; 64] };
    check(
        unsafe {
            cu::cuGraphKernelNodeGetAttribute(
                node as cu::CUgraphNode,
                cu::CU_LAUNCH_ATTRIBUTE_DEVICE_UPDATABLE_KERNEL_NODE,
                &mut out,
            )
        },
        "cuGraphKernelNodeGetAttribute(DEVICE_UPDATABLE)",
    )?;
    Ok(unsafe { out.deviceUpdatableKernelNode.devNode } as u64)
}

/// Create a CUDA conditional node handle (`CU_GRAPH_COND_ASSIGN_DEFAULT` when `assign_default` is true).
pub fn graph_conditional_handle_create(g: u64, default_val: u32, assign_default: bool) -> Res<u64> {
    let pr = primary()?;
    bind()?;
    let mut h: cu::CUgraphConditionalHandle = 0;
    let flags = if assign_default {
        cu::CU_GRAPH_COND_ASSIGN_DEFAULT
    } else {
        0
    };
    check(
        unsafe {
            cu::cuGraphConditionalHandleCreate(&mut h, g as cu::CUgraph, pr.ctx as cu::CUcontext, default_val, flags)
        },
        "cuGraphConditionalHandleCreate",
    )?;
    Ok(h)
}

/// Add a conditional node (`cond_type`: `0=IF`, `1=WHILE`, `2=SWITCH`) and return `(node_handle, body_graphs)`.
/// Note: body `CUgraph` handles are owned by the conditional node and must NOT be destroyed separately.
pub fn graph_add_conditional_node(
    g: u64,
    deps: &[u64],
    handle: u64,
    cond_type: u32,
    num_bodies: u32,
) -> Res<(u64, Vec<u64>)> {
    if num_bodies == 0 {
        return Err(CuError {
            code: cu::CUDA_ERROR_INVALID_VALUE,
            name: "CUDA_ERROR_INVALID_VALUE".into(),
            what: "graph_add_conditional_node(num_bodies == 0)",
        });
    }
    let pr = primary()?;
    bind()?;
    let mut np: cu::CUgraphNodeParams = unsafe { std::mem::zeroed() };
    np.node_type = cu::CU_GRAPH_NODE_TYPE_CONDITIONAL;
    np.payload.conditional = cu::CUDA_CONDITIONAL_NODE_PARAMS {
        handle,
        cond_type,
        size: num_bodies,
        phGraph_out: std::ptr::null_mut(),
        ctx: pr.ctx as cu::CUcontext,
    };
    let dep_nodes: Vec<cu::CUgraphNode> = deps.iter().map(|&x| x as cu::CUgraphNode).collect();
    let dep_ptr = if dep_nodes.is_empty() {
        std::ptr::null()
    } else {
        dep_nodes.as_ptr()
    };
    let mut out: cu::CUgraphNode = std::ptr::null_mut();
    check(
        unsafe {
            cu::cuGraphAddNode_v2(
                &mut out,
                g as cu::CUgraph,
                dep_ptr,
                std::ptr::null(),
                dep_nodes.len(),
                &mut np,
            )
        },
        "cuGraphAddNode_v2(CONDITIONAL)",
    )?;
    let bodies = unsafe {
        let ptr = np.payload.conditional.phGraph_out;
        if ptr.is_null() {
            Vec::new()
        } else {
            std::slice::from_raw_parts(ptr, num_bodies as usize)
                .iter()
                .map(|&cg| cg as u64)
                .collect()
        }
    };
    Ok((out as u64, bodies))
}

/// Add a child graph node (`cuGraphAddChildGraphNode`), cloning `child` into `g`.
pub fn graph_add_child_graph_node(g: u64, deps: &[u64], child: u64) -> Res<u64> {
    let _ = primary()?;
    bind()?;
    let dep_nodes: Vec<cu::CUgraphNode> = deps.iter().map(|&x| x as cu::CUgraphNode).collect();
    let dep_ptr = if dep_nodes.is_empty() {
        std::ptr::null()
    } else {
        dep_nodes.as_ptr()
    };
    let mut out: cu::CUgraphNode = std::ptr::null_mut();
    check(
        unsafe {
            cu::cuGraphAddChildGraphNode(
                &mut out,
                g as cu::CUgraph,
                dep_ptr,
                dep_nodes.len(),
                child as cu::CUgraph,
            )
        },
        "cuGraphAddChildGraphNode",
    )?;
    Ok(out as u64)
}

// ------------------------------------------------------------------------------------------- VMM (for Phase 1 cuMemMap comparison)

pub fn vmm_granularity() -> Res<usize> {
    let pr = primary()?;
    bind()?;
    let prop = cu::CUmemAllocationProp {
        alloc_type: cu::CU_MEM_ALLOCATION_TYPE_PINNED,
        requestedHandleTypes: 0,
        location: cu::CUmemLocation {
            loc_type: cu::CU_MEM_LOCATION_TYPE_DEVICE,
            id: pr.dev,
        },
        win32HandleMetaData: std::ptr::null_mut(),
        allocFlags: [0; 8],
    };
    let mut gran: usize = 0;
    check(
        unsafe { cu::cuMemGetAllocationGranularity(&mut gran, &prop, cu::CU_MEM_ALLOC_GRANULARITY_MINIMUM) },
        "cuMemGetAllocationGranularity",
    )?;
    Ok(gran)
}

pub fn vmm_reserve(size: usize, align: usize) -> Res<u64> {
    bind()?;
    let mut ptr: cu::CUdeviceptr = 0;
    check(
        unsafe { cu::cuMemAddressReserve(&mut ptr, size, align, 0, 0) },
        "cuMemAddressReserve",
    )?;
    Ok(ptr)
}

pub fn vmm_create(size: usize) -> Res<u64> {
    let pr = primary()?;
    bind()?;
    let prop = cu::CUmemAllocationProp {
        alloc_type: cu::CU_MEM_ALLOCATION_TYPE_PINNED,
        requestedHandleTypes: 0,
        location: cu::CUmemLocation {
            loc_type: cu::CU_MEM_LOCATION_TYPE_DEVICE,
            id: pr.dev,
        },
        win32HandleMetaData: std::ptr::null_mut(),
        allocFlags: [0; 8],
    };
    let mut handle: cu::CUmemGenericAllocationHandle = 0;
    check(unsafe { cu::cuMemCreate(&mut handle, size, &prop, 0) }, "cuMemCreate")?;
    Ok(handle)
}

pub fn vmm_map(va: u64, size: usize, handle: u64) -> Res<()> {
    let pr = primary()?;
    bind()?;
    check(unsafe { cu::cuMemMap(va, size, 0, handle, 0) }, "cuMemMap")?;
    let desc = cu::CUmemAccessDesc {
        location: cu::CUmemLocation {
            loc_type: cu::CU_MEM_LOCATION_TYPE_DEVICE,
            id: pr.dev,
        },
        flags: cu::CU_MEM_ACCESS_FLAGS_PROT_READWRITE,
    };
    check(unsafe { cu::cuMemSetAccess(va, size, &desc, 1) }, "cuMemSetAccess")
}

pub fn vmm_unmap(va: u64, size: usize) -> Res<()> {
    bind()?;
    check(unsafe { cu::cuMemUnmap(va, size) }, "cuMemUnmap")
}

pub fn vmm_release(handle: u64) -> Res<()> {
    check(unsafe { cu::cuMemRelease(handle) }, "cuMemRelease")
}

pub fn vmm_free(va: u64, size: usize) -> Res<()> {
    check(unsafe { cu::cuMemAddressFree(va, size) }, "cuMemAddressFree")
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
    fn cuda135_graph_and_vmm_abi_layout() {
        // Verified directly against /usr/local/cuda/include/cuda.h (CUDA 13.5, CUDA_VERSION 13050)
        assert_eq!(size_of::<cu::CUDA_KERNEL_NODE_PARAMS_v2>(), 72);
        assert_eq!(offset_of!(cu::CUDA_KERNEL_NODE_PARAMS_v2, func), 0);
        assert_eq!(offset_of!(cu::CUDA_KERNEL_NODE_PARAMS_v2, gridDimX), 8);
        assert_eq!(offset_of!(cu::CUDA_KERNEL_NODE_PARAMS_v2, blockDimX), 20);
        assert_eq!(offset_of!(cu::CUDA_KERNEL_NODE_PARAMS_v2, sharedMemBytes), 32);
        assert_eq!(offset_of!(cu::CUDA_KERNEL_NODE_PARAMS_v2, kernelParams), 40);
        assert_eq!(offset_of!(cu::CUDA_KERNEL_NODE_PARAMS_v2, extra), 48);
        assert_eq!(offset_of!(cu::CUDA_KERNEL_NODE_PARAMS_v2, kern), 56);
        assert_eq!(offset_of!(cu::CUDA_KERNEL_NODE_PARAMS_v2, ctx), 64);

        assert_eq!(size_of::<cu::CUgraphNodeParams>(), 256);
        assert_eq!(align_of::<cu::CUgraphNodeParams>(), 8);
        assert_eq!(offset_of!(cu::CUgraphNodeParams, node_type), 0);
        assert_eq!(offset_of!(cu::CUgraphNodeParams, payload), 16);

        assert_eq!(size_of::<cu::CUDA_MEMCPY_BATCH_NODE_PARAMS>(), 64);
        assert_eq!(offset_of!(cu::CUDA_MEMCPY_BATCH_NODE_PARAMS, count), 0);
        assert_eq!(offset_of!(cu::CUDA_MEMCPY_BATCH_NODE_PARAMS, dsts), 8);
        assert_eq!(offset_of!(cu::CUDA_MEMCPY_BATCH_NODE_PARAMS, srcs), 16);
        assert_eq!(offset_of!(cu::CUDA_MEMCPY_BATCH_NODE_PARAMS, sizes), 24);
        assert_eq!(offset_of!(cu::CUDA_MEMCPY_BATCH_NODE_PARAMS, attrs), 32);
        assert_eq!(offset_of!(cu::CUDA_MEMCPY_BATCH_NODE_PARAMS, attrsIdxs), 40);
        assert_eq!(offset_of!(cu::CUDA_MEMCPY_BATCH_NODE_PARAMS, numAttrs), 48);
        assert_eq!(offset_of!(cu::CUDA_MEMCPY_BATCH_NODE_PARAMS, ctx), 56);

        assert_eq!(size_of::<cu::CUmemcpyAttributes>(), 24);
        assert_eq!(offset_of!(cu::CUmemcpyAttributes, srcAccessOrder), 0);
        assert_eq!(offset_of!(cu::CUmemcpyAttributes, srcLocHint), 4);
        assert_eq!(offset_of!(cu::CUmemcpyAttributes, dstLocHint), 12);
        assert_eq!(offset_of!(cu::CUmemcpyAttributes, flags), 20);

        assert_eq!(size_of::<cu::CUDA_CONDITIONAL_NODE_PARAMS>(), 32);
        assert_eq!(offset_of!(cu::CUDA_CONDITIONAL_NODE_PARAMS, handle), 0);
        assert_eq!(offset_of!(cu::CUDA_CONDITIONAL_NODE_PARAMS, cond_type), 8);
        assert_eq!(offset_of!(cu::CUDA_CONDITIONAL_NODE_PARAMS, size), 12);
        assert_eq!(offset_of!(cu::CUDA_CONDITIONAL_NODE_PARAMS, phGraph_out), 16);
        assert_eq!(offset_of!(cu::CUDA_CONDITIONAL_NODE_PARAMS, ctx), 24);

        assert_eq!(size_of::<cu::CUgraphEdgeData>(), 8);
        assert_eq!(size_of::<cu::CUDA_MEMSET_NODE_PARAMS_v2>(), 48);
        assert_eq!(size_of::<cu::CUDA_MEMCPY3D>(), 200);
        assert_eq!(offset_of!(cu::CUDA_MEMCPY3D, dstXInBytes), 88);
        assert_eq!(offset_of!(cu::CUDA_MEMCPY3D, WidthInBytes), 176);
        assert_eq!(size_of::<cu::CUDA_MEMCPY_NODE_PARAMS>(), 216);

        assert_eq!(size_of::<cu::CUDA_GRAPH_INSTANTIATE_PARAMS>(), 32);
        assert_eq!(offset_of!(cu::CUDA_GRAPH_INSTANTIATE_PARAMS, hUploadStream), 8);
        assert_eq!(offset_of!(cu::CUDA_GRAPH_INSTANTIATE_PARAMS, hErrNode_out), 16);
        assert_eq!(offset_of!(cu::CUDA_GRAPH_INSTANTIATE_PARAMS, result_out), 24);

        assert_eq!(size_of::<cu::CUgraphExecUpdateResultInfo>(), 24);
        assert_eq!(size_of::<cu::CUtensorMap>(), 128);
        assert_eq!(align_of::<cu::CUtensorMap>(), 128);
        assert_eq!(size_of::<cu::CUmemAllocationProp>(), 32);
        assert_eq!(size_of::<cu::CUmemAccessDesc>(), 12);
        assert_eq!(offset_of!(cu::CUdeviceUpdatableKernelNode, deviceUpdatable), 0);
        assert_eq!(offset_of!(cu::CUdeviceUpdatableKernelNode, devNode), 8);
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
