// SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//! Raw CUDA driver API types, constants, `#[repr(C)]` ABI structs, and dynamic `dlopen`/`dlsym`
//! loader for `libcuda.so.1` (CUDA 12.x/13.5, zero build-time headers required).

/// The driver API Sleek uses: types, constants and entry points, resolved once from `libcuda.so.1`.
#[allow(non_snake_case, non_camel_case_types, non_upper_case_globals)]
pub(super) mod cu {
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
    pub type CUgreenCtx = *mut c_void;
    pub type CUdevResourceDesc = *mut c_void;
    pub type CUgraphConditionalHandle = u64;
    pub type CUgraphDeviceNode = *mut c_void;
    pub type CUmemGenericAllocationHandle = u64;
    pub type CUdevice_attribute = c_int;
    pub type CUlimit = c_uint;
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
    pub const CUDA_ERROR_NO_DEVICE: CUresult = 100;
    pub const CUDA_ERROR_NOT_READY: CUresult = 600;
    pub const CUDA_ERROR_NOT_SUPPORTED: CUresult = 801;
    pub const CUDA_ERROR_STREAM_CAPTURE_IMPLICIT: CUresult = 906;
    pub const CUDA_ERROR_INVALID_RESOURCE_CONFIGURATION: CUresult = 915;
    pub const CU_EVENT_DEFAULT: c_uint = 0x0;
    pub const CU_EVENT_DISABLE_TIMING: c_uint = 0x2;
    pub const CU_STREAM_DEFAULT: c_uint = 0x0;
    pub const CU_STREAM_NON_BLOCKING: c_uint = 0x1;
    pub const CU_STREAM_CAPTURE_STATUS_ACTIVE: CUstreamCaptureStatus = 1;
    pub const CU_MEMHOSTALLOC_PORTABLE: c_uint = 0x1;
    pub const CU_MEMORYTYPE_HOST: CUmemorytype = 0x1;
    pub const CU_MEMORYTYPE_DEVICE: CUmemorytype = 0x2;
    pub const CU_MEMORYTYPE_UNIFIED: CUmemorytype = 0x4;
    pub const CU_POINTER_ATTRIBUTE_MEMORY_TYPE: CUpointer_attribute = 2;
    pub const CU_POINTER_ATTRIBUTE_LOCALITY_DOMAIN_ORDINAL: CUpointer_attribute = 22;
    pub const CU_MEMPOOL_ATTR_RELEASE_THRESHOLD: CUmemPool_attribute = 4;
    pub const CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT: CUmemPool_attribute = 5;
    pub const CU_MEMPOOL_ATTR_RESERVED_MEM_HIGH: CUmemPool_attribute = 6;
    pub const CU_MEMPOOL_ATTR_USED_MEM_CURRENT: CUmemPool_attribute = 7;
    pub const CU_MEMPOOL_ATTR_USED_MEM_HIGH: CUmemPool_attribute = 8;
    pub const CU_MEMPOOL_ATTR_LOCALITY_DOMAIN_ID: CUmemPool_attribute = 15;
    pub const CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: CUdevice_attribute = 16;
    pub const CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN: CUdevice_attribute = 97;
    pub const CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE: CUdevice_attribute = 108;
    pub const CU_DEVICE_ATTRIBUTE_MAX_ACCESS_POLICY_WINDOW_SIZE: CUdevice_attribute = 109;
    pub const CU_DEVICE_ATTRIBUTE_LOCALITY_DOMAIN_COUNT: CUdevice_attribute = 149;
    pub const CU_DEVICE_ATTRIBUTE_LOCALITY_DOMAIN_MULTIPROCESSOR_COUNT: CUdevice_attribute = 157;
    pub const CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_WITH_LOCALIZED_MEMORY_SUPPORTED: CUdevice_attribute = 161;
    pub const CU_LIMIT_PERSISTING_L2_CACHE_SIZE: CUlimit = 0x06;

    // Green contexts & SM resource partitioning (CUDA 12.4+/13.5)
    pub const CU_GREEN_CTX_DEFAULT_STREAM: c_uint = 0x1;
    pub const CU_DEV_RESOURCE_TYPE_SM: c_uint = 1;
    pub const CU_DEV_RESOURCE_TYPE_WORKQUEUE_CONFIG: c_uint = 1000;
    pub const CU_DEV_SM_RESOURCE_GROUP_DEFAULT: c_uint = 0;
    pub const CU_DEV_SM_RESOURCE_GROUP_BACKFILL: c_uint = 0x1;
    pub const CU_DEV_SM_RESOURCE_GROUP_LOCALITY_DOMAIN_ID: c_uint = 0x1 << 1;
    pub const CU_DEV_SM_RESOURCE_GROUP_LOCALITY_DOMAIN_SUPPLEMENTAL_SMS: c_uint = 0x1 << 2;
    pub const CU_DEV_SM_RESOURCE_GROUP_LOCALITY_DOMAIN_ID_ANY: c_uint = u32::MAX;
    pub const CU_WORKQUEUE_SCOPE_GREEN_CTX_BALANCED: c_uint = 1;
    // Rubin DSMEM locality cluster scheduling policy (CUDA 13.5 driver ABI)
    #[allow(dead_code)]
    pub const CU_CLUSTER_SCHEDULING_POLICY_RUBIN_DSMEM_LOCALITY: c_uint = 3;
    pub const CU_GRAPH_CHILD_GRAPH_OWNERSHIP_CLONE: c_int = 0;
    pub const CU_LAUNCH_ATTRIBUTE_ACCESS_POLICY_WINDOW: c_uint = 1;
    pub const CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION: c_uint = 4;
    pub const CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION: c_uint = 6;
    pub const CU_LAUNCH_ATTRIBUTE_DEVICE_UPDATABLE_KERNEL_NODE: c_uint = 13;
    pub const CU_ACCESS_PROPERTY_NORMAL: c_uint = 0;
    pub const CU_ACCESS_PROPERTY_STREAMING: c_uint = 1;
    pub const CU_ACCESS_PROPERTY_PERSISTING: c_uint = 2;
    pub const CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES: c_int = 8;
    pub const CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED: c_int = 14;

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

    // Memcpy batch & memory location attributes
    pub const CU_MEMCPY_SRC_ACCESS_ORDER_STREAM: c_uint = 1;
    pub const CU_MEM_LOCATION_TYPE_NONE: c_uint = 0;
    pub const CU_MEM_LOCATION_TYPE_DEVICE: c_uint = 1;
    pub const CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN: c_uint = 6;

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

    /// Localized device + locality domain identifier inside `CUmemLocation`.
    #[repr(C)]
    #[derive(Copy, Clone, Default)]
    pub struct CUmemLocationLocalized {
        pub deviceId: u8,
        pub localityDomainId: u8,
        pub _pad: [u8; 2],
    }

    /// `CUmemLocation` payload union (4 B).
    #[repr(C)]
    #[derive(Copy, Clone)]
    pub union CUmemLocationId {
        pub id: c_int,
        pub localized: CUmemLocationLocalized,
    }

    /// `CUmemLocation` (8 B, CUDA 13.5 `CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN` compatible).
    #[repr(C)]
    #[derive(Copy, Clone)]
    pub struct CUmemLocation {
        pub loc_type: c_uint,
        pub u: CUmemLocationId,
    }

    impl CUmemLocation {
        #[inline]
        pub fn none() -> Self {
            Self {
                loc_type: CU_MEM_LOCATION_TYPE_NONE,
                u: CUmemLocationId { id: 0 },
            }
        }
        #[inline]
        pub fn device(dev: CUdevice) -> Self {
            Self {
                loc_type: CU_MEM_LOCATION_TYPE_DEVICE,
                u: CUmemLocationId { id: dev },
            }
        }
        #[inline]
        pub fn localized(dev: CUdevice, locality_domain: u8) -> Self {
            Self {
                loc_type: CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN,
                u: CUmemLocationId {
                    localized: CUmemLocationLocalized {
                        deviceId: dev as u8,
                        localityDomainId: locality_domain,
                        _pad: [0, 0],
                    },
                },
            }
        }
    }

    /// `CUmemPoolProps` (88 B, align 8, CUDA 13.5).
    #[repr(C)]
    #[derive(Copy, Clone)]
    pub struct CUmemPoolProps {
        pub allocType: c_uint,
        pub handleTypes: c_uint,
        pub location: CUmemLocation,
        pub win32SecurityAttributes: *mut c_void,
        pub maxSize: usize,
        pub usage: u16,
        pub gpuDirectRDMACapable: u8,
        pub reserved: [u8; 53],
    }

    /// `CUdevSmResource` (20 B, CUDA 13.5).
    #[repr(C)]
    #[derive(Copy, Clone, Default)]
    pub struct CUdevSmResource {
        pub smCount: c_uint,
        pub minSmPartitionSize: c_uint,
        pub smCoscheduledAlignment: c_uint,
        pub flags: c_uint,
        pub localityDomainId: c_uint,
    }

    /// `CUdevWorkqueueConfigResource` (12 B, CUDA 13.5).
    #[repr(C)]
    #[derive(Copy, Clone, Default)]
    pub struct CUdevWorkqueueConfigResource {
        pub device: CUdevice,
        pub wqConcurrencyLimit: c_uint,
        pub sharingScope: c_uint,
    }

    /// Payload union inside `CUdevResource` (40 B = `RESOURCE_ABI_BYTES`).
    #[repr(C)]
    #[derive(Copy, Clone)]
    pub union CUdevResourceUnion {
        pub sm: CUdevSmResource,
        pub wqConfig: CUdevWorkqueueConfigResource,
        #[allow(dead_code)]
        pub oversize: [u8; 40],
    }

    /// `CUdevResource` (144 B, align 8, CUDA 13.5).
    #[repr(C)]
    #[derive(Copy, Clone)]
    pub struct CUdevResource {
        pub res_type: c_uint,
        pub _internal_padding: [u8; 92],
        pub payload: CUdevResourceUnion,
        pub nextResource: *mut CUdevResource,
    }

    /// `CU_DEV_SM_RESOURCE_GROUP_PARAMS` (64 B, align 4, CUDA 13.5).
    #[repr(C)]
    #[derive(Copy, Clone, Default)]
    pub struct CU_DEV_SM_RESOURCE_GROUP_PARAMS {
        pub smCount: c_uint,
        pub coscheduledSmCount: c_uint,
        pub preferredCoscheduledSmCount: c_uint,
        pub flags: c_uint,
        pub localityDomainId: c_uint,
        pub reserved: [c_uint; 11],
    }

    /// `CUDA_CHILD_GRAPH_NODE_PARAMS` (16 B, align 8).
    #[repr(C)]
    #[derive(Copy, Clone)]
    pub struct CUDA_CHILD_GRAPH_NODE_PARAMS {
        pub graph: CUgraph,
        pub ownership: c_int,
        pub _pad: c_int,
    }

    /// `CUDA_EVENT_RECORD_NODE_PARAMS` (16 B, align 8).
    #[repr(C)]
    #[derive(Copy, Clone)]
    pub struct CUDA_EVENT_RECORD_NODE_PARAMS {
        pub event: CUevent,
        pub ctx: CUcontext,
    }

    /// `CUDA_EVENT_WAIT_NODE_PARAMS` (8 B, align 8).
    #[repr(C)]
    #[derive(Copy, Clone)]
    pub struct CUDA_EVENT_WAIT_NODE_PARAMS {
        pub event: CUevent,
    }

    /// `CUDA_HOST_NODE_PARAMS_v2` (32 B, align 8).
    #[allow(dead_code)]
    #[repr(C)]
    #[derive(Copy, Clone)]
    pub struct CUDA_HOST_NODE_PARAMS_v2 {
        pub func: *mut c_void,
        pub userData: *mut c_void,
        pub syncMode: c_uint,
        pub _pad: c_uint,
        pub ctx: CUcontext,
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
        #[allow(dead_code)]
        pub reserved1: [i64; 29],
        pub kernel: CUDA_KERNEL_NODE_PARAMS_v2,
        pub memcpy: CUDA_MEMCPY_NODE_PARAMS,
        pub memset: CUDA_MEMSET_NODE_PARAMS_v2,
        #[allow(dead_code)]
        pub host: CUDA_HOST_NODE_PARAMS_v2,
        pub childGraph: CUDA_CHILD_GRAPH_NODE_PARAMS,
        pub eventWait: CUDA_EVENT_WAIT_NODE_PARAMS,
        pub eventRecord: CUDA_EVENT_RECORD_NODE_PARAMS,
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
                lib: usize,
                $( $name: unsafe extern "C" fn($($ty),*) -> CUresult, )*
                $( $oname: Option<unsafe extern "C" fn($($oty),*) -> CUresult>, )*
            }

            fn load() -> Result<Api, String> {
                // SAFETY: dlopen/dlsym with NUL-terminated names; each symbol matches its CUDA driver API signature.
                unsafe {
                    let lib = libc::dlopen(c"libcuda.so.1".as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL);
                    if lib.is_null() {
                        let e = libc::dlerror();
                        let why = if e.is_null() {
                            "unknown".into()
                        } else {
                            CStr::from_ptr(e).to_string_lossy().into_owned()
                        };
                        return Err(format!("libcuda.so.1 could not be loaded: {why}"));
                    }
                    Ok(Api {
                        lib: lib as usize,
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
                #[allow(dead_code)]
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

    /// The already-loaded `libcuda.so.1` `dlopen` handle for sibling driver modules.
    pub fn lib_handle() -> Option<*mut c_void> {
        api().map(|a| a.lib as *mut c_void)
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
            cuTensorMapReplaceAddress = "cuTensorMapReplaceAddress" (tmap: *mut CUtensorMap, addr: *mut c_void);
            cuMemcpyBatchAsync_v2 = "cuMemcpyBatchAsync_v2" (
                dsts: *mut CUdeviceptr, srcs: *mut CUdeviceptr, sizes: *mut usize, count: usize,
                attrs: *mut CUmemcpyAttributes, attrs_idxs: *mut usize, num_attrs: usize, s: CUstream
            );
            cuMemGetAllocationGranularity = "cuMemGetAllocationGranularity" (gran: *mut usize, prop: *const CUmemAllocationProp, opt: c_uint);
            cuMemAddressReserve = "cuMemAddressReserve" (ptr: *mut CUdeviceptr, size: usize, align: usize, addr: CUdeviceptr, flags: u64);
            cuMemCreate = "cuMemCreate" (handle: *mut CUmemGenericAllocationHandle, size: usize, prop: *const CUmemAllocationProp, flags: u64);
            cuMemMap = "cuMemMap" (ptr: CUdeviceptr, size: usize, offset: usize, handle: CUmemGenericAllocationHandle, flags: u64);
            cuMemSetAccess = "cuMemSetAccess" (ptr: CUdeviceptr, size: usize, desc: *const CUmemAccessDesc, count: usize);
            cuMemUnmap = "cuMemUnmap" (ptr: CUdeviceptr, size: usize);
            cuMemRelease = "cuMemRelease" (handle: CUmemGenericAllocationHandle);
            cuMemAddressFree = "cuMemAddressFree" (ptr: CUdeviceptr, size: usize);
            // CUDA 12.4+/13.5 Green Contexts & Locality Domains
            cuDeviceGetDevResource = "cuDeviceGetDevResource" (dev: CUdevice, res: *mut CUdevResource, res_type: c_uint);
            cuGreenCtxGetDevResource = "cuGreenCtxGetDevResource" (gctx: CUgreenCtx, res: *mut CUdevResource, res_type: c_uint);
            cuDevSmResourceSplit = "cuDevSmResourceSplit" (
                result: *mut CUdevResource, nb_groups: c_uint, input: *const CUdevResource,
                remainder: *mut CUdevResource, flags: c_uint, group_params: *mut CU_DEV_SM_RESOURCE_GROUP_PARAMS
            );
            cuDevResourceGenerateDesc = "cuDevResourceGenerateDesc" (
                desc: *mut CUdevResourceDesc, resources: *mut CUdevResource, nb_resources: c_uint
            );
            cuGreenCtxCreate = "cuGreenCtxCreate" (
                gctx: *mut CUgreenCtx, desc: CUdevResourceDesc, dev: CUdevice, flags: c_uint
            );
            cuGreenCtxDestroy = "cuGreenCtxDestroy" (gctx: CUgreenCtx);
            cuGreenCtxGetId = "cuGreenCtxGetId" (gctx: CUgreenCtx, id: *mut u64);
            cuGreenCtxStreamCreate = "cuGreenCtxStreamCreate" (
                s: *mut CUstream, gctx: CUgreenCtx, flags: c_uint, priority: c_int
            );
            cuCtxFromGreenCtx = "cuCtxFromGreenCtx" (ctx: *mut CUcontext, gctx: CUgreenCtx);
            cuStreamGetCtx_v2 = "cuStreamGetCtx_v2" (s: CUstream, ctx: *mut CUcontext, gctx: *mut CUgreenCtx);
            cuGreenCtxRecordEvent = "cuGreenCtxRecordEvent" (gctx: CUgreenCtx, ev: CUevent);
            cuGreenCtxWaitEvent = "cuGreenCtxWaitEvent" (gctx: CUgreenCtx, ev: CUevent);
            // Localized memory pools
            cuMemPoolCreate = "cuMemPoolCreate" (pool: *mut CUmemoryPool, props: *const CUmemPoolProps);
            cuMemPoolDestroy = "cuMemPoolDestroy" (pool: CUmemoryPool);
            cuMemAllocFromPoolAsync = "cuMemAllocFromPoolAsync" (
                ptr: *mut CUdeviceptr, nbytes: usize, pool: CUmemoryPool, s: CUstream
            );
            // Unified / flexible graph node enable & update
            cuGraphNodeSetEnabled = "cuGraphNodeSetEnabled" (e: CUgraphExec, n: CUgraphNode, enabled: c_uint);
            cuGraphNodeGetEnabled = "cuGraphNodeGetEnabled" (e: CUgraphExec, n: CUgraphNode, enabled: *mut c_uint);
            cuGraphExecChildGraphNodeSetParams = "cuGraphExecChildGraphNodeSetParams" (e: CUgraphExec, n: CUgraphNode, child: CUgraph);
            cuGraphExecEventRecordNodeSetEvent = "cuGraphExecEventRecordNodeSetEvent" (e: CUgraphExec, n: CUgraphNode, ev: CUevent);
            cuGraphExecEventWaitNodeSetEvent = "cuGraphExecEventWaitNodeSetEvent" (e: CUgraphExec, n: CUgraphNode, ev: CUevent);
            // L2 persisting cache carve-out limits & graph memory trim
            cuCtxSetLimit = "cuCtxSetLimit" (limit: CUlimit, value: usize);
            cuCtxGetLimit = "cuCtxGetLimit" (pvalue: *mut usize, limit: CUlimit);
            cuDeviceGraphMemTrim = "cuDeviceGraphMemTrim" (device: CUdevice);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::cu;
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
        // Verified against /usr/local/cuda/include/cuda.h (CUaccessProperty_enum, CUlimit_enum, CUdevice_attribute_enum)
        assert_eq!(cu::CU_ACCESS_PROPERTY_NORMAL, 0);
        assert_eq!(cu::CU_ACCESS_PROPERTY_STREAMING, 1);
        assert_eq!(cu::CU_ACCESS_PROPERTY_PERSISTING, 2);
        assert_eq!(cu::CU_LIMIT_PERSISTING_L2_CACHE_SIZE, 0x06);
        assert_eq!(cu::CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE, 108);
        assert_eq!(cu::CU_DEVICE_ATTRIBUTE_MAX_ACCESS_POLICY_WINDOW_SIZE, 109);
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
        // Verified against /usr/local/cuda/include/cuda.h CUfunction_attribute_enum
        assert_eq!(cu::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 8);
        assert_eq!(cu::CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED, 14);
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
    fn cuda135_locality_and_green_ctx_abi_layout() {
        // Exact sizes & field offsets verified via gcc against /usr/local/cuda/include/cuda.h (CUDA 13.5)
        assert_eq!(size_of::<cu::CUdevSmResource>(), 20);
        assert_eq!(offset_of!(cu::CUdevSmResource, smCount), 0);
        assert_eq!(offset_of!(cu::CUdevSmResource, minSmPartitionSize), 4);
        assert_eq!(offset_of!(cu::CUdevSmResource, smCoscheduledAlignment), 8);
        assert_eq!(offset_of!(cu::CUdevSmResource, flags), 12);
        assert_eq!(offset_of!(cu::CUdevSmResource, localityDomainId), 16);

        assert_eq!(size_of::<cu::CUdevWorkqueueConfigResource>(), 12);
        assert_eq!(offset_of!(cu::CUdevWorkqueueConfigResource, device), 0);
        assert_eq!(offset_of!(cu::CUdevWorkqueueConfigResource, wqConcurrencyLimit), 4);
        assert_eq!(offset_of!(cu::CUdevWorkqueueConfigResource, sharingScope), 8);

        assert_eq!(size_of::<cu::CUdevResource>(), 144);
        assert_eq!(align_of::<cu::CUdevResource>(), 8);
        assert_eq!(offset_of!(cu::CUdevResource, res_type), 0);
        assert_eq!(offset_of!(cu::CUdevResource, payload), 96);
        assert_eq!(offset_of!(cu::CUdevResource, nextResource), 136);

        assert_eq!(size_of::<cu::CU_DEV_SM_RESOURCE_GROUP_PARAMS>(), 64);
        assert_eq!(offset_of!(cu::CU_DEV_SM_RESOURCE_GROUP_PARAMS, smCount), 0);
        assert_eq!(offset_of!(cu::CU_DEV_SM_RESOURCE_GROUP_PARAMS, coscheduledSmCount), 4);
        assert_eq!(
            offset_of!(cu::CU_DEV_SM_RESOURCE_GROUP_PARAMS, preferredCoscheduledSmCount),
            8
        );
        assert_eq!(offset_of!(cu::CU_DEV_SM_RESOURCE_GROUP_PARAMS, flags), 12);
        assert_eq!(offset_of!(cu::CU_DEV_SM_RESOURCE_GROUP_PARAMS, localityDomainId), 16);

        assert_eq!(size_of::<cu::CUmemLocation>(), 8);
        assert_eq!(offset_of!(cu::CUmemLocation, loc_type), 0);
        assert_eq!(offset_of!(cu::CUmemLocation, u), 4);
        assert_eq!(offset_of!(cu::CUmemLocationLocalized, deviceId), 0);
        assert_eq!(offset_of!(cu::CUmemLocationLocalized, localityDomainId), 1);

        assert_eq!(size_of::<cu::CUmemPoolProps>(), 88);
        assert_eq!(align_of::<cu::CUmemPoolProps>(), 8);
        assert_eq!(offset_of!(cu::CUmemPoolProps, allocType), 0);
        assert_eq!(offset_of!(cu::CUmemPoolProps, handleTypes), 4);
        assert_eq!(offset_of!(cu::CUmemPoolProps, location), 8);
        assert_eq!(offset_of!(cu::CUmemPoolProps, win32SecurityAttributes), 16);
        assert_eq!(offset_of!(cu::CUmemPoolProps, maxSize), 24);
        assert_eq!(offset_of!(cu::CUmemPoolProps, usage), 32);
        assert_eq!(offset_of!(cu::CUmemPoolProps, gpuDirectRDMACapable), 34);

        assert_eq!(size_of::<cu::CUDA_CHILD_GRAPH_NODE_PARAMS>(), 16);
        assert_eq!(offset_of!(cu::CUDA_CHILD_GRAPH_NODE_PARAMS, graph), 0);
        assert_eq!(offset_of!(cu::CUDA_CHILD_GRAPH_NODE_PARAMS, ownership), 8);
        assert_eq!(size_of::<cu::CUDA_EVENT_RECORD_NODE_PARAMS>(), 16);
        assert_eq!(offset_of!(cu::CUDA_EVENT_RECORD_NODE_PARAMS, event), 0);
        assert_eq!(offset_of!(cu::CUDA_EVENT_RECORD_NODE_PARAMS, ctx), 8);
        assert_eq!(size_of::<cu::CUDA_EVENT_WAIT_NODE_PARAMS>(), 8);
        assert_eq!(size_of::<cu::CUDA_HOST_NODE_PARAMS_v2>(), 32);
        assert_eq!(offset_of!(cu::CUDA_HOST_NODE_PARAMS_v2, ctx), 24);
        assert_eq!(size_of::<cu::CUgraphNodeParams>(), 256);
    }
}
