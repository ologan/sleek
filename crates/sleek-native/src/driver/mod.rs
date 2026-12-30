// SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//! The CUDA driver, wrapped. This is one of the FFI modules (with `centry`, `ffi`, and `files`): every
//! `unsafe` call to the driver lives here, behind a safe function that checks the result and returns a
//! `CuError` carrying the driver's error name.
//!
//! The driver is loaded at run time (`dlopen("libcuda.so.1")`, once). The entry points Sleek calls are
//! declared in `ffi::cu` by hand: their C signatures and constants as documented in `cuda.h` (CUDA 13),
//! with the versioned symbol each name resolves to (for example `cuMemGetInfo` is `cuMemGetInfo_v2`).
//! No CUDA header or toolkit is needed to build.
//!
//! Context: the process-wide **primary context** of device 0 (`cuDevicePrimaryCtxRetain`), the one the CUDA
//! runtime (and so torch) uses, made current on each thread that calls in. It is retained once and never
//! released.
//!
//! Thread safety: every function here may be called from any thread; the driver serialises what it must.

mod context;
mod ffi;
mod graph;
mod graph_nodes;
mod locality;
mod memory;
mod module;
mod multicast;
mod nccl;
mod streams;
mod vmm;

use ffi::cu;
use std::ffi::{CStr, c_char};

pub use context::{
    attribute, bind, bind_if_available, device_count, device_graph_mem_trim, device_name, get_persisting_l2_cache_size,
    is_initialized, mem_get_info, primary_device_ordinal, set_persisting_l2_cache_size, synchronize, total_memory,
};
pub use graph::{
    GraphEdgeMeta, begin_capture, end_capture, graph_add_dependencies, graph_create, graph_debug_dot_print,
    graph_destroy, graph_destroy_deferred, graph_exec_destroy, graph_exec_update, graph_get_edges, graph_get_nodes,
    graph_instantiate, graph_instantiate_ex, graph_launch, graph_node_count, graph_node_summary, graph_node_type,
    graph_node_type_name, graph_remove_dependencies, graph_upload,
};
pub use graph_nodes::{
    KernelNodeSnapshot, graph_add_child_graph_node, graph_add_conditional_node, graph_add_event_record_node,
    graph_add_event_wait_node, graph_add_kernel_node, graph_add_memcpy_1d_node, graph_add_memcpy_batch_node,
    graph_add_memset_1d_node, graph_conditional_handle_create, graph_exec_child_graph_node_set_params,
    graph_exec_event_record_node_set_event, graph_exec_event_wait_node_set_event, graph_exec_kernel_node_set_params,
    graph_exec_memcpy_node_set_1d, graph_exec_memset_node_set_1d, graph_exec_update_memcpy_batch_node,
    graph_kernel_node_set_device_updatable, graph_kernel_node_snapshot, graph_memcpy_batch_snapshot,
    graph_memcpy_node_snapshot, graph_memset_node_snapshot, graph_node_get_enabled, graph_node_set_enabled,
    tma_replace_address,
};
pub use locality::{
    SmGroupSpec, SmResourceInfo, device_sm_resource, discover_sm_split, gpudirect_rdma_localized_supported,
    green_ctx_create, green_ctx_destroy, green_ctx_record_event, green_ctx_stream_create, green_ctx_wait_event,
    locality_domain_count, locality_domain_sm_count, split_sm_resources, stream_get_green_ctx,
};
pub use memory::{
    alloc_async, alloc_from_pool_async, free_async, host_alloc, host_free, memcpy, memcpy_batch_async, memcpy2d,
    mempool_create_localized, mempool_destroy, mempool_get_locality_domain, mempool_get_u64_attr, mempool_trim_handle,
    memset, memset2d, pointer_locality_domain, pointer_memory_type, pool_attribute, pool_reset_high, pool_trim,
};
pub use module::{
    func_param_layout, launch_kernel_bytes, max_active_clusters, module_get_function, module_load_data, module_unload,
};
pub use multicast::{
    CU_MEM_HANDLE_TYPE_NONE, MulticastGroupHandle, MulticastRankHandle, alloc_on_device, device_can_access_peer,
    device_enable_peer_access, device_multicast_supported, device_name_for, device_set_current, device_synchronize_on,
    device_unified_addressing, free_on_device, launch_on_device_packed, launch_on_device_params, memcpy_dtoh_on_device,
    memcpy_htod_on_device, memcpy_on_device, module_get_function_on_device, module_load_on_device,
    module_unload_on_device, multicast_granularity, multicast_symbols_available, stream_create_on_device,
    stream_destroy_on_device, stream_synchronize_on_device,
};
pub use nccl::{
    NcclCommHandle, NcclError, nccl_available, nccl_get_unique_id, nccl_group_end, nccl_group_start, nccl_version,
    parse_nccl_dtype, parse_nccl_redop,
};
pub use streams::{
    event_create, event_destroy, event_elapsed_ms, event_query, event_record, event_synchronize, stream_capture_id,
    stream_capture_status, stream_capturing_node_count, stream_create, stream_destroy, stream_query,
    stream_reset_l2_window, stream_set_l2_window, stream_synchronize, stream_wait_event,
};
pub use vmm::{
    vmm_create_localized, vmm_free, vmm_granularity_localized, vmm_map, vmm_release, vmm_reserve, vmm_unmap,
};

pub type Stream = u64; // a CUstream handle as an integer (0: the legacy default stream)
pub type Event = u64;

#[derive(Debug, Clone)]
pub struct CuError {
    pub code: u32,
    pub name: String,
    pub what: &'static str,
}

impl CuError {
    pub fn new(code: u32, name: impl Into<String>, what: &'static str) -> Self {
        Self {
            code,
            name: name.into(),
            what,
        }
    }

    pub fn invalid_value(what: &'static str) -> Self {
        Self::new(cu::CUDA_ERROR_INVALID_VALUE, "CUDA_ERROR_INVALID_VALUE", what)
    }

    pub fn out_of_memory(what: &'static str) -> Self {
        Self::new(cu::CUDA_ERROR_OUT_OF_MEMORY, "CUDA_ERROR_OUT_OF_MEMORY", what)
    }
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
        Err(CuError::new(r, error_name(r), what))
    }
}

pub const ERROR_OUT_OF_MEMORY: u32 = cu::CUDA_ERROR_OUT_OF_MEMORY;
pub const ERROR_NOT_READY: u32 = cu::CUDA_ERROR_NOT_READY;

// Publicly exported CUDA constants for callers outside `driver/` (eliminating magic integers).
pub const CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT: i32 = cu::CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT;
pub const CU_MEMPOOL_ATTR_RESERVED_MEM_HIGH: i32 = cu::CU_MEMPOOL_ATTR_RESERVED_MEM_HIGH;
pub const CU_MEMPOOL_ATTR_USED_MEM_CURRENT: i32 = cu::CU_MEMPOOL_ATTR_USED_MEM_CURRENT;
pub const CU_MEMPOOL_ATTR_USED_MEM_HIGH: i32 = cu::CU_MEMPOOL_ATTR_USED_MEM_HIGH;
pub const CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: i32 = cu::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT;
pub const CU_ACCESS_PROPERTY_NORMAL: u32 = cu::CU_ACCESS_PROPERTY_NORMAL;
pub const CU_ACCESS_PROPERTY_STREAMING: u32 = cu::CU_ACCESS_PROPERTY_STREAMING;
pub const CU_ACCESS_PROPERTY_PERSISTING: u32 = cu::CU_ACCESS_PROPERTY_PERSISTING;
pub const CU_GRAPH_NODE_TYPE_KERNEL: u32 = cu::CU_GRAPH_NODE_TYPE_KERNEL;
pub const CU_GRAPH_COND_TYPE_IF: u32 = cu::CU_GRAPH_COND_TYPE_IF;
pub const CU_GRAPH_COND_TYPE_WHILE: u32 = cu::CU_GRAPH_COND_TYPE_WHILE;
pub const CU_GRAPH_COND_TYPE_SWITCH: u32 = cu::CU_GRAPH_COND_TYPE_SWITCH;
pub const CU_DEV_SM_RESOURCE_GROUP_LOCALITY_DOMAIN_ID: u32 = cu::CU_DEV_SM_RESOURCE_GROUP_LOCALITY_DOMAIN_ID;
pub const CU_DEV_SM_RESOURCE_GROUP_LOCALITY_DOMAIN_SUPPLEMENTAL_SMS: u32 =
    cu::CU_DEV_SM_RESOURCE_GROUP_LOCALITY_DOMAIN_SUPPLEMENTAL_SMS;
pub const CU_DEV_SM_RESOURCE_GROUP_LOCALITY_DOMAIN_ID_ANY: u32 = cu::CU_DEV_SM_RESOURCE_GROUP_LOCALITY_DOMAIN_ID_ANY;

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
        (
            "green_contexts",
            has("cuDeviceGetDevResource")
                && has("cuDevSmResourceSplit")
                && has("cuDevResourceGenerateDesc")
                && has("cuGreenCtxCreate")
                && has("cuGreenCtxStreamCreate"),
        ),
        (
            "locality_domains",
            ver >= 13040 && has("cuDevSmResourceSplit") && has("cuGreenCtxCreate"),
        ),
        (
            "localized_mempool",
            ver >= 13040 && has("cuMemPoolCreate") && has("cuMemAllocFromPoolAsync"),
        ),
        (
            "localized_vmm",
            ver >= 13040 && has("cuMemAddressReserve") && has("cuMemCreate"),
        ),
        (
            "graph_node_enable",
            has("cuGraphNodeSetEnabled") && has("cuGraphNodeGetEnabled"),
        ),
        (
            "workqueue_config",
            has("cuDeviceGetDevResource") && has("cuDevResourceGenerateDesc"),
        ),
        ("graph_mem_trim", has("cuDeviceGraphMemTrim")),
        ("l2_persist_limit", has("cuCtxSetLimit") && has("cuCtxGetLimit")),
        ("multicast", multicast_symbols_available()),
        ("nccl", nccl_available()),
    ]
}
