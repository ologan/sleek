// SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//! CUDA graph node snapshotting, creation (`cuGraphAddNode_v2`), in-place executable updates,
//! conditional nodes, TMA address replacement, and per-node enable/disable control.

use super::context::{bind, primary};
use super::graph::{GraphEdgeMeta, graph_add_node_unified, resolve_node_ctx};
use super::module::{func_param_layout, kernel_param_layout};
use super::{CuError, Event, Res, check, cu};
use std::ffi::c_void;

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

/// Preserve a graph node's original `CUcontext` / `CUgreenCtx` during in-place executable updates
/// (CUDA forbids changing a node's context or Green Context in `cuGraphExecNodeSetParams`).
fn preserve_node_ctx(node: u64, expected_type: cu::CUgraphNodeType, fallback: cu::CUcontext) -> cu::CUcontext {
    let mut orig: cu::CUgraphNodeParams = unsafe { std::mem::zeroed() };
    if unsafe { cu::cuGraphNodeGetParams(node as cu::CUgraphNode, &mut orig) } == cu::CUDA_SUCCESS
        && orig.node_type == expected_type
    {
        let c = unsafe {
            match expected_type {
                cu::CU_GRAPH_NODE_TYPE_MEMCPY => orig.payload.memcpy.copyCtx,
                cu::CU_GRAPH_NODE_TYPE_MEMSET => orig.payload.memset.ctx,
                cu::CU_GRAPH_NODE_TYPE_MEMCPY_BATCH => orig.payload.memcpyBatch.ctx,
                cu::CU_GRAPH_NODE_TYPE_EVENT_RECORD => orig.payload.eventRecord.ctx,
                _ => std::ptr::null_mut(),
            }
        };
        if !c.is_null() {
            return c;
        }
    }
    fallback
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
        return Err(CuError::invalid_value("kernel node has null func and kern"));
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
    if cu::has_symbol("cuGraphExecNodeSetParams") {
        let mut np: cu::CUgraphNodeParams = unsafe { std::mem::zeroed() };
        np.node_type = cu::CU_GRAPH_NODE_TYPE_KERNEL;
        np.payload.kernel = p;
        return check(
            unsafe { cu::cuGraphExecNodeSetParams(exec as cu::CUgraphExec, node as cu::CUgraphNode, &mut np) },
            "cuGraphExecNodeSetParams(KERNEL)",
        );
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
    if cu::has_symbol("cuGraphExecNodeSetParams") {
        let node_ctx = preserve_node_ctx(node, cu::CU_GRAPH_NODE_TYPE_MEMCPY, pr.ctx as cu::CUcontext);
        let mut np: cu::CUgraphNodeParams = unsafe { std::mem::zeroed() };
        np.node_type = cu::CU_GRAPH_NODE_TYPE_MEMCPY;
        np.payload.memcpy = cu::CUDA_MEMCPY_NODE_PARAMS {
            flags: 0,
            reserved: 0,
            copyCtx: node_ctx,
            copyParams: p,
        };
        return check(
            unsafe { cu::cuGraphExecNodeSetParams(exec as cu::CUgraphExec, node as cu::CUgraphNode, &mut np) },
            "cuGraphExecNodeSetParams(MEMCPY)",
        );
    }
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
    if cu::has_symbol("cuGraphExecNodeSetParams") {
        let node_ctx = preserve_node_ctx(node, cu::CU_GRAPH_NODE_TYPE_MEMSET, pr.ctx as cu::CUcontext);
        let mut np: cu::CUgraphNodeParams = unsafe { std::mem::zeroed() };
        np.node_type = cu::CU_GRAPH_NODE_TYPE_MEMSET;
        np.payload.memset = cu::CUDA_MEMSET_NODE_PARAMS_v2 {
            dst,
            pitch: 0,
            value,
            elementSize: elem_size,
            width,
            height: 1,
            ctx: node_ctx,
        };
        return check(
            unsafe { cu::cuGraphExecNodeSetParams(exec as cu::CUgraphExec, node as cu::CUgraphNode, &mut np) },
            "cuGraphExecNodeSetParams(MEMSET)",
        );
    }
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
        return Err(CuError::invalid_value(
            "tma_replace_address(expected 128-byte CUtensorMap)",
        ));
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

/// Add a CUDA 13.5 Batched 1D Copy Node (`CU_GRAPH_NODE_TYPE_MEMCPY_BATCH = 14`) to `g`
/// (optionally pinned to a `CUgreenCtx` handle).
pub fn graph_add_memcpy_batch_node(
    g: u64,
    deps: &[u64],
    dsts: &[u64],
    srcs: &[u64],
    sizes: &[usize],
    green_ctx: Option<u64>,
) -> Res<u64> {
    if dsts.len() != srcs.len() || dsts.len() != sizes.len() || dsts.is_empty() {
        return Err(CuError::invalid_value("graph_add_memcpy_batch_node(invalid counts)"));
    }
    let ctx_handle = resolve_node_ctx(green_ctx)?;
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
        ctx: ctx_handle,
    };
    graph_add_node_unified(g, deps, None, &mut np, "cuGraphAddNode_v2(MEMCPY_BATCH)")
}

/// Dynamically update `dsts`, `srcs`, and `sizes` (size `0` disables individual copy) on an instantiated
/// CUDA 13.5 `MEMCPY_BATCH` node in one `cuGraphExecNodeSetParams` call (preserving original node context).
pub fn graph_exec_update_memcpy_batch_node(
    exec: u64,
    node: u64,
    dsts: &[u64],
    srcs: &[u64],
    sizes: &[usize],
) -> Res<()> {
    if dsts.len() != srcs.len() || dsts.len() != sizes.len() || dsts.is_empty() {
        return Err(CuError::invalid_value(
            "graph_exec_update_memcpy_batch_node(invalid counts)",
        ));
    }
    let pr = primary()?;
    bind()?;
    let node_ctx = preserve_node_ctx(node, cu::CU_GRAPH_NODE_TYPE_MEMCPY_BATCH, pr.ctx as cu::CUcontext);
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
        ctx: node_ctx,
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
        return Err(CuError::invalid_value("node is not CU_GRAPH_NODE_TYPE_MEMCPY_BATCH"));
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
    let ctx_handle = resolve_node_ctx(None)?;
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
        ctx: ctx_handle,
    };
    graph_add_node_unified(g, deps, dep_edges, &mut np, "cuGraphAddNode_v2(KERNEL)")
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
    let ctx_handle = resolve_node_ctx(None)?;
    let mut h: cu::CUgraphConditionalHandle = 0;
    let flags = if assign_default {
        cu::CU_GRAPH_COND_ASSIGN_DEFAULT
    } else {
        0
    };
    check(
        unsafe { cu::cuGraphConditionalHandleCreate(&mut h, g as cu::CUgraph, ctx_handle, default_val, flags) },
        "cuGraphConditionalHandleCreate",
    )?;
    Ok(h)
}

/// Add a conditional node (`cond_type`: `CU_GRAPH_COND_TYPE_IF`/`WHILE`/`SWITCH`) and return `(node_handle, body_graphs)`.
/// Note: body `CUgraph` handles are owned by the conditional node and must NOT be destroyed separately.
pub fn graph_add_conditional_node(
    g: u64,
    deps: &[u64],
    handle: u64,
    cond_type: u32,
    num_bodies: u32,
) -> Res<(u64, Vec<u64>)> {
    if num_bodies == 0 {
        return Err(CuError::invalid_value("graph_add_conditional_node(num_bodies == 0)"));
    }
    let ctx_handle = resolve_node_ctx(None)?;
    let mut np: cu::CUgraphNodeParams = unsafe { std::mem::zeroed() };
    np.node_type = cu::CU_GRAPH_NODE_TYPE_CONDITIONAL;
    np.payload.conditional = cu::CUDA_CONDITIONAL_NODE_PARAMS {
        handle,
        cond_type,
        size: num_bodies,
        phGraph_out: std::ptr::null_mut(),
        ctx: ctx_handle,
    };
    let out = graph_add_node_unified(g, deps, None, &mut np, "cuGraphAddNode_v2(CONDITIONAL)")?;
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
    Ok((out, bodies))
}

/// Add a 1-D unified-memory copy node via unified `cuGraphAddNode_v2`.
pub fn graph_add_memcpy_1d_node(
    g: u64,
    deps: &[u64],
    dst: u64,
    src: u64,
    nbytes: usize,
    green_ctx: Option<u64>,
) -> Res<u64> {
    let ctx_handle = resolve_node_ctx(green_ctx)?;
    let mut copy_params: cu::CUDA_MEMCPY3D = unsafe { std::mem::zeroed() };
    copy_params.srcMemoryType = cu::CU_MEMORYTYPE_UNIFIED;
    copy_params.srcDevice = src;
    copy_params.dstMemoryType = cu::CU_MEMORYTYPE_UNIFIED;
    copy_params.dstDevice = dst;
    copy_params.WidthInBytes = nbytes;
    copy_params.Height = 1;
    copy_params.Depth = 1;
    let mut np: cu::CUgraphNodeParams = unsafe { std::mem::zeroed() };
    np.node_type = cu::CU_GRAPH_NODE_TYPE_MEMCPY;
    np.payload.memcpy = cu::CUDA_MEMCPY_NODE_PARAMS {
        flags: 0,
        reserved: 0,
        copyCtx: ctx_handle,
        copyParams: copy_params,
    };
    graph_add_node_unified(g, deps, None, &mut np, "cuGraphAddNode_v2(MEMCPY)")
}

/// Add a 1-D memset node via unified `cuGraphAddNode_v2`.
pub fn graph_add_memset_1d_node(
    g: u64,
    deps: &[u64],
    dst: u64,
    value: u32,
    elem_size: u32,
    width: usize,
    green_ctx: Option<u64>,
) -> Res<u64> {
    let ctx_handle = resolve_node_ctx(green_ctx)?;
    let mut np: cu::CUgraphNodeParams = unsafe { std::mem::zeroed() };
    np.node_type = cu::CU_GRAPH_NODE_TYPE_MEMSET;
    np.payload.memset = cu::CUDA_MEMSET_NODE_PARAMS_v2 {
        dst,
        pitch: 0,
        value,
        elementSize: elem_size,
        width,
        height: 1,
        ctx: ctx_handle,
    };
    graph_add_node_unified(g, deps, None, &mut np, "cuGraphAddNode_v2(MEMSET)")
}

/// Add an event-record node via unified `cuGraphAddNode_v2` (optionally bound to a `CUgreenCtx`).
pub fn graph_add_event_record_node(g: u64, deps: &[u64], event: Event, green_ctx: Option<u64>) -> Res<u64> {
    let ctx_handle = resolve_node_ctx(green_ctx)?;
    let mut np: cu::CUgraphNodeParams = unsafe { std::mem::zeroed() };
    np.node_type = cu::CU_GRAPH_NODE_TYPE_EVENT_RECORD;
    np.payload.eventRecord = cu::CUDA_EVENT_RECORD_NODE_PARAMS {
        event: event as cu::CUevent,
        ctx: ctx_handle,
    };
    graph_add_node_unified(g, deps, None, &mut np, "cuGraphAddNode_v2(EVENT_RECORD)")
}

/// Add an event-wait node via unified `cuGraphAddNode_v2`.
pub fn graph_add_event_wait_node(g: u64, deps: &[u64], event: Event) -> Res<u64> {
    let _ = primary()?;
    bind()?;
    let mut np: cu::CUgraphNodeParams = unsafe { std::mem::zeroed() };
    np.node_type = cu::CU_GRAPH_NODE_TYPE_WAIT_EVENT;
    np.payload.eventWait = cu::CUDA_EVENT_WAIT_NODE_PARAMS {
        event: event as cu::CUevent,
    };
    graph_add_node_unified(g, deps, None, &mut np, "cuGraphAddNode_v2(WAIT_EVENT)")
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

/// Update a child-graph node in-place inside an instantiated graph executable (unified `cuGraphExecNodeSetParams`
/// with fallback to `cuGraphExecChildGraphNodeSetParams`).
pub fn graph_exec_child_graph_node_set_params(exec: u64, node: u64, child: u64) -> Res<()> {
    bind()?;
    if cu::has_symbol("cuGraphExecNodeSetParams") {
        let mut np: cu::CUgraphNodeParams = unsafe { std::mem::zeroed() };
        np.node_type = cu::CU_GRAPH_NODE_TYPE_GRAPH;
        np.payload.childGraph = cu::CUDA_CHILD_GRAPH_NODE_PARAMS {
            graph: child as cu::CUgraph,
            ownership: cu::CU_GRAPH_CHILD_GRAPH_OWNERSHIP_CLONE,
            _pad: 0,
        };
        return check(
            unsafe { cu::cuGraphExecNodeSetParams(exec as cu::CUgraphExec, node as cu::CUgraphNode, &mut np) },
            "cuGraphExecNodeSetParams(CHILD_GRAPH)",
        );
    }
    check(
        unsafe {
            cu::cuGraphExecChildGraphNodeSetParams(
                exec as cu::CUgraphExec,
                node as cu::CUgraphNode,
                child as cu::CUgraph,
            )
        },
        "cuGraphExecChildGraphNodeSetParams",
    )
}

/// Update an event-record node's event in-place inside an instantiated graph executable.
pub fn graph_exec_event_record_node_set_event(exec: u64, node: u64, event: Event) -> Res<()> {
    let pr = primary()?;
    bind()?;
    if cu::has_symbol("cuGraphExecNodeSetParams") {
        let node_ctx = preserve_node_ctx(node, cu::CU_GRAPH_NODE_TYPE_EVENT_RECORD, pr.ctx as cu::CUcontext);
        let mut np: cu::CUgraphNodeParams = unsafe { std::mem::zeroed() };
        np.node_type = cu::CU_GRAPH_NODE_TYPE_EVENT_RECORD;
        np.payload.eventRecord = cu::CUDA_EVENT_RECORD_NODE_PARAMS {
            event: event as cu::CUevent,
            ctx: node_ctx,
        };
        return check(
            unsafe { cu::cuGraphExecNodeSetParams(exec as cu::CUgraphExec, node as cu::CUgraphNode, &mut np) },
            "cuGraphExecNodeSetParams(EVENT_RECORD)",
        );
    }
    check(
        unsafe {
            cu::cuGraphExecEventRecordNodeSetEvent(
                exec as cu::CUgraphExec,
                node as cu::CUgraphNode,
                event as cu::CUevent,
            )
        },
        "cuGraphExecEventRecordNodeSetEvent",
    )
}

/// Update an event-wait node's event in-place inside an instantiated graph executable.
pub fn graph_exec_event_wait_node_set_event(exec: u64, node: u64, event: Event) -> Res<()> {
    bind()?;
    if cu::has_symbol("cuGraphExecNodeSetParams") {
        let mut np: cu::CUgraphNodeParams = unsafe { std::mem::zeroed() };
        np.node_type = cu::CU_GRAPH_NODE_TYPE_WAIT_EVENT;
        np.payload.eventWait = cu::CUDA_EVENT_WAIT_NODE_PARAMS {
            event: event as cu::CUevent,
        };
        return check(
            unsafe { cu::cuGraphExecNodeSetParams(exec as cu::CUgraphExec, node as cu::CUgraphNode, &mut np) },
            "cuGraphExecNodeSetParams(WAIT_EVENT)",
        );
    }
    check(
        unsafe {
            cu::cuGraphExecEventWaitNodeSetEvent(exec as cu::CUgraphExec, node as cu::CUgraphNode, event as cu::CUevent)
        },
        "cuGraphExecEventWaitNodeSetEvent",
    )
}

/// Enable or disable a node in-place inside an instantiated graph (`cuGraphNodeSetEnabled`).
pub fn graph_node_set_enabled(exec: u64, node: u64, enabled: bool) -> Res<()> {
    bind()?;
    check(
        unsafe { cu::cuGraphNodeSetEnabled(exec as cu::CUgraphExec, node as cu::CUgraphNode, u32::from(enabled)) },
        "cuGraphNodeSetEnabled",
    )
}

/// Query whether a node is enabled inside an instantiated graph (`cuGraphNodeGetEnabled`).
pub fn graph_node_get_enabled(exec: u64, node: u64) -> Res<bool> {
    bind()?;
    let mut en: std::ffi::c_uint = 0;
    check(
        unsafe { cu::cuGraphNodeGetEnabled(exec as cu::CUgraphExec, node as cu::CUgraphNode, &mut en) },
        "cuGraphNodeGetEnabled",
    )?;
    Ok(en != 0)
}
