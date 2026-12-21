// SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//! CUDA graph capture, topology inspection, edge dependencies, instantiation, launch, and teardown helpers.

use super::context::{bind, primary, synchronize};
use super::locality::ctx_from_green_ctx;
use super::{CuError, Res, Stream, check, cu};
use std::collections::HashMap;
use std::ffi::CStr;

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

    pub(super) fn to_cu(self) -> cu::CUgraphEdgeData {
        cu::CUgraphEdgeData {
            from_port: self.from_port,
            to_port: self.to_port,
            edge_type: self.edge_type,
            reserved: [0; 5],
        }
    }

    pub(super) fn from_cu(d: cu::CUgraphEdgeData) -> Self {
        Self {
            from_port: d.from_port,
            to_port: d.to_port,
            edge_type: d.edge_type,
        }
    }
}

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

pub fn graph_create() -> Res<u64> {
    bind()?;
    let mut g: cu::CUgraph = std::ptr::null_mut();
    check(unsafe { cu::cuGraphCreate(&mut g, 0) }, "cuGraphCreate")?;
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

/// Return node counts grouped by CUDA node type name (`kernel`, `memcpy`, `memcpy_batch`, `conditional`, ...).
pub fn graph_node_summary(g: u64) -> Res<HashMap<String, usize>> {
    let nodes = graph_get_nodes(g)?;
    let mut counts = HashMap::new();
    for n in nodes {
        let ty = graph_node_type(n)?;
        *counts.entry(graph_node_type_name(ty).to_string()).or_insert(0) += 1;
    }
    Ok(counts)
}

/// Export a captured `CUgraph` topology to a Graphviz `.dot` file (`cuGraphDebugDotPrint`).
pub fn graph_debug_dot_print(g: u64, path: &CStr, flags: u32) -> Res<()> {
    bind()?;
    check(
        unsafe { cu::cuGraphDebugDotPrint(g as cu::CUgraph, path.as_ptr(), flags) },
        "cuGraphDebugDotPrint",
    )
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
        return Err(CuError::invalid_value("graph_add_dependencies(length mismatch)"));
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
                return Err(CuError::invalid_value(
                    "graph_add_dependencies(edge_data length mismatch)",
                ));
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
        return Err(CuError::invalid_value("graph_remove_dependencies(length mismatch)"));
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
                return Err(CuError::invalid_value(
                    "graph_remove_dependencies(edge_data length mismatch)",
                ));
            }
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

pub fn graph_instantiate(g: u64) -> Res<u64> {
    bind()?;
    let mut e: cu::CUgraphExec = std::ptr::null_mut();
    check(
        unsafe { cu::cuGraphInstantiateWithFlags(&mut e, g as cu::CUgraph, 0) },
        "cuGraphInstantiate",
    )?;
    Ok(e as u64)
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

pub fn graph_exec_update(exec: u64, graph: u64) -> Res<u32> {
    bind()?;
    let mut info: cu::CUgraphExecUpdateResultInfo = unsafe { std::mem::zeroed() };
    check(
        unsafe { cu::cuGraphExecUpdate_v2(exec as cu::CUgraphExec, graph as cu::CUgraph, &mut info) },
        "cuGraphExecUpdate_v2",
    )?;
    Ok(info.result)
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

/// Defer (if a graph capture is active) or immediately execute teardown of a `(CUgraphExec, CUgraph, keep)` triple.
pub fn graph_destroy_deferred<K: Send + 'static>(exec: u64, graph: u64, sync_before_destroy: bool, keep: K) {
    crate::memory::run_or_defer(move || {
        if sync_before_destroy {
            let _ = synchronize();
        }
        if exec != 0 {
            let _ = graph_exec_destroy(exec);
        }
        if graph != 0 {
            let _ = graph_destroy(graph);
        }
        drop(keep);
    });
}

/// Resolve the `CUcontext` for a newly added graph node: either the context view of `green_ctx` (when
/// `Some(gc)` with `gc != 0`) or the device primary context. Ensures the calling thread is bound first.
pub(super) fn resolve_node_ctx(green_ctx: Option<u64>) -> Res<cu::CUcontext> {
    let pr = primary()?;
    bind()?;
    match green_ctx {
        Some(gc) if gc != 0 => Ok(ctx_from_green_ctx(gc)? as cu::CUcontext),
        _ => Ok(pr.ctx as cu::CUcontext),
    }
}

/// Unified `cuGraphAddNode_v2` helper supporting optional per-dependency `CUgraphEdgeData` (e.g., PDL edges).
pub(super) fn graph_add_node_unified(
    g: u64,
    deps: &[u64],
    dep_edges: Option<&[GraphEdgeMeta]>,
    np: &mut cu::CUgraphNodeParams,
    what: &'static str,
) -> Res<u64> {
    let dep_nodes: Vec<cu::CUgraphNode> = deps.iter().map(|&x| x as cu::CUgraphNode).collect();
    let dep_ptr = if dep_nodes.is_empty() {
        std::ptr::null()
    } else {
        dep_nodes.as_ptr()
    };
    let e_vec: Vec<cu::CUgraphEdgeData>;
    let e_ptr = match dep_edges {
        Some(slice) if !slice.is_empty() => {
            if slice.len() != deps.len() {
                return Err(CuError::invalid_value(
                    "graph_add_node_unified(edge_data length mismatch)",
                ));
            }
            e_vec = slice.iter().map(|m| m.to_cu()).collect();
            e_vec.as_ptr()
        }
        _ => std::ptr::null(),
    };
    let mut out: cu::CUgraphNode = std::ptr::null_mut();
    check(
        unsafe { cu::cuGraphAddNode_v2(&mut out, g as cu::CUgraph, dep_ptr, e_ptr, dep_nodes.len(), np) },
        what,
    )?;
    Ok(out as u64)
}
