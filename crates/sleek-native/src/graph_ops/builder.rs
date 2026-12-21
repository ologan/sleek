// SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//! Explicit CUDA 13.5 graph builder (`GraphBuilder`).

use super::built::BuiltGraph;
use super::{encode_arg_specs, extract_child_graph, lock_mutex, resolve_deps};
use crate::driver::{self, GraphEdgeMeta};
use crate::locality::GreenContext;
use crate::streams::{Event, Stream};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyList;
use std::sync::{Arc, Mutex};

struct BuilderState {
    graph: u64,
    owns_graph: bool,
    nodes: Vec<u64>,
    keep: Arc<Mutex<Vec<Py<PyAny>>>>,
}

/// Explicit CUDA 13.5 graph builder supporting `MEMCPY_BATCH` (node type 14), `CONDITIONAL`
/// (`IF`/`WHILE`/`SWITCH`, node type 13), child graph nodes (`cuGraphAddChildGraphNode`),
/// PDL `CUgraphEdgeData`, and `device_updatable` kernel nodes.
#[pyclass(frozen, module = "sleek._native")]
pub struct GraphBuilder {
    st: Mutex<BuilderState>,
}

#[pymethods]
impl GraphBuilder {
    #[new]
    fn new() -> PyResult<Self> {
        let g = driver::graph_create().map_err(crate::err)?;
        Ok(GraphBuilder {
            st: Mutex::new(BuilderState {
                graph: g,
                owns_graph: true,
                nodes: Vec::new(),
                keep: Arc::new(Mutex::new(Vec::new())),
            }),
        })
    }

    #[getter]
    fn graph_handle(&self) -> PyResult<u64> {
        Ok(lock_mutex(&self.st)?.graph)
    }

    /// Add a kernel node (optionally with PDL incoming edges and/or `device_updatable=True`).
    /// Returns `(node_id, dev_node_handle)` where `dev_node_handle == 0` unless `device_updatable=True`.
    #[pyo3(signature = (func_handle, grid, block, arg_specs, smem = 0, deps = Vec::new(), pdl_deps = false, device_updatable = false))]
    fn add_kernel_node(
        &self,
        func_handle: u64,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        arg_specs: &Bound<'_, PyList>,
        smem: u32,
        deps: Vec<usize>,
        pdl_deps: bool,
        device_updatable: bool,
    ) -> PyResult<(usize, u64)> {
        let params = encode_arg_specs(arg_specs)?;
        let mut st = lock_mutex(&self.st)?;
        if st.graph == 0 {
            return Err(PyRuntimeError::new_err("GraphBuilder already consumed"));
        }
        let dep_handles = resolve_deps(&st.nodes, &deps)?;
        let edge_meta = if pdl_deps && !dep_handles.is_empty() {
            Some(vec![GraphEdgeMeta::PDL; dep_handles.len()])
        } else {
            None
        };
        let node = driver::graph_add_kernel_node(
            st.graph,
            &dep_handles,
            edge_meta.as_deref(),
            func_handle,
            [grid.0, grid.1, grid.2],
            [block.0, block.1, block.2],
            smem,
            &params,
        )
        .map_err(crate::err)?;
        let dev_node = if device_updatable {
            driver::graph_kernel_node_set_device_updatable(node).map_err(crate::err)?
        } else {
            0
        };
        let id = st.nodes.len();
        st.nodes.push(node);
        Ok((id, dev_node))
    }

    /// Add a CUDA 13.5 Batched 1D Copy Node (`CU_GRAPH_NODE_TYPE_MEMCPY_BATCH = 14`), optionally bound to `green_ctx`.
    #[pyo3(signature = (dsts, srcs, sizes, deps = Vec::new(), green_ctx = None))]
    fn add_memcpy_batch_node(
        &self,
        dsts: Vec<u64>,
        srcs: Vec<u64>,
        sizes: Vec<usize>,
        deps: Vec<usize>,
        green_ctx: Option<&GreenContext>,
    ) -> PyResult<usize> {
        let mut st = lock_mutex(&self.st)?;
        if st.graph == 0 {
            return Err(PyRuntimeError::new_err("GraphBuilder already consumed"));
        }
        let dep_handles = resolve_deps(&st.nodes, &deps)?;
        let gc_handle = green_ctx.map(|g| g.owner.handle);
        let node = driver::graph_add_memcpy_batch_node(st.graph, &dep_handles, &dsts, &srcs, &sizes, gc_handle)
            .map_err(crate::err)?;
        let id = st.nodes.len();
        st.nodes.push(node);
        Ok(id)
    }

    /// Add a 1-D unified-memory copy node (`CU_GRAPH_NODE_TYPE_MEMCPY`), optionally bound to `green_ctx`.
    #[pyo3(signature = (dst, src, nbytes, deps = Vec::new(), green_ctx = None))]
    fn add_memcpy_1d_node(
        &self,
        dst: u64,
        src: u64,
        nbytes: usize,
        deps: Vec<usize>,
        green_ctx: Option<&GreenContext>,
    ) -> PyResult<usize> {
        let mut st = lock_mutex(&self.st)?;
        if st.graph == 0 {
            return Err(PyRuntimeError::new_err("GraphBuilder already consumed"));
        }
        let dep_handles = resolve_deps(&st.nodes, &deps)?;
        let gc_handle = green_ctx.map(|g| g.owner.handle);
        let node = driver::graph_add_memcpy_1d_node(st.graph, &dep_handles, dst, src, nbytes, gc_handle)
            .map_err(crate::err)?;
        let id = st.nodes.len();
        st.nodes.push(node);
        Ok(id)
    }

    /// Add a 1-D memset node (`CU_GRAPH_NODE_TYPE_MEMSET`), optionally bound to `green_ctx`.
    #[pyo3(signature = (dst, value, elem_size, width, deps = Vec::new(), green_ctx = None))]
    fn add_memset_1d_node(
        &self,
        dst: u64,
        value: u32,
        elem_size: u32,
        width: usize,
        deps: Vec<usize>,
        green_ctx: Option<&GreenContext>,
    ) -> PyResult<usize> {
        let mut st = lock_mutex(&self.st)?;
        if st.graph == 0 {
            return Err(PyRuntimeError::new_err("GraphBuilder already consumed"));
        }
        let dep_handles = resolve_deps(&st.nodes, &deps)?;
        let gc_handle = green_ctx.map(|g| g.owner.handle);
        let node = driver::graph_add_memset_1d_node(st.graph, &dep_handles, dst, value, elem_size, width, gc_handle)
            .map_err(crate::err)?;
        let id = st.nodes.len();
        st.nodes.push(node);
        Ok(id)
    }

    /// Add an event-record node (`CU_GRAPH_NODE_TYPE_EVENT_RECORD`), optionally bound to `green_ctx`.
    #[pyo3(signature = (event, deps = Vec::new(), green_ctx = None))]
    fn add_event_record_node(
        &self,
        event: &Event,
        deps: Vec<usize>,
        green_ctx: Option<&GreenContext>,
    ) -> PyResult<usize> {
        let mut st = lock_mutex(&self.st)?;
        if st.graph == 0 {
            return Err(PyRuntimeError::new_err("GraphBuilder already consumed"));
        }
        let dep_handles = resolve_deps(&st.nodes, &deps)?;
        let gc_handle = green_ctx.map(|g| g.owner.handle);
        let node =
            driver::graph_add_event_record_node(st.graph, &dep_handles, event.handle, gc_handle).map_err(crate::err)?;
        let id = st.nodes.len();
        st.nodes.push(node);
        Ok(id)
    }

    /// Add an event-wait node (`CU_GRAPH_NODE_TYPE_WAIT_EVENT`).
    #[pyo3(signature = (event, deps = Vec::new()))]
    fn add_event_wait_node(&self, event: &Event, deps: Vec<usize>) -> PyResult<usize> {
        let mut st = lock_mutex(&self.st)?;
        if st.graph == 0 {
            return Err(PyRuntimeError::new_err("GraphBuilder already consumed"));
        }
        let dep_handles = resolve_deps(&st.nodes, &deps)?;
        let node = driver::graph_add_event_wait_node(st.graph, &dep_handles, event.handle).map_err(crate::err)?;
        let id = st.nodes.len();
        st.nodes.push(node);
        Ok(id)
    }

    /// Embed a captured `Graph` (or `sleek.cuda.CUDAGraph`) as a child graph node (`cuGraphAddChildGraphNode`),
    /// preserving its keep-alive objects.
    #[pyo3(signature = (child, deps = Vec::new()))]
    fn add_child_graph_node(&self, py: Python<'_>, child: &Bound<'_, PyAny>, deps: Vec<usize>) -> PyResult<usize> {
        let (child_g, child_keep) = extract_child_graph(py, child)?;
        let mut st = lock_mutex(&self.st)?;
        if st.graph == 0 {
            return Err(PyRuntimeError::new_err("GraphBuilder already consumed"));
        }
        let dep_handles = resolve_deps(&st.nodes, &deps)?;
        let node = driver::graph_add_child_graph_node(st.graph, &dep_handles, child_g).map_err(crate::err)?;
        if !child_keep.is_empty() {
            lock_mutex(&st.keep)?.extend(child_keep);
        }
        let id = st.nodes.len();
        st.nodes.push(node);
        Ok(id)
    }

    /// Attach Python objects (e.g. `NativeKernel`s or control buffers) to keep alive for the `BuiltGraph`'s lifetime.
    #[pyo3(signature = (*objs))]
    fn keep_objects(&self, objs: &Bound<'_, pyo3::types::PyTuple>) -> PyResult<()> {
        let st = lock_mutex(&self.st)?;
        lock_mutex(&st.keep)?.extend(objs.iter().map(|o| o.unbind()));
        Ok(())
    }

    /// Create a CUDA conditional node (`kind`: `"if"`, `"while"`, `"switch"`).
    /// Returns `(node_id, conditional_handle_u64, body_builders)`.
    #[pyo3(signature = (kind, num_bodies = 1, default_value = 0, assign_default = true, deps = Vec::new()))]
    fn add_conditional_node(
        &self,
        kind: &str,
        num_bodies: u32,
        default_value: u32,
        assign_default: bool,
        deps: Vec<usize>,
    ) -> PyResult<(usize, u64, Vec<GraphBuilder>)> {
        let cond_type: u32 = match kind.to_ascii_lowercase().as_str() {
            "if" => driver::CU_GRAPH_COND_TYPE_IF,
            "while" => driver::CU_GRAPH_COND_TYPE_WHILE,
            "switch" => driver::CU_GRAPH_COND_TYPE_SWITCH,
            _ => {
                return Err(PyValueError::new_err(format!(
                    "conditional kind must be 'if', 'while', or 'switch', got {kind:?}"
                )));
            }
        };
        let mut st = lock_mutex(&self.st)?;
        if st.graph == 0 {
            return Err(PyRuntimeError::new_err("GraphBuilder already consumed"));
        }
        let dep_handles = resolve_deps(&st.nodes, &deps)?;
        let handle =
            driver::graph_conditional_handle_create(st.graph, default_value, assign_default).map_err(crate::err)?;
        let (node, body_graphs) =
            driver::graph_add_conditional_node(st.graph, &dep_handles, handle, cond_type, num_bodies)
                .map_err(crate::err)?;
        let id = st.nodes.len();
        st.nodes.push(node);
        let builders: Vec<GraphBuilder> = body_graphs
            .into_iter()
            .map(|cg| GraphBuilder {
                st: Mutex::new(BuilderState {
                    graph: cg,
                    owns_graph: false, // owned by parent conditional node
                    nodes: Vec::new(),
                    keep: Arc::clone(&st.keep),
                }),
            })
            .collect();
        Ok((id, handle, builders))
    }

    /// Add an explicit edge `(src_id -> dst_id)`, optionally carrying PDL (`CU_GRAPH_DEPENDENCY_TYPE_PROGRAMMATIC`).
    #[pyo3(signature = (src_id, dst_id, pdl = false))]
    fn add_edge(&self, src_id: usize, dst_id: usize, pdl: bool) -> PyResult<()> {
        let st = lock_mutex(&self.st)?;
        let src = *st
            .nodes
            .get(src_id)
            .ok_or_else(|| PyValueError::new_err(format!("invalid src_id {src_id}")))?;
        let dst = *st
            .nodes
            .get(dst_id)
            .ok_or_else(|| PyValueError::new_err(format!("invalid dst_id {dst_id}")))?;
        let meta = if pdl {
            [GraphEdgeMeta::PDL]
        } else {
            [GraphEdgeMeta::DEFAULT]
        };
        driver::graph_add_dependencies(st.graph, &[src], &[dst], Some(&meta)).map_err(crate::err)
    }

    /// Instantiate this graph into a `BuiltGraph` executable (taking ownership of the underlying `CUgraph`).
    #[pyo3(signature = (device_launch = false, upload_stream = None))]
    fn instantiate(&self, device_launch: bool, upload_stream: Option<&Stream>) -> PyResult<BuiltGraph> {
        let mut st = lock_mutex(&self.st)?;
        if !st.owns_graph || st.graph == 0 {
            return Err(PyRuntimeError::new_err(
                "only a root un-instantiated GraphBuilder can be instantiated",
            ));
        }
        let up = upload_stream.map(|s| s.handle);
        let exec = driver::graph_instantiate_ex(st.graph, device_launch, up).map_err(crate::err)?;
        let g = st.graph;
        let nodes = std::mem::take(&mut st.nodes);
        let keep = Arc::clone(&st.keep);
        st.graph = 0;
        st.owns_graph = false;
        Ok(BuiltGraph::from_parts(g, exec, nodes, keep))
    }

    fn node_handle(&self, node_id: usize) -> PyResult<u64> {
        let st = lock_mutex(&self.st)?;
        st.nodes
            .get(node_id)
            .copied()
            .ok_or_else(|| PyValueError::new_err(format!("invalid node_id {node_id}")))
    }

    #[getter]
    fn num_nodes(&self) -> PyResult<usize> {
        Ok(lock_mutex(&self.st)?.nodes.len())
    }
}

impl Drop for GraphBuilder {
    fn drop(&mut self) {
        if let Ok(mut st) = self.st.lock()
            && st.owns_graph
            && st.graph != 0
        {
            let g = std::mem::replace(&mut st.graph, 0);
            crate::memory::run_or_defer(move || {
                let _ = driver::graph_destroy(g);
            });
        }
    }
}
