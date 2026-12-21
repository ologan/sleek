// SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//! Instantiated executable CUDA graph produced by `GraphBuilder.instantiate(...)` (`BuiltGraph`).

use super::{GraphEdgeTuple, encode_arg_specs, extract_child_graph, lock_mutex};
use crate::driver::{self, KernelNodeSnapshot};
use crate::streams::{self, Event, Stream};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyList;
use std::collections::HashMap;
use std::ffi::CString;
use std::sync::{Arc, Mutex};

struct BuiltGraphState {
    graph: u64,
    exec: u64,
    nodes: Vec<u64>,
    keep: Arc<Mutex<Vec<Py<PyAny>>>>,
    replayed: bool,
}

impl BuiltGraphState {
    fn node(&self, node_id: usize) -> PyResult<u64> {
        self.nodes
            .get(node_id)
            .copied()
            .ok_or_else(|| PyValueError::new_err(format!("invalid node_id {node_id}")))
    }
}

/// An instantiated executable CUDA graph produced by `GraphBuilder.instantiate(...)`.
#[pyclass(frozen, module = "sleek._native")]
pub struct BuiltGraph {
    st: Mutex<BuiltGraphState>,
}

impl BuiltGraph {
    pub(super) fn from_parts(graph: u64, exec: u64, nodes: Vec<u64>, keep: Arc<Mutex<Vec<Py<PyAny>>>>) -> Self {
        Self {
            st: Mutex::new(BuiltGraphState {
                graph,
                exec,
                nodes,
                keep,
                replayed: false,
            }),
        }
    }
}

#[pymethods]
impl BuiltGraph {
    #[getter]
    fn exec_handle(&self) -> PyResult<u64> {
        Ok(lock_mutex(&self.st)?.exec)
    }

    #[getter]
    fn graph_handle(&self) -> PyResult<u64> {
        Ok(lock_mutex(&self.st)?.graph)
    }

    #[getter]
    fn nodes(&self) -> PyResult<usize> {
        let st = lock_mutex(&self.st)?;
        driver::graph_node_count(st.graph).map_err(crate::err)
    }

    fn node_summary(&self) -> PyResult<HashMap<String, usize>> {
        let st = lock_mutex(&self.st)?;
        driver::graph_node_summary(st.graph).map_err(crate::err)
    }

    fn edges(&self) -> PyResult<Vec<GraphEdgeTuple>> {
        let st = lock_mutex(&self.st)?;
        let raw = driver::graph_get_edges(st.graph).map_err(crate::err)?;
        Ok(raw
            .into_iter()
            .map(|(f, t, m)| (f, t, m.from_port, m.to_port, m.edge_type))
            .collect())
    }

    #[pyo3(signature = (stream = None))]
    fn upload(&self, stream: Option<&Stream>) -> PyResult<()> {
        let st = lock_mutex(&self.st)?;
        let s = stream.map(|x| x.handle).unwrap_or_else(streams::current_handle);
        driver::graph_upload(st.exec, s).map_err(crate::err)
    }

    #[pyo3(signature = (stream = None))]
    fn launch(&self, stream: Option<&Stream>) -> PyResult<()> {
        let mut st = lock_mutex(&self.st)?;
        let s = stream.map(|x| x.handle).unwrap_or_else(streams::current_handle);
        driver::graph_launch(st.exec, s).map_err(crate::err)?;
        st.replayed = true;
        Ok(())
    }

    #[pyo3(signature = (count, stream = None))]
    fn launch_n(&self, count: usize, stream: Option<&Stream>) -> PyResult<()> {
        let mut st = lock_mutex(&self.st)?;
        let s = stream.map(|x| x.handle).unwrap_or_else(streams::current_handle);
        for _ in 0..count {
            driver::graph_launch(st.exec, s).map_err(crate::err)?;
            st.replayed = true;
        }
        Ok(())
    }

    /// Update a kernel node's function, grid/block/smem, and parameters in the executable graph.
    #[pyo3(signature = (node_id, func_handle, grid, block, arg_specs, smem = 0))]
    fn update_kernel_node(
        &self,
        node_id: usize,
        func_handle: u64,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        arg_specs: &Bound<'_, PyList>,
        smem: u32,
    ) -> PyResult<()> {
        let params = encode_arg_specs(arg_specs)?;
        let st = lock_mutex(&self.st)?;
        let node = st.node(node_id)?;
        let mut snap = KernelNodeSnapshot {
            func: func_handle,
            kern: 0,
            ctx: 0,
            grid: [grid.0, grid.1, grid.2],
            block: [block.0, block.1, block.2],
            smem,
            use_extra: false,
            param_layout: Vec::new(),
            param_bufs: params,
            extra_buf: Vec::new(),
        };
        driver::graph_exec_kernel_node_set_params(st.exec, node, &mut snap).map_err(crate::err)
    }

    /// Update a CUDA 13.5 `MEMCPY_BATCH` node's `(dsts, srcs, sizes)` in one driver call (`size=0` disables an entry).
    fn update_memcpy_batch(&self, node_id: usize, dsts: Vec<u64>, srcs: Vec<u64>, sizes: Vec<usize>) -> PyResult<()> {
        let st = lock_mutex(&self.st)?;
        let node = st.node(node_id)?;
        driver::graph_exec_update_memcpy_batch_node(st.exec, node, &dsts, &srcs, &sizes).map_err(crate::err)
    }

    /// Update a 1-D `MEMCPY` node in-place via unified CUDA 13.5 `cuGraphExecNodeSetParams`.
    fn update_memcpy_1d(&self, node_id: usize, dst: u64, src: u64, nbytes: usize) -> PyResult<()> {
        let st = lock_mutex(&self.st)?;
        let node = st.node(node_id)?;
        driver::graph_exec_memcpy_node_set_1d(st.exec, node, dst, src, nbytes).map_err(crate::err)
    }

    /// Update a 1-D `MEMSET` node in-place via unified CUDA 13.5 `cuGraphExecNodeSetParams`.
    fn update_memset_1d(&self, node_id: usize, dst: u64, value: u32, elem_size: u32, width: usize) -> PyResult<()> {
        let st = lock_mutex(&self.st)?;
        let node = st.node(node_id)?;
        driver::graph_exec_memset_node_set_1d(st.exec, node, dst, value, elem_size, width).map_err(crate::err)
    }

    /// Update a `CHILD_GRAPH` node in-place from a captured `Graph` / `CUDAGraph` with matching topology.
    fn update_child_graph(&self, py: Python<'_>, node_id: usize, child: &Bound<'_, PyAny>) -> PyResult<()> {
        let (child_g, child_keep) = extract_child_graph(py, child)?;
        let st = lock_mutex(&self.st)?;
        let node = st.node(node_id)?;
        driver::graph_exec_child_graph_node_set_params(st.exec, node, child_g).map_err(crate::err)?;
        if !child_keep.is_empty() {
            lock_mutex(&st.keep)?.extend(child_keep);
        }
        Ok(())
    }

    /// Update an `EVENT_RECORD` node's target event in-place via unified `cuGraphExecNodeSetParams`.
    fn update_event_record(&self, node_id: usize, event: &Event) -> PyResult<()> {
        let st = lock_mutex(&self.st)?;
        let node = st.node(node_id)?;
        driver::graph_exec_event_record_node_set_event(st.exec, node, event.handle).map_err(crate::err)
    }

    /// Update an `EVENT_WAIT` node's target event in-place via unified `cuGraphExecNodeSetParams`.
    fn update_event_wait(&self, node_id: usize, event: &Event) -> PyResult<()> {
        let st = lock_mutex(&self.st)?;
        let node = st.node(node_id)?;
        driver::graph_exec_event_wait_node_set_event(st.exec, node, event.handle).map_err(crate::err)
    }

    /// Enable or disable a kernel/memcpy/memset/memcpy_batch node in-place (`cuGraphNodeSetEnabled`).
    fn set_node_enabled(&self, node_id: usize, enabled: bool) -> PyResult<()> {
        let st = lock_mutex(&self.st)?;
        let node = st.node(node_id)?;
        driver::graph_node_set_enabled(st.exec, node, enabled).map_err(crate::err)
    }

    /// Query whether a node is currently enabled (`cuGraphNodeGetEnabled`).
    fn is_node_enabled(&self, node_id: usize) -> PyResult<bool> {
        let st = lock_mutex(&self.st)?;
        let node = st.node(node_id)?;
        driver::graph_node_get_enabled(st.exec, node).map_err(crate::err)
    }

    #[pyo3(signature = (path, flags = 0))]
    fn debug_dot(&self, path: &str, flags: u32) -> PyResult<()> {
        let st = lock_mutex(&self.st)?;
        let cpath = CString::new(path).map_err(|_| PyValueError::new_err("invalid path"))?;
        driver::graph_debug_dot_print(st.graph, &cpath, flags).map_err(crate::err)
    }

    /// Attach additional Python objects to keep alive until this `BuiltGraph` is dropped.
    #[pyo3(signature = (*objs))]
    fn keep_objects(&self, objs: &Bound<'_, pyo3::types::PyTuple>) -> PyResult<()> {
        let st = lock_mutex(&self.st)?;
        lock_mutex(&st.keep)?.extend(objs.iter().map(|o| o.unbind()));
        Ok(())
    }

    #[getter]
    fn kept(&self) -> PyResult<usize> {
        let st = lock_mutex(&self.st)?;
        let k = lock_mutex(&st.keep)?;
        Ok(k.len())
    }
}

impl Drop for BuiltGraph {
    fn drop(&mut self) {
        if let Ok(mut st) = self.st.lock() {
            let replayed = std::mem::replace(&mut st.replayed, false);
            let exec = std::mem::replace(&mut st.exec, 0);
            let graph = std::mem::replace(&mut st.graph, 0);
            let keep = if let Ok(mut k) = st.keep.lock() {
                std::mem::take(&mut *k)
            } else {
                Vec::new()
            };
            if exec != 0 || graph != 0 || !keep.is_empty() {
                driver::graph_destroy_deferred(exec, graph, replayed, keep);
            }
        }
    }
}
