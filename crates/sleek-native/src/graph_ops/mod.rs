// SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//! Parameterized Dynamic-Shape CUDA Graphs & CUDA 13.5 explicit graph primitives.
//!
//! All CUDA driver FFI lives inside `crate::driver`; this module is 100% safe Rust.
//! It provides:
//! - `sym`: `SymExprProgram` & `GuardOp` flat zero-allocation symbolic arithmetic & guard VM.
//! - `kernel`: `NativeKernel` direct PTX/cubin `CUmodule`/`CUfunction` loader + `cuFuncGetParamInfo` introspector.
//! - `inspect`: `inspect_graph_nodes` & `dual_capture_diff` node/param introspection & verified pointer/TMA byte-diffing.
//! - `patch`: `NativePatchExecutor` per-invocation Rust fast path (guards -> SymExpr -> liveness arena or caching
//!   pool with zero intermediate Python tensors -> progressive chunked `patch -> cuGraphLaunch` ->
//!   stream-ordered intermediate frees -> output `Storage` handles for post-launch Tensor wrapping).
//! - `builder` & `built`: `GraphBuilder` & `BuiltGraph` explicit CUDA 13.5 `MEMCPY_BATCH`, `CONDITIONAL`
//!   (`IF`/`WHILE`/`SWITCH`), PDL `CUgraphEdgeData`, and `device_updatable` graph APIs.

mod builder;
mod built;
mod inspect;
mod kernel;
mod patch;
mod sym;

pub use builder::GraphBuilder;
pub use built::BuiltGraph;
pub use inspect::{dual_capture_diff, inspect_graph_nodes};
pub use kernel::NativeKernel;
pub use patch::NativePatchExecutor;

use crate::streams::Graph;
use pyo3::exceptions::{PyKeyError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList};
use std::sync::{Mutex, MutexGuard};

pub(super) type GraphEdgeTuple = (u64, u64, u8, u8, u8);

/// Lock a mutex, turning poison into a Python `RuntimeError` instead of panicking.
pub(crate) fn lock_mutex<T>(m: &Mutex<T>) -> PyResult<MutexGuard<'_, T>> {
    m.lock().map_err(|_| PyRuntimeError::new_err("mutex poisoned"))
}

/// Pure key-presence check backing `dict_req` (unit-testable without linking `libpython`).
pub(super) fn require_key<T>(val: Option<T>, key: &str) -> Result<T, String> {
    val.ok_or_else(|| key.to_string())
}

/// Extract a required key from a Python `dict`, returning `KeyError(key)` if absent.
pub(super) fn dict_req<'py, T>(d: &Bound<'py, PyDict>, key: &str) -> PyResult<T>
where
    T: for<'a> FromPyObject<'a, 'py>,
{
    let val = require_key(d.get_item(key)?, key).map_err(PyKeyError::new_err)?;
    val.extract().map_err(Into::into)
}

/// Encode typed `arg_specs = [(kind, value), ...]` into little-endian kernel parameter byte buffers.
pub(super) fn encode_arg_specs(specs: &Bound<'_, PyList>) -> PyResult<Vec<Vec<u8>>> {
    let mut out = Vec::with_capacity(specs.len());
    for item in specs.iter() {
        let (kind, val): (String, Bound<'_, PyAny>) = item.extract()?;
        let bytes = match kind.as_str() {
            "u64" => val.extract::<u64>()?.to_le_bytes().to_vec(),
            "i64" => val.extract::<i64>()?.to_le_bytes().to_vec(),
            "i32" => val.extract::<i32>()?.to_le_bytes().to_vec(),
            "u32" => val.extract::<u32>()?.to_le_bytes().to_vec(),
            "f32" => val.extract::<f32>()?.to_le_bytes().to_vec(),
            "f64" => val.extract::<f64>()?.to_le_bytes().to_vec(),
            "bytes" => val.cast::<PyBytes>()?.as_bytes().to_vec(),
            _ => return Err(PyValueError::new_err(format!("unknown kernel arg kind {kind:?}"))),
        };
        out.push(bytes);
    }
    Ok(out)
}

/// Extract `(CUgraph handle, cloned keep-alive refs)` from either a native `Graph` or a `sleek.cuda.CUDAGraph` wrapper.
pub(super) fn extract_child_graph<'py>(py: Python<'py>, child: &Bound<'py, PyAny>) -> PyResult<(u64, Vec<Py<PyAny>>)> {
    let child_ref: PyRef<'_, Graph> = if let Ok(g) = child.extract::<PyRef<'_, Graph>>() {
        g
    } else {
        child.getattr("_g")?.extract::<PyRef<'_, Graph>>()?
    };
    let (child_g, _) = child_ref.raw_handles()?;
    if child_g == 0 {
        return Err(PyRuntimeError::new_err("child graph has not been captured"));
    }
    let child_keep = child_ref.clone_keep(py)?;
    Ok((child_g, child_keep))
}

/// Resolve builder node indices to driver `CUgraphNode` handles.
pub(super) fn resolve_deps(nodes: &[u64], deps: &[usize]) -> PyResult<Vec<u64>> {
    let mut out = Vec::with_capacity(deps.len());
    for &idx in deps {
        let &h = nodes
            .get(idx)
            .ok_or_else(|| PyValueError::new_err(format!("invalid dependency node_id {idx}")))?;
        out.push(h);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::require_key;

    #[test]
    fn require_key_returns_value_or_missing_key_name() {
        assert_eq!(require_key(Some(42usize), "node_index"), Ok(42));
        assert_eq!(require_key::<usize>(None, "dst_reg"), Err("dst_reg".to_string()));
        assert_eq!(require_key::<String>(None, "kind"), Err("kind".to_string()));
    }
}
