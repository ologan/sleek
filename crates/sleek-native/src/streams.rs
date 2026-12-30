// SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//! Streams, events and CUDA graphs, and each thread's current stream.
//!
//! Streams Sleek creates are non-blocking (they do not synchronise with the legacy default stream), as torch's
//! are. A thread's current stream starts as the legacy default stream (handle 0), as in torch; `set_current`
//! changes it (the Python layer's `stream(...)` context manager). The current stream is what kernels launched
//! through TVM-FFI use (`ffi::current_work_stream`) and where Sleek allocates, copies and fills.
//!
//! Graphs: `Graph.begin(stream)` starts a global-mode capture on `stream` (other streams join it through
//! event waits); `Graph.end()` ends and instantiates it; `replay(stream)` launches it. While any capture is
//! active, allocation raises and frees are deferred (`memory`).
//!
//! Thread safety: `Stream`, `Event` and `Graph` objects may be used from any thread, like the driver objects
//! they wrap; a `Graph`'s begin/end/replay are serialised by its mutex. The current stream is per thread.

use crate::driver::{self, Event as EventHandle, Stream as StreamHandle};
use crate::locality::GreenCtxOwner;
use crate::memory;
use pyo3::prelude::*;
use std::cell::RefCell;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};

/// Metadata cached on a stream created from a Sleek `GreenContext`.
#[derive(Clone, Copy, Debug)]
pub struct StreamGreenMeta {
    pub id: u64,
    pub sm_count: u32,
    pub locality_domain: Option<u32>,
    pub flags: u32,
}

/// Destroys a stream Sleek created when the last reference (a Python `Stream`, a storage allocated on it, or
/// a thread's current-stream slot) goes. Also keeps any parent `GreenCtxOwner` alive until after stream teardown.
pub struct StreamOwner {
    pub handle: StreamHandle,
    pub green_ctx: Option<Arc<GreenCtxOwner>>,
    pub green_meta: Option<StreamGreenMeta>,
}

impl Drop for StreamOwner {
    fn drop(&mut self) {
        let h = self.handle;
        let gc = self.green_ctx.take();
        memory::run_or_defer(move || {
            let _ = driver::stream_destroy(h);
            drop(gc);
        });
    }
}

thread_local! {
    static CURRENT: RefCell<(StreamHandle, Option<Arc<StreamOwner>>)> = const { RefCell::new((0, None)) };
}

pub fn current() -> (StreamHandle, Option<Arc<StreamOwner>>) {
    CURRENT.with(|c| c.borrow().clone())
}

#[inline]
pub fn current_handle() -> StreamHandle {
    CURRENT.with(|c| c.borrow().0)
}

#[pyclass(frozen, module = "sleek._native")]
pub struct Stream {
    #[pyo3(get)]
    pub handle: u64,
    pub owner: Option<Arc<StreamOwner>>,
}

#[pymethods]
impl Stream {
    /// A new non-blocking stream (`priority`: lower is higher, as in CUDA).
    #[new]
    #[pyo3(signature = (priority = 0))]
    fn new(priority: i32) -> PyResult<Self> {
        let h = driver::stream_create(priority).map_err(crate::err)?;
        Ok(Stream {
            handle: h,
            owner: Some(Arc::new(StreamOwner {
                handle: h,
                green_ctx: None,
                green_meta: None,
            })),
        })
    }

    /// A stream someone else owns (the legacy default stream is 0); Sleek never destroys it.
    #[staticmethod]
    fn external(handle: u64) -> Self {
        Stream { handle, owner: None }
    }

    /// Unique green-context ID if this stream is bound to a CUDA Green Context, else `None`.
    #[getter]
    fn green_ctx_id(&self) -> Option<u64> {
        if let Some(m) = self.owner.as_ref().and_then(|o| o.green_meta) {
            return Some(m.id);
        }
        driver::stream_get_green_ctx(self.handle).map(|(_, id, _)| id)
    }

    /// SM count of this stream's Green Context, or `None` for regular primary-context streams.
    #[getter]
    fn sm_count(&self) -> Option<u32> {
        if let Some(m) = self.owner.as_ref().and_then(|o| o.green_meta) {
            return Some(m.sm_count);
        }
        driver::stream_get_green_ctx(self.handle).map(|(_, _, info)| info.sm_count)
    }

    /// Locality domain ID of this stream's Green Context, if localized, else `None`.
    #[getter]
    fn locality_domain(&self) -> Option<u32> {
        if let Some(m) = self.owner.as_ref().and_then(|o| o.green_meta) {
            return m.locality_domain;
        }
        driver::stream_get_green_ctx(self.handle).and_then(|(_, _, info)| {
            if (info.flags & driver::CU_DEV_SM_RESOURCE_GROUP_LOCALITY_DOMAIN_ID) != 0
                && info.locality_domain_id != driver::CU_DEV_SM_RESOURCE_GROUP_LOCALITY_DOMAIN_ID_ANY
            {
                Some(info.locality_domain_id)
            } else {
                None
            }
        })
    }

    fn synchronize(&self, py: Python<'_>) -> PyResult<()> {
        let h = self.handle;
        py.detach(|| driver::stream_synchronize(h)).map_err(crate::err)
    }

    fn query(&self) -> PyResult<bool> {
        driver::stream_query(self.handle).map_err(crate::err)
    }

    /// This stream waits for everything enqueued on `other` so far.
    fn wait_stream(&self, other: &Stream) -> PyResult<()> {
        let e = driver::event_create(false).map_err(crate::err)?;
        let r = driver::event_record(e, other.handle).and_then(|_| driver::stream_wait_event(self.handle, e));
        let _ = driver::event_destroy(e); // safe: the wait is enqueued; the driver keeps what it needs
        r.map_err(crate::err)
    }

    fn wait_event(&self, event: &Event) -> PyResult<()> {
        driver::stream_wait_event(self.handle, event.handle).map_err(crate::err)
    }

    /// 0: not capturing, 1: capturing, 2: invalidated.
    fn capture_status(&self) -> PyResult<u32> {
        driver::stream_capture_status(self.handle).map_err(crate::err)
    }

    /// Make this stream the calling thread's current stream; returns the previous one.
    fn set_current(slf: &Bound<'_, Self>) -> Stream {
        let me = slf.get();
        let prev = CURRENT.with(|c| c.replace((me.handle, me.owner.clone())));
        Stream {
            handle: prev.0,
            owner: prev.1,
        }
    }

    fn __eq__(&self, other: &Bound<'_, PyAny>) -> bool {
        other
            .cast::<Stream>()
            .map(|o| o.get().handle == self.handle)
            .unwrap_or(false)
    }

    fn __hash__(&self) -> u64 {
        self.handle
    }
}

impl Stream {
    pub(crate) fn from_green_ctx(handle: u64, green_ctx: Arc<GreenCtxOwner>, green_meta: StreamGreenMeta) -> Self {
        Stream {
            handle,
            owner: Some(Arc::new(StreamOwner {
                handle,
                green_ctx: Some(green_ctx),
                green_meta: Some(green_meta),
            })),
        }
    }
}

#[pyfunction]
pub fn current_stream() -> Stream {
    let (h, o) = current();
    Stream { handle: h, owner: o }
}

#[pyclass(frozen, module = "sleek._native")]
pub struct Event {
    #[pyo3(get)]
    pub handle: EventHandle,
    #[pyo3(get)]
    pub timing: bool,
}

#[pymethods]
impl Event {
    #[new]
    #[pyo3(signature = (enable_timing = false))]
    fn new(enable_timing: bool) -> PyResult<Self> {
        Ok(Event {
            handle: driver::event_create(enable_timing).map_err(crate::err)?,
            timing: enable_timing,
        })
    }

    /// Record on `stream` (default: the current stream).
    #[pyo3(signature = (stream = None))]
    fn record(&self, stream: Option<&Stream>) -> PyResult<()> {
        let s = stream.map(|s| s.handle).unwrap_or_else(current_handle);
        driver::event_record(self.handle, s).map_err(crate::err)
    }

    /// `stream` (default: the current stream) waits for this event.
    #[pyo3(signature = (stream = None))]
    fn wait(&self, stream: Option<&Stream>) -> PyResult<()> {
        let s = stream.map(|s| s.handle).unwrap_or_else(current_handle);
        driver::stream_wait_event(s, self.handle).map_err(crate::err)
    }

    fn synchronize(&self, py: Python<'_>) -> PyResult<()> {
        let h = self.handle;
        py.detach(|| driver::event_synchronize(h)).map_err(crate::err)
    }

    fn query(&self) -> PyResult<bool> {
        driver::event_query(self.handle).map_err(crate::err)
    }

    /// Milliseconds from this event to `end` (both recorded with timing enabled).
    fn elapsed_time(&self, end: &Event) -> PyResult<f32> {
        driver::event_elapsed_ms(self.handle, end.handle).map_err(crate::err)
    }
}

impl Drop for Event {
    fn drop(&mut self) {
        let _ = driver::event_destroy(self.handle);
    }
}

struct GraphState {
    graph: u64,
    exec: u64,
    capturing: Option<(StreamHandle, Option<Arc<StreamOwner>>)>,
    /// The thread that began the capture: what the capture keeps is noted in that thread's `CAPTURE_KEEP`, so only that
    /// thread can end it (before this rule, `end()` elsewhere took an empty list, and the graph kept nothing).
    thread: Option<std::thread::ThreadId>,
    nodes: usize,
    /// What the captured work reads and writes, kept alive for as long as the graph can replay: every Sleek tensor
    /// handed to a kernel during the capture (through the DLPack exchange table), and every object Python
    /// registered (`capture_keep`: Sleek's own copies and fills, `PreparedCall`s).
    keep: Vec<Py<PyAny>>,
    replayed: bool,
}

thread_local! {
    /// The objects noted by this thread's active capture, if one is active.
    static CAPTURE_KEEP: RefCell<Option<Vec<Py<PyAny>>>> = const { RefCell::new(None) };
}

/// Note `obj` in this thread's active capture (no-op without one). Called by the DLPack exchange for each Sleek
/// tensor converted for a kernel; costs one thread-local read outside a capture.
pub fn capture_note(obj: &Bound<'_, PyAny>) {
    CAPTURE_KEEP.with(|k| {
        if let Some(v) = k.borrow_mut().as_mut() {
            v.push(obj.clone().unbind());
        }
    });
}

/// Keep `objs` alive with the graph this thread is capturing; returns whether a capture was active.
#[pyfunction]
#[pyo3(signature = (*objs))]
pub fn capture_keep(objs: &Bound<'_, pyo3::types::PyTuple>) -> bool {
    CAPTURE_KEEP.with(|k| match k.borrow_mut().as_mut() {
        Some(v) => {
            v.extend(objs.iter().map(|o| o.unbind()));
            true
        }
        None => false,
    })
}

#[pyclass(frozen, module = "sleek._native")]
pub struct Graph {
    st: Mutex<GraphState>,
}

fn graph_state<'a>(g: &'a Graph) -> PyResult<std::sync::MutexGuard<'a, GraphState>> {
    g.st.lock()
        .map_err(|_| pyo3::exceptions::PyRuntimeError::new_err("graph state poisoned"))
}

#[pymethods]
impl Graph {
    #[new]
    fn new() -> Self {
        Graph {
            st: Mutex::new(GraphState {
                graph: 0,
                exec: 0,
                capturing: None,
                thread: None,
                nodes: 0,
                keep: Vec::new(),
                replayed: false,
            }),
        }
    }

    /// Begin capturing `stream` (mode 0: global, 1: thread-local, 2: relaxed).
    #[pyo3(signature = (stream, mode = 0))]
    fn begin(&self, stream: &Stream, mode: u32) -> PyResult<()> {
        let mut st = graph_state(self)?;
        if st.capturing.is_some() || st.exec != 0 {
            return Err(pyo3::exceptions::PyRuntimeError::new_err("graph already captured"));
        }
        if stream.handle == 0 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "the legacy default stream cannot be captured",
            ));
        }
        if CAPTURE_KEEP.with(|k| k.borrow().is_some()) {
            return Err(pyo3::exceptions::PyRuntimeError::new_err(
                "this thread is already capturing a graph",
            ));
        }
        // Every earlier free must be issued before the capture starts (they are deferred during it).
        memory::flush_deferred();
        memory::CAPTURES.fetch_add(1, Ordering::SeqCst);
        if let Err(e) = driver::begin_capture(stream.handle, mode) {
            memory::CAPTURES.fetch_sub(1, Ordering::SeqCst);
            return Err(crate::err(e));
        }
        st.capturing = Some((stream.handle, stream.owner.clone()));
        st.thread = Some(std::thread::current().id());
        CAPTURE_KEEP.with(|k| *k.borrow_mut() = Some(Vec::new()));
        Ok(())
    }

    /// End the capture and instantiate the graph.
    fn end(&self) -> PyResult<usize> {
        let mut st = graph_state(self)?;
        if st.capturing.is_none() {
            return Err(pyo3::exceptions::PyRuntimeError::new_err("graph is not capturing"));
        }
        if st.thread != Some(std::thread::current().id()) {
            // the capture stays as it is: what it keeps is noted on the other thread, which must end it
            return Err(pyo3::exceptions::PyRuntimeError::new_err(
                "a graph capture must end on the thread that began it (the objects it keeps were noted there)",
            ));
        }
        let Some((h, _owner)) = st.capturing.take() else {
            unreachable!()
        };
        st.thread = None;
        let r = driver::end_capture(h);
        memory::CAPTURES.fetch_sub(1, Ordering::SeqCst);
        // Take what the capture noted (one reference per object) before the deferred frees run.
        let mut keep = CAPTURE_KEEP.with(|k| k.borrow_mut().take()).unwrap_or_default();
        let mut seen = std::collections::HashSet::new();
        keep.retain(|o| seen.insert(o.as_ptr() as usize));
        st.keep = keep;
        memory::flush_deferred();
        let g = r.map_err(crate::err)?;
        st.graph = g;
        st.nodes = driver::graph_node_count(g).map_err(crate::err)?;
        st.exec = driver::graph_instantiate(g).map_err(crate::err)?;
        Ok(st.nodes)
    }

    /// Pre-upload the instantiated graph executable to the GPU on `stream` (eliminates first-replay cold latency).
    #[pyo3(signature = (stream = None))]
    fn upload(&self, stream: Option<&Stream>) -> PyResult<()> {
        let st = graph_state(self)?;
        if st.exec == 0 {
            return Err(pyo3::exceptions::PyRuntimeError::new_err("graph has not been captured"));
        }
        let s = stream.map(|s| s.handle).unwrap_or_else(current_handle);
        driver::graph_upload(st.exec, s).map_err(crate::err)
    }

    /// Launch the instantiated graph on `stream` (default: the current stream).
    #[pyo3(signature = (stream = None))]
    fn replay(&self, stream: Option<&Stream>) -> PyResult<()> {
        let mut st = graph_state(self)?;
        if st.exec == 0 {
            return Err(pyo3::exceptions::PyRuntimeError::new_err("graph has not been captured"));
        }
        let s = stream.map(|s| s.handle).unwrap_or_else(current_handle);
        driver::graph_launch(st.exec, s).map_err(crate::err)?;
        st.replayed = true;
        Ok(())
    }

    /// Launch the instantiated graph `count` times back-to-back on `stream` in tight Rust (zero per-replay Python overhead).
    #[pyo3(signature = (count, stream = None))]
    fn replay_n(&self, count: usize, stream: Option<&Stream>) -> PyResult<()> {
        let mut st = graph_state(self)?;
        if st.exec == 0 {
            return Err(pyo3::exceptions::PyRuntimeError::new_err("graph has not been captured"));
        }
        let s = stream.map(|s| s.handle).unwrap_or_else(current_handle);
        for _ in 0..count {
            driver::graph_launch(st.exec, s).map_err(crate::err)?;
            st.replayed = true;
        }
        Ok(())
    }

    /// How many objects the graph keeps alive (tests).
    #[getter]
    fn kept(&self) -> PyResult<usize> {
        Ok(graph_state(self)?.keep.len())
    }

    #[getter]
    fn nodes(&self) -> PyResult<usize> {
        Ok(graph_state(self)?.nodes)
    }

    /// Export this captured CUDA graph's topology to a Graphviz `.dot` file (`cuGraphDebugDotPrint`).
    #[pyo3(signature = (path, flags = 0))]
    fn debug_dot(&self, path: &str, flags: u32) -> PyResult<()> {
        let st = graph_state(self)?;
        if st.graph == 0 {
            return Err(pyo3::exceptions::PyRuntimeError::new_err("graph has not been captured"));
        }
        let cpath = std::ffi::CString::new(path)
            .map_err(|_| pyo3::exceptions::PyValueError::new_err("path must not contain interior NUL bytes"))?;
        driver::graph_debug_dot_print(st.graph, &cpath, flags).map_err(crate::err)
    }

    #[getter]
    fn capturing(&self) -> PyResult<bool> {
        Ok(graph_state(self)?.capturing.is_some())
    }

    #[getter]
    fn graph_handle(&self) -> PyResult<u64> {
        Ok(graph_state(self)?.graph)
    }

    #[getter]
    fn exec_handle(&self) -> PyResult<u64> {
        Ok(graph_state(self)?.exec)
    }

    /// Return counts of captured nodes grouped by CUDA node type (`kernel`, `memcpy`, `memcpy_batch`, `conditional`, ...).
    fn node_summary(&self) -> PyResult<std::collections::HashMap<String, usize>> {
        let st = graph_state(self)?;
        if st.graph == 0 {
            return Err(pyo3::exceptions::PyRuntimeError::new_err("graph has not been captured"));
        }
        driver::graph_node_summary(st.graph).map_err(crate::err)
    }

    /// Return captured graph edges as `(from_node, to_node, from_port, to_port, edge_type)` via `cuGraphGetEdges_v2`.
    #[allow(clippy::type_complexity)]
    fn edges(&self) -> PyResult<Vec<(u64, u64, u8, u8, u8)>> {
        let st = graph_state(self)?;
        if st.graph == 0 {
            return Err(pyo3::exceptions::PyRuntimeError::new_err("graph has not been captured"));
        }
        let raw = driver::graph_get_edges(st.graph).map_err(crate::err)?;
        Ok(raw
            .into_iter()
            .map(|(f, t, m)| (f, t, m.from_port, m.to_port, m.edge_type))
            .collect())
    }

    /// Upgrade default kernel->kernel dependency edges in this captured graph to Programmatic Dependent Launch (PDL)
    /// edge metadata (`CU_GRAPH_DEPENDENCY_TYPE_PROGRAMMATIC`), re-instantiating the executable graph.
    /// Returns the number of upgraded edges.
    fn upgrade_pdl_edges(&self) -> PyResult<usize> {
        let mut st = graph_state(self)?;
        if st.graph == 0 {
            return Err(pyo3::exceptions::PyRuntimeError::new_err("graph has not been captured"));
        }
        let raw = driver::graph_get_edges(st.graph).map_err(crate::err)?;
        let mut from_v = Vec::new();
        let mut to_v = Vec::new();
        let mut old_meta = Vec::new();
        for (f, t, m) in raw {
            if !m.is_pdl() {
                let ft = driver::graph_node_type(f).map_err(crate::err)?;
                let tt = driver::graph_node_type(t).map_err(crate::err)?;
                if ft == driver::CU_GRAPH_NODE_TYPE_KERNEL && tt == driver::CU_GRAPH_NODE_TYPE_KERNEL {
                    from_v.push(f);
                    to_v.push(t);
                    old_meta.push(m);
                }
            }
        }
        if from_v.is_empty() {
            return Ok(0);
        }
        driver::graph_remove_dependencies(st.graph, &from_v, &to_v, Some(&old_meta)).map_err(crate::err)?;
        let pdl_meta = vec![driver::GraphEdgeMeta::PDL; from_v.len()];
        driver::graph_add_dependencies(st.graph, &from_v, &to_v, Some(&pdl_meta)).map_err(crate::err)?;
        if st.exec != 0 {
            driver::graph_exec_destroy(st.exec).map_err(crate::err)?;
            st.exec = 0;
        }
        st.exec = driver::graph_instantiate(st.graph).map_err(crate::err)?;
        Ok(from_v.len())
    }

    /// Explicitly destroy the captured `CUgraphExec` and `CUgraph` immediately (idempotent).
    ///
    /// Synchronizes the device first if the graph was replayed, then destroys `CUgraphExec` and
    /// `CUgraph` BEFORE releasing kept Python objects (ensuring NCCL persistent graph references
    /// and VMM mappings tear down cleanly before `ProcessGroup.close()` / `MulticastRank.close()`).
    fn reset(&self, py: Python<'_>) -> PyResult<()> {
        let mut st = graph_state(self)?;
        if st.capturing.is_some() {
            return Err(pyo3::exceptions::PyRuntimeError::new_err(
                "cannot reset a CUDA graph while capture is active",
            ));
        }
        let exec = std::mem::replace(&mut st.exec, 0);
        let graph = std::mem::replace(&mut st.graph, 0);
        st.nodes = 0;
        let replayed = std::mem::replace(&mut st.replayed, false);
        let keep = std::mem::take(&mut st.keep);
        drop(st);
        if exec != 0 || graph != 0 || !keep.is_empty() {
            let need_sync = replayed && (exec != 0 || !keep.is_empty());
            py.detach(|| {
                if need_sync {
                    let _ = driver::synchronize();
                }
                if exec != 0 {
                    let _ = driver::graph_exec_destroy(exec);
                }
                if graph != 0 {
                    let _ = driver::graph_destroy(graph);
                }
            });
            drop(keep);
        }
        Ok(())
    }

    /// Update this graph's executable in-place from another captured `Graph` with identical topology (`cuGraphExecUpdate_v2`).
    /// Returns the driver `CUgraphExecUpdateResult` code (`0` = success).
    fn exec_update_from(&self, other: &Graph) -> PyResult<u32> {
        let st = graph_state(self)?;
        if st.exec == 0 {
            return Err(pyo3::exceptions::PyRuntimeError::new_err("graph has not been captured"));
        }
        let ost = graph_state(other)?;
        if ost.graph == 0 {
            return Err(pyo3::exceptions::PyRuntimeError::new_err(
                "source graph has not been captured",
            ));
        }
        driver::graph_exec_update(st.exec, ost.graph).map_err(crate::err)
    }
}

impl Graph {
    /// Internal Rust helper returning `(CUgraph, CUgraphExec)` handles.
    pub(crate) fn raw_handles(&self) -> PyResult<(u64, u64)> {
        let st = graph_state(self)?;
        Ok((st.graph, st.exec))
    }

    /// Clone Python keep-alive references held by this captured `Graph` (e.g. when embedded as a child graph).
    pub(crate) fn clone_keep(&self, py: Python<'_>) -> PyResult<Vec<Py<PyAny>>> {
        let st = graph_state(self)?;
        Ok(st.keep.iter().map(|o| o.clone_ref(py)).collect())
    }

    /// Take ownership of `(CUgraph, CUgraphExec, keep)` out of this `Graph` (leaving it empty) so
    /// `NativePatchExecutor` can own the graph handles and keep-alive objects directly.
    pub(crate) fn take_owned(&self) -> PyResult<(u64, u64, Vec<Py<PyAny>>)> {
        let mut st = graph_state(self)?;
        if st.capturing.is_some() || st.graph == 0 || st.exec == 0 {
            return Err(pyo3::exceptions::PyRuntimeError::new_err(
                "graph must be captured and instantiated before taking ownership",
            ));
        }
        let g = st.graph;
        let e = st.exec;
        let keep = std::mem::take(&mut st.keep);
        st.graph = 0;
        st.exec = 0;
        st.nodes = 0;
        st.replayed = false;
        Ok((g, e, keep))
    }
}

/// If `stream` (default: current) is actively capturing a CUDA graph, return its current node count.
#[pyfunction]
#[pyo3(signature = (stream = None))]
pub fn capturing_node_count(stream: Option<&Stream>) -> PyResult<Option<usize>> {
    let s = stream.map(|s| s.handle).unwrap_or_else(current_handle);
    driver::stream_capturing_node_count(s).map_err(crate::err)
}

/// If `stream` (raw CUstream handle; default: current) is actively capturing a CUDA graph,
/// return its driver capture ID; otherwise `None` (returns `None` when CUDA is uninitialized).
#[pyfunction]
#[pyo3(signature = (stream = None))]
pub fn stream_capture_id(stream: Option<u64>) -> PyResult<Option<u64>> {
    let s = stream.unwrap_or_else(current_handle);
    driver::stream_capture_id(s).map_err(crate::err)
}

impl Drop for Graph {
    fn drop(&mut self) {
        let mut ended_capture = false;
        let mut cleanup: Option<(bool, u64, u64, Vec<Py<PyAny>>)> = None;
        if let Ok(mut st) = self.st.lock() {
            if st.capturing.take().is_some() {
                memory::CAPTURES.fetch_sub(1, Ordering::SeqCst);
                ended_capture = true;
                // only the beginning thread's list is this capture's: elsewhere it may be another graph's
                if st.thread.take() == Some(std::thread::current().id()) {
                    CAPTURE_KEEP.with(|k| k.borrow_mut().take());
                }
            }
            let exec = std::mem::replace(&mut st.exec, 0);
            let graph = std::mem::replace(&mut st.graph, 0);
            st.nodes = 0;
            let replayed = std::mem::replace(&mut st.replayed, false);
            let keep = std::mem::take(&mut st.keep);
            if exec != 0 || graph != 0 || !keep.is_empty() {
                cleanup = Some((replayed, exec, graph, keep));
            }
        }
        if let Some((replayed, exec, graph, keep)) = cleanup {
            // A replay may still be running on any stream: wait for the device before the kept storage is
            // released (its frees are ordered on the streams that allocated it, not on the replay's stream).
            let need_sync = replayed && !keep.is_empty();
            driver::graph_destroy_deferred(exec, graph, need_sync, keep);
        }
        if ended_capture {
            memory::flush_deferred();
        }
    }
}
