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
use crate::memory;
use pyo3::prelude::*;
use std::cell::RefCell;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};

/// Destroys a stream Sleek created when the last reference (a Python `Stream`, a storage allocated on it, or
/// a thread's current-stream slot) goes.
pub struct StreamOwner {
    pub handle: StreamHandle,
}

impl Drop for StreamOwner {
    fn drop(&mut self) {
        let _ = driver::stream_destroy(self.handle);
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
            owner: Some(Arc::new(StreamOwner { handle: h })),
        })
    }

    /// A stream someone else owns (the legacy default stream is 0); Sleek never destroys it.
    #[staticmethod]
    fn external(handle: u64) -> Self {
        Stream { handle, owner: None }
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
}

/// If `stream` (default: current) is actively capturing a CUDA graph, return its current node count.
#[pyfunction]
#[pyo3(signature = (stream = None))]
pub fn capturing_node_count(stream: Option<&Stream>) -> PyResult<Option<usize>> {
    let s = stream.map(|s| s.handle).unwrap_or_else(current_handle);
    driver::stream_capturing_node_count(s).map_err(crate::err)
}

fn destroy(st: &mut GraphState) -> PyResult<()> {
    if st.exec != 0 {
        driver::graph_exec_destroy(st.exec).map_err(crate::err)?;
        st.exec = 0;
    }
    if st.graph != 0 {
        driver::graph_destroy(st.graph).map_err(crate::err)?;
        st.graph = 0;
    }
    st.nodes = 0;
    Ok(())
}

impl Drop for Graph {
    fn drop(&mut self) {
        if let Ok(mut st) = self.st.lock() {
            if st.capturing.take().is_some() {
                memory::CAPTURES.fetch_sub(1, Ordering::SeqCst);
                // only the beginning thread's list is this capture's: elsewhere it may be another graph's
                if st.thread.take() == Some(std::thread::current().id()) {
                    CAPTURE_KEEP.with(|k| k.borrow_mut().take());
                }
            }
            // A replay may still be running on any stream: wait for the device before the kept storage is
            // released (its frees are ordered on the streams that allocated it, not on the replay's stream).
            if st.replayed && !st.keep.is_empty() {
                let _ = driver::synchronize();
            }
            let _ = destroy(&mut st);
            st.keep.clear();
        }
    }
}
