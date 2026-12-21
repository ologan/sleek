// SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//! Zero-Python-overhead parameterized CUDA graph executor (`NativePatchExecutor`).

use super::sym::{GuardOp, SymExprProgram, SymOp};
use super::{dict_req, lock_mutex};
use crate::driver::{self, KernelNodeSnapshot};
use crate::memory::{self, Storage};
use crate::streams::{self, Graph, Stream, StreamOwner};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

/// RAII guard for stream-ordered temporary intermediate device allocations inside `NativePatchExecutor::execute`.
/// Automatically frees every recorded allocation (updating `LIVE_BYTES`/`FREES` and respecting `CAPTURES`)
/// on both normal exit and any early `?` return.
struct TempDeviceAllocs {
    stream: driver::Stream,
    owner: Option<Arc<StreamOwner>>,
    ptrs: Vec<(u64, usize)>,
}

impl TempDeviceAllocs {
    fn new(stream: driver::Stream, owner: Option<Arc<StreamOwner>>) -> Self {
        Self {
            stream,
            owner,
            ptrs: Vec::new(),
        }
    }

    fn alloc(&mut self, nbytes: usize) -> Result<u64, memory::AllocError> {
        let ptr = memory::alloc_raw_tracked(nbytes, self.stream)?;
        if ptr != 0 {
            self.ptrs.push((ptr, nbytes));
        }
        Ok(ptr)
    }
}

impl Drop for TempDeviceAllocs {
    fn drop(&mut self) {
        for (ptr, nbytes) in self.ptrs.drain(..) {
            memory::free_raw_tracked(ptr, nbytes, self.stream, self.owner.clone(), None);
        }
    }
}

#[derive(Clone, Debug)]
enum KernelFieldPatch {
    WriteU64 {
        param_idx: usize,
        byte_off: usize,
        reg: usize,
    },
    WriteI64 {
        param_idx: usize,
        byte_off: usize,
        reg: usize,
    },
    WriteI32 {
        param_idx: usize,
        byte_off: usize,
        reg: usize,
    },
    WriteU32 {
        param_idx: usize,
        byte_off: usize,
        reg: usize,
    },
    WriteF32 {
        param_idx: usize,
        byte_off: usize,
        scalar_f32_idx: usize,
    },
    PatchTmaAddr {
        param_idx: usize,
        reg: usize,
    },
}

#[derive(Clone, Debug)]
struct LocalDispatchVariant {
    guards: Vec<GuardOp>,
    func: u64,
}

#[derive(Clone, Debug)]
enum NodePatch {
    Kernel {
        node: u64,
        default_func: u64,
        snap: Box<KernelNodeSnapshot>,
        grid_regs: [Option<usize>; 3],
        block_regs: [Option<usize>; 3],
        smem_reg: Option<usize>,
        field_patches: Vec<KernelFieldPatch>,
        local_variants: Vec<LocalDispatchVariant>,
    },
    Memcpy1D {
        node: u64,
        dst_reg: usize,
        src_reg: usize,
        nbytes_reg: usize,
    },
    Memset1D {
        node: u64,
        dst_reg: usize,
        value: u32,
        elem_size: u32,
        width_reg: usize,
    },
    MemcpyBatch {
        node: u64,
        dst_regs: Vec<usize>,
        src_regs: Vec<usize>,
        size_regs: Vec<usize>,
    },
}

struct ExecChunk {
    graph: u64,
    exec: u64,
    _keep: Vec<Py<PyAny>>,
    patches: Vec<NodePatch>,
}

impl Drop for ExecChunk {
    fn drop(&mut self) {
        let exec = std::mem::replace(&mut self.exec, 0);
        let graph = std::mem::replace(&mut self.graph, 0);
        if exec != 0 || graph != 0 {
            let keep = std::mem::take(&mut self._keep);
            driver::graph_destroy_deferred(exec, graph, false, keep);
        }
    }
}

#[derive(Clone, Debug)]
struct SlotSpec {
    is_output: bool,
    size_reg: usize,
    offset_reg: Option<usize>, // Some(reg) in LivenessArena mode for intermediates; None in CachingAllocator
}

struct ExecutorState {
    chunks: Vec<ExecChunk>,
    regs: Vec<i64>,
    slot_ptrs: Vec<u64>,
    replayed: bool,
}

/// Zero-Python-overhead Rust executor for a compiled `ParameterizedGraph` variant.
///
/// Per-launch fast path:
/// 1. Evaluate `SymExprProgram` Phase A + `GuardProgram` in Rust (returns `None` on guard miss).
/// 2. Allocate intermediate buffers (1 contiguous `liveness_arena` OR per-slot `caching_allocator`)
///    and output buffers (`Storage`), with zero intermediate Python `Tensor` objects.
/// 3. Evaluate `SymExprProgram` Phase B (resolving allocated `SlotPtr`s).
/// 4. For each progressive chunk: patch executable graph nodes -> `cuGraphLaunch` (overlapping GPU
///    execution of chunk `k` with CPU patching of chunk `k+1`).
/// 5. Stream-free pure intermediate memory and return output `Storage` handles for post-launch wrapping.
#[pyclass(frozen, module = "sleek._native")]
pub struct NativePatchExecutor {
    sym: SymExprProgram,
    guards: Vec<GuardOp>,
    slots: Vec<SlotSpec>,
    liveness_arena: bool,
    interm_arena_bytes_reg: Option<usize>,
    state: Mutex<ExecutorState>,
    launches: AtomicU64,
    guard_misses: AtomicU64,
    total_patch_ns: AtomicU64,
    total_launch_ns: AtomicU64,
}

impl NativePatchExecutor {
    fn apply_node_patch(
        exec: u64,
        patch: &mut NodePatch,
        regs: &[i64],
        input_ptrs: &[u64],
        scalars_f32: &[f32],
    ) -> driver::Res<()> {
        match patch {
            NodePatch::Kernel {
                node,
                default_func,
                snap,
                grid_regs,
                block_regs,
                smem_reg,
                field_patches,
                local_variants,
            } => {
                // Local per-kernel dispatch guard selection (no whole-graph invalidation!)
                if !local_variants.is_empty() {
                    snap.func = *default_func;
                    for v in local_variants.iter() {
                        if v.guards.iter().all(|g| g.check(regs, input_ptrs)) {
                            snap.func = v.func;
                            break;
                        }
                    }
                }
                for i in 0..3 {
                    if let Some(r) = grid_regs[i] {
                        snap.grid[i] = regs[r].max(1) as u32;
                    }
                    if let Some(r) = block_regs[i] {
                        snap.block[i] = regs[r].max(1) as u32;
                    }
                }
                if let Some(r) = *smem_reg {
                    snap.smem = regs[r].max(0) as u32;
                }
                for fp in field_patches.iter() {
                    match *fp {
                        KernelFieldPatch::WriteU64 {
                            param_idx,
                            byte_off,
                            reg,
                        } => {
                            let bytes = (regs[reg] as u64).to_le_bytes();
                            write_snap_bytes(snap, param_idx, byte_off, &bytes)?;
                        }
                        KernelFieldPatch::WriteI64 {
                            param_idx,
                            byte_off,
                            reg,
                        } => {
                            let bytes = regs[reg].to_le_bytes();
                            write_snap_bytes(snap, param_idx, byte_off, &bytes)?;
                        }
                        KernelFieldPatch::WriteI32 {
                            param_idx,
                            byte_off,
                            reg,
                        } => {
                            let bytes = (regs[reg] as i32).to_le_bytes();
                            write_snap_bytes(snap, param_idx, byte_off, &bytes)?;
                        }
                        KernelFieldPatch::WriteU32 {
                            param_idx,
                            byte_off,
                            reg,
                        } => {
                            let bytes = (regs[reg] as u32).to_le_bytes();
                            write_snap_bytes(snap, param_idx, byte_off, &bytes)?;
                        }
                        KernelFieldPatch::WriteF32 {
                            param_idx,
                            byte_off,
                            scalar_f32_idx,
                        } => {
                            let val = scalars_f32.get(scalar_f32_idx).copied().unwrap_or(0.0);
                            let bytes = val.to_le_bytes();
                            write_snap_bytes(snap, param_idx, byte_off, &bytes)?;
                        }
                        KernelFieldPatch::PatchTmaAddr { param_idx, reg } => {
                            let addr = regs[reg] as u64;
                            if snap.use_extra {
                                let (off, sz) = snap.param_layout.get(param_idx).copied().unwrap_or((0, 0));
                                if sz == 128 && off + 128 <= snap.extra_buf.len() {
                                    driver::tma_replace_address(&mut snap.extra_buf[off..off + 128], addr)?;
                                }
                            } else if let Some(buf) = snap.param_bufs.get_mut(param_idx) {
                                driver::tma_replace_address(buf, addr)?;
                            }
                        }
                    }
                }
                driver::graph_exec_kernel_node_set_params(exec, *node, snap)
            }
            NodePatch::Memcpy1D {
                node,
                dst_reg,
                src_reg,
                nbytes_reg,
            } => driver::graph_exec_memcpy_node_set_1d(
                exec,
                *node,
                regs[*dst_reg] as u64,
                regs[*src_reg] as u64,
                regs[*nbytes_reg].max(0) as usize,
            ),
            NodePatch::Memset1D {
                node,
                dst_reg,
                value,
                elem_size,
                width_reg,
            } => driver::graph_exec_memset_node_set_1d(
                exec,
                *node,
                regs[*dst_reg] as u64,
                *value,
                *elem_size,
                regs[*width_reg].max(0) as usize,
            ),
            NodePatch::MemcpyBatch {
                node,
                dst_regs,
                src_regs,
                size_regs,
            } => {
                let dsts: Vec<u64> = dst_regs.iter().map(|&r| regs[r] as u64).collect();
                let srcs: Vec<u64> = src_regs.iter().map(|&r| regs[r] as u64).collect();
                let sizes: Vec<usize> = size_regs.iter().map(|&r| regs[r].max(0) as usize).collect();
                driver::graph_exec_update_memcpy_batch_node(exec, *node, &dsts, &srcs, &sizes)
            }
        }
    }
}

#[inline]
fn write_snap_bytes(snap: &mut KernelNodeSnapshot, param_idx: usize, byte_off: usize, bytes: &[u8]) -> driver::Res<()> {
    if snap.use_extra {
        let end = byte_off + bytes.len();
        if end > snap.extra_buf.len() {
            return Err(driver::CuError::invalid_value("extra_buf patch out of bounds"));
        }
        snap.extra_buf[byte_off..end].copy_from_slice(bytes);
    } else {
        let Some(buf) = snap.param_bufs.get_mut(param_idx) else {
            return Err(driver::CuError::invalid_value("param_idx out of bounds"));
        };
        let end = byte_off + bytes.len();
        if end > buf.len() {
            return Err(driver::CuError::invalid_value("param_buf patch out of bounds"));
        }
        buf[byte_off..end].copy_from_slice(bytes);
    }
    Ok(())
}

fn parse_field_patch(spec: &Bound<'_, PyAny>) -> PyResult<KernelFieldPatch> {
    let (kind, param_idx, byte_off, reg): (String, usize, usize, usize) = spec.extract()?;
    match kind.as_str() {
        "u64" => Ok(KernelFieldPatch::WriteU64 {
            param_idx,
            byte_off,
            reg,
        }),
        "i64" => Ok(KernelFieldPatch::WriteI64 {
            param_idx,
            byte_off,
            reg,
        }),
        "i32" => Ok(KernelFieldPatch::WriteI32 {
            param_idx,
            byte_off,
            reg,
        }),
        "u32" => Ok(KernelFieldPatch::WriteU32 {
            param_idx,
            byte_off,
            reg,
        }),
        "f32" => Ok(KernelFieldPatch::WriteF32 {
            param_idx,
            byte_off,
            scalar_f32_idx: reg,
        }),
        "tma_addr" => Ok(KernelFieldPatch::PatchTmaAddr { param_idx, reg }),
        _ => Err(PyValueError::new_err(format!("unknown field patch kind {kind:?}"))),
    }
}

#[pymethods]
impl NativePatchExecutor {
    /// Construct a `NativePatchExecutor` taking ownership of one or more chunk `Graph`s.
    ///
    /// Pass `keep_objects` for kernel modules and `StaticAddress`-pinned buffers; when `drop_capture_keep`
    /// is `true` (default), transient probe tensors captured only to record topology are released so
    /// parameterized graphs never pin dead probe VRAM.
    #[new]
    #[pyo3(signature = (
        chunk_graphs,
        chunk_patch_specs,
        sym_ops,
        split_idx,
        guards,
        slot_specs,
        liveness_arena = true,
        interm_arena_bytes_reg = None,
        keep_objects = Vec::new(),
        drop_capture_keep = true
    ))]
    fn new(
        chunk_graphs: Vec<PyRef<'_, Graph>>,
        chunk_patch_specs: &Bound<'_, PyList>,
        sym_ops: Vec<(u8, i64, i64)>,
        split_idx: usize,
        guards: Vec<(u8, i64, i64, i64)>,
        slot_specs: Vec<(bool, usize, Option<usize>)>,
        liveness_arena: bool,
        interm_arena_bytes_reg: Option<usize>,
        keep_objects: Vec<Py<PyAny>>,
        drop_capture_keep: bool,
    ) -> PyResult<Self> {
        if chunk_graphs.is_empty() || chunk_graphs.len() != chunk_patch_specs.len() {
            return Err(PyValueError::new_err(
                "chunk_graphs and chunk_patch_specs must be non-empty and equal length",
            ));
        }
        let mut ops = Vec::with_capacity(sym_ops.len());
        for (op, a, b) in sym_ops {
            ops.push(SymOp::from_tuple(op, a, b).map_err(PyValueError::new_err)?);
        }
        let sym = SymExprProgram { ops, split_idx };
        sym.validate().map_err(PyValueError::new_err)?;

        let mut guard_ops = Vec::with_capacity(guards.len());
        for (k, a, b, imm) in guards {
            guard_ops.push(GuardOp::from_tuple(k, a, b, imm).map_err(PyValueError::new_err)?);
        }

        let slots: Vec<SlotSpec> = slot_specs
            .into_iter()
            .map(|(is_output, size_reg, offset_reg)| SlotSpec {
                is_output,
                size_reg,
                offset_reg,
            })
            .collect();

        let mut chunks = Vec::with_capacity(chunk_graphs.len());
        let mut keep_extra = Some(keep_objects);
        for (cg, ps_any) in chunk_graphs.iter().zip(chunk_patch_specs.iter()) {
            let (g, exec, cap_keep) = cg.take_owned()?;
            let mut keep = if drop_capture_keep { Vec::new() } else { cap_keep };
            if let Some(extra) = keep_extra.take() {
                keep.extend(extra);
            }
            // Wrap immediately in `ExecChunk` so any `?` below cleans up `(g, exec)` via `Drop`.
            let mut chunk = ExecChunk {
                graph: g,
                exec,
                _keep: keep,
                patches: Vec::new(),
            };
            let nodes = driver::graph_get_nodes(g).map_err(crate::err)?;
            let ps_list = ps_any.cast::<PyList>()?;
            chunk.patches.reserve(ps_list.len());
            for item in ps_list.iter() {
                let d = item.cast::<PyDict>()?;
                let kind: String = dict_req(d, "kind")?;
                let node_idx: usize = dict_req(d, "node_index")?;
                let &node = nodes
                    .get(node_idx)
                    .ok_or_else(|| PyValueError::new_err(format!("node_index {node_idx} out of range")))?;
                match kind.as_str() {
                    "kernel" => {
                        let snap = driver::graph_kernel_node_snapshot(node).map_err(crate::err)?;
                        let grid_regs: [Option<usize>; 3] = match d.get_item("grid_regs")? {
                            Some(v) => v.extract()?,
                            None => [None, None, None],
                        };
                        let block_regs: [Option<usize>; 3] = match d.get_item("block_regs")? {
                            Some(v) => v.extract()?,
                            None => [None, None, None],
                        };
                        let smem_reg: Option<usize> = match d.get_item("smem_reg")? {
                            Some(v) => v.extract()?,
                            None => None,
                        };
                        let mut field_patches = Vec::new();
                        if let Some(fp_obj) = d.get_item("fields")? {
                            for fitem in fp_obj.cast::<PyList>()?.iter() {
                                field_patches.push(parse_field_patch(&fitem)?);
                            }
                        }
                        let mut local_variants = Vec::new();
                        if let Some(lv_obj) = d.get_item("local_variants")? {
                            for vitem in lv_obj.cast::<PyList>()?.iter() {
                                let (g_tuples, func_h): (Vec<(u8, i64, i64, i64)>, u64) = vitem.extract()?;
                                let mut lg = Vec::with_capacity(g_tuples.len());
                                for (k, a, b, imm) in g_tuples {
                                    lg.push(GuardOp::from_tuple(k, a, b, imm).map_err(PyValueError::new_err)?);
                                }
                                local_variants.push(LocalDispatchVariant {
                                    guards: lg,
                                    func: func_h,
                                });
                            }
                        }
                        let default_func = snap.func;
                        chunk.patches.push(NodePatch::Kernel {
                            node,
                            default_func,
                            snap: Box::new(snap),
                            grid_regs,
                            block_regs,
                            smem_reg,
                            field_patches,
                            local_variants,
                        });
                    }
                    "memcpy_1d" => {
                        chunk.patches.push(NodePatch::Memcpy1D {
                            node,
                            dst_reg: dict_req(d, "dst_reg")?,
                            src_reg: dict_req(d, "src_reg")?,
                            nbytes_reg: dict_req(d, "nbytes_reg")?,
                        });
                    }
                    "memset_1d" => {
                        chunk.patches.push(NodePatch::Memset1D {
                            node,
                            dst_reg: dict_req(d, "dst_reg")?,
                            value: dict_req(d, "value")?,
                            elem_size: dict_req(d, "elem_size")?,
                            width_reg: dict_req(d, "width_reg")?,
                        });
                    }
                    "memcpy_batch" => {
                        chunk.patches.push(NodePatch::MemcpyBatch {
                            node,
                            dst_regs: dict_req(d, "dst_regs")?,
                            src_regs: dict_req(d, "src_regs")?,
                            size_regs: dict_req(d, "size_regs")?,
                        });
                    }
                    _ => return Err(PyValueError::new_err(format!("unknown node patch kind {kind:?}"))),
                }
            }
            chunks.push(chunk);
        }

        let n_regs = sym.ops.len();
        let n_slots = slots.len();
        Ok(NativePatchExecutor {
            sym,
            guards: guard_ops,
            slots,
            liveness_arena,
            interm_arena_bytes_reg,
            state: Mutex::new(ExecutorState {
                chunks,
                regs: vec![0i64; n_regs],
                slot_ptrs: vec![0u64; n_slots],
                replayed: false,
            }),
            launches: AtomicU64::new(0),
            guard_misses: AtomicU64::new(0),
            total_patch_ns: AtomicU64::new(0),
            total_launch_ns: AtomicU64::new(0),
        })
    }

    /// Execute the parameterized graph fast path in Rust.
    ///
    /// Returns `None` on guard miss (caller retraces/caches a variant); otherwise returns
    /// `Some(Vec<Storage>)` containing the freshly allocated output `Storage` objects (wrapped into
    /// Python `Tensor`s **after** `cuGraphLaunch` returns).
    #[pyo3(signature = (dims, strides, input_ptrs, scalars_i64 = Vec::new(), scalars_f32 = Vec::new(), stream = None))]
    fn execute(
        &self,
        dims: Vec<i64>,
        strides: Vec<i64>,
        input_ptrs: Vec<u64>,
        scalars_i64: Vec<i64>,
        scalars_f32: Vec<f32>,
        stream: Option<&Stream>,
    ) -> PyResult<Option<Vec<Storage>>> {
        let mut st = lock_mutex(&self.state)?;

        // 1. Evaluate Phase A symbolic expressions (input-dependent sizes/guards)
        let split = self.sym.split_idx;
        let state_ref = &mut *st;
        self.sym
            .eval_range(
                0..split,
                &dims,
                &strides,
                &input_ptrs,
                &scalars_i64,
                &state_ref.slot_ptrs,
                &mut state_ref.regs,
            )
            .map_err(PyValueError::new_err)?;

        // 2. Check top-level guards in nanoseconds
        for g in &self.guards {
            if !g.check(&state_ref.regs, &input_ptrs) {
                self.guard_misses.fetch_add(1, Ordering::Relaxed);
                return Ok(None);
            }
        }

        // 3. Allocate intermediate buffers (RAII-guarded, zero intermediate Python objects!) and output buffers
        let (s_handle, s_owner) = match stream {
            Some(s) => (s.handle, s.owner.clone()),
            None => streams::current(),
        };

        let mut temp_allocs = TempDeviceAllocs::new(s_handle, s_owner.clone());
        let mut output_storages: Vec<Storage> = Vec::new();

        if self.liveness_arena {
            if let Some(arena_reg) = self.interm_arena_bytes_reg {
                let arena_bytes = state_ref.regs[arena_reg].max(0) as usize;
                let arena_base = temp_allocs.alloc(arena_bytes).map_err(crate::alloc_err)?;
                for (idx, slot) in self.slots.iter().enumerate() {
                    if !slot.is_output {
                        let off = slot.offset_reg.map(|r| state_ref.regs[r].max(0) as u64).unwrap_or(0);
                        state_ref.slot_ptrs[idx] = if arena_base != 0 { arena_base + off } else { 0 };
                    }
                }
            }
        }

        // Allocate outputs (and per-slot intermediates in caching_allocator mode).
        // Any `?` failure here automatically drops `temp_allocs`, freeing all prior intermediates.
        for (idx, slot) in self.slots.iter().enumerate() {
            if slot.is_output {
                let nbytes = state_ref.regs[slot.size_reg].max(0) as usize;
                let storage = Storage::device(nbytes, s_handle, s_owner.clone()).map_err(crate::alloc_err)?;
                state_ref.slot_ptrs[idx] = storage.ptr;
                output_storages.push(storage);
            } else if !self.liveness_arena {
                let nbytes = state_ref.regs[slot.size_reg].max(0) as usize;
                state_ref.slot_ptrs[idx] = temp_allocs.alloc(nbytes).map_err(crate::alloc_err)?;
            }
        }

        // 4. Evaluate Phase B symbolic expressions (resolving SlotPtr addresses)
        let total_ops = self.sym.ops.len();
        self.sym
            .eval_range(
                split..total_ops,
                &dims,
                &strides,
                &input_ptrs,
                &scalars_i64,
                &state_ref.slot_ptrs,
                &mut state_ref.regs,
            )
            .map_err(PyValueError::new_err)?;

        // 5. Progressive chunk loop: patch chunk k -> cuGraphLaunch(chunk k) -> patch chunk k+1 ...
        let mut patch_ns_sum = 0u64;
        let mut launch_ns_sum = 0u64;
        let mut exec_err: Option<driver::CuError> = None;
        for chunk in &mut state_ref.chunks {
            let t0 = Instant::now();
            for patch in &mut chunk.patches {
                if let Err(e) = Self::apply_node_patch(chunk.exec, patch, &state_ref.regs, &input_ptrs, &scalars_f32) {
                    exec_err = Some(e);
                    break;
                }
            }
            patch_ns_sum += t0.elapsed().as_nanos() as u64;
            if exec_err.is_some() {
                break;
            }
            let t1 = Instant::now();
            if let Err(e) = driver::graph_launch(chunk.exec, s_handle) {
                exec_err = Some(e);
                break;
            }
            launch_ns_sum += t1.elapsed().as_nanos() as u64;
            state_ref.replayed = true;
        }

        // 6. Stream-ordered free of pure intermediates (hardware waits until launched graph finishes!)
        drop(temp_allocs);
        if let Some(e) = exec_err {
            return Err(crate::err(e));
        }

        self.launches.fetch_add(1, Ordering::Relaxed);
        self.total_patch_ns.fetch_add(patch_ns_sum, Ordering::Relaxed);
        self.total_launch_ns.fetch_add(launch_ns_sum, Ordering::Relaxed);
        Ok(Some(output_storages))
    }

    #[pyo3(signature = (stream = None))]
    fn upload(&self, stream: Option<&Stream>) -> PyResult<()> {
        let st = lock_mutex(&self.state)?;
        let s = stream.map(|x| x.handle).unwrap_or_else(streams::current_handle);
        for chunk in &st.chunks {
            driver::graph_upload(chunk.exec, s).map_err(crate::err)?;
        }
        Ok(())
    }

    fn stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let st = lock_mutex(&self.state)?;
        let d = PyDict::new(py);
        let launches = self.launches.load(Ordering::Relaxed);
        let patch_ns = self.total_patch_ns.load(Ordering::Relaxed);
        let launch_ns = self.total_launch_ns.load(Ordering::Relaxed);
        d.set_item("launches", launches)?;
        d.set_item("guard_misses", self.guard_misses.load(Ordering::Relaxed))?;
        d.set_item("chunks", st.chunks.len())?;
        d.set_item(
            "patched_nodes",
            st.chunks.iter().map(|c| c.patches.len()).sum::<usize>(),
        )?;
        d.set_item(
            "avg_patch_us",
            if launches > 0 {
                (patch_ns as f64) / (launches as f64) / 1000.0
            } else {
                0.0
            },
        )?;
        d.set_item(
            "avg_launch_us",
            if launches > 0 {
                (launch_ns as f64) / (launches as f64) / 1000.0
            } else {
                0.0
            },
        )?;
        Ok(d)
    }
}

impl Drop for NativePatchExecutor {
    fn drop(&mut self) {
        if let Ok(mut st) = self.state.lock() {
            let replayed = std::mem::replace(&mut st.replayed, false);
            let chunks = std::mem::take(&mut st.chunks);
            if !chunks.is_empty() {
                crate::memory::run_or_defer(move || {
                    if replayed {
                        let _ = driver::synchronize();
                    }
                    for mut chunk in chunks {
                        let exec = std::mem::replace(&mut chunk.exec, 0);
                        let graph = std::mem::replace(&mut chunk.graph, 0);
                        if exec != 0 {
                            let _ = driver::graph_exec_destroy(exec);
                        }
                        if graph != 0 {
                            let _ = driver::graph_destroy(graph);
                        }
                    }
                });
            }
        }
    }
}
