// SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//! Parameterized Dynamic-Shape CUDA Graphs & CUDA 13.5 explicit graph primitives.
//!
//! All CUDA driver FFI lives inside `crate::driver`; this module is 100% safe Rust.
//! It provides:
//! - `SymExprProgram` & `GuardProgram`: flat zero-allocation symbolic arithmetic & guard VM.
//! - `NativeKernel`: direct PTX/cubin `CUmodule`/`CUfunction` loader + `cuFuncGetParamInfo` introspector.
//! - `inspect_graph` & `dual_capture_diff`: node/param introspection & verified pointer/TMA byte-diffing.
//! - `NativePatchExecutor`: per-invocation Rust fast path (guards -> SymExpr -> liveness arena or caching
//!   pool with zero intermediate Python tensors -> progressive chunked `patch -> cuGraphLaunch` ->
//!   stream-ordered intermediate frees -> output `Storage` handles for post-launch Tensor wrapping).
//! - `GraphBuilder` & `BuiltGraph`: explicit CUDA 13.5 `MEMCPY_BATCH`, `CONDITIONAL` (`IF`/`WHILE`/`SWITCH`),
//!   PDL `CUgraphEdgeData`, and `device_updatable` (`cudaGraphKernelNodeUpdatesApply`) graph APIs.
//! - `VmmArena`: driver VMM wrapper (`cuMemMap`/`cuMemUnmap`) for Phase 1 comparison benchmarks.

use crate::driver::{self, GraphEdgeMeta, KernelNodeSnapshot};
use crate::memory::{self, Storage};
use crate::streams::{self, Graph, Stream};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList};
use std::collections::HashMap;
use std::ffi::CString;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

type GraphEdgeTuple = (u64, u64, u8, u8, u8);
type DiffPatchTuple = (String, usize, usize, usize);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SymOp {
    Const(i64),
    InputDim(usize),
    InputStride(usize),
    InputPtr(usize),
    InputScalarI64(usize),
    SlotPtr(usize),
    Add(usize, usize),
    Sub(usize, usize),
    Mul(usize, usize),
    FloorDiv(usize, usize),
    CeilDiv(usize, usize),
    Mod(usize, usize),
    Min(usize, usize),
    Max(usize, usize),
    AlignUp(usize, usize),
    Shl(usize, usize),
    Shr(usize, usize),
    BitAnd(usize, usize),
}

impl SymOp {
    pub fn from_tuple(op: u8, a: i64, b: i64) -> Result<Self, String> {
        let ua = || usize::try_from(a).map_err(|_| format!("negative SymOp operand a={a}"));
        let ub = || usize::try_from(b).map_err(|_| format!("negative SymOp operand b={b}"));
        match op {
            0 => Ok(SymOp::Const(a)),
            1 => Ok(SymOp::InputDim(ua()?)),
            2 => Ok(SymOp::InputStride(ua()?)),
            3 => Ok(SymOp::InputPtr(ua()?)),
            4 => Ok(SymOp::InputScalarI64(ua()?)),
            5 => Ok(SymOp::SlotPtr(ua()?)),
            10 => Ok(SymOp::Add(ua()?, ub()?)),
            11 => Ok(SymOp::Sub(ua()?, ub()?)),
            12 => Ok(SymOp::Mul(ua()?, ub()?)),
            13 => Ok(SymOp::FloorDiv(ua()?, ub()?)),
            14 => Ok(SymOp::CeilDiv(ua()?, ub()?)),
            15 => Ok(SymOp::Mod(ua()?, ub()?)),
            16 => Ok(SymOp::Min(ua()?, ub()?)),
            17 => Ok(SymOp::Max(ua()?, ub()?)),
            18 => Ok(SymOp::AlignUp(ua()?, ub()?)),
            19 => Ok(SymOp::Shl(ua()?, ub()?)),
            20 => Ok(SymOp::Shr(ua()?, ub()?)),
            21 => Ok(SymOp::BitAnd(ua()?, ub()?)),
            _ => Err(format!("unknown SymOp opcode {op}")),
        }
    }
}

#[derive(Debug, Clone)]
pub struct SymExprProgram {
    pub ops: Vec<SymOp>,
    /// Instructions `0..split_idx` depend only on inputs (used for guards & allocation sizes).
    /// Instructions `split_idx..ops.len()` may also read `SlotPtr` (allocated addresses).
    pub split_idx: usize,
}

impl SymExprProgram {
    pub fn validate(&self) -> Result<(), String> {
        if self.split_idx > self.ops.len() {
            return Err("SymExprProgram split_idx exceeds ops length".into());
        }
        for (i, &op) in self.ops.iter().enumerate() {
            let check_reg = |r: usize| -> Result<(), String> {
                if r >= i {
                    Err(format!("SymOp at {i} references non-earlier register {r}"))
                } else {
                    Ok(())
                }
            };
            match op {
                SymOp::SlotPtr(_) if i < self.split_idx => {
                    return Err(format!("SlotPtr at {i} appears before split_idx {}", self.split_idx));
                }
                SymOp::Add(a, b)
                | SymOp::Sub(a, b)
                | SymOp::Mul(a, b)
                | SymOp::FloorDiv(a, b)
                | SymOp::CeilDiv(a, b)
                | SymOp::Mod(a, b)
                | SymOp::Min(a, b)
                | SymOp::Max(a, b)
                | SymOp::AlignUp(a, b)
                | SymOp::Shl(a, b)
                | SymOp::Shr(a, b)
                | SymOp::BitAnd(a, b) => {
                    check_reg(a)?;
                    check_reg(b)?;
                }
                _ => {}
            }
        }
        Ok(())
    }

    #[inline]
    pub fn eval_range(
        &self,
        range: std::ops::Range<usize>,
        dims: &[i64],
        strides: &[i64],
        input_ptrs: &[u64],
        scalars_i64: &[i64],
        slot_ptrs: &[u64],
        regs: &mut [i64],
    ) -> Result<(), String> {
        for i in range {
            let v = match self.ops[i] {
                SymOp::Const(c) => c,
                SymOp::InputDim(idx) => *dims.get(idx).ok_or_else(|| format!("InputDim({idx}) out of range"))?,
                SymOp::InputStride(idx) => *strides
                    .get(idx)
                    .ok_or_else(|| format!("InputStride({idx}) out of range"))?,
                SymOp::InputPtr(idx) => *input_ptrs
                    .get(idx)
                    .ok_or_else(|| format!("InputPtr({idx}) out of range"))?
                    as i64,
                SymOp::InputScalarI64(idx) => *scalars_i64
                    .get(idx)
                    .ok_or_else(|| format!("InputScalarI64({idx}) out of range"))?,
                SymOp::SlotPtr(idx) => *slot_ptrs
                    .get(idx)
                    .ok_or_else(|| format!("SlotPtr({idx}) out of range"))?
                    as i64,
                SymOp::Add(a, b) => regs[a].wrapping_add(regs[b]),
                SymOp::Sub(a, b) => regs[a].wrapping_sub(regs[b]),
                SymOp::Mul(a, b) => regs[a].wrapping_mul(regs[b]),
                SymOp::FloorDiv(a, b) => {
                    let d = regs[b];
                    if d == 0 {
                        return Err("division by zero in SymExpr".into());
                    }
                    regs[a].div_euclid(d)
                }
                SymOp::CeilDiv(a, b) => {
                    let x = regs[a];
                    let d = regs[b];
                    if d <= 0 {
                        return Err("non-positive divisor in CeilDiv".into());
                    }
                    if x <= 0 { 0 } else { (x.saturating_add(d - 1)) / d }
                }
                SymOp::Mod(a, b) => {
                    let d = regs[b];
                    if d == 0 {
                        return Err("modulo by zero in SymExpr".into());
                    }
                    regs[a].rem_euclid(d)
                }
                SymOp::Min(a, b) => regs[a].min(regs[b]),
                SymOp::Max(a, b) => regs[a].max(regs[b]),
                SymOp::AlignUp(a, b) => {
                    let x = regs[a];
                    let al = regs[b];
                    if al <= 0 {
                        return Err("non-positive alignment in AlignUp".into());
                    }
                    if x <= 0 {
                        0
                    } else {
                        ((x.saturating_add(al - 1)) / al).saturating_mul(al)
                    }
                }
                SymOp::Shl(a, b) => regs[a].wrapping_shl(regs[b] as u32),
                SymOp::Shr(a, b) => regs[a].wrapping_shr(regs[b] as u32),
                SymOp::BitAnd(a, b) => regs[a] & regs[b],
            };
            regs[i] = v;
        }
        Ok(())
    }
}

// ------------------------------------------------------------------------------------------- Guard Evaluator

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GuardOp {
    Eq(usize, usize),
    Ne(usize, usize),
    Lt(usize, usize),
    Le(usize, usize),
    Gt(usize, usize),
    Ge(usize, usize),
    DivisibleBy(usize, i64),
    PtrAligned(usize, u64),
    Int32Bounds(usize),
    PinnedPtrEq(usize, u64),
}

impl GuardOp {
    pub fn from_tuple(kind: u8, a: i64, b: i64, imm: i64) -> Result<Self, String> {
        let ua = || usize::try_from(a).map_err(|_| format!("negative GuardOp operand a={a}"));
        let ub = || usize::try_from(b).map_err(|_| format!("negative GuardOp operand b={b}"));
        match kind {
            0 => Ok(GuardOp::Eq(ua()?, ub()?)),
            1 => Ok(GuardOp::Ne(ua()?, ub()?)),
            2 => Ok(GuardOp::Lt(ua()?, ub()?)),
            3 => Ok(GuardOp::Le(ua()?, ub()?)),
            4 => Ok(GuardOp::Gt(ua()?, ub()?)),
            5 => Ok(GuardOp::Ge(ua()?, ub()?)),
            6 => Ok(GuardOp::DivisibleBy(ua()?, imm)),
            7 => Ok(GuardOp::PtrAligned(ua()?, imm as u64)),
            8 => Ok(GuardOp::Int32Bounds(ua()?)),
            9 => Ok(GuardOp::PinnedPtrEq(ua()?, imm as u64)),
            _ => Err(format!("unknown GuardOp kind {kind}")),
        }
    }

    #[inline]
    pub fn check(&self, regs: &[i64], input_ptrs: &[u64]) -> bool {
        match *self {
            GuardOp::Eq(a, b) => regs[a] == regs[b],
            GuardOp::Ne(a, b) => regs[a] != regs[b],
            GuardOp::Lt(a, b) => regs[a] < regs[b],
            GuardOp::Le(a, b) => regs[a] <= regs[b],
            GuardOp::Gt(a, b) => regs[a] > regs[b],
            GuardOp::Ge(a, b) => regs[a] >= regs[b],
            GuardOp::DivisibleBy(a, m) => m > 0 && (regs[a] % m == 0),
            GuardOp::PtrAligned(idx, align) => align > 0 && input_ptrs.get(idx).is_some_and(|&p| p % align == 0),
            GuardOp::Int32Bounds(a) => regs[a] >= i32::MIN as i64 && regs[a] <= i32::MAX as i64,
            GuardOp::PinnedPtrEq(idx, expected) => input_ptrs.get(idx).copied() == Some(expected),
        }
    }
}

// ------------------------------------------------------------------------------------------- Typed kernel arg encoding

fn encode_arg_specs(specs: &Bound<'_, PyList>) -> PyResult<Vec<Vec<u8>>> {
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

// ------------------------------------------------------------------------------------------- NativeKernel (Tier 1)

/// Direct PTX or cubin kernel loaded via `cuModuleLoadData` + `cuModuleGetFunction` (Tier 1 native path).
#[pyclass(frozen, module = "sleek._native")]
pub struct NativeKernel {
    module: u64,
    #[pyo3(get)]
    pub func: u64,
    #[pyo3(get)]
    pub name: String,
    layout: Vec<(usize, usize)>,
}

#[pymethods]
impl NativeKernel {
    /// Load a PTX text (bytes/str) or cubin binary and resolve entry function `name`.
    #[new]
    #[pyo3(signature = (image, name))]
    fn new(image: &Bound<'_, PyAny>, name: String) -> PyResult<Self> {
        let mut raw: Vec<u8> = if let Ok(s) = image.extract::<String>() {
            s.into_bytes()
        } else if let Ok(b) = image.cast::<PyBytes>() {
            b.as_bytes().to_vec()
        } else {
            return Err(PyValueError::new_err(
                "NativeKernel image must be bytes or str (PTX/cubin)",
            ));
        };
        // PTX images must be NUL-terminated for cuModuleLoadData; cubins start with 0x7f ELF.
        let is_elf = raw.len() >= 4 && &raw[0..4] == b"\x7fELF";
        if !is_elf && raw.last().copied() != Some(0) {
            raw.push(0);
        }
        let cname =
            CString::new(name.as_str()).map_err(|_| PyValueError::new_err("kernel name must not contain NUL bytes"))?;
        let module = driver::module_load_data(&raw).map_err(crate::err)?;
        let func = match driver::module_get_function(module, &cname) {
            Ok(f) => f,
            Err(e) => {
                let _ = driver::module_unload(module);
                return Err(crate::err(e));
            }
        };
        let layout = driver::func_param_layout(func).unwrap_or_default();
        Ok(NativeKernel {
            module,
            func,
            name,
            layout,
        })
    }

    /// Parameter layout `[(offset, size), ...]` returned by `cuFuncGetParamInfo`.
    fn param_layout(&self) -> Vec<(usize, usize)> {
        self.layout.clone()
    }

    /// Launch kernel with typed `arg_specs = [(kind, value), ...]` (`u64`, `i64`, `i32`, `u32`, `f32`, `f64`, `bytes`).
    #[pyo3(signature = (grid, block, arg_specs, smem = 0, stream = None, pdl = false))]
    fn launch(
        &self,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        arg_specs: &Bound<'_, PyList>,
        smem: u32,
        stream: Option<&Stream>,
        pdl: bool,
    ) -> PyResult<()> {
        let params = encode_arg_specs(arg_specs)?;
        let s = stream.map(|st| st.handle).unwrap_or_else(streams::current_handle);
        driver::launch_kernel_bytes(
            self.func,
            [grid.0, grid.1, grid.2],
            [block.0, block.1, block.2],
            smem,
            s,
            &params,
            pdl,
        )
        .map_err(crate::err)
    }

    fn __repr__(&self) -> String {
        format!(
            "NativeKernel({:?}, func={:#x}, params={})",
            self.name,
            self.func,
            self.layout.len()
        )
    }
}

impl Drop for NativeKernel {
    fn drop(&mut self) {
        let module = self.module;
        if module != 0 {
            crate::memory::run_or_defer(move || {
                let _ = driver::module_unload(module);
            });
        }
    }
}

// ------------------------------------------------------------------------------------------- Graph Introspection & Dual-Capture Differ

/// Return node-level metadata for every node in a captured `Graph`.
#[pyfunction]
pub fn inspect_graph_nodes<'py>(py: Python<'py>, graph: &Graph) -> PyResult<Bound<'py, PyList>> {
    let (g, _exec) = graph.raw_handles()?;
    if g == 0 {
        return Err(PyRuntimeError::new_err("graph has not been captured"));
    }
    let nodes = driver::graph_get_nodes(g).map_err(crate::err)?;
    let out = PyList::empty(py);
    for (idx, node) in nodes.into_iter().enumerate() {
        let ty = driver::graph_node_type(node).map_err(crate::err)?;
        let ty_name = driver::graph_node_type_name(ty);
        let d = PyDict::new(py);
        d.set_item("index", idx)?;
        d.set_item("handle", node)?;
        d.set_item("type_id", ty)?;
        d.set_item("type", ty_name)?;
        match ty_name {
            "kernel" => {
                let snap = driver::graph_kernel_node_snapshot(node).map_err(crate::err)?;
                d.set_item("func", snap.func)?;
                d.set_item("kern", snap.kern)?;
                d.set_item("grid", (snap.grid[0], snap.grid[1], snap.grid[2]))?;
                d.set_item("block", (snap.block[0], snap.block[1], snap.block[2]))?;
                d.set_item("smem", snap.smem)?;
                d.set_item("use_extra", snap.use_extra)?;
                d.set_item("param_layout", snap.param_layout)?;
            }
            "memcpy" => {
                let snap = driver::graph_memcpy_node_snapshot(node).map_err(crate::err)?;
                d.set_item("dst", snap.dst)?;
                d.set_item("src", snap.src)?;
                d.set_item("width_bytes", snap.width_bytes)?;
                d.set_item("height", snap.height)?;
                d.set_item("depth", snap.depth)?;
                d.set_item("is_1d_device", snap.is_1d_device)?;
            }
            "memset" => {
                let snap = driver::graph_memset_node_snapshot(node).map_err(crate::err)?;
                d.set_item("dst", snap.dst)?;
                d.set_item("value", snap.value)?;
                d.set_item("elem_size", snap.elem_size)?;
                d.set_item("width", snap.width)?;
                d.set_item("height", snap.height)?;
            }
            "memcpy_batch" => {
                let (dsts, srcs, sizes) = driver::graph_memcpy_batch_snapshot(node).map_err(crate::err)?;
                d.set_item("count", dsts.len())?;
                d.set_item("dsts", dsts)?;
                d.set_item("srcs", srcs)?;
                d.set_item("sizes", sizes)?;
            }
            _ => {}
        }
        out.append(d)?;
    }
    Ok(out)
}

fn diff_byte_slice_for_ptrs(
    node_idx: usize,
    param_idx: usize,
    buf_a: &[u8],
    buf_b: &[u8],
    probe_pairs: &[(u64, u64)],
    ctrl_a: Option<&[u8]>,
    ctrl_b: Option<&[u8]>,
) -> Result<Vec<DiffPatchTuple>, String> {
    if buf_a.len() != buf_b.len() {
        return Err(format!(
            "node {node_idx} param {param_idx}: param buffer length mismatch ({} vs {})",
            buf_a.len(),
            buf_b.len()
        ));
    }
    // Empirically identify non-deterministic padding bytes ONLY inside proven ABI padding zones:
    //   1. Reserved hardware tail bytes `[64..128]` of a 128-byte `CUtensorMap` TMA descriptor.
    //   2. Alignment tail padding `[len-4..len]` of an 8-byte-aligned multi-field C/LLVM struct (`len >= 16`, `len != 128`).
    // Never mask scalar parameters (`len <= 8`) or active payload bytes so stateful/adversarial
    // scalar parameters always fail loud!
    let mut nondet = vec![false; buf_a.len()];
    let allow_padding_range: Option<std::ops::Range<usize>> = if buf_a.len() == 128 {
        Some(64..128)
    } else if buf_a.len() >= 16 && buf_a.len() % 8 == 0 {
        Some((buf_a.len() - 4)..buf_a.len())
    } else {
        None
    };
    if let Some(pad_range) = allow_padding_range {
        if let Some(ca) = ctrl_a
            && ca.len() == buf_a.len()
        {
            for i in pad_range.clone() {
                if buf_a[i] != ca[i] {
                    nondet[i] = true;
                }
            }
        }
        if let Some(cb) = ctrl_b
            && cb.len() == buf_b.len()
        {
            for i in pad_range {
                if buf_b[i] != cb[i] {
                    nondet[i] = true;
                }
            }
        }
    }
    if (0..buf_a.len()).all(|i| buf_a[i] == buf_b[i] || nondet[i]) {
        return Ok(Vec::new());
    }
    // Check 128-byte CUtensorMap (TMA descriptor) via official cuTensorMapReplaceAddress round-trip!
    if buf_a.len() == 128 {
        let mut matched: Vec<usize> = Vec::new();
        for (p_idx, &(_pa, pb)) in probe_pairs.iter().enumerate() {
            let mut test = buf_a.to_vec();
            if driver::tma_replace_address(&mut test, pb).is_ok()
                && test != buf_a
                && (0..128).all(|i| test[i] == buf_b[i] || nondet[i])
                && (0..128).any(|i| !nondet[i] && buf_a[i] != buf_b[i] && test[i] == buf_b[i])
            {
                matched.push(p_idx);
            }
        }
        if matched.len() == 1 {
            return Ok(vec![("tma_addr".into(), param_idx, 0, matched[0])]);
        }
    }
    // Otherwise locate 8-byte pointer fields matching a unique (pa, pb) probe pair.
    let mut covered = vec![false; buf_a.len()];
    let mut patches = Vec::new();
    let mut off = 0usize;
    while off + 8 <= buf_a.len() {
        let any_nondet = nondet[off..off + 8].iter().any(|&b| b);
        let va = u64::from_le_bytes(buf_a[off..off + 8].try_into().unwrap());
        let vb = u64::from_le_bytes(buf_b[off..off + 8].try_into().unwrap());
        if !any_nondet && va != vb {
            let mut matched = Vec::new();
            for (p_idx, &(pa, pb)) in probe_pairs.iter().enumerate() {
                if va == pa && vb == pb {
                    matched.push(p_idx);
                }
            }
            if matched.len() == 1 {
                patches.push(("ptr_u64".into(), param_idx, off, matched[0]));
                for c in &mut covered[off..off + 8] {
                    *c = true;
                }
                off += 8;
                continue;
            } else if matched.len() > 1 {
                return Err(format!(
                    "node {node_idx} param {param_idx} offset {off}: ambiguous pointer diff (matched probes {matched:?})"
                ));
            }
        }
        off += 4; // allow 4-byte aligned struct packing
    }
    // Fail loud on ANY deterministic unexplained byte difference!
    for i in 0..buf_a.len() {
        if buf_a[i] != buf_b[i] && !covered[i] && !nondet[i] {
            return Err(format!(
                "node {node_idx} param {param_idx} byte {i}: unexplained parameter byte diff \
                 (0x{:02x} -> 0x{:02x}); refusing unsafe pointer parameterization",
                buf_a[i], buf_b[i]
            ));
        }
    }
    Ok(patches)
}

/// Safe dual-capture parameter byte-differ for Tier 2 (CuTe-DSL/Triton) & Tier 3 (cuBLAS/cuDNN/FlashInfer) nodes.
///
/// Compares two captured `Graph`s recorded with disjoint probe pointers `probe_pairs = [(ptr_a, ptr_b), ...]`,
/// locates every 8-byte device pointer and 128-byte `CUtensorMap` (verified via `cuTensorMapReplaceAddress`),
/// and raises `ValueError` on ANY deterministic unexplained byte diff.
///
/// Optional `ctrl_a` / `ctrl_b` control graphs (captured with the same pointers as `graph_a` / `graph_b`)
/// empirically identify uninitialized C/LLVM struct tail padding or reserved `CUtensorMap` bytes that
/// fluctuate even across identical-pointer captures without weakening deterministic diff checks.
#[pyfunction]
#[pyo3(signature = (graph_a, graph_b, probe_pairs, ctrl_a = None, ctrl_b = None))]
pub fn dual_capture_diff<'py>(
    py: Python<'py>,
    graph_a: &Graph,
    graph_b: &Graph,
    probe_pairs: Vec<(u64, u64)>,
    ctrl_a: Option<&Graph>,
    ctrl_b: Option<&Graph>,
) -> PyResult<Bound<'py, PyList>> {
    let (ga, _) = graph_a.raw_handles()?;
    let (gb, _) = graph_b.raw_handles()?;
    if ga == 0 || gb == 0 {
        return Err(PyRuntimeError::new_err("both graphs must be captured before diffing"));
    }
    let nodes_a = driver::graph_get_nodes(ga).map_err(crate::err)?;
    let nodes_b = driver::graph_get_nodes(gb).map_err(crate::err)?;
    if nodes_a.len() != nodes_b.len() {
        return Err(PyValueError::new_err(format!(
            "dual-capture topology mismatch: graph A has {} nodes, graph B has {}",
            nodes_a.len(),
            nodes_b.len()
        )));
    }
    let nodes_ca: Option<Vec<u64>> = match ctrl_a {
        Some(g) => {
            let (h, _) = g.raw_handles()?;
            if h == 0 {
                return Err(PyRuntimeError::new_err("ctrl_a graph has not been captured"));
            }
            let ns = driver::graph_get_nodes(h).map_err(crate::err)?;
            if ns.len() != nodes_a.len() {
                return Err(PyValueError::new_err(format!(
                    "dual-capture ctrl_a topology mismatch: {} vs {} nodes",
                    ns.len(),
                    nodes_a.len()
                )));
            }
            Some(ns)
        }
        None => None,
    };
    let nodes_cb: Option<Vec<u64>> = match ctrl_b {
        Some(g) => {
            let (h, _) = g.raw_handles()?;
            if h == 0 {
                return Err(PyRuntimeError::new_err("ctrl_b graph has not been captured"));
            }
            let ns = driver::graph_get_nodes(h).map_err(crate::err)?;
            if ns.len() != nodes_b.len() {
                return Err(PyValueError::new_err(format!(
                    "dual-capture ctrl_b topology mismatch: {} vs {} nodes",
                    ns.len(),
                    nodes_b.len()
                )));
            }
            Some(ns)
        }
        None => None,
    };
    let out = PyList::empty(py);
    for (idx, (&na, &nb)) in nodes_a.iter().zip(nodes_b.iter()).enumerate() {
        let ta = driver::graph_node_type(na).map_err(crate::err)?;
        let tb = driver::graph_node_type(nb).map_err(crate::err)?;
        if ta != tb {
            return Err(PyValueError::new_err(format!(
                "dual-capture node {idx} type mismatch: {} vs {}",
                driver::graph_node_type_name(ta),
                driver::graph_node_type_name(tb)
            )));
        }
        let ty_name = driver::graph_node_type_name(ta);
        let d = PyDict::new(py);
        d.set_item("node_index", idx)?;
        d.set_item("node_handle", na)?;
        d.set_item("type", ty_name)?;
        match ty_name {
            "kernel" => {
                let sa = driver::graph_kernel_node_snapshot(na).map_err(crate::err)?;
                let sb = driver::graph_kernel_node_snapshot(nb).map_err(crate::err)?;
                let sca = match &nodes_ca {
                    Some(ns) => Some(driver::graph_kernel_node_snapshot(ns[idx]).map_err(crate::err)?),
                    None => None,
                };
                let scb = match &nodes_cb {
                    Some(ns) => Some(driver::graph_kernel_node_snapshot(ns[idx]).map_err(crate::err)?),
                    None => None,
                };
                if sa.func != sb.func || sa.kern != sb.kern {
                    return Err(PyValueError::new_err(format!(
                        "dual-capture node {idx}: kernel function changed between probe captures"
                    )));
                }
                if sa.grid != sb.grid || sa.block != sb.block || sa.smem != sb.smem {
                    return Err(PyValueError::new_err(format!(
                        "dual-capture node {idx}: launch geometry changed between pointer-only probes"
                    )));
                }
                if sa.use_extra != sb.use_extra {
                    return Err(PyValueError::new_err(format!(
                        "dual-capture node {idx}: kernelParams vs extra mode changed"
                    )));
                }
                let mut found: Vec<(String, usize, usize, usize)> = Vec::new();
                if sa.use_extra {
                    let ca_extra = sca
                        .as_ref()
                        .filter(|s| s.use_extra && s.extra_buf.len() == sa.extra_buf.len())
                        .map(|s| s.extra_buf.as_slice());
                    let cb_extra = scb
                        .as_ref()
                        .filter(|s| s.use_extra && s.extra_buf.len() == sb.extra_buf.len())
                        .map(|s| s.extra_buf.as_slice());
                    // Diff per parameter slice inside extra_buf using param_layout when available.
                    if !sa.param_layout.is_empty() {
                        let mut covered_total = vec![false; sa.extra_buf.len()];
                        for (p_idx, &(poff, psz)) in sa.param_layout.iter().enumerate() {
                            if poff + psz > sa.extra_buf.len() || poff + psz > sb.extra_buf.len() {
                                continue;
                            }
                            let sub = diff_byte_slice_for_ptrs(
                                idx,
                                p_idx,
                                &sa.extra_buf[poff..poff + psz],
                                &sb.extra_buf[poff..poff + psz],
                                &probe_pairs,
                                ca_extra.map(|s| &s[poff..poff + psz]),
                                cb_extra.map(|s| &s[poff..poff + psz]),
                            )
                            .map_err(PyValueError::new_err)?;
                            for (kind, _p, rel_off, probe_i) in sub {
                                found.push((kind, p_idx, poff + rel_off, probe_i));
                            }
                            for c in &mut covered_total[poff..poff + psz] {
                                *c = true;
                            }
                        }
                        for i in 0..sa.extra_buf.len() {
                            let is_nd = ca_extra.is_some_and(|ca| sa.extra_buf[i] != ca[i])
                                || cb_extra.is_some_and(|cb| sb.extra_buf[i] != cb[i]);
                            if sa.extra_buf[i] != sb.extra_buf[i] && !covered_total[i] && !is_nd {
                                return Err(PyValueError::new_err(format!(
                                    "node {idx} extra_buf byte {i}: unexplained diff outside param_layout"
                                )));
                            }
                        }
                    } else {
                        found = diff_byte_slice_for_ptrs(
                            idx,
                            0,
                            &sa.extra_buf,
                            &sb.extra_buf,
                            &probe_pairs,
                            ca_extra,
                            cb_extra,
                        )
                        .map_err(PyValueError::new_err)?;
                    }
                } else {
                    for (p_idx, (ba, bb)) in sa.param_bufs.iter().zip(sb.param_bufs.iter()).enumerate() {
                        let ca_p = sca
                            .as_ref()
                            .filter(|s| !s.use_extra)
                            .and_then(|s| s.param_bufs.get(p_idx))
                            .map(|v| v.as_slice());
                        let cb_p = scb
                            .as_ref()
                            .filter(|s| !s.use_extra)
                            .and_then(|s| s.param_bufs.get(p_idx))
                            .map(|v| v.as_slice());
                        let sub = diff_byte_slice_for_ptrs(idx, p_idx, ba, bb, &probe_pairs, ca_p, cb_p)
                            .map_err(PyValueError::new_err)?;
                        found.extend(sub);
                    }
                }
                d.set_item("patches", found)?;
                d.set_item("grid", (sa.grid[0], sa.grid[1], sa.grid[2]))?;
                d.set_item("block", (sa.block[0], sa.block[1], sa.block[2]))?;
                d.set_item("smem", sa.smem)?;
                d.set_item("use_extra", sa.use_extra)?;
            }
            "memcpy" => {
                let sa = driver::graph_memcpy_node_snapshot(na).map_err(crate::err)?;
                let sb = driver::graph_memcpy_node_snapshot(nb).map_err(crate::err)?;
                let mut dst_probe: Option<usize> = None;
                let mut src_probe: Option<usize> = None;
                for (p_idx, &(pa, pb)) in probe_pairs.iter().enumerate() {
                    if sa.dst == pa && sb.dst == pb {
                        dst_probe = Some(p_idx);
                    }
                    if sa.src == pa && sb.src == pb {
                        src_probe = Some(p_idx);
                    }
                }
                if sa.dst != sb.dst && dst_probe.is_none() {
                    return Err(PyValueError::new_err(format!(
                        "dual-capture memcpy node {idx}: unexplained dst pointer change"
                    )));
                }
                if sa.src != sb.src && src_probe.is_none() {
                    return Err(PyValueError::new_err(format!(
                        "dual-capture memcpy node {idx}: unexplained src pointer change"
                    )));
                }
                d.set_item("dst_probe", dst_probe)?;
                d.set_item("src_probe", src_probe)?;
                d.set_item("dst_ptr", sa.dst)?;
                d.set_item("src_ptr", sa.src)?;
                d.set_item("width_bytes", sa.width_bytes)?;
                d.set_item("is_1d_device", sa.is_1d_device)?;
            }
            "memset" => {
                let sa = driver::graph_memset_node_snapshot(na).map_err(crate::err)?;
                let sb = driver::graph_memset_node_snapshot(nb).map_err(crate::err)?;
                let mut dst_probe: Option<usize> = None;
                for (p_idx, &(pa, pb)) in probe_pairs.iter().enumerate() {
                    if sa.dst == pa && sb.dst == pb {
                        dst_probe = Some(p_idx);
                    }
                }
                if sa.dst != sb.dst && dst_probe.is_none() {
                    return Err(PyValueError::new_err(format!(
                        "dual-capture memset node {idx}: unexplained dst pointer change"
                    )));
                }
                d.set_item("dst_probe", dst_probe)?;
                d.set_item("value", sa.value)?;
                d.set_item("elem_size", sa.elem_size)?;
                d.set_item("width", sa.width)?;
            }
            "memcpy_batch" => {
                let (da, sa, sza) = driver::graph_memcpy_batch_snapshot(na).map_err(crate::err)?;
                let (db, sb, _szb) = driver::graph_memcpy_batch_snapshot(nb).map_err(crate::err)?;
                if da.len() != db.len() {
                    return Err(PyValueError::new_err(format!(
                        "dual-capture memcpy_batch node {idx}: batch count mismatch"
                    )));
                }
                let mut dst_probes = Vec::with_capacity(da.len());
                let mut src_probes = Vec::with_capacity(sa.len());
                for k in 0..da.len() {
                    let dp = probe_pairs.iter().position(|&(pa, pb)| da[k] == pa && db[k] == pb);
                    let sp = probe_pairs.iter().position(|&(pa, pb)| sa[k] == pa && sb[k] == pb);
                    if da[k] != db[k] && dp.is_none() {
                        return Err(PyValueError::new_err(format!(
                            "dual-capture memcpy_batch node {idx} entry {k}: unexplained dst change"
                        )));
                    }
                    if sa[k] != sb[k] && sp.is_none() {
                        return Err(PyValueError::new_err(format!(
                            "dual-capture memcpy_batch node {idx} entry {k}: unexplained src change"
                        )));
                    }
                    dst_probes.push(dp);
                    src_probes.push(sp);
                }
                d.set_item("dst_probes", dst_probes)?;
                d.set_item("src_probes", src_probes)?;
                d.set_item("dst_ptrs", da)?;
                d.set_item("src_ptrs", sa)?;
                d.set_item("sizes", sza)?;
            }
            _ => {}
        }
        out.append(d)?;
    }
    Ok(out)
}

// ------------------------------------------------------------------------------------------- NativePatchExecutor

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
            return Err(driver::CuError {
                code: 1,
                name: "CUDA_ERROR_INVALID_VALUE".into(),
                what: "extra_buf patch out of bounds",
            });
        }
        snap.extra_buf[byte_off..end].copy_from_slice(bytes);
    } else {
        let Some(buf) = snap.param_bufs.get_mut(param_idx) else {
            return Err(driver::CuError {
                code: 1,
                name: "CUDA_ERROR_INVALID_VALUE".into(),
                what: "param_idx out of bounds",
            });
        };
        let end = byte_off + bytes.len();
        if end > buf.len() {
            return Err(driver::CuError {
                code: 1,
                name: "CUDA_ERROR_INVALID_VALUE".into(),
                what: "param_buf patch out of bounds",
            });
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
    #[allow(clippy::too_many_arguments)]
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
            let nodes = driver::graph_get_nodes(g).map_err(crate::err)?;
            let ps_list = ps_any.cast::<PyList>()?;
            let mut patches = Vec::with_capacity(ps_list.len());
            for item in ps_list.iter() {
                let d = item.cast::<PyDict>()?;
                let kind: String = d.get_item("kind")?.unwrap().extract()?;
                let node_idx: usize = d.get_item("node_index")?.unwrap().extract()?;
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
                        patches.push(NodePatch::Kernel {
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
                        patches.push(NodePatch::Memcpy1D {
                            node,
                            dst_reg: d.get_item("dst_reg")?.unwrap().extract()?,
                            src_reg: d.get_item("src_reg")?.unwrap().extract()?,
                            nbytes_reg: d.get_item("nbytes_reg")?.unwrap().extract()?,
                        });
                    }
                    "memset_1d" => {
                        patches.push(NodePatch::Memset1D {
                            node,
                            dst_reg: d.get_item("dst_reg")?.unwrap().extract()?,
                            value: d.get_item("value")?.unwrap().extract()?,
                            elem_size: d.get_item("elem_size")?.unwrap().extract()?,
                            width_reg: d.get_item("width_reg")?.unwrap().extract()?,
                        });
                    }
                    "memcpy_batch" => {
                        patches.push(NodePatch::MemcpyBatch {
                            node,
                            dst_regs: d.get_item("dst_regs")?.unwrap().extract()?,
                            src_regs: d.get_item("src_regs")?.unwrap().extract()?,
                            size_regs: d.get_item("size_regs")?.unwrap().extract()?,
                        });
                    }
                    _ => return Err(PyValueError::new_err(format!("unknown node patch kind {kind:?}"))),
                }
            }
            chunks.push(ExecChunk {
                graph: g,
                exec,
                _keep: keep,
                patches,
            });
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
        let mut st = self
            .state
            .lock()
            .map_err(|_| PyRuntimeError::new_err("NativePatchExecutor mutex poisoned"))?;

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

        // 3. Allocate intermediate buffers (zero intermediate Python objects!) and output buffers
        let (s_handle, s_owner) = match stream {
            Some(s) => (s.handle, s.owner.clone()),
            None => streams::current(),
        };

        let mut interm_ptrs_to_free: Vec<(u64, usize)> = Vec::new();
        let mut output_storages: Vec<Storage> = Vec::new();

        if self.liveness_arena {
            if let Some(arena_reg) = self.interm_arena_bytes_reg {
                let arena_bytes = state_ref.regs[arena_reg].max(0) as usize;
                let arena_base = if arena_bytes > 0 {
                    let rounded = memory::round_alloc_size(arena_bytes)
                        .ok_or_else(|| PyValueError::new_err("liveness arena size overflow"))?;
                    let p = driver::alloc_async(rounded, s_handle).map_err(crate::err)?;
                    memory::ALLOCS.fetch_add(1, Ordering::Relaxed);
                    let live = memory::LIVE_BYTES.fetch_add(arena_bytes as u64, Ordering::Relaxed) + arena_bytes as u64;
                    memory::PEAK_BYTES.fetch_max(live, Ordering::Relaxed);
                    interm_ptrs_to_free.push((p, arena_bytes));
                    p
                } else {
                    0
                };
                for (idx, slot) in self.slots.iter().enumerate() {
                    if !slot.is_output {
                        let off = slot.offset_reg.map(|r| state_ref.regs[r].max(0) as u64).unwrap_or(0);
                        state_ref.slot_ptrs[idx] = if arena_base != 0 { arena_base + off } else { 0 };
                    }
                }
            }
        }

        // Allocate outputs (and per-slot intermediates in caching_allocator mode)
        for (idx, slot) in self.slots.iter().enumerate() {
            if slot.is_output {
                let nbytes = state_ref.regs[slot.size_reg].max(0) as usize;
                let storage = Storage::device(nbytes, s_handle, s_owner.clone()).map_err(crate::alloc_err)?;
                state_ref.slot_ptrs[idx] = storage.ptr;
                output_storages.push(storage);
            } else if !self.liveness_arena {
                let nbytes = state_ref.regs[slot.size_reg].max(0) as usize;
                if nbytes > 0 {
                    let rounded = memory::round_alloc_size(nbytes)
                        .ok_or_else(|| PyValueError::new_err("intermediate allocation size overflow"))?;
                    let p = driver::alloc_async(rounded, s_handle).map_err(crate::err)?;
                    memory::ALLOCS.fetch_add(1, Ordering::Relaxed);
                    let live = memory::LIVE_BYTES.fetch_add(nbytes as u64, Ordering::Relaxed) + nbytes as u64;
                    memory::PEAK_BYTES.fetch_max(live, Ordering::Relaxed);
                    interm_ptrs_to_free.push((p, nbytes));
                    state_ref.slot_ptrs[idx] = p;
                } else {
                    state_ref.slot_ptrs[idx] = 0;
                }
            }
        }

        // 4. Evaluate Phase B symbolic expressions (resolving SlotPtr addresses)
        let total_ops = self.sym.ops.len();
        let eval_res = self.sym.eval_range(
            split..total_ops,
            &dims,
            &strides,
            &input_ptrs,
            &scalars_i64,
            &state_ref.slot_ptrs,
            &mut state_ref.regs,
        );
        if let Err(e) = eval_res {
            for (p, nb) in interm_ptrs_to_free {
                let _ = driver::free_async(p, s_handle);
                memory::LIVE_BYTES.fetch_sub(nb as u64, Ordering::Relaxed);
                memory::FREES.fetch_add(1, Ordering::Relaxed);
            }
            return Err(PyValueError::new_err(e));
        }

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
        for (p, nb) in interm_ptrs_to_free {
            let _ = driver::free_async(p, s_handle);
            memory::LIVE_BYTES.fetch_sub(nb as u64, Ordering::Relaxed);
            memory::FREES.fetch_add(1, Ordering::Relaxed);
        }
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
        let st = self
            .state
            .lock()
            .map_err(|_| PyRuntimeError::new_err("NativePatchExecutor mutex poisoned"))?;
        let s = stream.map(|x| x.handle).unwrap_or_else(streams::current_handle);
        for chunk in &st.chunks {
            driver::graph_upload(chunk.exec, s).map_err(crate::err)?;
        }
        Ok(())
    }

    fn stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let st = self
            .state
            .lock()
            .map_err(|_| PyRuntimeError::new_err("NativePatchExecutor mutex poisoned"))?;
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
                    for chunk in chunks {
                        if chunk.exec != 0 {
                            let _ = driver::graph_exec_destroy(chunk.exec);
                        }
                        if chunk.graph != 0 {
                            let _ = driver::graph_destroy(chunk.graph);
                        }
                    }
                });
            }
        }
    }
}

// ------------------------------------------------------------------------------------------- Explicit CUDA 13.5 GraphBuilder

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
        Ok(self.st.lock().map_err(|_| PyRuntimeError::new_err("poisoned"))?.graph)
    }

    /// Add a kernel node (optionally with PDL incoming edges and/or `device_updatable=True`).
    /// Returns `(node_id, dev_node_handle)` where `dev_node_handle == 0` unless `device_updatable=True`.
    #[pyo3(signature = (func_handle, grid, block, arg_specs, smem = 0, deps = Vec::new(), pdl_deps = false, device_updatable = false))]
    #[allow(clippy::too_many_arguments)]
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
        let mut st = self.st.lock().map_err(|_| PyRuntimeError::new_err("poisoned"))?;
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

    /// Add a CUDA 13.5 Batched 1D Copy Node (`CU_GRAPH_NODE_TYPE_MEMCPY_BATCH = 14`).
    #[pyo3(signature = (dsts, srcs, sizes, deps = Vec::new()))]
    fn add_memcpy_batch_node(
        &self,
        dsts: Vec<u64>,
        srcs: Vec<u64>,
        sizes: Vec<usize>,
        deps: Vec<usize>,
    ) -> PyResult<usize> {
        let mut st = self.st.lock().map_err(|_| PyRuntimeError::new_err("poisoned"))?;
        if st.graph == 0 {
            return Err(PyRuntimeError::new_err("GraphBuilder already consumed"));
        }
        let dep_handles = resolve_deps(&st.nodes, &deps)?;
        let node =
            driver::graph_add_memcpy_batch_node(st.graph, &dep_handles, &dsts, &srcs, &sizes).map_err(crate::err)?;
        let id = st.nodes.len();
        st.nodes.push(node);
        Ok(id)
    }

    /// Embed a captured `Graph` (or `sleek.cuda.CUDAGraph`) as a child graph node (`cuGraphAddChildGraphNode`),
    /// preserving its keep-alive objects.
    #[pyo3(signature = (child, deps = Vec::new()))]
    fn add_child_graph_node(&self, py: Python<'_>, child: &Bound<'_, PyAny>, deps: Vec<usize>) -> PyResult<usize> {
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
        let mut st = self.st.lock().map_err(|_| PyRuntimeError::new_err("poisoned"))?;
        if st.graph == 0 {
            return Err(PyRuntimeError::new_err("GraphBuilder already consumed"));
        }
        let dep_handles = resolve_deps(&st.nodes, &deps)?;
        let node = driver::graph_add_child_graph_node(st.graph, &dep_handles, child_g).map_err(crate::err)?;
        if !child_keep.is_empty() {
            let mut k = st.keep.lock().map_err(|_| PyRuntimeError::new_err("poisoned"))?;
            k.extend(child_keep);
        }
        let id = st.nodes.len();
        st.nodes.push(node);
        Ok(id)
    }

    /// Attach Python objects (e.g. `NativeKernel`s or control buffers) to keep alive for the `BuiltGraph`'s lifetime.
    #[pyo3(signature = (*objs))]
    fn keep_objects(&self, objs: &Bound<'_, pyo3::types::PyTuple>) -> PyResult<()> {
        let st = self.st.lock().map_err(|_| PyRuntimeError::new_err("poisoned"))?;
        let mut k = st.keep.lock().map_err(|_| PyRuntimeError::new_err("poisoned"))?;
        k.extend(objs.iter().map(|o| o.unbind()));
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
            "if" => 0,
            "while" => 1,
            "switch" => 2,
            _ => {
                return Err(PyValueError::new_err(format!(
                    "conditional kind must be 'if', 'while', or 'switch', got {kind:?}"
                )));
            }
        };
        let mut st = self.st.lock().map_err(|_| PyRuntimeError::new_err("poisoned"))?;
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
        let st = self.st.lock().map_err(|_| PyRuntimeError::new_err("poisoned"))?;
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
        let mut st = self.st.lock().map_err(|_| PyRuntimeError::new_err("poisoned"))?;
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
        Ok(BuiltGraph {
            st: Mutex::new(BuiltGraphState {
                graph: g,
                exec,
                nodes,
                keep,
                replayed: false,
            }),
        })
    }

    fn node_handle(&self, node_id: usize) -> PyResult<u64> {
        let st = self.st.lock().map_err(|_| PyRuntimeError::new_err("poisoned"))?;
        st.nodes
            .get(node_id)
            .copied()
            .ok_or_else(|| PyValueError::new_err(format!("invalid node_id {node_id}")))
    }

    #[getter]
    fn num_nodes(&self) -> PyResult<usize> {
        Ok(self
            .st
            .lock()
            .map_err(|_| PyRuntimeError::new_err("poisoned"))?
            .nodes
            .len())
    }
}

impl Drop for GraphBuilder {
    fn drop(&mut self) {
        if let Ok(mut st) = self.st.lock() {
            if st.owns_graph && st.graph != 0 {
                let g = std::mem::replace(&mut st.graph, 0);
                crate::memory::run_or_defer(move || {
                    let _ = driver::graph_destroy(g);
                });
            }
        }
    }
}

fn resolve_deps(nodes: &[u64], deps: &[usize]) -> PyResult<Vec<u64>> {
    let mut out = Vec::with_capacity(deps.len());
    for &idx in deps {
        let &h = nodes
            .get(idx)
            .ok_or_else(|| PyValueError::new_err(format!("invalid dependency node_id {idx}")))?;
        out.push(h);
    }
    Ok(out)
}

struct BuiltGraphState {
    graph: u64,
    exec: u64,
    nodes: Vec<u64>,
    keep: Arc<Mutex<Vec<Py<PyAny>>>>,
    replayed: bool,
}

/// An instantiated executable CUDA graph produced by `GraphBuilder.instantiate(...)`.
#[pyclass(frozen, module = "sleek._native")]
pub struct BuiltGraph {
    st: Mutex<BuiltGraphState>,
}

#[pymethods]
impl BuiltGraph {
    #[getter]
    fn exec_handle(&self) -> PyResult<u64> {
        Ok(self.st.lock().map_err(|_| PyRuntimeError::new_err("poisoned"))?.exec)
    }

    #[getter]
    fn graph_handle(&self) -> PyResult<u64> {
        Ok(self.st.lock().map_err(|_| PyRuntimeError::new_err("poisoned"))?.graph)
    }

    #[getter]
    fn nodes(&self) -> PyResult<usize> {
        let st = self.st.lock().map_err(|_| PyRuntimeError::new_err("poisoned"))?;
        driver::graph_node_count(st.graph).map_err(crate::err)
    }

    fn node_summary(&self) -> PyResult<HashMap<String, usize>> {
        let st = self.st.lock().map_err(|_| PyRuntimeError::new_err("poisoned"))?;
        let ns = driver::graph_get_nodes(st.graph).map_err(crate::err)?;
        let mut counts = HashMap::new();
        for n in ns {
            let ty = driver::graph_node_type(n).map_err(crate::err)?;
            *counts.entry(driver::graph_node_type_name(ty).to_string()).or_insert(0) += 1;
        }
        Ok(counts)
    }

    fn edges(&self) -> PyResult<Vec<GraphEdgeTuple>> {
        let st = self.st.lock().map_err(|_| PyRuntimeError::new_err("poisoned"))?;
        let raw = driver::graph_get_edges(st.graph).map_err(crate::err)?;
        Ok(raw
            .into_iter()
            .map(|(f, t, m)| (f, t, m.from_port, m.to_port, m.edge_type))
            .collect())
    }

    #[pyo3(signature = (stream = None))]
    fn upload(&self, stream: Option<&Stream>) -> PyResult<()> {
        let st = self.st.lock().map_err(|_| PyRuntimeError::new_err("poisoned"))?;
        let s = stream.map(|x| x.handle).unwrap_or_else(streams::current_handle);
        driver::graph_upload(st.exec, s).map_err(crate::err)
    }

    #[pyo3(signature = (stream = None))]
    fn launch(&self, stream: Option<&Stream>) -> PyResult<()> {
        let mut st = self.st.lock().map_err(|_| PyRuntimeError::new_err("poisoned"))?;
        let s = stream.map(|x| x.handle).unwrap_or_else(streams::current_handle);
        driver::graph_launch(st.exec, s).map_err(crate::err)?;
        st.replayed = true;
        Ok(())
    }

    #[pyo3(signature = (count, stream = None))]
    fn launch_n(&self, count: usize, stream: Option<&Stream>) -> PyResult<()> {
        let mut st = self.st.lock().map_err(|_| PyRuntimeError::new_err("poisoned"))?;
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
        let st = self.st.lock().map_err(|_| PyRuntimeError::new_err("poisoned"))?;
        let &node = st
            .nodes
            .get(node_id)
            .ok_or_else(|| PyValueError::new_err(format!("invalid node_id {node_id}")))?;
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
        let st = self.st.lock().map_err(|_| PyRuntimeError::new_err("poisoned"))?;
        let &node = st
            .nodes
            .get(node_id)
            .ok_or_else(|| PyValueError::new_err(format!("invalid node_id {node_id}")))?;
        driver::graph_exec_update_memcpy_batch_node(st.exec, node, &dsts, &srcs, &sizes).map_err(crate::err)
    }

    #[pyo3(signature = (path, flags = 0))]
    fn debug_dot(&self, path: &str, flags: u32) -> PyResult<()> {
        let st = self.st.lock().map_err(|_| PyRuntimeError::new_err("poisoned"))?;
        let cpath = CString::new(path).map_err(|_| PyValueError::new_err("invalid path"))?;
        driver::graph_debug_dot_print(st.graph, &cpath, flags).map_err(crate::err)
    }

    /// Attach additional Python objects to keep alive until this `BuiltGraph` is dropped.
    #[pyo3(signature = (*objs))]
    fn keep_objects(&self, objs: &Bound<'_, pyo3::types::PyTuple>) -> PyResult<()> {
        let st = self.st.lock().map_err(|_| PyRuntimeError::new_err("poisoned"))?;
        let mut k = st.keep.lock().map_err(|_| PyRuntimeError::new_err("poisoned"))?;
        k.extend(objs.iter().map(|o| o.unbind()));
        Ok(())
    }

    #[getter]
    fn kept(&self) -> PyResult<usize> {
        let st = self.st.lock().map_err(|_| PyRuntimeError::new_err("poisoned"))?;
        let k = st.keep.lock().map_err(|_| PyRuntimeError::new_err("poisoned"))?;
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
                crate::memory::run_or_defer(move || {
                    if replayed {
                        let _ = driver::synchronize();
                    }
                    if exec != 0 {
                        let _ = driver::graph_exec_destroy(exec);
                    }
                    if graph != 0 {
                        let _ = driver::graph_destroy(graph);
                    }
                    drop(keep);
                });
            }
        }
    }
}

// ------------------------------------------------------------------------------------------- VmmArena (Phase 1 benchmark)

struct VmmState {
    va: u64,
    size: usize,
    mapped: Option<u64>,
}

/// Thin CUDA VMM virtual-address region (`cuMemAddressReserve` / `cuMemMap` / `cuMemUnmap`) for
/// Phase 1 benchmarks comparing VMM remapping against `cuGraphExecKernelNodeSetParams_v2`.
#[pyclass(frozen, module = "sleek._native")]
pub struct VmmArena {
    st: Mutex<VmmState>,
}

#[pymethods]
impl VmmArena {
    #[new]
    fn new(min_bytes: usize) -> PyResult<Self> {
        let gran = driver::vmm_granularity().map_err(crate::err)?;
        let size = min_bytes.max(1).div_ceil(gran) * gran;
        let va = driver::vmm_reserve(size, gran).map_err(crate::err)?;
        Ok(VmmArena {
            st: Mutex::new(VmmState { va, size, mapped: None }),
        })
    }

    #[getter]
    fn ptr(&self) -> PyResult<u64> {
        Ok(self.st.lock().map_err(|_| PyRuntimeError::new_err("poisoned"))?.va)
    }

    #[getter]
    fn nbytes(&self) -> PyResult<usize> {
        Ok(self.st.lock().map_err(|_| PyRuntimeError::new_err("poisoned"))?.size)
    }

    /// Map a fresh physical allocation into this VA range (unmapping any prior mapping first).
    fn remap_fresh(&self) -> PyResult<()> {
        let mut st = self.st.lock().map_err(|_| PyRuntimeError::new_err("poisoned"))?;
        if let Some(old) = st.mapped.take() {
            driver::vmm_unmap(st.va, st.size).map_err(crate::err)?;
            driver::vmm_release(old).map_err(crate::err)?;
        }
        let h = driver::vmm_create(st.size).map_err(crate::err)?;
        if let Err(e) = driver::vmm_map(st.va, st.size, h) {
            let _ = driver::vmm_release(h);
            return Err(crate::err(e));
        }
        st.mapped = Some(h);
        Ok(())
    }

    /// Unmap and release physical backing while keeping the virtual address range reserved.
    fn unmap(&self) -> PyResult<()> {
        let mut st = self.st.lock().map_err(|_| PyRuntimeError::new_err("poisoned"))?;
        if let Some(old) = st.mapped.take() {
            driver::vmm_unmap(st.va, st.size).map_err(crate::err)?;
            driver::vmm_release(old).map_err(crate::err)?;
        }
        Ok(())
    }
}

impl Drop for VmmArena {
    fn drop(&mut self) {
        if let Ok(mut st) = self.st.lock() {
            let mapped = st.mapped.take();
            let va = std::mem::replace(&mut st.va, 0);
            let size = st.size;
            if mapped.is_some() || va != 0 {
                crate::memory::run_or_defer(move || {
                    if let Some(old) = mapped {
                        let _ = driver::vmm_unmap(va, size);
                        let _ = driver::vmm_release(old);
                    }
                    if va != 0 {
                        let _ = driver::vmm_free(va, size);
                    }
                });
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sym_expr_and_guards_eval() {
        // Compute grid_x = ceil_div(dim0 * dim1, 256), bytes = align_up(dim0 * dim1 * 2, 512), ptr = slot0 + 1024
        let prog = SymExprProgram {
            ops: vec![
                SymOp::InputDim(0),   // r0 = M
                SymOp::InputDim(1),   // r1 = N
                SymOp::Mul(0, 1),     // r2 = M * N
                SymOp::Const(256),    // r3 = 256
                SymOp::CeilDiv(2, 3), // r4 = ceil_div(M * N, 256)
                SymOp::Const(2),      // r5 = 2
                SymOp::Mul(2, 5),     // r6 = M * N * 2
                SymOp::Const(512),    // r7 = 512
                SymOp::AlignUp(6, 7), // r8 = align_up(bytes, 512)
                // Phase B (split_idx = 9)
                SymOp::SlotPtr(0),  // r9 = slot0_base
                SymOp::Const(1024), // r10 = 1024
                SymOp::Add(9, 10),  // r11 = slot0_base + 1024
            ],
            split_idx: 9,
        };
        prog.validate().unwrap();
        let mut regs = vec![0i64; prog.ops.len()];
        let dims = [333i64, 128i64];
        let strides = [128i64, 1i64];
        let ptrs = [0x1000_0000u64];
        prog.eval_range(0..9, &dims, &strides, &ptrs, &[], &[0], &mut regs)
            .unwrap();
        assert_eq!(regs[2], 333 * 128);
        assert_eq!(regs[4], (333 * 128 + 255) / 256);
        assert_eq!(regs[8], ((333 * 128 * 2 + 511) / 512) * 512);

        let guards = [
            GuardOp::DivisibleBy(1, 16),
            GuardOp::PtrAligned(0, 32),
            GuardOp::Int32Bounds(2),
            GuardOp::PinnedPtrEq(0, 0x1000_0000),
        ];
        assert!(guards.iter().all(|g| g.check(&regs, &ptrs)));
        assert!(!GuardOp::PtrAligned(0, 64).check(&regs, &[0x1000_0020]));

        prog.eval_range(9..12, &dims, &strides, &ptrs, &[], &[0x2000_0000], &mut regs)
            .unwrap();
        assert_eq!(regs[11] as u64, 0x2000_0400);
    }

    #[test]
    fn sym_expr_rejects_slot_before_split() {
        let bad = SymExprProgram {
            ops: vec![SymOp::SlotPtr(0)],
            split_idx: 1,
        };
        assert!(bad.validate().is_err());
    }
}
