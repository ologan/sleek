// SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//! CUDA graph node introspection (`inspect_graph_nodes`) and verified dual-capture byte-differ (`dual_capture_diff`).

use crate::driver;
use crate::streams::Graph;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

type DiffPatchTuple = (String, usize, usize, usize);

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

fn load_control_nodes(ctrl: Option<&Graph>, label: &str, expected_len: usize) -> PyResult<Option<Vec<u64>>> {
    let Some(g) = ctrl else {
        return Ok(None);
    };
    let (h, _) = g.raw_handles()?;
    if h == 0 {
        return Err(PyRuntimeError::new_err(format!("{label} graph has not been captured")));
    }
    let ns = driver::graph_get_nodes(h).map_err(crate::err)?;
    if ns.len() != expected_len {
        return Err(PyValueError::new_err(format!(
            "dual-capture {label} topology mismatch: {} vs {expected_len} nodes",
            ns.len(),
        )));
    }
    Ok(Some(ns))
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
    let nodes_ca = load_control_nodes(ctrl_a, "ctrl_a", nodes_a.len())?;
    let nodes_cb = load_control_nodes(ctrl_b, "ctrl_b", nodes_b.len())?;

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
                let mut found: Vec<DiffPatchTuple> = Vec::new();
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

#[cfg(test)]
mod tests {
    use super::diff_byte_slice_for_ptrs;

    #[test]
    fn diff_byte_slice_matches_unique_ptr_and_rejects_unexplained() {
        let pa = 0x1000_2000u64;
        let pb = 0x3000_4000u64;
        let mut a = vec![0u8; 16];
        let mut b = vec![0u8; 16];
        a[0..8].copy_from_slice(&pa.to_le_bytes());
        b[0..8].copy_from_slice(&pb.to_le_bytes());
        a[8..12].copy_from_slice(&42u32.to_le_bytes());
        b[8..12].copy_from_slice(&42u32.to_le_bytes());
        // Fluctuating ABI tail padding [12..16] detected via control capture
        a[12..16].copy_from_slice(&[1, 2, 3, 4]);
        b[12..16].copy_from_slice(&[5, 6, 7, 8]);
        let mut ctrl_a = a.clone();
        ctrl_a[12..16].copy_from_slice(&[9, 9, 9, 9]);

        let patches = diff_byte_slice_for_ptrs(0, 1, &a, &b, &[(pa, pb)], Some(&ctrl_a), None).unwrap();
        assert_eq!(patches, vec![("ptr_u64".to_string(), 1, 0, 0)]);

        // Without control capture, unexplained bytes fail loud
        assert!(diff_byte_slice_for_ptrs(0, 1, &a, &b, &[(pa, pb)], None, None).is_err());

        // Ambiguous probe pairs fail loud
        let mut a8 = pa.to_le_bytes().to_vec();
        let b8 = pb.to_le_bytes().to_vec();
        assert!(diff_byte_slice_for_ptrs(0, 0, &a8, &b8, &[(pa, pb), (pa, pb)], None, None).is_err());

        // Identical buffers produce zero patches
        a8.copy_from_slice(&b8);
        assert!(
            diff_byte_slice_for_ptrs(0, 0, &a8, &b8, &[(pa, pb)], None, None)
                .unwrap()
                .is_empty()
        );
    }
}
