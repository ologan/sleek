// SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//! CUDA Virtual Memory Management (VMM) arena (`VmmArena`: `cuMemAddressReserve` / `cuMemMap` / `cuMemUnmap`).

use crate::driver;
use crate::graph_ops::lock_mutex;
use pyo3::prelude::*;
use std::sync::Mutex;

struct VmmState {
    va: u64,
    size: usize,
    mapped: Option<u64>,
    locality_domain: Option<u8>,
}

/// Thin CUDA VMM virtual-address region (`cuMemAddressReserve` / `cuMemMap` / `cuMemUnmap`),
/// optionally pinned to a CUDA 13.5 locality domain (`CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN`).
#[pyclass(frozen, module = "sleek._native")]
pub struct VmmArena {
    st: Mutex<VmmState>,
}

#[pymethods]
impl VmmArena {
    #[new]
    #[pyo3(signature = (min_bytes, locality_domain = None))]
    fn new(min_bytes: usize, locality_domain: Option<u8>) -> PyResult<Self> {
        let gran = driver::vmm_granularity_localized(locality_domain).map_err(crate::err)?;
        let size = min_bytes.max(1).div_ceil(gran) * gran;
        let va = driver::vmm_reserve(size, gran).map_err(crate::err)?;
        Ok(VmmArena {
            st: Mutex::new(VmmState {
                va,
                size,
                mapped: None,
                locality_domain,
            }),
        })
    }

    #[getter]
    fn ptr(&self) -> PyResult<u64> {
        Ok(lock_mutex(&self.st)?.va)
    }

    #[getter]
    fn nbytes(&self) -> PyResult<usize> {
        Ok(lock_mutex(&self.st)?.size)
    }

    #[getter]
    fn locality_domain(&self) -> PyResult<Option<u8>> {
        Ok(lock_mutex(&self.st)?.locality_domain)
    }

    /// Driver-reported `CU_POINTER_ATTRIBUTE_LOCALITY_DOMAIN_ORDINAL` of the mapped VA (`-1` if unmapped/unlocalized).
    fn driver_locality_domain(&self) -> PyResult<i32> {
        let st = lock_mutex(&self.st)?;
        if st.mapped.is_none() {
            return Ok(-1);
        }
        Ok(driver::pointer_locality_domain(st.va))
    }

    /// Map a fresh physical allocation into this VA range (unmapping any prior mapping first).
    fn remap_fresh(&self) -> PyResult<()> {
        let mut st = lock_mutex(&self.st)?;
        if let Some(old) = st.mapped.take() {
            driver::vmm_unmap(st.va, st.size).map_err(crate::err)?;
            driver::vmm_release(old).map_err(crate::err)?;
        }
        let h = driver::vmm_create_localized(st.size, st.locality_domain).map_err(crate::err)?;
        if let Err(e) = driver::vmm_map(st.va, st.size, h) {
            let _ = driver::vmm_release(h);
            return Err(crate::err(e));
        }
        st.mapped = Some(h);
        Ok(())
    }

    /// Unmap and release physical backing while keeping the virtual address range reserved.
    fn unmap(&self) -> PyResult<()> {
        let mut st = lock_mutex(&self.st)?;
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
