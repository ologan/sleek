// SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//! CUDA 13.4/13.5 Locality Domains, Green Contexts, and Localized Memory Pools.
//!
//! A `GreenContext` owns a provisioned `CUgreenCtx` handle via `Arc<GreenCtxOwner>`. Every `Stream` created
//! from it retains a strong reference to `GreenCtxOwner` so `cuGreenCtxDestroy` never runs while streams,
//! storages, or captured graphs still reference that partition. Similarly, a `MemoryPool` owns a `CUmemoryPool`
//! via `Arc<MemPoolOwner>` shared with every `Storage` allocated from it.

use crate::driver::{self, SmGroupSpec, SmResourceInfo};
use crate::memory::{self, Storage};
use crate::streams::{self, Event, Stream, StreamGreenMeta};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::sync::Arc;

/// Shared RAII owner for a provisioned `CUgreenCtx` handle.
pub struct GreenCtxOwner {
    pub handle: u64,
    pub id: u64,
    pub info: SmResourceInfo,
    pub requested_locality_domain: Option<u32>,
    pub supplemental_sms: bool,
    pub workqueue_balanced: bool,
}

impl Drop for GreenCtxOwner {
    fn drop(&mut self) {
        let h = self.handle;
        if h != 0 {
            memory::run_or_defer(move || {
                let _ = driver::green_ctx_destroy(h);
            });
        }
    }
}

/// Shared RAII owner for a localized `CUmemoryPool` handle.
pub struct MemPoolOwner {
    pub handle: u64,
    pub requested_locality_domain: Option<u8>,
}

impl Drop for MemPoolOwner {
    fn drop(&mut self) {
        let h = self.handle;
        if h != 0 {
            memory::run_or_defer(move || {
                let _ = driver::mempool_destroy(h);
            });
        }
    }
}

/// Spatial SM partition backed by a CUDA Green Context (`CUgreenCtx`).
#[pyclass(frozen, module = "sleek._native")]
pub struct GreenContext {
    pub(crate) owner: Arc<GreenCtxOwner>,
}

impl GreenContext {
    pub(crate) fn from_owner(owner: Arc<GreenCtxOwner>) -> Self {
        Self { owner }
    }
}

#[pymethods]
impl GreenContext {
    #[getter]
    fn handle(&self) -> u64 {
        self.owner.handle
    }

    #[getter]
    fn id(&self) -> u64 {
        self.owner.id
    }

    #[getter]
    fn sm_count(&self) -> u32 {
        self.owner.info.sm_count
    }

    #[getter]
    fn min_sm_partition_size(&self) -> u32 {
        self.owner.info.min_sm_partition_size
    }

    #[getter]
    fn coscheduled_alignment(&self) -> u32 {
        self.owner.info.coscheduled_alignment
    }

    #[getter]
    fn flags(&self) -> u32 {
        self.owner.info.flags
    }

    /// Locality domain ID (explicitly requested domain if specified, otherwise the driver's reported domain
    /// when `CU_DEV_SM_RESOURCE_GROUP_LOCALITY_DOMAIN_ID` is active).
    #[getter]
    fn locality_domain(&self) -> Option<u32> {
        if let Some(d) = self.owner.requested_locality_domain
            && d != driver::CU_DEV_SM_RESOURCE_GROUP_LOCALITY_DOMAIN_ID_ANY
        {
            return Some(d);
        }
        if (self.owner.info.flags & driver::CU_DEV_SM_RESOURCE_GROUP_LOCALITY_DOMAIN_ID) != 0
            && self.owner.info.locality_domain_id != driver::CU_DEV_SM_RESOURCE_GROUP_LOCALITY_DOMAIN_ID_ANY
        {
            Some(self.owner.info.locality_domain_id)
        } else {
            None
        }
    }

    #[getter]
    fn supplemental_sms(&self) -> bool {
        self.owner.supplemental_sms
            || (self.owner.info.flags & driver::CU_DEV_SM_RESOURCE_GROUP_LOCALITY_DOMAIN_SUPPLEMENTAL_SMS) != 0
    }

    #[getter]
    fn workqueue_balanced(&self) -> bool {
        self.owner.workqueue_balanced
    }

    /// Create a non-blocking stream bound to this green context (`cuGreenCtxStreamCreate`).
    #[pyo3(signature = (priority = 0))]
    fn create_stream(&self, priority: i32) -> PyResult<Stream> {
        let h = driver::green_ctx_stream_create(self.owner.handle, priority).map_err(crate::err)?;
        let meta = StreamGreenMeta {
            id: self.owner.id,
            sm_count: self.owner.info.sm_count,
            locality_domain: self.locality_domain(),
            flags: self.owner.info.flags,
        };
        Ok(Stream::from_green_ctx(h, Arc::clone(&self.owner), meta))
    }

    /// Record all activities of this green context into `event` (`cuGreenCtxRecordEvent`).
    fn record_event(&self, event: &Event) -> PyResult<()> {
        driver::green_ctx_record_event(self.owner.handle, event.handle).map_err(crate::err)
    }

    /// Make this green context wait on `event` (`cuGreenCtxWaitEvent`).
    fn wait_event(&self, event: &Event) -> PyResult<()> {
        driver::green_ctx_wait_event(self.owner.handle, event.handle).map_err(crate::err)
    }

    fn __repr__(&self) -> String {
        match self.locality_domain() {
            Some(d) => format!(
                "GreenContext(id={}, sm_count={}, locality_domain={}, supplemental_sms={})",
                self.owner.id,
                self.owner.info.sm_count,
                d,
                self.supplemental_sms()
            ),
            None => format!(
                "GreenContext(id={}, sm_count={}, locality_domain=None)",
                self.owner.id, self.owner.info.sm_count
            ),
        }
    }
}

/// Stream-ordered CUDA memory pool optionally pinned to a CUDA 13.5 locality domain.
#[pyclass(frozen, module = "sleek._native")]
pub struct MemoryPool {
    pub(crate) owner: Arc<MemPoolOwner>,
}

#[pymethods]
impl MemoryPool {
    #[new]
    #[pyo3(signature = (locality_domain = None))]
    fn new(locality_domain: Option<u8>) -> PyResult<Self> {
        let handle = driver::mempool_create_localized(locality_domain).map_err(crate::err)?;
        Ok(Self {
            owner: Arc::new(MemPoolOwner {
                handle,
                requested_locality_domain: locality_domain,
            }),
        })
    }

    #[getter]
    fn handle(&self) -> u64 {
        self.owner.handle
    }

    #[getter]
    fn locality_domain(&self) -> Option<u8> {
        self.owner.requested_locality_domain
    }

    /// Live driver-reported `CU_MEMPOOL_ATTR_LOCALITY_DOMAIN_ID` (`-1` on unlocalized or single-domain devices).
    #[getter]
    fn driver_locality_domain(&self) -> i32 {
        driver::mempool_get_locality_domain(self.owner.handle)
    }

    #[pyo3(signature = (keep = 0))]
    fn trim(&self, keep: usize) -> PyResult<()> {
        driver::mempool_trim_handle(self.owner.handle, keep).map_err(crate::err)
    }

    fn stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item(
            "reserved",
            driver::mempool_get_u64_attr(self.owner.handle, driver::CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT)
                .map_err(crate::err)?,
        )?;
        d.set_item(
            "peak_reserved",
            driver::mempool_get_u64_attr(self.owner.handle, driver::CU_MEMPOOL_ATTR_RESERVED_MEM_HIGH)
                .map_err(crate::err)?,
        )?;
        d.set_item(
            "used",
            driver::mempool_get_u64_attr(self.owner.handle, driver::CU_MEMPOOL_ATTR_USED_MEM_CURRENT)
                .map_err(crate::err)?,
        )?;
        d.set_item(
            "peak_used",
            driver::mempool_get_u64_attr(self.owner.handle, driver::CU_MEMPOOL_ATTR_USED_MEM_HIGH)
                .map_err(crate::err)?,
        )?;
        d.set_item("requested_locality_domain", self.owner.requested_locality_domain)?;
        d.set_item("driver_locality_domain", self.driver_locality_domain())?;
        Ok(d)
    }

    fn __repr__(&self) -> String {
        format!(
            "MemoryPool(handle={:#x}, locality_domain={:?}, driver_locality_domain={})",
            self.owner.handle,
            self.owner.requested_locality_domain,
            self.driver_locality_domain()
        )
    }
}

fn parse_group_specs(specs: Vec<(u32, u32, u32, bool, Option<u32>, bool)>) -> PyResult<Vec<SmGroupSpec>> {
    if specs.is_empty() {
        return Err(PyValueError::new_err("specs must not be empty"));
    }
    Ok(specs
        .into_iter()
        .map(
            |(sm_count, cosched, pref_cosched, backfill, locality_domain, supplemental_sms)| SmGroupSpec {
                sm_count,
                coscheduled_sm_count: cosched,
                preferred_coscheduled_sm_count: pref_cosched,
                backfill,
                locality_domain,
                supplemental_sms,
            },
        )
        .collect())
}

/// Inspect hardware locality domains, uniform SM count, GPC alignment, and CUDA 13.5 discovery max SMs/domain.
#[pyfunction]
pub fn locality_topology<'py>(py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
    let dev_name = driver::device_name().map_err(crate::err)?;
    let domain_count = driver::locality_domain_count().map_err(crate::err)?;
    let uniform_sms = driver::locality_domain_sm_count().map_err(crate::err)?;
    let dev_sm = driver::device_sm_resource().ok().map(|r| r.sm_info());
    let total_sms = dev_sm.map(|s| s.sm_count).unwrap_or_else(|| {
        driver::attribute(driver::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)
            .unwrap_or(0)
            .max(0) as u32
    });
    let min_part = dev_sm.map(|s| s.min_sm_partition_size).unwrap_or(0);
    let cosched_align = dev_sm.map(|s| s.coscheduled_alignment).unwrap_or(0);

    // Discover per-domain uniform & supplemental-SM maximums via CUDA 13.5 discovery mode when supported.
    let mut per_domain_uniform: Vec<u32> = Vec::with_capacity(domain_count as usize);
    let mut per_domain_max: Vec<u32> = Vec::with_capacity(domain_count as usize);
    for d in 0..domain_count {
        let spec_u = [SmGroupSpec {
            sm_count: 0,
            coscheduled_sm_count: 0,
            preferred_coscheduled_sm_count: 0,
            backfill: false,
            locality_domain: Some(d),
            supplemental_sms: false,
        }];
        let u = driver::discover_sm_split(&spec_u)
            .ok()
            .and_then(|v| v.first().map(|x| x.0))
            .unwrap_or(uniform_sms);
        let spec_m = [SmGroupSpec {
            sm_count: 0,
            coscheduled_sm_count: 0,
            preferred_coscheduled_sm_count: 0,
            backfill: false,
            locality_domain: Some(d),
            supplemental_sms: true,
        }];
        let m = driver::discover_sm_split(&spec_m)
            .ok()
            .and_then(|v| v.first().map(|x| x.0))
            .unwrap_or(u);
        per_domain_uniform.push(u);
        per_domain_max.push(m);
    }

    let d = PyDict::new(py);
    d.set_item("device_name", dev_name)?;
    d.set_item("total_sms", total_sms)?;
    d.set_item("locality_domain_count", domain_count)?;
    d.set_item("uniform_sms_per_domain", uniform_sms)?;
    d.set_item("per_domain_uniform_sms", per_domain_uniform)?;
    d.set_item("per_domain_max_sms", per_domain_max)?;
    d.set_item("min_sm_partition_size", min_part)?;
    d.set_item("coscheduled_alignment", cosched_align)?;
    d.set_item("gpudirect_rdma_localized", driver::gpudirect_rdma_localized_supported())?;
    Ok(d)
}

/// CUDA 13.5 SM split discovery (`cuDevSmResourceSplit(NULL, ...)`).
/// Each tuple is `(sm_count, coscheduled_sm_count, preferred_coscheduled_sm_count, backfill, locality_domain, supplemental_sms)`.
#[pyfunction]
#[allow(clippy::type_complexity)]
pub fn discover_sm_split(specs: Vec<(u32, u32, u32, bool, Option<u32>, bool)>) -> PyResult<Vec<(u32, u32)>> {
    let parsed = parse_group_specs(specs)?;
    driver::discover_sm_split(&parsed).map_err(crate::err)
}

/// Partition device SMs and provision `GreenContext` objects (+ optional remainder `GreenContext`).
#[pyfunction]
#[pyo3(signature = (specs, workqueue_balanced = true, create_remainder = false))]
#[allow(clippy::type_complexity)]
pub fn split_sms(
    specs: Vec<(u32, u32, u32, bool, Option<u32>, bool)>,
    workqueue_balanced: bool,
    create_remainder: bool,
) -> PyResult<(Vec<GreenContext>, Option<GreenContext>)> {
    let parsed = parse_group_specs(specs)?;
    let (groups, remainder) = driver::split_sm_resources(&parsed).map_err(crate::err)?;
    let mut out = Vec::with_capacity(groups.len());
    for (res, spec) in groups.into_iter().zip(parsed.iter()) {
        let (handle, id, info) = driver::green_ctx_create(res, workqueue_balanced).map_err(crate::err)?;
        out.push(GreenContext::from_owner(Arc::new(GreenCtxOwner {
            handle,
            id,
            info,
            requested_locality_domain: spec.locality_domain,
            supplemental_sms: spec.supplemental_sms,
            workqueue_balanced,
        })));
    }
    let rem_gc = if create_remainder {
        match remainder {
            Some(r) if r.is_valid_sm() => {
                let (handle, id, info) = driver::green_ctx_create(r, workqueue_balanced).map_err(crate::err)?;
                Some(GreenContext::from_owner(Arc::new(GreenCtxOwner {
                    handle,
                    id,
                    info,
                    requested_locality_domain: None,
                    supplemental_sms: false,
                    workqueue_balanced,
                })))
            }
            _ => None,
        }
    } else {
        None
    };
    Ok((out, rem_gc))
}

/// Hardware locality domain ordinal of a device pointer (`-1` if unlocalized or single-domain device).
#[pyfunction]
pub fn pointer_locality_domain(ptr: u64) -> i32 {
    driver::pointer_locality_domain(ptr)
}

/// Allocate stream-ordered device `Storage` from a localized `MemoryPool` on the current stream.
#[pyfunction]
#[pyo3(signature = (nbytes, pool, address_pinned = false))]
pub fn device_storage_in_pool(nbytes: usize, pool: &MemoryPool, address_pinned: bool) -> PyResult<Storage> {
    let (s, owner) = streams::current();
    Storage::device_in_pool(nbytes, s, owner, Arc::clone(&pool.owner), address_pinned).map_err(crate::alloc_err)
}
