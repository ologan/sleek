// SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//! CUDA 12.4+/13.5 Green Contexts, SM resource partitioning, and hardware locality domains.

use super::context::{attribute, bind, primary};
use super::{CuError, Event, Res, Stream, check, cu};

/// Snapshot of a `CUdevSmResource` descriptor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SmResourceInfo {
    pub sm_count: u32,
    pub min_sm_partition_size: u32,
    pub coscheduled_alignment: u32,
    pub flags: u32,
    pub locality_domain_id: u32,
}

/// Request specification for one SM partition in `cuDevSmResourceSplit`.
#[derive(Clone, Copy, Debug)]
pub struct SmGroupSpec {
    pub sm_count: u32,
    pub coscheduled_sm_count: u32,
    pub preferred_coscheduled_sm_count: u32,
    pub backfill: bool,
    pub locality_domain: Option<u32>,
    pub supplemental_sms: bool,
}

impl SmGroupSpec {
    fn to_cu(self) -> cu::CU_DEV_SM_RESOURCE_GROUP_PARAMS {
        let mut flags = cu::CU_DEV_SM_RESOURCE_GROUP_DEFAULT;
        if self.backfill {
            flags |= cu::CU_DEV_SM_RESOURCE_GROUP_BACKFILL;
        }
        let loc_id = match self.locality_domain {
            Some(d) => {
                flags |= cu::CU_DEV_SM_RESOURCE_GROUP_LOCALITY_DOMAIN_ID;
                if self.supplemental_sms {
                    flags |= cu::CU_DEV_SM_RESOURCE_GROUP_LOCALITY_DOMAIN_SUPPLEMENTAL_SMS;
                }
                d
            }
            None => 0,
        };
        cu::CU_DEV_SM_RESOURCE_GROUP_PARAMS {
            smCount: self.sm_count,
            coscheduledSmCount: self.coscheduled_sm_count,
            preferredCoscheduledSmCount: self.preferred_coscheduled_sm_count,
            flags,
            localityDomainId: loc_id,
            reserved: [0; 11],
        }
    }
}

fn sm_info_from_raw(res: &cu::CUdevResource) -> SmResourceInfo {
    if res.res_type != cu::CU_DEV_RESOURCE_TYPE_SM {
        return SmResourceInfo {
            sm_count: 0,
            min_sm_partition_size: 0,
            coscheduled_alignment: 0,
            flags: 0,
            locality_domain_id: 0,
        };
    }
    let sm = unsafe { res.payload.sm };
    SmResourceInfo {
        sm_count: sm.smCount,
        min_sm_partition_size: sm.minSmPartitionSize,
        coscheduled_alignment: sm.smCoscheduledAlignment,
        flags: sm.flags,
        locality_domain_id: sm.localityDomainId,
    }
}

/// Opaque wrapper around a split `CUdevResource` ready to provision a `CUgreenCtx`.
#[derive(Clone, Copy)]
pub struct RawDevResource {
    raw: cu::CUdevResource,
}

impl RawDevResource {
    pub fn sm_info(&self) -> SmResourceInfo {
        sm_info_from_raw(&self.raw)
    }

    pub fn is_valid_sm(&self) -> bool {
        self.raw.res_type == cu::CU_DEV_RESOURCE_TYPE_SM && self.sm_info().sm_count > 0
    }
}

/// Number of hardware locality domains reported by the driver (defaults to 1 on drivers < 13.4).
pub fn locality_domain_count() -> Res<u32> {
    match attribute(cu::CU_DEVICE_ATTRIBUTE_LOCALITY_DOMAIN_COUNT) {
        Ok(v) if v > 0 => Ok(v as u32),
        _ => Ok(1),
    }
}

/// Guaranteed uniform SM count per locality domain (falls back to total SM count on drivers < 13.4).
pub fn locality_domain_sm_count() -> Res<u32> {
    match attribute(cu::CU_DEVICE_ATTRIBUTE_LOCALITY_DOMAIN_MULTIPROCESSOR_COUNT) {
        Ok(v) if v > 0 => Ok(v as u32),
        _ => Ok(attribute(cu::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)?.max(0) as u32),
    }
}

/// Whether GPUDirect RDMA supports localized memory on the default RDMA link (CUDA 13.5 attr 161).
pub fn gpudirect_rdma_localized_supported() -> bool {
    attribute(cu::CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_WITH_LOCALIZED_MEMORY_SUPPORTED).unwrap_or(0) != 0
}

/// Fetch the device's top-level SM resource descriptor (`cuDeviceGetDevResource`).
pub fn device_sm_resource() -> Res<RawDevResource> {
    let pr = primary()?;
    bind()?;
    let mut raw: cu::CUdevResource = unsafe { std::mem::zeroed() };
    check(
        unsafe { cu::cuDeviceGetDevResource(pr.dev, &mut raw, cu::CU_DEV_RESOURCE_TYPE_SM) },
        "cuDeviceGetDevResource(SM)",
    )?;
    Ok(RawDevResource { raw })
}

/// CUDA 13.5 discovery mode (`cuDevSmResourceSplit(NULL, ...)`): returns the achievable SM count for each
/// requested `SmGroupSpec` (with `sm_count = 0` discovering the maximum available SMs per spec).
pub fn discover_sm_split(specs: &[SmGroupSpec]) -> Res<Vec<(u32, u32)>> {
    if specs.is_empty() {
        return Ok(Vec::new());
    }
    let dev_res = device_sm_resource()?;
    let mut params: Vec<cu::CU_DEV_SM_RESOURCE_GROUP_PARAMS> = specs.iter().map(|s| s.to_cu()).collect();
    check(
        unsafe {
            cu::cuDevSmResourceSplit(
                std::ptr::null_mut(),
                params.len() as std::ffi::c_uint,
                &dev_res.raw,
                std::ptr::null_mut(),
                0,
                params.as_mut_ptr(),
            )
        },
        "cuDevSmResourceSplit(discovery)",
    )?;
    Ok(params.into_iter().map(|p| (p.smCount, p.coscheduledSmCount)).collect())
}

/// Split the device's SM resources into `specs.len()` non-overlapping `RawDevResource`s plus optional remainder.
pub fn split_sm_resources(specs: &[SmGroupSpec]) -> Res<(Vec<RawDevResource>, Option<RawDevResource>)> {
    if specs.is_empty() {
        return Err(CuError::invalid_value("split_sm_resources(empty specs)"));
    }
    let dev_res = device_sm_resource()?;
    let mut out: Vec<cu::CUdevResource> = vec![unsafe { std::mem::zeroed() }; specs.len()];
    let mut rem: cu::CUdevResource = unsafe { std::mem::zeroed() };
    let mut params: Vec<cu::CU_DEV_SM_RESOURCE_GROUP_PARAMS> = specs.iter().map(|s| s.to_cu()).collect();
    let r = unsafe {
        cu::cuDevSmResourceSplit(
            out.as_mut_ptr(),
            params.len() as std::ffi::c_uint,
            &dev_res.raw,
            &mut rem,
            0,
            params.as_mut_ptr(),
        )
    };
    if r == cu::CUDA_ERROR_INVALID_RESOURCE_CONFIGURATION {
        return Err(CuError::new(
            r,
            "CUDA_ERROR_INVALID_RESOURCE_CONFIGURATION",
            "cuDevSmResourceSplit (GPC co-scheduled alignment or SM budget exceeded; try coscheduled_sm_count=0, backfill=True, or discover_sm_split)",
        ));
    }
    check(r, "cuDevSmResourceSplit")?;
    let groups: Vec<RawDevResource> = out.into_iter().map(|raw| RawDevResource { raw }).collect();
    let remainder = if rem.res_type == cu::CU_DEV_RESOURCE_TYPE_SM && sm_info_from_raw(&rem).sm_count > 0 {
        Some(RawDevResource { raw: rem })
    } else {
        None
    };
    Ok((groups, remainder))
}

/// Provision a `CUgreenCtx` from an SM resource (optionally paired with a balanced workqueue configuration).
pub fn green_ctx_create(sm_res: RawDevResource, workqueue_balanced: bool) -> Res<(u64, u64, SmResourceInfo)> {
    let pr = primary()?;
    bind()?;
    let mut resources: Vec<cu::CUdevResource> = vec![sm_res.raw];
    if workqueue_balanced {
        let mut wq: cu::CUdevResource = unsafe { std::mem::zeroed() };
        if unsafe { cu::cuDeviceGetDevResource(pr.dev, &mut wq, cu::CU_DEV_RESOURCE_TYPE_WORKQUEUE_CONFIG) }
            == cu::CUDA_SUCCESS
            && wq.res_type == cu::CU_DEV_RESOURCE_TYPE_WORKQUEUE_CONFIG
        {
            wq.payload.wqConfig.sharingScope = cu::CU_WORKQUEUE_SCOPE_GREEN_CTX_BALANCED;
            resources.push(wq);
        }
    }
    let mut desc: cu::CUdevResourceDesc = std::ptr::null_mut();
    let mut r = unsafe {
        cu::cuDevResourceGenerateDesc(&mut desc, resources.as_mut_ptr(), resources.len() as std::ffi::c_uint)
    };
    // If the driver rejected combining wqConfig on this platform, fall back cleanly to SM-only descriptor.
    if r != cu::CUDA_SUCCESS && resources.len() > 1 {
        resources.truncate(1);
        r = unsafe { cu::cuDevResourceGenerateDesc(&mut desc, resources.as_mut_ptr(), 1) };
    }
    check(r, "cuDevResourceGenerateDesc")?;
    let mut gctx: cu::CUgreenCtx = std::ptr::null_mut();
    check(
        unsafe { cu::cuGreenCtxCreate(&mut gctx, desc, pr.dev, cu::CU_GREEN_CTX_DEFAULT_STREAM) },
        "cuGreenCtxCreate",
    )?;
    // Materialize the CUcontext view of this green context immediately so CUDA 13.5's
    // `cuGraphExecNodeSetParams` accepts in-place updates on nodes captured in this green context
    // without returning CUDA_ERROR_INVALID_CONTEXT (201).
    let _ = ctx_from_green_ctx(gctx as u64);
    let mut id: u64 = 0;
    let _ = unsafe { cu::cuGreenCtxGetId(gctx, &mut id) };
    let info = green_ctx_get_sm_resource(gctx as u64).unwrap_or_else(|_| sm_res.sm_info());
    Ok((gctx as u64, id, info))
}

pub fn green_ctx_destroy(gctx: u64) -> Res<()> {
    if gctx == 0 {
        return Ok(());
    }
    check(
        unsafe { cu::cuGreenCtxDestroy(gctx as cu::CUgreenCtx) },
        "cuGreenCtxDestroy",
    )
}

fn green_ctx_get_id(gctx: u64) -> Res<u64> {
    let mut id: u64 = 0;
    check(
        unsafe { cu::cuGreenCtxGetId(gctx as cu::CUgreenCtx, &mut id) },
        "cuGreenCtxGetId",
    )?;
    Ok(id)
}

fn green_ctx_get_sm_resource(gctx: u64) -> Res<SmResourceInfo> {
    let mut res: cu::CUdevResource = unsafe { std::mem::zeroed() };
    check(
        unsafe { cu::cuGreenCtxGetDevResource(gctx as cu::CUgreenCtx, &mut res, cu::CU_DEV_RESOURCE_TYPE_SM) },
        "cuGreenCtxGetDevResource(SM)",
    )?;
    Ok(sm_info_from_raw(&res))
}

pub(super) fn ctx_from_green_ctx(gctx: u64) -> Res<u64> {
    let mut ctx: cu::CUcontext = std::ptr::null_mut();
    check(
        unsafe { cu::cuCtxFromGreenCtx(&mut ctx, gctx as cu::CUgreenCtx) },
        "cuCtxFromGreenCtx",
    )?;
    Ok(ctx as u64)
}

pub fn green_ctx_stream_create(gctx: u64, priority: i32) -> Res<Stream> {
    bind()?;
    let mut s: cu::CUstream = std::ptr::null_mut();
    check(
        unsafe { cu::cuGreenCtxStreamCreate(&mut s, gctx as cu::CUgreenCtx, cu::CU_STREAM_NON_BLOCKING, priority) },
        "cuGreenCtxStreamCreate",
    )?;
    Ok(s as u64)
}

/// Inspect a stream for an associated `CUgreenCtx` via `cuStreamGetCtx_v2`; returns `Some((gctx, id, info))`
/// when the stream belongs to a green context, or `None` for regular primary-context streams.
pub fn stream_get_green_ctx(stream: Stream) -> Option<(u64, u64, SmResourceInfo)> {
    if stream == 0 || !cu::has_symbol("cuStreamGetCtx_v2") {
        return None;
    }
    let mut ctx: cu::CUcontext = std::ptr::null_mut();
    let mut gctx: cu::CUgreenCtx = std::ptr::null_mut();
    let r = unsafe { cu::cuStreamGetCtx_v2(stream as cu::CUstream, &mut ctx, &mut gctx) };
    if r != cu::CUDA_SUCCESS || gctx.is_null() {
        return None;
    }
    let h = gctx as u64;
    let id = green_ctx_get_id(h).unwrap_or(0);
    let info = green_ctx_get_sm_resource(h).ok()?;
    Some((h, id, info))
}

pub fn green_ctx_record_event(gctx: u64, event: Event) -> Res<()> {
    bind()?;
    check(
        unsafe { cu::cuGreenCtxRecordEvent(gctx as cu::CUgreenCtx, event as cu::CUevent) },
        "cuGreenCtxRecordEvent",
    )
}

pub fn green_ctx_wait_event(gctx: u64, event: Event) -> Res<()> {
    bind()?;
    check(
        unsafe { cu::cuGreenCtxWaitEvent(gctx as cu::CUgreenCtx, event as cu::CUevent) },
        "cuGreenCtxWaitEvent",
    )
}
