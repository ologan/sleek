// SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//! CUDA Virtual Memory Management (VMM) driver wrappers (`cuMemAddressReserve` / `cuMemMap` / `cuMemUnmap`).

use super::context::{bind, primary};
use super::memory::make_mem_location;
use super::{Res, check, cu};

pub fn vmm_granularity_localized(locality_domain: Option<u8>) -> Res<usize> {
    let pr = primary()?;
    bind()?;
    let prop = cu::CUmemAllocationProp {
        alloc_type: cu::CU_MEM_ALLOCATION_TYPE_PINNED,
        requestedHandleTypes: 0,
        location: make_mem_location(pr.dev, locality_domain),
        win32HandleMetaData: std::ptr::null_mut(),
        allocFlags: [0; 8],
    };
    let mut gran: usize = 0;
    check(
        unsafe { cu::cuMemGetAllocationGranularity(&mut gran, &prop, cu::CU_MEM_ALLOC_GRANULARITY_MINIMUM) },
        "cuMemGetAllocationGranularity",
    )?;
    Ok(gran)
}

pub fn vmm_reserve(size: usize, align: usize) -> Res<u64> {
    bind()?;
    let mut ptr: cu::CUdeviceptr = 0;
    check(
        unsafe { cu::cuMemAddressReserve(&mut ptr, size, align, 0, 0) },
        "cuMemAddressReserve",
    )?;
    Ok(ptr)
}

pub fn vmm_create_localized(size: usize, locality_domain: Option<u8>) -> Res<u64> {
    let pr = primary()?;
    bind()?;
    let prop = cu::CUmemAllocationProp {
        alloc_type: cu::CU_MEM_ALLOCATION_TYPE_PINNED,
        requestedHandleTypes: 0,
        location: make_mem_location(pr.dev, locality_domain),
        win32HandleMetaData: std::ptr::null_mut(),
        allocFlags: [0; 8],
    };
    let mut handle: cu::CUmemGenericAllocationHandle = 0;
    check(unsafe { cu::cuMemCreate(&mut handle, size, &prop, 0) }, "cuMemCreate")?;
    Ok(handle)
}

pub fn vmm_map(va: u64, size: usize, handle: u64) -> Res<()> {
    let pr = primary()?;
    bind()?;
    check(unsafe { cu::cuMemMap(va, size, 0, handle, 0) }, "cuMemMap")?;
    let desc = cu::CUmemAccessDesc {
        location: cu::CUmemLocation::device(pr.dev),
        flags: cu::CU_MEM_ACCESS_FLAGS_PROT_READWRITE,
    };
    check(unsafe { cu::cuMemSetAccess(va, size, &desc, 1) }, "cuMemSetAccess")
}

pub fn vmm_unmap(va: u64, size: usize) -> Res<()> {
    bind()?;
    check(unsafe { cu::cuMemUnmap(va, size) }, "cuMemUnmap")
}

pub fn vmm_release(handle: u64) -> Res<()> {
    check(unsafe { cu::cuMemRelease(handle) }, "cuMemRelease")
}

pub fn vmm_free(va: u64, size: usize) -> Res<()> {
    check(unsafe { cu::cuMemAddressFree(va, size) }, "cuMemAddressFree")
}
