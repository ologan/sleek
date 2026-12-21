// SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//! Primary CUDA context lifecycle and device property queries.

use super::{CuError, Res, check, cu};
use std::cell::Cell;
use std::ffi::{CStr, c_char};
use std::sync::OnceLock;

pub(super) struct Primary {
    pub(super) ctx: usize, // CUcontext as an integer (a raw pointer is not Sync)
    pub(super) dev: cu::CUdevice,
}

static PRIMARY: OnceLock<Result<Primary, CuError>> = OnceLock::new();
thread_local! { static BOUND: Cell<bool> = const { Cell::new(false) }; }

pub(super) fn primary() -> Res<&'static Primary> {
    let p = PRIMARY.get_or_init(|| {
        // SAFETY: plain driver calls with valid out-pointers.
        unsafe {
            check(cu::cuInit(0), "cuInit")?;
            let mut dev: cu::CUdevice = 0;
            check(cu::cuDeviceGet(&mut dev, 0), "cuDeviceGet")?;
            let mut ctx: cu::CUcontext = std::ptr::null_mut();
            check(cu::cuDevicePrimaryCtxRetain(&mut ctx, dev), "cuDevicePrimaryCtxRetain")?;
            Ok(Primary { ctx: ctx as usize, dev })
        }
    });
    p.as_ref().map_err(|e| e.clone())
}

/// Make the primary context current on this thread (once per thread).
#[inline]
pub fn bind() -> Res<()> {
    if BOUND.with(|b| b.get()) {
        return Ok(());
    }
    let p = primary()?;
    // SAFETY: the context is retained for the life of the process.
    check(
        unsafe { cu::cuCtxSetCurrent(p.ctx as cu::CUcontext) },
        "cuCtxSetCurrent",
    )?;
    BOUND.with(|b| b.set(true));
    Ok(())
}

pub fn is_initialized() -> bool {
    matches!(PRIMARY.get(), Some(Ok(_)))
}

pub fn device_count() -> i32 {
    let mut n = 0;
    // SAFETY: out-pointer; cuInit may be repeated.
    unsafe {
        if cu::cuInit(0) != cu::CUDA_SUCCESS || cu::cuDeviceGetCount(&mut n) != cu::CUDA_SUCCESS {
            return 0;
        }
    }
    n
}

pub fn synchronize() -> Res<()> {
    bind()?;
    check(unsafe { cu::cuCtxSynchronize() }, "cuCtxSynchronize")
}

pub fn attribute(attr: i32) -> Res<i32> {
    let p = primary()?;
    let mut v = 0;
    check(
        unsafe { cu::cuDeviceGetAttribute(&mut v, attr as cu::CUdevice_attribute, p.dev) },
        "cuDeviceGetAttribute",
    )?;
    Ok(v)
}

pub fn device_name() -> Res<String> {
    let p = primary()?;
    let mut buf = [0 as c_char; 256];
    check(
        unsafe { cu::cuDeviceGetName(buf.as_mut_ptr(), 256, p.dev) },
        "cuDeviceGetName",
    )?;
    Ok(unsafe { CStr::from_ptr(buf.as_ptr()) }.to_string_lossy().into_owned())
}

pub fn total_memory() -> Res<usize> {
    let p = primary()?;
    let mut n = 0usize;
    check(unsafe { cu::cuDeviceTotalMem_v2(&mut n, p.dev) }, "cuDeviceTotalMem")?;
    Ok(n)
}

pub fn mem_get_info() -> Res<(usize, usize)> {
    bind()?;
    let (mut free, mut total) = (0usize, 0usize);
    check(unsafe { cu::cuMemGetInfo_v2(&mut free, &mut total) }, "cuMemGetInfo")?;
    Ok((free, total))
}
