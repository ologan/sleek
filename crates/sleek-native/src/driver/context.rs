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
    pub(super) ordinal: i32,
}

static PRIMARY: OnceLock<Result<Primary, CuError>> = OnceLock::new();
thread_local! { static BOUND: Cell<bool> = const { Cell::new(false) }; }

fn parse_ordinal_str(raw: &str) -> Res<i32> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(0);
    }
    match trimmed.parse::<i32>() {
        Ok(v) if v >= 0 => Ok(v),
        _ => Err(CuError::new(
            cu::CUDA_ERROR_INVALID_VALUE,
            format!("invalid SLEEK_CUDA_DEVICE={raw:?}: expected a non-negative integer ordinal"),
            "SLEEK_CUDA_DEVICE",
        )),
    }
}

fn parse_configured_device_ordinal() -> Res<i32> {
    match std::env::var("SLEEK_CUDA_DEVICE") {
        Ok(val) => parse_ordinal_str(&val),
        Err(std::env::VarError::NotPresent) => Ok(0),
        Err(std::env::VarError::NotUnicode(_)) => Err(CuError::new(
            cu::CUDA_ERROR_INVALID_VALUE,
            "invalid SLEEK_CUDA_DEVICE: value is not valid UTF-8",
            "SLEEK_CUDA_DEVICE",
        )),
    }
}

/// Active primary CUDA device ordinal (configured via `SLEEK_CUDA_DEVICE`, default `0`).
/// Safe to call before CUDA is initialized (never triggers `cuInit`).
pub fn primary_device_ordinal() -> i32 {
    if let Some(Ok(p)) = PRIMARY.get() {
        return p.ordinal;
    }
    parse_configured_device_ordinal().unwrap_or(0)
}

pub(super) fn primary() -> Res<&'static Primary> {
    let p = PRIMARY.get_or_init(|| {
        let ordinal = parse_configured_device_ordinal()?;
        // SAFETY: plain driver calls with valid out-pointers.
        unsafe {
            check(cu::cuInit(0), "cuInit")?;
            let mut count: std::ffi::c_int = 0;
            check(cu::cuDeviceGetCount(&mut count), "cuDeviceGetCount")?;
            if ordinal >= count {
                return Err(CuError::new(
                    cu::CUDA_ERROR_INVALID_VALUE,
                    format!("SLEEK_CUDA_DEVICE={ordinal} is out of range for visible CUDA device count ({count})"),
                    "cuDeviceGet",
                ));
            }
            let mut dev: cu::CUdevice = 0;
            check(cu::cuDeviceGet(&mut dev, ordinal), "cuDeviceGet")?;
            let mut ctx: cu::CUcontext = std::ptr::null_mut();
            check(cu::cuDevicePrimaryCtxRetain(&mut ctx, dev), "cuDevicePrimaryCtxRetain")?;
            Ok(Primary {
                ctx: ctx as usize,
                dev,
                ordinal,
            })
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

/// Bind the primary context when a CUDA driver and device are present, silently skipping on driverless/GPU-less hosts
/// while still propagating configuration errors such as an invalid `SLEEK_CUDA_DEVICE`.
#[inline]
pub fn bind_if_available() -> Res<()> {
    match bind() {
        Ok(()) => Ok(()),
        Err(e) if e.code == cu::CUDA_ERROR_NOT_INITIALIZED || e.code == cu::CUDA_ERROR_NO_DEVICE => Ok(()),
        Err(e) => Err(e),
    }
}

/// Clear this thread's cached device-0 primary-context binding flag after switching to another context.
#[inline]
pub(super) fn invalidate_bound() {
    BOUND.with(|b| b.set(false));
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

#[inline]
fn clamp_persisting_l2_bytes(requested: usize, max_hw_bytes: i32) -> usize {
    if max_hw_bytes <= 0 {
        0
    } else {
        requested.min(max_hw_bytes as usize)
    }
}

/// Hardware maximum persisting L2 cache size in bytes (`CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE = 108`).
#[allow(dead_code)]
pub fn max_persisting_l2_cache_size() -> Res<usize> {
    Ok(attribute(cu::CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE)?.max(0) as usize)
}

/// Hardware maximum access policy window size in bytes (`CU_DEVICE_ATTRIBUTE_MAX_ACCESS_POLICY_WINDOW_SIZE = 109`).
#[allow(dead_code)]
pub fn max_access_policy_window_size() -> Res<usize> {
    Ok(attribute(cu::CU_DEVICE_ATTRIBUTE_MAX_ACCESS_POLICY_WINDOW_SIZE)?.max(0) as usize)
}

/// Configure the primary context's persisting L2 cache carve-out (`CU_LIMIT_PERSISTING_L2_CACHE_SIZE`).
/// Clamps `nbytes` to the hardware maximum and returns the effective limit reported by `cuCtxGetLimit`.
pub fn set_persisting_l2_cache_size(nbytes: usize) -> Res<usize> {
    bind()?;
    let max_hw = attribute(cu::CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE)?;
    let target = clamp_persisting_l2_bytes(nbytes, max_hw);
    if max_hw <= 0 {
        return Ok(0);
    }
    check(
        unsafe { cu::cuCtxSetLimit(cu::CU_LIMIT_PERSISTING_L2_CACHE_SIZE, target) },
        "cuCtxSetLimit",
    )?;
    get_persisting_l2_cache_size()
}

/// Query the primary context's current persisting L2 cache carve-out (`CU_LIMIT_PERSISTING_L2_CACHE_SIZE`).
pub fn get_persisting_l2_cache_size() -> Res<usize> {
    bind()?;
    let mut val: usize = 0;
    check(
        unsafe { cu::cuCtxGetLimit(&mut val, cu::CU_LIMIT_PERSISTING_L2_CACHE_SIZE) },
        "cuCtxGetLimit",
    )?;
    Ok(val)
}

/// Trim unused device memory reserved for CUDA graph memory nodes (`cuDeviceGraphMemTrim`).
/// Returns `Ok(true)` if trimmed, or `Ok(false)` gracefully on older drivers lacking the symbol.
pub fn device_graph_mem_trim() -> Res<bool> {
    let p = primary()?;
    if !cu::has_symbol("cuDeviceGraphMemTrim") {
        return Ok(false);
    }
    bind()?;
    let r = unsafe { cu::cuDeviceGraphMemTrim(p.dev) };
    if r == cu::CUDA_ERROR_NOT_SUPPORTED {
        return Ok(false);
    }
    check(r, "cuDeviceGraphMemTrim")?;
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invalidate_bound_clears_tls_flag() {
        BOUND.with(|b| b.set(true));
        assert!(BOUND.with(Cell::get));
        invalidate_bound();
        assert!(!BOUND.with(Cell::get));
    }

    #[test]
    fn parse_ordinal_str_valid_and_invalid() {
        assert_eq!(parse_ordinal_str("").unwrap(), 0);
        assert_eq!(parse_ordinal_str("   ").unwrap(), 0);
        assert_eq!(parse_ordinal_str("0").unwrap(), 0);
        assert_eq!(parse_ordinal_str(" 3 ").unwrap(), 3);
        assert_eq!(parse_ordinal_str("-1").unwrap_err().code, cu::CUDA_ERROR_INVALID_VALUE);
        assert_eq!(
            parse_ordinal_str("cuda:0").unwrap_err().code,
            cu::CUDA_ERROR_INVALID_VALUE
        );
    }

    #[test]
    fn clamp_persisting_l2_bytes_handles_zero_negative_and_ceiling() {
        assert_eq!(clamp_persisting_l2_bytes(16 << 20, -1), 0);
        assert_eq!(clamp_persisting_l2_bytes(16 << 20, 0), 0);
        assert_eq!(clamp_persisting_l2_bytes(0, 32 << 20), 0);
        assert_eq!(clamp_persisting_l2_bytes(16 << 20, 32 << 20), 16 << 20);
        assert_eq!(clamp_persisting_l2_bytes(64 << 20, 32 << 20), 32 << 20);
    }
}
