// SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//! Minimal CUDA Driver API loader (`libcuda.so.1` via `dlopen`/`dlsym`), zero CUDA headers required.

use std::ffi::{CStr, c_char, c_int, c_uint, c_void};
use std::sync::OnceLock;

pub type CUresult = c_uint;
pub type CUdevice = c_int;
pub type CUdeviceptr = u64;
pub type CUcontext = *mut c_void;
pub type CUstream = *mut c_void;
pub type CUgraph = *mut c_void;
pub type CUgraphExec = *mut c_void;

pub const CUDA_SUCCESS: CUresult = 0;
pub const CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: c_int = 16;
pub const CU_STREAM_NON_BLOCKING: c_uint = 0x1;
pub const CU_STREAM_CAPTURE_MODE_THREAD_LOCAL: c_uint = 1;

#[allow(non_snake_case)]
struct DriverApi {
    cuGetErrorName: unsafe extern "C" fn(CUresult, *mut *const c_char) -> CUresult,
    cuInit: unsafe extern "C" fn(c_uint) -> CUresult,
    cuDeviceGet: unsafe extern "C" fn(*mut CUdevice, c_int) -> CUresult,
    cuDeviceGetCount: unsafe extern "C" fn(*mut c_int) -> CUresult,
    cuDeviceGetAttribute: unsafe extern "C" fn(*mut c_int, c_int, CUdevice) -> CUresult,
    cuDevicePrimaryCtxRetain: unsafe extern "C" fn(*mut CUcontext, CUdevice) -> CUresult,
    cuCtxSetCurrent: unsafe extern "C" fn(CUcontext) -> CUresult,
    cuMemAlloc_v2: unsafe extern "C" fn(*mut CUdeviceptr, usize) -> CUresult,
    cuMemFree_v2: unsafe extern "C" fn(CUdeviceptr) -> CUresult,
    cuMemcpyHtoD_v2: unsafe extern "C" fn(CUdeviceptr, *const c_void, usize) -> CUresult,
    cuMemcpyDtoH_v2: unsafe extern "C" fn(*mut c_void, CUdeviceptr, usize) -> CUresult,
    cuMemsetD8_v2: unsafe extern "C" fn(CUdeviceptr, u8, usize) -> CUresult,
    cuStreamCreate: unsafe extern "C" fn(*mut CUstream, c_uint) -> CUresult,
    cuStreamDestroy_v2: unsafe extern "C" fn(CUstream) -> CUresult,
    cuStreamSynchronize: unsafe extern "C" fn(CUstream) -> CUresult,
    cuStreamBeginCapture_v2: unsafe extern "C" fn(CUstream, c_uint) -> CUresult,
    cuStreamEndCapture: unsafe extern "C" fn(CUstream, *mut CUgraph) -> CUresult,
    cuGraphInstantiateWithFlags: unsafe extern "C" fn(*mut CUgraphExec, CUgraph, u64) -> CUresult,
    cuGraphLaunch: unsafe extern "C" fn(CUgraphExec, CUstream) -> CUresult,
    cuGraphDestroy: unsafe extern "C" fn(CUgraph) -> CUresult,
    cuGraphExecDestroy: unsafe extern "C" fn(CUgraphExec) -> CUresult,
}

static API: OnceLock<Result<DriverApi, String>> = OnceLock::new();

unsafe fn sym<T>(lib: *mut c_void, name: &[u8]) -> Result<T, String> {
    let p = unsafe { libc::dlsym(lib, name.as_ptr() as *const c_char) };
    if p.is_null() {
        return Err(format!(
            "libcuda.so.1 missing symbol {}",
            String::from_utf8_lossy(&name[..name.len().saturating_sub(1)])
        ));
    }
    Ok(unsafe { std::mem::transmute_copy(&p) })
}

fn load_api() -> Result<DriverApi, String> {
    unsafe {
        let lib = libc::dlopen(c"libcuda.so.1".as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL);
        if lib.is_null() {
            let e = libc::dlerror();
            let msg = if e.is_null() {
                "unknown".to_string()
            } else {
                CStr::from_ptr(e).to_string_lossy().into_owned()
            };
            return Err(format!("dlopen(libcuda.so.1) failed: {msg}"));
        }
        Ok(DriverApi {
            cuGetErrorName: sym(lib, b"cuGetErrorName\0")?,
            cuInit: sym(lib, b"cuInit\0")?,
            cuDeviceGet: sym(lib, b"cuDeviceGet\0")?,
            cuDeviceGetCount: sym(lib, b"cuDeviceGetCount\0")?,
            cuDeviceGetAttribute: sym(lib, b"cuDeviceGetAttribute\0")?,
            cuDevicePrimaryCtxRetain: sym(lib, b"cuDevicePrimaryCtxRetain\0")?,
            cuCtxSetCurrent: sym(lib, b"cuCtxSetCurrent\0")?,
            cuMemAlloc_v2: sym(lib, b"cuMemAlloc_v2\0")?,
            cuMemFree_v2: sym(lib, b"cuMemFree_v2\0")?,
            cuMemcpyHtoD_v2: sym(lib, b"cuMemcpyHtoD_v2\0")?,
            cuMemcpyDtoH_v2: sym(lib, b"cuMemcpyDtoH_v2\0")?,
            cuMemsetD8_v2: sym(lib, b"cuMemsetD8_v2\0")?,
            cuStreamCreate: sym(lib, b"cuStreamCreate\0")?,
            cuStreamDestroy_v2: sym(lib, b"cuStreamDestroy_v2\0")?,
            cuStreamSynchronize: sym(lib, b"cuStreamSynchronize\0")?,
            cuStreamBeginCapture_v2: sym(lib, b"cuStreamBeginCapture_v2\0")?,
            cuStreamEndCapture: sym(lib, b"cuStreamEndCapture\0")?,
            cuGraphInstantiateWithFlags: sym(lib, b"cuGraphInstantiateWithFlags\0")?,
            cuGraphLaunch: sym(lib, b"cuGraphLaunch\0")?,
            cuGraphDestroy: sym(lib, b"cuGraphDestroy\0")?,
            cuGraphExecDestroy: sym(lib, b"cuGraphExecDestroy\0")?,
        })
    }
}

fn api() -> Result<&'static DriverApi, String> {
    API.get_or_init(load_api).as_ref().map_err(Clone::clone)
}

fn check(a: &DriverApi, r: CUresult, what: &str) -> Result<(), String> {
    if r == CUDA_SUCCESS {
        return Ok(());
    }
    let mut name_ptr: *const c_char = std::ptr::null();
    unsafe { (a.cuGetErrorName)(r, &mut name_ptr) };
    let name = if name_ptr.is_null() {
        format!("CUresult({r})")
    } else {
        unsafe { CStr::from_ptr(name_ptr) }.to_string_lossy().into_owned()
    };
    Err(format!("{what} failed: {name} ({r})"))
}

pub struct CudaContext {
    pub device_count: i32,
    pub sm_count: i32,
}

impl CudaContext {
    pub fn init_primary(ordinal: i32) -> Result<Self, String> {
        let a = api()?;
        unsafe {
            check(a, (a.cuInit)(0), "cuInit")?;
            let mut count = 0;
            check(a, (a.cuDeviceGetCount)(&mut count), "cuDeviceGetCount")?;
            let mut dev = 0;
            check(a, (a.cuDeviceGet)(&mut dev, ordinal), "cuDeviceGet")?;
            let mut ctx: CUcontext = std::ptr::null_mut();
            check(
                a,
                (a.cuDevicePrimaryCtxRetain)(&mut ctx, dev),
                "cuDevicePrimaryCtxRetain",
            )?;
            check(a, (a.cuCtxSetCurrent)(ctx), "cuCtxSetCurrent")?;
            let mut sms = 0;
            check(
                a,
                (a.cuDeviceGetAttribute)(&mut sms, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev),
                "cuDeviceGetAttribute(SM)",
            )?;
            Ok(CudaContext {
                device_count: count,
                sm_count: sms,
            })
        }
    }
}

pub struct DeviceBuf {
    pub ptr: CUdeviceptr,
    pub len: usize,
}

impl DeviceBuf {
    pub fn alloc(bytes: usize) -> Result<Self, String> {
        let a = api()?;
        let mut ptr: CUdeviceptr = 0;
        unsafe { check(a, (a.cuMemAlloc_v2)(&mut ptr, bytes.max(1)), "cuMemAlloc_v2")? };
        Ok(DeviceBuf { ptr, len: bytes })
    }

    #[inline]
    fn check_copy_len(&self, transfer_len: usize) {
        assert!(
            transfer_len <= self.len,
            "transfer length ({transfer_len} B) exceeds DeviceBuf capacity ({} B)",
            self.len
        );
    }

    pub fn copy_from_host(&self, src: &[u8]) -> Result<(), String> {
        self.check_copy_len(src.len());
        if src.is_empty() {
            return Ok(());
        }
        let a = api()?;
        unsafe {
            check(
                a,
                (a.cuMemcpyHtoD_v2)(self.ptr, src.as_ptr() as *const c_void, src.len()),
                "cuMemcpyHtoD_v2",
            )
        }
    }

    pub fn copy_to_host(&self, dst: &mut [u8]) -> Result<(), String> {
        self.check_copy_len(dst.len());
        if dst.is_empty() {
            return Ok(());
        }
        let a = api()?;
        unsafe {
            check(
                a,
                (a.cuMemcpyDtoH_v2)(dst.as_mut_ptr() as *mut c_void, self.ptr, dst.len()),
                "cuMemcpyDtoH_v2",
            )
        }
    }

    pub fn memset_zero(&self) -> Result<(), String> {
        let a = api()?;
        unsafe { check(a, (a.cuMemsetD8_v2)(self.ptr, 0, self.len), "cuMemsetD8_v2") }
    }
}

impl Drop for DeviceBuf {
    fn drop(&mut self) {
        if let Ok(a) = api()
            && self.ptr != 0
        {
            unsafe {
                let _ = (a.cuMemFree_v2)(self.ptr);
            }
        }
    }
}

pub struct Stream {
    pub raw: CUstream,
}

impl Stream {
    pub fn new() -> Result<Self, String> {
        let a = api()?;
        let mut raw: CUstream = std::ptr::null_mut();
        unsafe {
            check(
                a,
                (a.cuStreamCreate)(&mut raw, CU_STREAM_NON_BLOCKING),
                "cuStreamCreate",
            )?
        };
        Ok(Stream { raw })
    }

    pub fn sync(&self) -> Result<(), String> {
        let a = api()?;
        unsafe { check(a, (a.cuStreamSynchronize)(self.raw), "cuStreamSynchronize") }
    }

    pub fn begin_capture(&self) -> Result<(), String> {
        let a = api()?;
        unsafe {
            check(
                a,
                (a.cuStreamBeginCapture_v2)(self.raw, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL),
                "cuStreamBeginCapture_v2",
            )
        }
    }

    pub fn end_capture(&self) -> Result<GraphExec, String> {
        let a = api()?;
        let mut g: CUgraph = std::ptr::null_mut();
        let mut exec: CUgraphExec = std::ptr::null_mut();
        unsafe {
            check(a, (a.cuStreamEndCapture)(self.raw, &mut g), "cuStreamEndCapture")?;
            let inst = (a.cuGraphInstantiateWithFlags)(&mut exec, g, 0);
            let _ = (a.cuGraphDestroy)(g);
            check(a, inst, "cuGraphInstantiateWithFlags")?;
        }
        Ok(GraphExec { raw: exec })
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        if let Ok(a) = api()
            && !self.raw.is_null()
        {
            unsafe {
                let _ = (a.cuStreamDestroy_v2)(self.raw);
            }
        }
    }
}

pub struct GraphExec {
    raw: CUgraphExec,
}

impl GraphExec {
    pub fn launch(&self, stream: &Stream) -> Result<(), String> {
        let a = api()?;
        unsafe { check(a, (a.cuGraphLaunch)(self.raw, stream.raw), "cuGraphLaunch") }
    }
}

impl Drop for GraphExec {
    fn drop(&mut self) {
        if let Ok(a) = api()
            && !self.raw.is_null()
        {
            unsafe {
                let _ = (a.cuGraphExecDestroy)(self.raw);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::DeviceBuf;

    #[test]
    fn small_tensor_under_16b_copy_bounds_accepted() {
        // Tensors < 16 B are allocated as `bytes.len().max(16)` so `DeviceBuf.len == 16`
        // while `src.len()` / `dst.len()` is 0..16.
        let buf = DeviceBuf { ptr: 0, len: 16 };
        for n in [0usize, 1, 2, 4, 8, 12, 15, 16] {
            buf.check_copy_len(n);
        }
        assert!(buf.copy_from_host(&[]).is_ok());
        assert!(buf.copy_to_host(&mut []).is_ok());
    }

    #[test]
    #[should_panic(expected = "exceeds DeviceBuf capacity")]
    fn copy_from_host_rejects_oversized_slice() {
        let buf = DeviceBuf { ptr: 0, len: 16 };
        let _ = buf.copy_from_host(&[0u8; 17]);
    }

    #[test]
    #[should_panic(expected = "exceeds DeviceBuf capacity")]
    fn copy_to_host_rejects_oversized_slice() {
        let buf = DeviceBuf { ptr: 0, len: 16 };
        let mut dst = [0u8; 17];
        let _ = buf.copy_to_host(&mut dst);
    }
}
