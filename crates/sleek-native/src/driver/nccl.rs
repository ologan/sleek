// SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//! Zero-static-dependency dynamic `dlopen("libnccl.so.2")` Rust wrapper for NCCL 2.x collectives.
//!
//! `sleek._native` never links against `libnccl` at build time: `ldd _native.abi3.so` has zero NCCL
//! dependency. If `libnccl.so.2` (or `libnccl.so`) is absent at runtime, `nccl_available()` returns
//! `false` and collective entry points return a clean `NcclError` without crashing or panicking.

use std::cell::Cell;
use std::ffi::{CStr, c_char, c_int, c_void};
use std::sync::OnceLock;

thread_local! {
    static GROUP_DEPTH: Cell<usize> = const { Cell::new(0) };
}

#[inline]
fn group_depth() -> usize {
    GROUP_DEPTH.with(Cell::get)
}

/// Size of `ncclUniqueId::internal` (128 bytes, immutable NCCL 2.x C ABI).
pub const NCCL_UNIQUE_ID_BYTES: usize = 128;

/// Opaque NCCL communicator handle (`ncclComm_t`).
#[allow(non_camel_case_types)]
pub type ncclComm_t = *mut c_void;
/// NCCL result enum (`ncclResult_t`).
#[allow(non_camel_case_types)]
pub type ncclResult_t = c_int;
/// NCCL data type enum (`ncclDataType_t`).
#[allow(non_camel_case_types)]
pub type ncclDataType_t = c_int;
/// NCCL reduction op enum (`ncclRedOp_t`).
#[allow(non_camel_case_types)]
pub type ncclRedOp_t = c_int;

/// `ncclUniqueId` (128 B, align 1; immutable NCCL 2.x C ABI).
#[repr(C)]
#[derive(Copy, Clone)]
#[allow(non_camel_case_types)]
pub struct ncclUniqueId {
    pub internal: [c_char; NCCL_UNIQUE_ID_BYTES],
}

impl Default for ncclUniqueId {
    fn default() -> Self {
        Self {
            internal: [0; NCCL_UNIQUE_ID_BYTES],
        }
    }
}

// `ncclResult_t` constants (verified against `nccl.h`).
pub const NCCL_SUCCESS: ncclResult_t = 0;
pub const NCCL_IN_PROGRESS: ncclResult_t = 7;

// `ncclDataType_t` constants (verified against `nccl.h`).
pub const NCCL_INT8: ncclDataType_t = 0;
pub const NCCL_UINT8: ncclDataType_t = 1;
pub const NCCL_INT32: ncclDataType_t = 2;
pub const NCCL_UINT32: ncclDataType_t = 3;
pub const NCCL_INT64: ncclDataType_t = 4;
pub const NCCL_UINT64: ncclDataType_t = 5;
pub const NCCL_FLOAT16: ncclDataType_t = 6;
pub const NCCL_FLOAT32: ncclDataType_t = 7;
pub const NCCL_FLOAT64: ncclDataType_t = 8;
pub const NCCL_BFLOAT16: ncclDataType_t = 9;
pub const NCCL_FLOAT8E4M3: ncclDataType_t = 10;
pub const NCCL_FLOAT8E5M2: ncclDataType_t = 11;

// `ncclRedOp_t` constants (verified against `nccl.h`).
pub const NCCL_SUM: ncclRedOp_t = 0;
pub const NCCL_PROD: ncclRedOp_t = 1;
pub const NCCL_MAX: ncclRedOp_t = 2;
pub const NCCL_MIN: ncclRedOp_t = 3;
pub const NCCL_AVG: ncclRedOp_t = 4;

/// Error returned by dynamic NCCL operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NcclError {
    pub code: Option<i32>,
    pub message: String,
    pub what: &'static str,
}

impl NcclError {
    pub fn unavailable(msg: impl Into<String>, what: &'static str) -> Self {
        Self {
            code: None,
            message: msg.into(),
            what,
        }
    }

    pub fn invalid(msg: impl Into<String>, what: &'static str) -> Self {
        Self {
            code: Some(4),
            message: msg.into(),
            what,
        }
    }
}

impl std::fmt::Display for NcclError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.code {
            Some(c) => write!(f, "{}: {} (ncclResult={c})", self.what, self.message),
            None => write!(f, "{}: {}", self.what, self.message),
        }
    }
}

pub type NcclRes<T> = Result<T, NcclError>;

/// Map a canonical dtype name (or Sleek/NumPy shorthand) to `ncclDataType_t`.
pub fn parse_nccl_dtype(name: &str) -> NcclRes<ncclDataType_t> {
    let norm = name.trim().to_ascii_lowercase();
    let stripped = norm
        .strip_prefix("sleek.")
        .or_else(|| norm.strip_prefix("torch."))
        .unwrap_or(&norm);
    match stripped {
        "int8" | "i8" | "char" => Ok(NCCL_INT8),
        "uint8" | "u8" => Ok(NCCL_UINT8),
        "int32" | "i32" | "int" => Ok(NCCL_INT32),
        "uint32" | "u32" => Ok(NCCL_UINT32),
        "int64" | "i64" => Ok(NCCL_INT64),
        "uint64" | "u64" => Ok(NCCL_UINT64),
        "float16" | "fp16" | "f16" | "half" => Ok(NCCL_FLOAT16),
        "float32" | "fp32" | "f32" | "float" => Ok(NCCL_FLOAT32),
        "float64" | "fp64" | "f64" | "double" => Ok(NCCL_FLOAT64),
        "bfloat16" | "bf16" => Ok(NCCL_BFLOAT16),
        "float8_e4m3fn" | "fp8_e4m3" | "f8e4m3" | "float8e4m3" => Ok(NCCL_FLOAT8E4M3),
        "float8_e5m2" | "fp8_e5m2" | "f8e5m2" | "float8e5m2" => Ok(NCCL_FLOAT8E5M2),
        _ => Err(NcclError::invalid(
            format!("unsupported NCCL dtype {name:?}"),
            "parse_nccl_dtype",
        )),
    }
}

/// Map a reduction op name (`sum`, `prod`, `max`, `min`, `avg`) to `ncclRedOp_t`.
pub fn parse_nccl_redop(name: &str) -> NcclRes<ncclRedOp_t> {
    match name.trim().to_ascii_lowercase().as_str() {
        "sum" | "add" => Ok(NCCL_SUM),
        "prod" | "product" | "mul" => Ok(NCCL_PROD),
        "max" => Ok(NCCL_MAX),
        "min" => Ok(NCCL_MIN),
        "avg" | "mean" => Ok(NCCL_AVG),
        _ => Err(NcclError::invalid(
            format!("unsupported NCCL reduction op {name:?} (expected sum|prod|max|min|avg)"),
            "parse_nccl_redop",
        )),
    }
}

#[allow(non_snake_case)]
struct NcclApi {
    ncclGetVersion: unsafe extern "C" fn(*mut c_int) -> ncclResult_t,
    ncclGetErrorString: unsafe extern "C" fn(ncclResult_t) -> *const c_char,
    ncclGetUniqueId: unsafe extern "C" fn(*mut ncclUniqueId) -> ncclResult_t,
    ncclCommInitRank: unsafe extern "C" fn(*mut ncclComm_t, c_int, ncclUniqueId, c_int) -> ncclResult_t,
    ncclCommInitAll: unsafe extern "C" fn(*mut ncclComm_t, c_int, *const c_int) -> ncclResult_t,
    ncclCommDestroy: unsafe extern "C" fn(ncclComm_t) -> ncclResult_t,
    ncclCommCount: unsafe extern "C" fn(ncclComm_t, *mut c_int) -> ncclResult_t,
    ncclCommUserRank: unsafe extern "C" fn(ncclComm_t, *mut c_int) -> ncclResult_t,
    ncclCommCuDevice: Option<unsafe extern "C" fn(ncclComm_t, *mut c_int) -> ncclResult_t>,
    ncclAllReduce: unsafe extern "C" fn(
        *const c_void,
        *mut c_void,
        usize,
        ncclDataType_t,
        ncclRedOp_t,
        ncclComm_t,
        *mut c_void,
    ) -> ncclResult_t,
    ncclReduceScatter: unsafe extern "C" fn(
        *const c_void,
        *mut c_void,
        usize,
        ncclDataType_t,
        ncclRedOp_t,
        ncclComm_t,
        *mut c_void,
    ) -> ncclResult_t,
    ncclAllGather: unsafe extern "C" fn(
        *const c_void,
        *mut c_void,
        usize,
        ncclDataType_t,
        ncclComm_t,
        *mut c_void,
    ) -> ncclResult_t,
    ncclBroadcast: unsafe extern "C" fn(
        *const c_void,
        *mut c_void,
        usize,
        ncclDataType_t,
        c_int,
        ncclComm_t,
        *mut c_void,
    ) -> ncclResult_t,
    ncclSend:
        unsafe extern "C" fn(*const c_void, usize, ncclDataType_t, c_int, ncclComm_t, *mut c_void) -> ncclResult_t,
    ncclRecv: unsafe extern "C" fn(*mut c_void, usize, ncclDataType_t, c_int, ncclComm_t, *mut c_void) -> ncclResult_t,
    ncclGroupStart: unsafe extern "C" fn() -> ncclResult_t,
    ncclGroupEnd: unsafe extern "C" fn() -> ncclResult_t,
}

static NCCL_API: OnceLock<Result<NcclApi, String>> = OnceLock::new();

unsafe fn sym_req<T>(lib: *mut c_void, name: &'static CStr) -> Result<T, String> {
    let p = unsafe { libc::dlsym(lib, name.as_ptr()) };
    if p.is_null() {
        return Err(format!(
            "libnccl.so.2 is missing required symbol {}",
            name.to_string_lossy()
        ));
    }
    // SAFETY: caller ensures `T` matches the exact C signature of `name` in `nccl.h`.
    Ok(unsafe { std::mem::transmute_copy::<*mut c_void, T>(&p) })
}

unsafe fn sym_opt<T>(lib: *mut c_void, name: &'static CStr) -> Option<T> {
    let p = unsafe { libc::dlsym(lib, name.as_ptr()) };
    if p.is_null() {
        None
    } else {
        Some(unsafe { std::mem::transmute_copy::<*mut c_void, T>(&p) })
    }
}

fn load_nccl() -> Result<NcclApi, String> {
    // SAFETY: NUL-terminated library names and NCCL 2.x symbol signatures from `nccl.h`.
    unsafe {
        let mut lib = libc::dlopen(c"libnccl.so.2".as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL);
        if lib.is_null() {
            lib = libc::dlopen(c"libnccl.so".as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL);
        }
        if lib.is_null() {
            let e = libc::dlerror();
            let why = if e.is_null() {
                "shared library not found".to_string()
            } else {
                CStr::from_ptr(e).to_string_lossy().into_owned()
            };
            return Err(format!("libnccl.so.2 not found ({why})"));
        }
        let res = (|| -> Result<NcclApi, String> {
            Ok(NcclApi {
                ncclGetVersion: sym_req(lib, c"ncclGetVersion")?,
                ncclGetErrorString: sym_req(lib, c"ncclGetErrorString")?,
                ncclGetUniqueId: sym_req(lib, c"ncclGetUniqueId")?,
                ncclCommInitRank: sym_req(lib, c"ncclCommInitRank")?,
                ncclCommInitAll: sym_req(lib, c"ncclCommInitAll")?,
                ncclCommDestroy: sym_req(lib, c"ncclCommDestroy")?,
                ncclCommCount: sym_req(lib, c"ncclCommCount")?,
                ncclCommUserRank: sym_req(lib, c"ncclCommUserRank")?,
                ncclCommCuDevice: sym_opt(lib, c"ncclCommCuDevice"),
                ncclAllReduce: sym_req(lib, c"ncclAllReduce")?,
                ncclReduceScatter: sym_req(lib, c"ncclReduceScatter")?,
                ncclAllGather: sym_req(lib, c"ncclAllGather")?,
                ncclBroadcast: sym_req(lib, c"ncclBroadcast")?,
                ncclSend: sym_req(lib, c"ncclSend")?,
                ncclRecv: sym_req(lib, c"ncclRecv")?,
                ncclGroupStart: sym_req(lib, c"ncclGroupStart")?,
                ncclGroupEnd: sym_req(lib, c"ncclGroupEnd")?,
            })
        })();
        if res.is_err() {
            libc::dlclose(lib);
        }
        res
    }
}

fn api(what: &'static str) -> NcclRes<&'static NcclApi> {
    NCCL_API
        .get_or_init(load_nccl)
        .as_ref()
        .map_err(|msg| NcclError::unavailable(msg.clone(), what))
}

fn check_nccl(a: &NcclApi, r: ncclResult_t, what: &'static str) -> NcclRes<()> {
    if r == NCCL_SUCCESS || r == NCCL_IN_PROGRESS {
        Ok(())
    } else {
        let p = unsafe { (a.ncclGetErrorString)(r) };
        let msg = if p.is_null() {
            format!("ncclResult {r}")
        } else {
            // SAFETY: `ncclGetErrorString` returns a static NUL-terminated string.
            unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
        };
        Err(NcclError {
            code: Some(r),
            message: msg,
            what,
        })
    }
}

/// Whether `libnccl.so.2` (or `libnccl.so`) could be dynamically loaded with all required symbols.
pub fn nccl_available() -> bool {
    NCCL_API.get_or_init(load_nccl).is_ok()
}

/// Query NCCL version integer (`ncclGetVersion`), or `None` if NCCL is unavailable.
pub fn nccl_version() -> Option<i32> {
    let a = api("ncclGetVersion").ok()?;
    let mut v: c_int = 0;
    if check_nccl(a, unsafe { (a.ncclGetVersion)(&mut v) }, "ncclGetVersion").is_ok() {
        Some(v)
    } else {
        None
    }
}

/// Generate a 128-byte `ncclUniqueId` for multi-process `ncclCommInitRank` rendezvous.
pub fn nccl_get_unique_id() -> NcclRes<[u8; NCCL_UNIQUE_ID_BYTES]> {
    let a = api("ncclGetUniqueId")?;
    let mut uid = ncclUniqueId::default();
    check_nccl(a, unsafe { (a.ncclGetUniqueId)(&mut uid) }, "ncclGetUniqueId")?;
    let mut out = [0u8; NCCL_UNIQUE_ID_BYTES];
    for (dst, &src) in out.iter_mut().zip(uid.internal.iter()) {
        *dst = src as u8;
    }
    Ok(out)
}

/// Start an NCCL group call (`ncclGroupStart`).
pub fn nccl_group_start() -> NcclRes<()> {
    let a = api("ncclGroupStart")?;
    check_nccl(a, unsafe { (a.ncclGroupStart)() }, "ncclGroupStart")?;
    GROUP_DEPTH.with(|d| d.set(d.get().saturating_add(1)));
    Ok(())
}

/// End an NCCL group call (`ncclGroupEnd`).
pub fn nccl_group_end() -> NcclRes<()> {
    let a = api("ncclGroupEnd")?;
    let res = check_nccl(a, unsafe { (a.ncclGroupEnd)() }, "ncclGroupEnd");
    GROUP_DEPTH.with(|d| d.set(d.get().saturating_sub(1)));
    res
}

/// Safe RAII wrapper around an opaque `ncclComm_t` handle.
///
/// `Drop` automatically calls `ncclCommDestroy`.
#[derive(Debug)]
pub struct NcclCommHandle {
    comm: usize, // ncclComm_t as integer so handle is Send
    pub rank: i32,
    pub world_size: i32,
    pub device: i32,
}

impl NcclCommHandle {
    fn from_raw(a: &NcclApi, raw: ncclComm_t, fallback_device: i32) -> NcclRes<Self> {
        if raw.is_null() {
            return Err(NcclError::invalid(
                "NCCL returned null communicator handle",
                "ncclCommInit",
            ));
        }
        let mut rank: c_int = 0;
        let mut world_size: c_int = 0;
        check_nccl(a, unsafe { (a.ncclCommUserRank)(raw, &mut rank) }, "ncclCommUserRank")?;
        check_nccl(a, unsafe { (a.ncclCommCount)(raw, &mut world_size) }, "ncclCommCount")?;
        let mut dev: c_int = fallback_device;
        if let Some(f_dev) = a.ncclCommCuDevice {
            let _ = unsafe { f_dev(raw, &mut dev) };
        }
        Ok(Self {
            comm: raw as usize,
            rank,
            world_size,
            device: dev,
        })
    }

    /// Single-process multi-GPU initialization (`ncclCommInitAll`).
    pub fn init_all(devices: &[i32]) -> NcclRes<Vec<Self>> {
        if group_depth() > 0 {
            return Err(NcclError::invalid(
                "ncclCommInitAll cannot be called inside ncclGroupStart/ncclGroupEnd",
                "ncclCommInitAll",
            ));
        }
        if devices.is_empty() {
            return Err(NcclError::invalid("devices must not be empty", "ncclCommInitAll"));
        }
        let ndev = c_int::try_from(devices.len())
            .map_err(|_| NcclError::invalid("device list exceeds c_int::MAX", "ncclCommInitAll"))?;
        let a = api("ncclCommInitAll")?;
        let mut raw_comms: Vec<ncclComm_t> = vec![std::ptr::null_mut(); devices.len()];
        let devlist: Vec<c_int> = devices.iter().map(|&d| d as c_int).collect();
        check_nccl(
            a,
            unsafe { (a.ncclCommInitAll)(raw_comms.as_mut_ptr(), ndev, devlist.as_ptr()) },
            "ncclCommInitAll",
        )?;
        let mut out = Vec::with_capacity(devices.len());
        for (&raw, &dev) in raw_comms.iter().zip(devices.iter()) {
            let step = if raw.is_null() {
                Err(NcclError::invalid(
                    "ncclCommInitAll returned null communicator handle",
                    "ncclCommInitAll",
                ))
            } else {
                Self::from_raw(a, raw, dev)
            };
            match step {
                Ok(h) => out.push(h),
                Err(e) => {
                    for &rem in &raw_comms[out.len()..] {
                        if !rem.is_null() {
                            let _ = unsafe { (a.ncclCommDestroy)(rem) };
                        }
                    }
                    return Err(e);
                }
            }
        }
        Ok(out)
    }

    /// Multi-process / multi-thread rank initialization (`ncclCommInitRank`).
    ///
    /// Caller must ensure the desired CUDA device is current on this thread before calling.
    pub fn init_rank(nranks: i32, unique_id: &[u8], rank: i32, device_hint: i32) -> NcclRes<Self> {
        if group_depth() > 0 {
            return Err(NcclError::invalid(
                "ncclCommInitRank cannot be called inside ncclGroupStart/ncclGroupEnd \
                 (deferred init would write to a dead stack pointer)",
                "ncclCommInitRank",
            ));
        }
        if nranks <= 0 || rank < 0 || rank >= nranks {
            return Err(NcclError::invalid(
                format!("invalid rank={rank} for nranks={nranks}"),
                "ncclCommInitRank",
            ));
        }
        if unique_id.len() != NCCL_UNIQUE_ID_BYTES {
            return Err(NcclError::invalid(
                format!(
                    "unique_id must be exactly {NCCL_UNIQUE_ID_BYTES} bytes, got {}",
                    unique_id.len()
                ),
                "ncclCommInitRank",
            ));
        }
        let a = api("ncclCommInitRank")?;
        let mut uid = ncclUniqueId::default();
        for (dst, &src) in uid.internal.iter_mut().zip(unique_id.iter()) {
            *dst = src as c_char;
        }
        let mut raw: ncclComm_t = std::ptr::null_mut();
        check_nccl(
            a,
            unsafe { (a.ncclCommInitRank)(&mut raw, nranks as c_int, uid, rank as c_int) },
            "ncclCommInitRank",
        )?;
        if raw.is_null() {
            return Err(NcclError::invalid(
                "ncclCommInitRank returned null communicator handle",
                "ncclCommInitRank",
            ));
        }
        match Self::from_raw(a, raw, device_hint) {
            Ok(h) => Ok(h),
            Err(e) => {
                let _ = unsafe { (a.ncclCommDestroy)(raw) };
                Err(e)
            }
        }
    }

    pub fn raw_handle(&self) -> u64 {
        self.comm as u64
    }

    fn as_comm(&self, what: &'static str) -> NcclRes<ncclComm_t> {
        if self.comm == 0 {
            return Err(NcclError::invalid("communicator has been destroyed", what));
        }
        Ok(self.comm as ncclComm_t)
    }

    pub fn all_reduce(
        &self,
        sendbuff: u64,
        recvbuff: u64,
        count: usize,
        dtype: ncclDataType_t,
        op: ncclRedOp_t,
        stream: u64,
    ) -> NcclRes<()> {
        let a = api("ncclAllReduce")?;
        let c = self.as_comm("ncclAllReduce")?;
        check_nccl(
            a,
            unsafe {
                (a.ncclAllReduce)(
                    sendbuff as *const c_void,
                    recvbuff as *mut c_void,
                    count,
                    dtype,
                    op,
                    c,
                    stream as *mut c_void,
                )
            },
            "ncclAllReduce",
        )
    }

    pub fn reduce_scatter(
        &self,
        sendbuff: u64,
        recvbuff: u64,
        recvcount: usize,
        dtype: ncclDataType_t,
        op: ncclRedOp_t,
        stream: u64,
    ) -> NcclRes<()> {
        let a = api("ncclReduceScatter")?;
        let c = self.as_comm("ncclReduceScatter")?;
        check_nccl(
            a,
            unsafe {
                (a.ncclReduceScatter)(
                    sendbuff as *const c_void,
                    recvbuff as *mut c_void,
                    recvcount,
                    dtype,
                    op,
                    c,
                    stream as *mut c_void,
                )
            },
            "ncclReduceScatter",
        )
    }

    pub fn all_gather(
        &self,
        sendbuff: u64,
        recvbuff: u64,
        sendcount: usize,
        dtype: ncclDataType_t,
        stream: u64,
    ) -> NcclRes<()> {
        let a = api("ncclAllGather")?;
        let c = self.as_comm("ncclAllGather")?;
        check_nccl(
            a,
            unsafe {
                (a.ncclAllGather)(
                    sendbuff as *const c_void,
                    recvbuff as *mut c_void,
                    sendcount,
                    dtype,
                    c,
                    stream as *mut c_void,
                )
            },
            "ncclAllGather",
        )
    }

    pub fn broadcast(
        &self,
        sendbuff: u64,
        recvbuff: u64,
        count: usize,
        dtype: ncclDataType_t,
        root: i32,
        stream: u64,
    ) -> NcclRes<()> {
        let a = api("ncclBroadcast")?;
        let c = self.as_comm("ncclBroadcast")?;
        check_nccl(
            a,
            unsafe {
                (a.ncclBroadcast)(
                    sendbuff as *const c_void,
                    recvbuff as *mut c_void,
                    count,
                    dtype,
                    root as c_int,
                    c,
                    stream as *mut c_void,
                )
            },
            "ncclBroadcast",
        )
    }

    pub fn send(&self, sendbuff: u64, count: usize, dtype: ncclDataType_t, peer: i32, stream: u64) -> NcclRes<()> {
        let a = api("ncclSend")?;
        let c = self.as_comm("ncclSend")?;
        check_nccl(
            a,
            unsafe {
                (a.ncclSend)(
                    sendbuff as *const c_void,
                    count,
                    dtype,
                    peer as c_int,
                    c,
                    stream as *mut c_void,
                )
            },
            "ncclSend",
        )
    }

    pub fn recv(&self, recvbuff: u64, count: usize, dtype: ncclDataType_t, peer: i32, stream: u64) -> NcclRes<()> {
        let a = api("ncclRecv")?;
        let c = self.as_comm("ncclRecv")?;
        check_nccl(
            a,
            unsafe {
                (a.ncclRecv)(
                    recvbuff as *mut c_void,
                    count,
                    dtype,
                    peer as c_int,
                    c,
                    stream as *mut c_void,
                )
            },
            "ncclRecv",
        )
    }

    /// Explicitly destroy the communicator (idempotent; also called by `Drop`).
    pub fn destroy(&mut self) -> NcclRes<()> {
        let raw = std::mem::replace(&mut self.comm, 0);
        if raw == 0 {
            return Ok(());
        }
        let a = api("ncclCommDestroy")?;
        check_nccl(a, unsafe { (a.ncclCommDestroy)(raw as ncclComm_t) }, "ncclCommDestroy")
    }
}

impl Drop for NcclCommHandle {
    fn drop(&mut self) {
        let _ = self.destroy();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{align_of, size_of};

    #[test]
    fn nccl_abi_layout_and_constants() {
        assert_eq!(size_of::<ncclUniqueId>(), 128);
        assert_eq!(align_of::<ncclUniqueId>(), 1);
        assert_eq!(size_of::<ncclDataType_t>(), 4);
        assert_eq!(size_of::<ncclRedOp_t>(), 4);
        assert_eq!(size_of::<ncclResult_t>(), 4);

        assert_eq!(NCCL_INT8, 0);
        assert_eq!(NCCL_UINT8, 1);
        assert_eq!(NCCL_INT32, 2);
        assert_eq!(NCCL_UINT32, 3);
        assert_eq!(NCCL_INT64, 4);
        assert_eq!(NCCL_UINT64, 5);
        assert_eq!(NCCL_FLOAT16, 6);
        assert_eq!(NCCL_FLOAT32, 7);
        assert_eq!(NCCL_FLOAT64, 8);
        assert_eq!(NCCL_BFLOAT16, 9);
        assert_eq!(NCCL_FLOAT8E4M3, 10);
        assert_eq!(NCCL_FLOAT8E5M2, 11);

        assert_eq!(NCCL_SUM, 0);
        assert_eq!(NCCL_PROD, 1);
        assert_eq!(NCCL_MAX, 2);
        assert_eq!(NCCL_MIN, 3);
        assert_eq!(NCCL_AVG, 4);
    }

    #[test]
    fn nccl_parse_dtype_and_redop() {
        assert_eq!(parse_nccl_dtype("bfloat16").unwrap(), NCCL_BFLOAT16);
        assert_eq!(parse_nccl_dtype("bf16").unwrap(), NCCL_BFLOAT16);
        assert_eq!(parse_nccl_dtype("sleek.float32").unwrap(), NCCL_FLOAT32);
        assert_eq!(parse_nccl_dtype("torch.float16").unwrap(), NCCL_FLOAT16);
        assert_eq!(parse_nccl_dtype("float8_e4m3fn").unwrap(), NCCL_FLOAT8E4M3);
        assert_eq!(parse_nccl_dtype("float8_e5m2").unwrap(), NCCL_FLOAT8E5M2);
        assert!(parse_nccl_dtype("complex128").is_err());

        assert_eq!(parse_nccl_redop("sum").unwrap(), NCCL_SUM);
        assert_eq!(parse_nccl_redop("prod").unwrap(), NCCL_PROD);
        assert_eq!(parse_nccl_redop("max").unwrap(), NCCL_MAX);
        assert_eq!(parse_nccl_redop("min").unwrap(), NCCL_MIN);
        assert_eq!(parse_nccl_redop("avg").unwrap(), NCCL_AVG);
        assert!(parse_nccl_redop("xor").is_err());
    }

    #[test]
    fn nccl_init_validation_and_graceful_probe() {
        // Validation fails cleanly regardless of whether libnccl is installed.
        assert!(NcclCommHandle::init_all(&[]).is_err());
        assert!(NcclCommHandle::init_rank(0, &[0u8; 128], 0, 0).is_err());
        assert!(NcclCommHandle::init_rank(2, &[0u8; 16], 0, 0).is_err());
        assert!(NcclCommHandle::init_rank(2, &[0u8; 128], 2, 0).is_err());

        // Probing availability never panics; if available, version is positive.
        if nccl_available() {
            assert!(nccl_version().unwrap_or(0) > 0);
        } else {
            assert!(nccl_version().is_none());
        }
    }

    #[test]
    fn nccl_group_depth_blocks_deferred_comm_init() {
        // Simulate active ncclGroupStart without requiring libnccl.so.2.
        GROUP_DEPTH.with(|d| d.set(1));
        let err_rank = NcclCommHandle::init_rank(2, &[0u8; 128], 0, 0).unwrap_err();
        assert_eq!(err_rank.code, Some(4));
        assert!(err_rank.message.contains("ncclGroupStart"));
        let err_all = NcclCommHandle::init_all(&[0]).unwrap_err();
        assert_eq!(err_all.code, Some(4));
        assert!(err_all.message.contains("ncclGroupStart"));
        GROUP_DEPTH.with(|d| d.set(0));
    }

    #[test]
    fn nccl_from_raw_rejects_null_handle() {
        unsafe extern "C" fn stub_ver(_: *mut c_int) -> ncclResult_t {
            NCCL_SUCCESS
        }
        unsafe extern "C" fn stub_err(_: ncclResult_t) -> *const c_char {
            c"ok".as_ptr()
        }
        unsafe extern "C" fn stub_uid(_: *mut ncclUniqueId) -> ncclResult_t {
            NCCL_SUCCESS
        }
        unsafe extern "C" fn stub_init_rank(_: *mut ncclComm_t, _: c_int, _: ncclUniqueId, _: c_int) -> ncclResult_t {
            NCCL_SUCCESS
        }
        unsafe extern "C" fn stub_init_all(_: *mut ncclComm_t, _: c_int, _: *const c_int) -> ncclResult_t {
            NCCL_SUCCESS
        }
        unsafe extern "C" fn stub_destroy(_: ncclComm_t) -> ncclResult_t {
            NCCL_SUCCESS
        }
        unsafe extern "C" fn stub_q(_: ncclComm_t, _: *mut c_int) -> ncclResult_t {
            NCCL_SUCCESS
        }
        unsafe extern "C" fn stub_ar(
            _: *const c_void,
            _: *mut c_void,
            _: usize,
            _: ncclDataType_t,
            _: ncclRedOp_t,
            _: ncclComm_t,
            _: *mut c_void,
        ) -> ncclResult_t {
            NCCL_SUCCESS
        }
        unsafe extern "C" fn stub_ag(
            _: *const c_void,
            _: *mut c_void,
            _: usize,
            _: ncclDataType_t,
            _: ncclComm_t,
            _: *mut c_void,
        ) -> ncclResult_t {
            NCCL_SUCCESS
        }
        unsafe extern "C" fn stub_bcast(
            _: *const c_void,
            _: *mut c_void,
            _: usize,
            _: ncclDataType_t,
            _: c_int,
            _: ncclComm_t,
            _: *mut c_void,
        ) -> ncclResult_t {
            NCCL_SUCCESS
        }
        unsafe extern "C" fn stub_send(
            _: *const c_void,
            _: usize,
            _: ncclDataType_t,
            _: c_int,
            _: ncclComm_t,
            _: *mut c_void,
        ) -> ncclResult_t {
            NCCL_SUCCESS
        }
        unsafe extern "C" fn stub_recv(
            _: *mut c_void,
            _: usize,
            _: ncclDataType_t,
            _: c_int,
            _: ncclComm_t,
            _: *mut c_void,
        ) -> ncclResult_t {
            NCCL_SUCCESS
        }
        unsafe extern "C" fn stub_grp() -> ncclResult_t {
            NCCL_SUCCESS
        }

        let fake_api = NcclApi {
            ncclGetVersion: stub_ver,
            ncclGetErrorString: stub_err,
            ncclGetUniqueId: stub_uid,
            ncclCommInitRank: stub_init_rank,
            ncclCommInitAll: stub_init_all,
            ncclCommDestroy: stub_destroy,
            ncclCommCount: stub_q,
            ncclCommUserRank: stub_q,
            ncclCommCuDevice: None,
            ncclAllReduce: stub_ar,
            ncclReduceScatter: stub_ar,
            ncclAllGather: stub_ag,
            ncclBroadcast: stub_bcast,
            ncclSend: stub_send,
            ncclRecv: stub_recv,
            ncclGroupStart: stub_grp,
            ncclGroupEnd: stub_grp,
        };
        let err = NcclCommHandle::from_raw(&fake_api, std::ptr::null_mut(), 0).unwrap_err();
        assert_eq!(err.code, Some(4));
        assert!(err.message.contains("null"));
    }
}
