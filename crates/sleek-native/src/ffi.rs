// SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//! DLPack, the second FFI module (with `driver.rs`): the C structures of DLPack 1.x, capsules in both
//! directions, and the DLPack C exchange table (`__dlpack_c_exchange_api__`) that TVM-FFI reads from a tensor
//! class to convert its tensors at the C level and to find the current stream.
//!
//! Struct layouts follow `dlpack.h` (DLPack 1.3, Apache-2.0). No panic crosses into C: every `extern "C"`
//! function catches unwinding and reports errors as DLPack says (a Python exception and -1, or `SetError`).
//!
//! Thread safety: the exchange table is immutable and static. Its functions are called with the GIL held
//! (TVM-FFI calls them from a Python call), except the allocator and `current_work_stream`, which do not
//! need it.

use crate::memory::{AllocError, Storage};
use crate::streams;
use pyo3::exceptions::{PyBufferError, PyValueError};
use pyo3::prelude::*;
use std::ffi::{c_char, c_int, c_void};
use std::sync::OnceLock;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct DLDevice {
    pub device_type: i32,
    pub device_id: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct DLDataType {
    pub code: u8,
    pub bits: u8,
    pub lanes: u16,
}

#[repr(C)]
pub struct DLTensor {
    pub data: *mut c_void,
    pub device: DLDevice,
    pub ndim: i32,
    pub dtype: DLDataType,
    pub shape: *mut i64,
    pub strides: *mut i64,
    pub byte_offset: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct DLPackVersion {
    pub major: u32,
    pub minor: u32,
}

#[repr(C)]
pub struct DLManagedTensor {
    pub dl_tensor: DLTensor,
    pub manager_ctx: *mut c_void,
    pub deleter: Option<unsafe extern "C" fn(*mut DLManagedTensor)>,
}

#[repr(C)]
pub struct DLManagedTensorVersioned {
    pub version: DLPackVersion,
    pub manager_ctx: *mut c_void,
    pub deleter: Option<unsafe extern "C" fn(*mut DLManagedTensorVersioned)>,
    pub flags: u64,
    pub dl_tensor: DLTensor,
}

pub const VERSION: DLPackVersion = DLPackVersion { major: 1, minor: 3 };
pub const KDL_CUDA: i32 = 2;
pub const DLPACK_FLAG_BITMASK_READ_ONLY: u64 = 1 << 0;
#[allow(dead_code)]
pub const DLPACK_FLAG_BITMASK_IS_COPIED: u64 = 1 << 1;

/// A view's DLPack description, cached on the Python tensor (`Tensor._dl`). The shape and stride arrays
/// live as long as this object, which is what `dltensor_from_py_object_no_sync` hands out.
#[pyclass(frozen, module = "sleek._native")]
pub struct DLMeta {
    #[pyo3(get)]
    pub data: u64,
    pub shape: Vec<i64>,
    pub strides: Vec<i64>,
    pub dtype: (u8, u8, u16),
    pub device_type: i32,
}

#[pymethods]
impl DLMeta {
    #[new]
    fn new(data: u64, shape: Vec<i64>, strides: Vec<i64>, dtype: (u8, u8, u16), device_type: i32) -> PyResult<Self> {
        if shape.len() != strides.len() {
            return Err(PyValueError::new_err("shape and strides differ in length"));
        }
        Ok(DLMeta {
            data,
            shape,
            strides,
            dtype,
            device_type,
        })
    }
}

impl DLMeta {
    fn fill(&self, out: &mut DLTensor) {
        out.data = self.data as *mut c_void;
        out.device = DLDevice {
            device_type: self.device_type,
            device_id: 0,
        };
        out.ndim = self.shape.len() as i32;
        out.dtype = DLDataType {
            code: self.dtype.0,
            bits: self.dtype.1,
            lanes: self.dtype.2,
        };
        out.shape = self.shape.as_ptr() as *mut i64;
        out.strides = self.strides.as_ptr() as *mut i64;
        out.byte_offset = 0;
    }
}

// ------------------------------------------------------------------------------------------- export

/// What an exported DLPack tensor owns: a reference to the Python object that keeps the memory alive, and
/// the shape/stride arrays the DLTensor points to.
struct ExportCtx {
    _keep: Py<PyAny>,
    _shape: Vec<i64>,
    _strides: Vec<i64>,
}

/// Drop what holds a Python reference from a DLPack deleter. A consumer may call the deleter with the GIL
/// released, even from inside a Python deallocation that PyO3 entered (torch destroys a tensor's storage with the
/// GIL released), so PyO3's own bookkeeping cannot tell: take the GIL for real (`PyGILState_Ensure` is
/// re-entrant) around the decref. A Sleek -> torch -> Sleek round trip released last crashed here before.
fn drop_with_gil<T>(v: T) {
    // SAFETY: plain CPython GIL-state calls; after finalisation the reference is leaked rather than decref'd.
    unsafe {
        if pyo3::ffi::Py_IsInitialized() == 0 {
            std::mem::forget(v);
            return;
        }
        let st = pyo3::ffi::PyGILState_Ensure();
        drop(v);
        pyo3::ffi::PyGILState_Release(st);
    }
}

unsafe extern "C" fn delete_versioned(mt: *mut DLManagedTensorVersioned) {
    let _ = std::panic::catch_unwind(|| {
        // SAFETY: `mt` and its context were made by `Box::into_raw` in `export_*`/`alloc` and are freed once.
        unsafe {
            let b = Box::from_raw(mt);
            drop_with_gil(Box::from_raw(b.manager_ctx as *mut ExportCtx));
        }
    });
}

unsafe extern "C" fn delete_legacy(mt: *mut DLManagedTensor) {
    let _ = std::panic::catch_unwind(|| unsafe {
        let b = Box::from_raw(mt);
        drop_with_gil(Box::from_raw(b.manager_ctx as *mut ExportCtx));
    });
}

unsafe extern "C" fn capsule_destructor_versioned(cap: *mut pyo3::ffi::PyObject) {
    unsafe {
        let p = pyo3::ffi::PyCapsule_GetPointer(cap, c"dltensor_versioned".as_ptr()) as *mut DLManagedTensorVersioned;
        if p.is_null() {
            pyo3::ffi::PyErr_Clear(); // consumed: renamed to used_dltensor_versioned
            return;
        }
        if let Some(d) = (*p).deleter {
            d(p)
        }
    }
}

unsafe extern "C" fn capsule_destructor_legacy(cap: *mut pyo3::ffi::PyObject) {
    unsafe {
        let p = pyo3::ffi::PyCapsule_GetPointer(cap, c"dltensor".as_ptr()) as *mut DLManagedTensor;
        if p.is_null() {
            pyo3::ffi::PyErr_Clear();
            return;
        }
        if let Some(d) = (*p).deleter {
            d(p)
        }
    }
}

fn managed_versioned(keep: Py<PyAny>, meta: &DLMeta, flags: u64) -> *mut DLManagedTensorVersioned {
    let ctx = Box::new(ExportCtx {
        _keep: keep,
        _shape: meta.shape.clone(),
        _strides: meta.strides.clone(),
    });
    let mut t = DLTensor {
        data: std::ptr::null_mut(),
        device: DLDevice {
            device_type: 0,
            device_id: 0,
        },
        ndim: 0,
        dtype: DLDataType {
            code: 0,
            bits: 0,
            lanes: 0,
        },
        shape: std::ptr::null_mut(),
        strides: std::ptr::null_mut(),
        byte_offset: 0,
    };
    meta.fill(&mut t);
    t.shape = ctx._shape.as_ptr() as *mut i64;
    t.strides = ctx._strides.as_ptr() as *mut i64;
    Box::into_raw(Box::new(DLManagedTensorVersioned {
        version: VERSION,
        manager_ctx: Box::into_raw(ctx) as *mut c_void,
        deleter: Some(delete_versioned),
        flags,
        dl_tensor: t,
    }))
}

/// A DLPack capsule for a view: versioned (`dltensor_versioned`, DLPack >= 1.0) or legacy (`dltensor`).
#[pyfunction]
#[pyo3(signature = (keep, meta, versioned, flags=0))]
pub fn export_capsule<'py>(
    py: Python<'py>,
    keep: Py<PyAny>,
    meta: &DLMeta,
    versioned: bool,
    flags: u64,
) -> PyResult<Bound<'py, PyAny>> {
    // SAFETY: the capsule takes ownership of the managed tensor; its destructor runs the deleter unless a
    // consumer renamed the capsule (then the consumer calls the deleter).
    unsafe {
        let cap = if versioned {
            let mt = managed_versioned(keep, meta, flags);
            pyo3::ffi::PyCapsule_New(
                mt as *mut c_void,
                c"dltensor_versioned".as_ptr(),
                Some(capsule_destructor_versioned),
            )
        } else {
            let ctx = Box::new(ExportCtx {
                _keep: keep,
                _shape: meta.shape.clone(),
                _strides: meta.strides.clone(),
            });
            let mut t = DLTensor {
                data: std::ptr::null_mut(),
                device: DLDevice {
                    device_type: 0,
                    device_id: 0,
                },
                ndim: 0,
                dtype: DLDataType {
                    code: 0,
                    bits: 0,
                    lanes: 0,
                },
                shape: std::ptr::null_mut(),
                strides: std::ptr::null_mut(),
                byte_offset: 0,
            };
            meta.fill(&mut t);
            t.shape = ctx._shape.as_ptr() as *mut i64;
            t.strides = ctx._strides.as_ptr() as *mut i64;
            let mt = Box::into_raw(Box::new(DLManagedTensor {
                dl_tensor: t,
                manager_ctx: Box::into_raw(ctx) as *mut c_void,
                deleter: Some(delete_legacy),
            }));
            pyo3::ffi::PyCapsule_New(mt as *mut c_void, c"dltensor".as_ptr(), Some(capsule_destructor_legacy))
        };
        Bound::from_owned_ptr_or_err(py, cap)
    }
}

// ------------------------------------------------------------------------------------------- import

/// Keeps a producer's managed tensor alive; runs its deleter when the last Sleek view goes.
enum Producer {
    Versioned(*mut DLManagedTensorVersioned),
    Legacy(*mut DLManagedTensor),
}
// SAFETY: DLPack deleters may be called from any thread; the pointers are not dereferenced otherwise.
unsafe impl Send for Producer {}
unsafe impl Sync for Producer {}
impl Drop for Producer {
    fn drop(&mut self) {
        unsafe {
            match *self {
                Producer::Versioned(p) => {
                    if let Some(d) = (*p).deleter {
                        d(p)
                    }
                }
                Producer::Legacy(p) => {
                    if let Some(d) = (*p).deleter {
                        d(p)
                    }
                }
            }
        }
    }
}

pub type Imported = (Storage, u64, Vec<i64>, Vec<i64>, (u8, u8, u16), i32, i32, bool);

/// Consume a DLPack capsule: (storage, data pointer, shape, strides, dtype, device type, device id, read-only).
#[pyfunction]
pub fn import_capsule(cap: &Bound<'_, PyAny>) -> PyResult<Imported> {
    let raw = cap.as_ptr();
    // SAFETY: capsule accessors on a Python object; names follow the DLPack protocol.
    unsafe {
        let (t, producer, ro): (*const DLTensor, Producer, bool) =
            if pyo3::ffi::PyCapsule_IsValid(raw, c"dltensor_versioned".as_ptr()) == 1 {
                let p = pyo3::ffi::PyCapsule_GetPointer(raw, c"dltensor_versioned".as_ptr())
                    as *mut DLManagedTensorVersioned;
                if (*p).version.major != 1 {
                    return Err(PyBufferError::new_err(format!(
                        "DLPack major version {}",
                        (*p).version.major
                    )));
                }
                pyo3::ffi::PyCapsule_SetName(raw, c"used_dltensor_versioned".as_ptr());
                (&(*p).dl_tensor, Producer::Versioned(p), (*p).flags & 1 != 0)
            } else if pyo3::ffi::PyCapsule_IsValid(raw, c"dltensor".as_ptr()) == 1 {
                let p = pyo3::ffi::PyCapsule_GetPointer(raw, c"dltensor".as_ptr()) as *mut DLManagedTensor;
                pyo3::ffi::PyCapsule_SetName(raw, c"used_dltensor".as_ptr());
                (&(*p).dl_tensor, Producer::Legacy(p), false)
            } else {
                return Err(PyValueError::new_err("not an unconsumed DLPack capsule"));
            };
        let t = &*t;
        let nd = t.ndim as usize;
        let shape: Vec<i64> = (0..nd).map(|i| *t.shape.add(i)).collect();
        let strides: Vec<i64> = if t.strides.is_null() {
            let mut s = vec![1i64; nd];
            for i in (0..nd.saturating_sub(1)).rev() {
                s[i] = s[i + 1] * shape[i + 1];
            }
            s
        } else {
            (0..nd).map(|i| *t.strides.add(i)).collect()
        };
        if strides.iter().any(|&s| s < 0) {
            return Err(PyValueError::new_err("negative strides are not supported"));
        }
        let elem_bits = t.dtype.bits as u64 * t.dtype.lanes as u64;
        let span: u64 = if shape.contains(&0) {
            0
        } else {
            1 + shape
                .iter()
                .zip(&strides)
                .map(|(d, s)| ((d - 1) * s) as u64)
                .sum::<u64>()
        };
        let nbytes = (span * elem_bits).div_ceil(8) as usize;
        let data = t.data as u64 + t.byte_offset;
        let dt = (t.dtype.code, t.dtype.bits, t.dtype.lanes);
        let (dev, id) = (t.device.device_type, t.device.device_id);
        Ok((
            Storage::foreign(data, nbytes, Box::new(producer)),
            data,
            shape,
            strides,
            dt,
            dev,
            id,
            ro,
        ))
    }
}

// ------------------------------------------------------------------------------------------- exchange table

#[repr(C)]
pub struct ApiHeader {
    version: DLPackVersion,
    prev_api: *mut ApiHeader,
}

type SetError = unsafe extern "C" fn(*mut c_void, *const c_char, *const c_char);

#[repr(C)]
pub struct ExchangeApi {
    header: ApiHeader,
    managed_tensor_allocator:
        unsafe extern "C" fn(*mut DLTensor, *mut *mut DLManagedTensorVersioned, *mut c_void, Option<SetError>) -> c_int,
    managed_tensor_from_py_object_no_sync:
        unsafe extern "C" fn(*mut c_void, *mut *mut DLManagedTensorVersioned) -> c_int,
    managed_tensor_to_py_object_no_sync: unsafe extern "C" fn(*mut DLManagedTensorVersioned, *mut *mut c_void) -> c_int,
    dltensor_from_py_object_no_sync: unsafe extern "C" fn(*mut c_void, *mut DLTensor) -> c_int,
    current_work_stream: unsafe extern "C" fn(i32, i32, *mut *mut c_void) -> c_int,
}
// SAFETY: immutable after construction; the only pointer is a null `prev_api`.
unsafe impl Sync for ExchangeApi {}

static API: ExchangeApi = ExchangeApi {
    header: ApiHeader {
        version: VERSION,
        prev_api: std::ptr::null_mut(),
    },
    managed_tensor_allocator: api_alloc,
    managed_tensor_from_py_object_no_sync: api_managed_from_py,
    managed_tensor_to_py_object_no_sync: api_to_py,
    dltensor_from_py_object_no_sync: api_dltensor_from_py,
    current_work_stream: api_current_stream,
};

/// The Python function that makes a Sleek tensor from a DLPack capsule (set by `sleek` at import).
static FACTORY: OnceLock<Py<PyAny>> = OnceLock::new();

#[pyfunction]
pub fn set_tensor_factory(f: Py<PyAny>) {
    let _ = FACTORY.set(f);
}

/// The cached `_dl` of a Sleek tensor, made by its `_make_dl()` on first use.
fn meta_of<'py>(obj: &Bound<'py, PyAny>) -> PyResult<Bound<'py, DLMeta>> {
    let dl = obj.getattr(pyo3::intern!(obj.py(), "_dl"))?;
    let dl = if dl.is_none() {
        obj.call_method0(pyo3::intern!(obj.py(), "_make_dl"))?
    } else {
        dl
    };
    Ok(dl.cast_into::<DLMeta>()?)
}

unsafe extern "C" fn api_dltensor_from_py(obj: *mut c_void, out: *mut DLTensor) -> c_int {
    std::panic::catch_unwind(|| {
        // SAFETY: the caller holds the GIL and passes a live object of Sleek's tensor class.
        let py = unsafe { Python::assume_attached() };
        let obj = unsafe { Bound::from_borrowed_ptr(py, obj as *mut pyo3::ffi::PyObject) };
        match meta_of(&obj) {
            Ok(m) => {
                m.get().fill(unsafe { &mut *out });
                streams::capture_note(&obj);
                0
            }
            Err(e) => {
                e.restore(py);
                -1
            }
        }
    })
    .unwrap_or(-1)
}

unsafe extern "C" fn api_managed_from_py(obj: *mut c_void, out: *mut *mut DLManagedTensorVersioned) -> c_int {
    std::panic::catch_unwind(|| {
        let py = unsafe { Python::assume_attached() };
        let obj = unsafe { Bound::from_borrowed_ptr(py, obj as *mut pyo3::ffi::PyObject) };
        match meta_of(&obj) {
            Ok(m) => {
                let ro = obj
                    .getattr(pyo3::intern!(py, "_ro"))
                    .and_then(|v| v.extract::<bool>())
                    .unwrap_or(false);
                let flags = if ro { DLPACK_FLAG_BITMASK_READ_ONLY } else { 0 };
                unsafe { *out = managed_versioned(obj.clone().unbind(), m.get(), flags) };
                streams::capture_note(&obj);
                0
            }
            Err(e) => {
                e.restore(py);
                -1
            }
        }
    })
    .unwrap_or(-1)
}

unsafe extern "C" fn api_to_py(t: *mut DLManagedTensorVersioned, out: *mut *mut c_void) -> c_int {
    std::panic::catch_unwind(|| {
        let py = unsafe { Python::assume_attached() };
        let r = (|| -> PyResult<Py<PyAny>> {
            let f = FACTORY
                .get()
                .ok_or_else(|| PyValueError::new_err("sleek tensor factory not set"))?;
            // SAFETY: the capsule takes the managed tensor; the factory consumes it (renaming the capsule).
            let cap = unsafe {
                Bound::from_owned_ptr_or_err(
                    py,
                    pyo3::ffi::PyCapsule_New(
                        t as *mut c_void,
                        c"dltensor_versioned".as_ptr(),
                        Some(capsule_destructor_versioned),
                    ),
                )?
            };
            f.call1(py, (cap,))
        })();
        match r {
            Ok(o) => {
                unsafe { *out = o.into_ptr() as *mut c_void };
                0
            }
            Err(e) => {
                e.restore(py);
                -1
            }
        }
    })
    .unwrap_or(-1)
}

struct AllocCtx {
    _storage: Storage,
    shape: Vec<i64>,
    strides: Vec<i64>,
}

unsafe extern "C" fn delete_alloc(mt: *mut DLManagedTensorVersioned) {
    let _ = std::panic::catch_unwind(|| unsafe {
        let b = Box::from_raw(mt);
        drop(Box::from_raw(b.manager_ctx as *mut AllocCtx));
    });
}

unsafe extern "C" fn api_alloc(
    proto: *mut DLTensor,
    out: *mut *mut DLManagedTensorVersioned,
    ectx: *mut c_void,
    set_error: Option<SetError>,
) -> c_int {
    let fail = |msg: &str| {
        if let Some(f) = set_error {
            let m = std::ffi::CString::new(msg).unwrap_or_default();
            unsafe { f(ectx, c"RuntimeError".as_ptr(), m.as_ptr()) };
        }
        -1
    };
    std::panic::catch_unwind(|| unsafe {
        let p = &*proto;
        if p.device.device_type != KDL_CUDA {
            return fail("sleek allocates CUDA tensors only");
        }
        let nd = p.ndim as usize;
        let shape: Vec<i64> = (0..nd).map(|i| *p.shape.add(i)).collect();
        let mut strides = vec![1i64; nd];
        for i in (0..nd.saturating_sub(1)).rev() {
            strides[i] = strides[i + 1] * shape[i + 1];
        }
        let n: i64 = shape.iter().product();
        let bytes = ((n as u64) * p.dtype.bits as u64 * p.dtype.lanes as u64).div_ceil(8) as usize;
        let (stream, owner) = streams::current();
        let st = match Storage::device(bytes, stream, owner) {
            Ok(s) => s,
            Err(AllocError::Capture) => return fail("allocation during graph capture"),
            Err(AllocError::Cuda(e)) => return fail(&e.to_string()),
        };
        let ctx = Box::new(AllocCtx {
            shape,
            strides,
            _storage: st,
        });
        let t = DLTensor {
            data: ctx._storage.ptr as *mut c_void,
            device: DLDevice {
                device_type: KDL_CUDA,
                device_id: 0,
            },
            ndim: p.ndim,
            dtype: p.dtype,
            shape: ctx.shape.as_ptr() as *mut i64,
            strides: ctx.strides.as_ptr() as *mut i64,
            byte_offset: 0,
        };
        *out = Box::into_raw(Box::new(DLManagedTensorVersioned {
            version: VERSION,
            manager_ctx: Box::into_raw(ctx) as *mut c_void,
            deleter: Some(delete_alloc),
            flags: 0,
            dl_tensor: t,
        }));
        0
    })
    .unwrap_or_else(|p| {
        // a panic is a failure with its message, as every other failure here (it returned -1 with none)
        let why = p
            .downcast_ref::<&str>()
            .map(|s| s.to_string())
            .or_else(|| p.downcast_ref::<String>().cloned());
        fail(&format!(
            "sleek's DLPack allocator panicked: {}",
            why.as_deref().unwrap_or("(no message)")
        ))
    })
}

unsafe extern "C" fn api_current_stream(device_type: i32, _id: i32, out: *mut *mut c_void) -> c_int {
    unsafe {
        *out = if device_type == KDL_CUDA {
            streams::current_handle() as *mut c_void
        } else {
            std::ptr::null_mut()
        };
    }
    0
}

/// The `__dlpack_c_exchange_api__` capsule for Sleek's tensor class.
#[pyfunction]
pub fn exchange_api_capsule(py: Python<'_>) -> PyResult<Bound<'_, PyAny>> {
    // SAFETY: the table is a static that lives for the whole process; the capsule has no destructor.
    unsafe {
        let cap = pyo3::ffi::PyCapsule_New(
            &API as *const ExchangeApi as *mut c_void,
            c"dlpack_exchange_api".as_ptr(),
            None,
        );
        Bound::from_owned_ptr_or_err(py, cap)
    }
}
