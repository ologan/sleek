// SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//! Pure-Rust loader and launcher for Sleek exported `.so` + `.h` + `.manifest.json` kernel objects.

use std::collections::BTreeMap;
use std::ffi::{CStr, CString, c_void};
use std::path::Path;

use crate::cuda::{CUstream, CudaContext};
use crate::header::{FieldType, ParsedHeader, StructField, parse_header};
use crate::manifest::{Manifest, TensorDesc};

type InitFn = unsafe extern "C" fn(*mut *mut c_void);
type LoadFn = unsafe extern "C" fn(*mut *mut c_void);
type EntryFn = unsafe extern "C" fn(*mut *mut c_void, i32);

#[repr(C)]
struct InitArgs {
    library: *mut *mut *mut c_void,
    ret: *mut i32,
}

#[repr(C)]
struct LoadArgs {
    library: *mut *mut *mut c_void,
    device_id: *mut i32,
    ret: *mut i32,
}

/// Packs a C tensor descriptor struct matching the exact C ABI layout in `<name>.h`.
fn pack_tensor_struct(fields: &[StructField], t: &TensorDesc, lead: usize) -> Vec<u8> {
    let mut buf = Vec::with_capacity(64);
    let align_to = |buf: &mut Vec<u8>, a: usize| {
        let rem = buf.len() % a;
        if rem != 0 {
            buf.resize(buf.len() + (a - rem), 0);
        }
    };
    let mut shp = t.shape.clone();
    while shp.len() < 3 {
        shp.push(1);
    }
    let mut st = t.strides.clone();
    if st.len() == 2 {
        st.push(t.shape[0] * t.shape[1]);
    }
    let dyn_strides: Vec<i64> = st
        .iter()
        .enumerate()
        .filter_map(|(i, &v)| if i != lead { Some(v) } else { None })
        .collect();

    for f in fields {
        match f.ty {
            FieldType::VoidPtr => {
                align_to(&mut buf, 8);
                buf.extend_from_slice(&t.data_ptr.to_ne_bytes());
            }
            FieldType::Int32 => {
                align_to(&mut buf, 4);
                let cnt = f.count.max(1);
                for i in 0..cnt {
                    let v = if f.name == "dynamic_shapes" {
                        shp.get(i).copied().unwrap_or(1) as i32
                    } else {
                        0
                    };
                    buf.extend_from_slice(&v.to_ne_bytes());
                }
            }
            FieldType::Int64 => {
                align_to(&mut buf, 8);
                let cnt = f.count.max(1);
                for i in 0..cnt {
                    let v = if f.name == "dynamic_strides" {
                        dyn_strides.get(i).copied().unwrap_or(0)
                    } else {
                        0
                    };
                    buf.extend_from_slice(&v.to_ne_bytes());
                }
            }
        }
    }
    align_to(&mut buf, 8);
    buf
}

fn dlopen_path(path: &Path, flags: libc::c_int) -> Result<*mut c_void, String> {
    let cpath =
        CString::new(path.to_string_lossy().as_bytes()).map_err(|_| format!("NUL byte in path {}", path.display()))?;
    let h = unsafe { libc::dlopen(cpath.as_ptr(), flags) };
    if h.is_null() {
        let e = unsafe { libc::dlerror() };
        let why = if e.is_null() {
            "unknown".to_string()
        } else {
            unsafe { CStr::from_ptr(e) }.to_string_lossy().into_owned()
        };
        return Err(format!("dlopen({}) failed: {why}", path.display()));
    }
    Ok(h)
}

unsafe fn dlsym_fn<T>(handle: *mut c_void, name: &str) -> Result<T, String> {
    let cname = CString::new(name).map_err(|_| format!("NUL in symbol {name}"))?;
    let p = unsafe { libc::dlsym(handle, cname.as_ptr()) };
    if p.is_null() {
        return Err(format!("dlsym({name}) returned null"));
    }
    Ok(unsafe { std::mem::transmute_copy(&p) })
}

pub struct HostKernel {
    pub manifest: Manifest,
    pub header: ParsedHeader,
    entry: EntryFn,
    _lib_handle: *mut c_void,
    _runtime_handles: Vec<*mut c_void>,
    // Keep the CUDA library handle alive on the heap
    _cuda_lib: Box<*mut c_void>,
}

impl HostKernel {
    pub fn load(
        ctx: &CudaContext,
        so_path: &Path,
        header_path: &Path,
        manifest_path: &Path,
        runtime_libs: &[&Path],
    ) -> Result<Self, String> {
        let header_text = std::fs::read_to_string(header_path)
            .map_err(|e| format!("reading header {}: {e}", header_path.display()))?;
        let header = parse_header(&header_text)?;
        let manifest_text = std::fs::read_to_string(manifest_path)
            .map_err(|e| format!("reading manifest {}: {e}", manifest_path.display()))?;
        let manifest = Manifest::from_json_str(&manifest_text).map_err(|e| e.to_string())?;

        // Load runtime libraries with RTLD_GLOBAL so the kernel .so resolves `cudaLibraryLoad*` symbols
        let mut runtime_handles = Vec::new();
        for rt in runtime_libs {
            runtime_handles.push(dlopen_path(rt, libc::RTLD_NOW | libc::RTLD_GLOBAL)?);
        }

        let lib_handle = dlopen_path(so_path, libc::RTLD_NOW | libc::RTLD_LOCAL)?;
        let init_fn: InitFn = unsafe { dlsym_fn(lib_handle, &header.init_symbol)? };
        let load_fn: LoadFn = unsafe { dlsym_fn(lib_handle, &header.load_symbol)? };
        let entry: EntryFn = unsafe { dlsym_fn(lib_handle, &header.entry_symbol)? };

        let mut cuda_lib: Box<*mut c_void> = Box::new(std::ptr::null_mut());
        let mut lib_ptr: *mut c_void = *cuda_lib;
        let mut lib_ptr_ptr: *mut *mut c_void = &mut lib_ptr;
        let mut ret: i32 = 0;

        let mut init_args = InitArgs {
            library: &mut lib_ptr_ptr,
            ret: &mut ret,
        };
        unsafe { init_fn((&mut init_args as *mut InitArgs).cast()) };
        if ret != 0 {
            return Err(format!("{}: _cuda_init returned cudaError {ret}", manifest.program));
        }
        *cuda_lib = lib_ptr;

        for dev in 0..ctx.device_count.max(1) {
            let mut dev_id = dev;
            let mut load_args = LoadArgs {
                library: &mut lib_ptr_ptr,
                device_id: &mut dev_id,
                ret: &mut ret,
            };
            unsafe { load_fn((&mut load_args as *mut LoadArgs).cast()) };
            if ret != 0 {
                return Err(format!(
                    "{}: _cuda_load_to_device({dev}) returned cudaError {ret}",
                    manifest.program
                ));
            }
        }

        Ok(HostKernel {
            manifest,
            header,
            entry,
            _lib_handle: lib_handle,
            _runtime_handles: runtime_handles,
            _cuda_lib: cuda_lib,
        })
    }

    pub fn launch(
        &self,
        ctx: &CudaContext,
        stream: CUstream,
        tensors: &BTreeMap<String, TensorDesc>,
    ) -> Result<(), String> {
        let (_dims, leads) = self.manifest.check_arguments(tensors).map_err(|e| e.to_string())?;
        let lead_map: BTreeMap<String, usize> = leads.into_iter().collect();

        let n_data = self.manifest.arguments.len();
        let hparams = &self.header.params[..n_data];
        let mut packed_structs: Vec<Vec<u8>> = Vec::with_capacity(n_data);
        for p in hparams {
            let fields = self
                .header
                .structs
                .get(&p.ty)
                .ok_or_else(|| format!("header missing struct {}", p.ty))?;
            let t = tensors
                .get(&p.name)
                .ok_or_else(|| format!("missing tensor {}", p.name))?;
            let lead = lead_map[&p.name];
            packed_structs.push(pack_tensor_struct(fields, t, lead));
        }

        let mut extra_vals: Vec<i32> = Vec::new();
        if self.manifest.has_max_active_clusters {
            extra_vals.push(ctx.sm_count);
        }
        if self.manifest.has_raster_m {
            extra_vals.push(0); // N-major default raster
        }
        let mut stream_val: CUstream = stream;
        let mut ret_val: i32 = 0;

        let mut arg_ptrs: Vec<*mut c_void> = Vec::with_capacity(n_data + extra_vals.len() + 2);
        for buf in &mut packed_structs {
            arg_ptrs.push(buf.as_mut_ptr().cast());
        }
        for v in &mut extra_vals {
            arg_ptrs.push((v as *mut i32).cast());
        }
        arg_ptrs.push((&mut stream_val as *mut CUstream).cast());
        arg_ptrs.push((&mut ret_val as *mut i32).cast());

        unsafe { (self.entry)(arg_ptrs.as_mut_ptr(), arg_ptrs.len() as i32) };
        if ret_val != 0 {
            return Err(format!(
                "{}: launch returned error code {ret_val}",
                self.manifest.program
            ));
        }
        Ok(())
    }
}
