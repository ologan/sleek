// SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//! Tier 1 direct PTX/cubin `CUmodule`/`CUfunction` loader and launcher (`NativeKernel`).

use super::encode_arg_specs;
use crate::driver;
use crate::streams::{self, Stream};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyList};
use std::ffi::CString;

/// Direct PTX or cubin kernel loaded via `cuModuleLoadData` + `cuModuleGetFunction` (Tier 1 native path).
#[pyclass(frozen, module = "sleek._native")]
pub struct NativeKernel {
    module: u64,
    #[pyo3(get)]
    pub func: u64,
    #[pyo3(get)]
    pub name: String,
    layout: Vec<(usize, usize)>,
}

#[pymethods]
impl NativeKernel {
    /// Load a PTX text (bytes/str) or cubin binary and resolve entry function `name`.
    #[new]
    #[pyo3(signature = (image, name))]
    fn new(image: &Bound<'_, PyAny>, name: String) -> PyResult<Self> {
        let mut raw: Vec<u8> = if let Ok(s) = image.extract::<String>() {
            s.into_bytes()
        } else if let Ok(b) = image.cast::<PyBytes>() {
            b.as_bytes().to_vec()
        } else {
            return Err(PyValueError::new_err(
                "NativeKernel image must be bytes or str (PTX/cubin)",
            ));
        };
        // PTX images must be NUL-terminated for cuModuleLoadData; cubins start with 0x7f ELF.
        let is_elf = raw.len() >= 4 && &raw[0..4] == b"\x7fELF";
        if !is_elf && raw.last().copied() != Some(0) {
            raw.push(0);
        }
        let cname =
            CString::new(name.as_str()).map_err(|_| PyValueError::new_err("kernel name must not contain NUL bytes"))?;
        let module = driver::module_load_data(&raw).map_err(crate::err)?;
        let func = match driver::module_get_function(module, &cname) {
            Ok(f) => f,
            Err(e) => {
                let _ = driver::module_unload(module);
                return Err(crate::err(e));
            }
        };
        let layout = driver::func_param_layout(func).unwrap_or_default();
        Ok(NativeKernel {
            module,
            func,
            name,
            layout,
        })
    }

    /// Parameter layout `[(offset, size), ...]` returned by `cuFuncGetParamInfo`.
    fn param_layout(&self) -> Vec<(usize, usize)> {
        self.layout.clone()
    }

    /// Launch kernel with typed `arg_specs = [(kind, value), ...]` (`u64`, `i64`, `i32`, `u32`, `f32`, `f64`, `bytes`).
    #[pyo3(signature = (grid, block, arg_specs, smem = 0, stream = None, pdl = false, cluster = None))]
    #[allow(clippy::too_many_arguments)]
    fn launch(
        &self,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        arg_specs: &Bound<'_, PyList>,
        smem: u32,
        stream: Option<&Stream>,
        pdl: bool,
        cluster: Option<(u32, u32, u32)>,
    ) -> PyResult<()> {
        let params = encode_arg_specs(arg_specs)?;
        let s = stream.map(|st| st.handle).unwrap_or_else(streams::current_handle);
        driver::launch_kernel_bytes(
            self.func,
            [grid.0, grid.1, grid.2],
            [block.0, block.1, block.2],
            smem,
            s,
            &params,
            pdl,
            cluster.map(|(cx, cy, cz)| [cx, cy, cz]),
        )
        .map_err(crate::err)
    }

    fn __repr__(&self) -> String {
        format!(
            "NativeKernel({:?}, func={:#x}, params={})",
            self.name,
            self.func,
            self.layout.len()
        )
    }
}

impl Drop for NativeKernel {
    fn drop(&mut self) {
        let module = self.module;
        if module != 0 {
            crate::memory::run_or_defer(move || {
                let _ = driver::module_unload(module);
            });
        }
    }
}
