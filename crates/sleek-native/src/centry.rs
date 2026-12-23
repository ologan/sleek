// SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//! Prepared calls of C entry points of the form `void f(void **args, int32_t num_args)` (the entry point of
//! an object the DSL exported with `export_to_c`, which `sleek.hosted` launches). The caller builds the argument array once
//! (pointers to the argument structs and scalars, then to a stream slot and a result slot) and keeps that memory alive for
//! as long as this object lives; each call writes the current stream into the stream slot, zeroes the tap targets (one
//! float32 each) on that stream, calls the function and returns the int32 the result slot holds (0: launched).
//!
//! `CEntryBatch` executes an ordered sequence of `CEntry` objects in one tight Rust loop on the current stream with
//! zero per-kernel Python/PyO3 dispatch overhead, short-circuiting on the first non-zero return code.

use std::ffi::c_void;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::{driver, streams};

type Entry = unsafe extern "C" fn(*mut *mut c_void, i32);

#[derive(Clone)]
struct EntrySpec {
    entry: usize,
    args: usize,
    n: i32,
    stream_slot: usize,
    ret_slot: usize,
    taps: Vec<u64>,
}

impl EntrySpec {
    fn validate(
        entry: usize,
        args: usize,
        n: i32,
        stream_slot: usize,
        ret_slot: usize,
        taps: Vec<u64>,
    ) -> Result<Self, &'static str> {
        if entry == 0 || args == 0 || stream_slot == 0 || ret_slot == 0 || n < 2 {
            return Err(
                "CEntry: the entry point, the argument array, its stream and result slots \
                 (non-null), and at least two arguments",
            );
        }
        if stream_slot % std::mem::align_of::<u64>() != 0 || ret_slot % std::mem::align_of::<i32>() != 0 {
            return Err("CEntry: a misaligned stream or result slot");
        }
        Ok(Self {
            entry,
            args,
            n,
            stream_slot,
            ret_slot,
            taps,
        })
    }

    #[inline]
    fn invoke(&self, stream: u64) -> driver::Res<i32> {
        for &p in &self.taps {
            driver::memset(p, 0, 4, 1, stream)?;
        }
        // SAFETY: the caller guarantees (sleek.hosted.Launch) that `entry` is the address of a function of this signature
        // in a loaded library, and that the argument array and every slot it points to live as long as this object.
        unsafe {
            *(self.stream_slot as *mut u64) = stream;
            let f: Entry = std::mem::transmute::<usize, Entry>(self.entry);
            f(self.args as *mut *mut c_void, self.n);
            Ok(*(self.ret_slot as *const i32))
        }
    }
}

#[pyclass(module = "sleek._native", frozen)]
pub struct CEntry {
    spec: EntrySpec,
}

#[pymethods]
impl CEntry {
    #[new]
    #[pyo3(signature = (entry, args, n, stream_slot, ret_slot, taps = Vec::new()))]
    fn new(entry: usize, args: usize, n: i32, stream_slot: usize, ret_slot: usize, taps: Vec<u64>) -> PyResult<Self> {
        Ok(Self {
            spec: EntrySpec::validate(entry, args, n, stream_slot, ret_slot, taps).map_err(PyValueError::new_err)?,
        })
    }

    /// One call on the current stream; returns the entry point's result slot (0: launched).
    fn __call__(&self) -> PyResult<i32> {
        driver::bind_if_available().map_err(crate::err)?;
        self.spec.invoke(streams::current_handle()).map_err(crate::err)
    }
}

/// Ordered batch of `CEntry` launches executed in one Rust loop on the current stream.
#[pyclass(module = "sleek._native", frozen)]
pub struct CEntryBatch {
    specs: Vec<EntrySpec>,
    _keep: Vec<Py<CEntry>>,
}

#[pymethods]
impl CEntryBatch {
    #[new]
    fn new(entries: Vec<Bound<'_, CEntry>>) -> Self {
        let mut specs = Vec::with_capacity(entries.len());
        let mut keep = Vec::with_capacity(entries.len());
        for e in entries {
            specs.push(e.get().spec.clone());
            keep.push(e.unbind());
        }
        Self { specs, _keep: keep }
    }

    fn __len__(&self) -> usize {
        self.specs.len()
    }

    /// Execute every entry in order on the current stream; stops and returns the first non-zero result code (or 0).
    fn __call__(&self) -> PyResult<i32> {
        driver::bind_if_available().map_err(crate::err)?;
        let s = streams::current_handle();
        for spec in &self.specs {
            let rc = spec.invoke(s).map_err(crate::err)?;
            if rc != 0 {
                return Ok(rc);
            }
        }
        Ok(0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    unsafe extern "C" fn dummy_ok(args: *mut *mut c_void, n: i32) {
        unsafe {
            let counter = *args.add(0) as *mut i32;
            let stream_slot = *args.add(1) as *const u64;
            let ret_slot = *args.add(2) as *mut i32;
            assert_eq!(n, 3);
            *counter += 1 + (*stream_slot as i32);
            *ret_slot = 0;
        }
    }

    unsafe extern "C" fn dummy_fail(args: *mut *mut c_void, _n: i32) {
        unsafe {
            let ret_slot = *args.add(2) as *mut i32;
            *ret_slot = 42;
        }
    }

    #[test]
    fn entry_spec_validates_and_invokes() {
        let mut counter: i32 = 0;
        let mut stream_slot: u64 = 999;
        let mut ret_slot: i32 = -1;
        let mut argv: [*mut c_void; 3] = [
            (&mut counter as *mut i32).cast(),
            (&mut stream_slot as *mut u64).cast(),
            (&mut ret_slot as *mut i32).cast(),
        ];

        let ok_fn = dummy_ok as *const () as usize;
        let fail_fn = dummy_fail as *const () as usize;
        assert!(
            EntrySpec::validate(
                0,
                argv.as_mut_ptr() as usize,
                3,
                &mut stream_slot as *mut u64 as usize,
                &mut ret_slot as *mut i32 as usize,
                vec![]
            )
            .is_err()
        );
        assert!(
            EntrySpec::validate(
                ok_fn,
                argv.as_mut_ptr() as usize,
                1,
                &mut stream_slot as *mut u64 as usize,
                &mut ret_slot as *mut i32 as usize,
                vec![]
            )
            .is_err()
        );
        // Misaligned stream_slot (+1 byte)
        assert!(
            EntrySpec::validate(
                ok_fn,
                argv.as_mut_ptr() as usize,
                3,
                (&mut stream_slot as *mut u64 as usize) + 1,
                &mut ret_slot as *mut i32 as usize,
                vec![]
            )
            .is_err()
        );

        let ok_spec = EntrySpec::validate(
            ok_fn,
            argv.as_mut_ptr() as usize,
            3,
            &mut stream_slot as *mut u64 as usize,
            &mut ret_slot as *mut i32 as usize,
            vec![],
        )
        .unwrap();
        let fail_spec = EntrySpec::validate(
            fail_fn,
            argv.as_mut_ptr() as usize,
            3,
            &mut stream_slot as *mut u64 as usize,
            &mut ret_slot as *mut i32 as usize,
            vec![],
        )
        .unwrap();

        assert_eq!(ok_spec.invoke(5).unwrap(), 0);
        assert_eq!(stream_slot, 5);
        assert_eq!(counter, 6);
        assert_eq!(fail_spec.invoke(5).unwrap(), 42);
    }
}
