// SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//! CUDA streams, L2 persistence windows, capture status queries, and events.

use super::context::bind;
use super::graph::graph_node_count;
use super::{CuError, ERROR_NOT_READY, Event, Res, Stream, check, cu};
use std::ffi::c_void;

pub fn stream_create(priority: i32) -> Res<Stream> {
    bind()?;
    let mut s: cu::CUstream = std::ptr::null_mut();
    check(
        unsafe { cu::cuStreamCreateWithPriority(&mut s, cu::CU_STREAM_NON_BLOCKING, priority) },
        "cuStreamCreateWithPriority",
    )?;
    Ok(s as u64)
}

pub fn stream_destroy(s: Stream) -> Res<()> {
    check(unsafe { cu::cuStreamDestroy_v2(s as cu::CUstream) }, "cuStreamDestroy")
}

pub fn stream_synchronize(s: Stream) -> Res<()> {
    bind()?;
    check(
        unsafe { cu::cuStreamSynchronize(s as cu::CUstream) },
        "cuStreamSynchronize",
    )
}

pub fn stream_query(s: Stream) -> Res<bool> {
    bind()?;
    let r = unsafe { cu::cuStreamQuery(s as cu::CUstream) };
    if r == ERROR_NOT_READY {
        Ok(false)
    } else {
        check(r, "cuStreamQuery").map(|_| true)
    }
}

pub fn stream_wait_event(s: Stream, e: Event) -> Res<()> {
    bind()?;
    check(
        unsafe { cu::cuStreamWaitEvent(s as cu::CUstream, e as cu::CUevent, 0) },
        "cuStreamWaitEvent",
    )
}

/// Validate an L2 access property value for `CUaccessPolicyWindow::missProp` (`NORMAL=0` or `STREAMING=1`).
#[inline]
pub(crate) fn validate_l2_miss_prop(miss_prop: u32) -> Res<u32> {
    match miss_prop {
        cu::CU_ACCESS_PROPERTY_NORMAL | cu::CU_ACCESS_PROPERTY_STREAMING => Ok(miss_prop),
        _ => Err(CuError::invalid_value(
            "l2_persist_window miss_prop (expected CU_ACCESS_PROPERTY_NORMAL=0 or CU_ACCESS_PROPERTY_STREAMING=1)",
        )),
    }
}

/// Set a stream-scoped L2 cache persistence window (`CU_LAUNCH_ATTRIBUTE_ACCESS_POLICY_WINDOW`).
pub fn stream_set_l2_window(s: Stream, ptr: u64, num_bytes: usize, hit_ratio: f32, miss_prop: u32) -> Res<()> {
    if !hit_ratio.is_finite() {
        return Err(CuError::invalid_value("l2_persist_window hit_ratio"));
    }
    let validated_miss = validate_l2_miss_prop(miss_prop)?;
    bind()?;
    let mut val = cu::CUstreamAttrValue { pad: [0u8; 64] };
    val.accessPolicyWindow = cu::CUaccessPolicyWindow {
        base_ptr: ptr as *mut c_void,
        num_bytes,
        hitRatio: hit_ratio.clamp(0.0, 1.0),
        hitProp: cu::CU_ACCESS_PROPERTY_PERSISTING,
        missProp: validated_miss,
    };
    check(
        unsafe { cu::cuStreamSetAttribute(s as cu::CUstream, cu::CU_LAUNCH_ATTRIBUTE_ACCESS_POLICY_WINDOW, &val) },
        "cuStreamSetAttribute",
    )
}

/// Reset a stream's L2 cache persistence window back to normal.
pub fn stream_reset_l2_window(s: Stream) -> Res<()> {
    bind()?;
    let mut val = cu::CUstreamAttrValue { pad: [0u8; 64] };
    val.accessPolicyWindow = cu::CUaccessPolicyWindow {
        base_ptr: std::ptr::null_mut(),
        num_bytes: 0,
        hitRatio: 0.0,
        hitProp: cu::CU_ACCESS_PROPERTY_NORMAL,
        missProp: cu::CU_ACCESS_PROPERTY_NORMAL,
    };
    check(
        unsafe { cu::cuStreamSetAttribute(s as cu::CUstream, cu::CU_LAUNCH_ATTRIBUTE_ACCESS_POLICY_WINDOW, &val) },
        "cuStreamSetAttribute",
    )
}

/// 0: not capturing, 1: capturing, 2: capture invalidated.
pub fn stream_capture_status(s: Stream) -> Res<u32> {
    bind()?;
    let mut st: cu::CUstreamCaptureStatus = 0;
    check(
        unsafe { cu::cuStreamIsCapturing(s as cu::CUstream, &mut st) },
        "cuStreamIsCapturing",
    )?;
    Ok(st)
}

/// If `s` is actively capturing a CUDA graph, return its current node count; otherwise `None`.
pub fn stream_capturing_node_count(s: Stream) -> Res<Option<usize>> {
    bind()?;
    let mut status: cu::CUstreamCaptureStatus = 0;
    let mut graph: cu::CUgraph = std::ptr::null_mut();
    check(
        unsafe {
            cu::cuStreamGetCaptureInfo_v2(
                s as cu::CUstream,
                &mut status,
                std::ptr::null_mut(),
                &mut graph,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            )
        },
        "cuStreamGetCaptureInfo_v2",
    )?;
    if status == cu::CU_STREAM_CAPTURE_STATUS_ACTIVE && !graph.is_null() {
        Ok(Some(graph_node_count(graph as u64)?))
    } else {
        Ok(None)
    }
}

/// If `s` is actively capturing a CUDA graph, return its driver capture ID; otherwise `None`.
/// Returns `Ok(None)` without initializing CUDA on CPU-only hosts.
pub fn stream_capture_id(s: Stream) -> Res<Option<u64>> {
    if !super::is_initialized() || bind().is_err() {
        return Ok(None);
    }
    let mut status: cu::CUstreamCaptureStatus = 0;
    let mut id: u64 = 0;
    let r = unsafe {
        cu::cuStreamGetCaptureInfo_v2(
            s as cu::CUstream,
            &mut status,
            &mut id,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        )
    };
    if r == cu::CUDA_ERROR_STREAM_CAPTURE_IMPLICIT {
        return Ok(None);
    }
    check(r, "cuStreamGetCaptureInfo_v2")?;
    if status == cu::CU_STREAM_CAPTURE_STATUS_ACTIVE {
        Ok(Some(id))
    } else {
        Ok(None)
    }
}

pub fn event_create(timing: bool) -> Res<Event> {
    bind()?;
    let flags = if timing {
        cu::CU_EVENT_DEFAULT
    } else {
        cu::CU_EVENT_DISABLE_TIMING
    };
    let mut e: cu::CUevent = std::ptr::null_mut();
    check(unsafe { cu::cuEventCreate(&mut e, flags) }, "cuEventCreate")?;
    Ok(e as u64)
}

pub fn event_destroy(e: Event) -> Res<()> {
    check(unsafe { cu::cuEventDestroy_v2(e as cu::CUevent) }, "cuEventDestroy")
}

pub fn event_record(e: Event, s: Stream) -> Res<()> {
    bind()?;
    check(
        unsafe { cu::cuEventRecord(e as cu::CUevent, s as cu::CUstream) },
        "cuEventRecord",
    )
}

pub fn event_synchronize(e: Event) -> Res<()> {
    bind()?;
    check(
        unsafe { cu::cuEventSynchronize(e as cu::CUevent) },
        "cuEventSynchronize",
    )
}

pub fn event_query(e: Event) -> Res<bool> {
    bind()?;
    let r = unsafe { cu::cuEventQuery(e as cu::CUevent) };
    if r == ERROR_NOT_READY {
        Ok(false)
    } else {
        check(r, "cuEventQuery").map(|_| true)
    }
}

pub fn event_elapsed_ms(start: Event, end: Event) -> Res<f32> {
    bind()?;
    let mut ms = 0f32;
    check(
        unsafe { cu::cuEventElapsedTime_v2(&mut ms, start as cu::CUevent, end as cu::CUevent) },
        "cuEventElapsedTime",
    )?;
    Ok(ms)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validate_l2_miss_prop_accepts_normal_and_streaming_only() {
        assert_eq!(validate_l2_miss_prop(cu::CU_ACCESS_PROPERTY_NORMAL).unwrap(), 0);
        assert_eq!(validate_l2_miss_prop(cu::CU_ACCESS_PROPERTY_STREAMING).unwrap(), 1);
        assert_eq!(
            validate_l2_miss_prop(cu::CU_ACCESS_PROPERTY_PERSISTING)
                .unwrap_err()
                .code,
            cu::CUDA_ERROR_INVALID_VALUE
        );
        assert_eq!(
            validate_l2_miss_prop(99).unwrap_err().code,
            cu::CUDA_ERROR_INVALID_VALUE
        );
    }
}
