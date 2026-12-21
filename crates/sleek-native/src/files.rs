// SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//! File reads into device memory, the third FFI module: every `unsafe` call to the OS (`libc`:
//! pread, O_DIRECT, mmap, mincore, posix_fadvise) is here, behind safe functions.
//!
//! `load(path, segments, method, ...)` copies byte ranges of a file (each to its own device destination) and
//! returns timings. Methods:
//! - `read`: read the range into pageable memory, then one copy (the driver stages pageable memory itself);
//! - `mmap`: map the file and copy from the mapping;
//! - `pinned`: one reader fills page-locked buffers of `chunk` bytes in turn; each buffer is copied
//!   asynchronously while the next is read;
//! - `direct`: `threads` readers with O_DIRECT (no page cache) fill page-locked buffers in parallel; the calling
//!   thread issues each buffer's copy as it arrives and recycles buffers once their copies are done;
//! - `parallel`: the same pipeline with ordinary (page-cache) reads: the fast path when the file is cached.
//!
//! `direct` reads whole aligned 4096-byte blocks over the span (chunks must be multiples of 4096), so segment
//! offsets need no alignment; the last read may be short (reads past the end return less).
//!
//! Thread safety: every function may be called from any thread; reader threads touch only host memory.

use crate::driver::{self, CuError};
use std::collections::VecDeque;
use std::ffi::CString;
use std::os::unix::ffi::OsStrExt;
use std::sync::Mutex;
use std::sync::mpsc;
use std::time::Instant;

#[derive(Debug)]
pub enum FileError {
    Io(String),
    Cuda(CuError),
}

impl From<CuError> for FileError {
    fn from(e: CuError) -> Self {
        FileError::Cuda(e)
    }
}

fn io(what: &str, path: &str) -> FileError {
    FileError::Io(format!("{what} {path}: {}", std::io::Error::last_os_error()))
}

struct Fd(i32);

impl Drop for Fd {
    fn drop(&mut self) {
        // SAFETY: a descriptor this module opened, closed once.
        unsafe { libc::close(self.0) };
    }
}

fn open(path: &str, direct: bool) -> Result<Fd, FileError> {
    let c =
        CString::new(std::path::Path::new(path).as_os_str().as_bytes()).map_err(|e| FileError::Io(e.to_string()))?;
    let flags = libc::O_RDONLY | libc::O_CLOEXEC | if direct { libc::O_DIRECT } else { 0 };
    // SAFETY: a NUL-terminated path.
    let fd = unsafe { libc::open(c.as_ptr(), flags) };
    if fd < 0 { Err(io("open", path)) } else { Ok(Fd(fd)) }
}

/// Read `len` bytes at `off` into `buf` (host memory, `len` bytes writable); returns the bytes read (short at EOF).
fn pread_all(fd: i32, buf: u64, len: usize, off: u64, path: &str) -> Result<usize, FileError> {
    let mut done = 0usize;
    while done < len {
        // SAFETY: the caller guarantees `buf..buf+len` is writable host memory.
        let r = unsafe {
            libc::pread(
                fd,
                (buf as usize + done) as *mut libc::c_void,
                len - done,
                (off + done as u64) as i64,
            )
        };
        if r < 0 {
            return Err(io("pread", path));
        }
        if r == 0 {
            break;
        }
        done += r as usize;
    }
    Ok(done)
}

#[derive(Default, Debug, Clone)]
pub struct Stats {
    pub seconds: f64,
    pub read_seconds: f64,
    pub copy_seconds: f64,
    pub bytes: usize,
    pub copies: usize,
}

/// A byte range of the file and its device destination.
#[derive(Clone, Copy, Debug)]
pub struct Segment {
    pub offset: u64,
    pub nbytes: usize,
    pub dst: u64,
}

/// Issue the copies of every segment piece that falls in the file range [lo, lo + got) held at host `buf`.
fn copy_pieces(segs: &[Segment], lo: u64, got: usize, buf: u64, stream: u64, st: &mut Stats) -> Result<(), CuError> {
    let hi = lo + got as u64;
    for s in segs {
        let (a, b) = (s.offset.max(lo), (s.offset + s.nbytes as u64).min(hi));
        if a < b {
            driver::memcpy(s.dst + (a - s.offset), buf + (a - lo), (b - a) as usize, stream)?;
            st.copies += 1;
        }
    }
    Ok(())
}

fn checked_span(segs: &[Segment]) -> Result<(usize, u64, u64), FileError> {
    let total = segs
        .iter()
        .try_fold(0usize, |acc, s| acc.checked_add(s.nbytes))
        .ok_or_else(|| FileError::Io("segment byte total overflow".into()))?;
    let mut span_lo = u64::MAX;
    let mut span_hi = 0u64;
    for s in segs {
        let end = s
            .offset
            .checked_add(s.nbytes as u64)
            .ok_or_else(|| FileError::Io("segment offset + nbytes overflow".into()))?;
        span_lo = span_lo.min(s.offset);
        span_hi = span_hi.max(end);
    }
    Ok((total, span_lo, span_hi))
}

/// Copy byte ranges of a file to device memory (see the module doc for the methods). The file is read once,
/// in order, over the span the segments cover; with `pinned` and `direct` each chunk read issues the copies
/// of the segment pieces it holds.
pub fn load(
    path: &str,
    segs: &[Segment],
    method: &str,
    chunk: usize,
    nbuf: usize,
    threads: usize,
    stream: u64,
) -> Result<Stats, FileError> {
    let t0 = Instant::now();
    let mut segs = segs.to_vec();
    segs.sort_by_key(|s| s.offset);
    if segs.is_empty() {
        return Ok(Stats::default());
    }
    let (total, span_lo, span_hi) = checked_span(&segs)?;
    let mut st = Stats {
        bytes: total,
        ..Default::default()
    };
    if span_hi == span_lo {
        return Ok(st);
    }
    match method {
        "read" => {
            let fd = open(path, false)?;
            let n = (span_hi - span_lo) as usize;
            let mut v: Vec<u8> = Vec::with_capacity(n);
            let got = pread_all(fd.0, v.as_mut_ptr() as u64, n, span_lo, path)?;
            // SAFETY: pread wrote `got` bytes.
            unsafe { v.set_len(got) };
            st.read_seconds = t0.elapsed().as_secs_f64();
            let t1 = Instant::now();
            copy_pieces(&segs, span_lo, got, v.as_ptr() as u64, stream, &mut st)?;
            driver::stream_synchronize(stream)?;
            st.copy_seconds = t1.elapsed().as_secs_f64();
        }
        "mmap" => {
            let fd = open(path, false)?;
            let base = span_lo / 4096 * 4096;
            let len = (span_hi - base) as usize;
            // SAFETY: a read-only private mapping of an open file, unmapped below.
            let p = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    len,
                    libc::PROT_READ,
                    libc::MAP_PRIVATE,
                    fd.0,
                    base as i64,
                )
            };
            if p == libc::MAP_FAILED {
                return Err(io("mmap", path));
            }
            let r = copy_pieces(&segs, base, len, p as u64, stream, &mut st)
                .and_then(|_| driver::stream_synchronize(stream));
            // SAFETY: the mapping made above.
            unsafe { libc::munmap(p, len) };
            r?;
            st.copy_seconds = t0.elapsed().as_secs_f64();
        }
        "pinned" => {
            let fd = open(path, false)?;
            let staging = StagingBuffers::alloc(chunk, nbuf.max(2))?;
            let mut used = vec![false; staging.len()];
            let r = (|| -> Result<(), FileError> {
                let (mut lo, mut i) = (span_lo, 0usize);
                while lo < span_hi {
                    let b = i % staging.len();
                    if used[b] {
                        driver::event_synchronize(staging.events[b])?;
                    }
                    let n = chunk.min((span_hi - lo) as usize);
                    let tr = Instant::now();
                    let got = pread_all(fd.0, staging.bufs[b], n, lo, path)?;
                    st.read_seconds += tr.elapsed().as_secs_f64();
                    if got == 0 {
                        break;
                    }
                    copy_pieces(&segs, lo, got, staging.bufs[b], stream, &mut st)?;
                    driver::event_record(staging.events[b], stream)?;
                    used[b] = true;
                    lo += got as u64;
                    i += 1;
                }
                Ok(())
            })();
            // Always drain the stream before `staging` drops and frees the pinned host buffers.
            let sync = driver::stream_synchronize(stream);
            drop(staging);
            r?;
            sync?;
        }
        "direct" | "parallel" => {
            if chunk % 4096 != 0 {
                return Err(FileError::Io("direct: chunk must be a multiple of 4096".into()));
            }
            let fd = open(path, method == "direct")?;
            let alo = span_lo / 4096 * 4096; // O_DIRECT reads whole aligned blocks
            let nbytes = (span_hi - alo) as usize;
            let nbuf = nbuf.max(threads + 1);
            let staging = StagingBuffers::alloc(chunk, nbuf)?;
            let nchunks = nbytes.div_ceil(chunk);
            let res = run_staged_pipeline(
                &staging,
                nbuf,
                nchunks,
                threads,
                stream,
                &mut st,
                |k, buf| {
                    let rem = chunk.min(nbytes - k * chunk);
                    let want = rem.div_ceil(4096) * 4096;
                    let got = pread_all(fd.0, buf, want, alo + (k * chunk) as u64, path)?;
                    Ok(got.min(rem))
                },
                |k, buf, got, st| copy_pieces(&segs, alo + (k * chunk) as u64, got, buf, stream, st),
            );
            drop(staging);
            res?;
        }
        _ => return Err(FileError::Io(format!("unknown method {method}"))),
    }
    st.seconds = t0.elapsed().as_secs_f64();
    Ok(st)
}

/// Overlapped multi-threaded producer + single-threaded DMA consumer over `nbuf` page-locked staging
/// buffers and CUDA events. Joins all workers and synchronizes `stream` before returning so `staging`
/// is always idle afterwards.
fn run_staged_pipeline<P, E>(
    staging: &StagingBuffers,
    nbuf: usize,
    nchunks: usize,
    threads: usize,
    stream: u64,
    st: &mut Stats,
    produce: P,
    mut enqueue: E,
) -> Result<(), FileError>
where
    P: Fn(usize, u64) -> Result<usize, FileError> + Sync,
    E: FnMut(usize, u64, usize, &mut Stats) -> Result<(), CuError>,
{
    let (free_tx, free_rx) = mpsc::channel::<usize>();
    for b in 0..nbuf {
        let _ = free_tx.send(b);
    }
    let free_rx = Mutex::new(free_rx);
    let next = Mutex::new(0usize);
    let (full_tx, full_rx) = mpsc::channel::<Result<(usize, usize, usize, f64), FileError>>();
    let produce_ref = &produce;
    let bufs = &staging.bufs;
    let events = &staging.events;

    let result = std::thread::scope(|scope| {
        for _ in 0..threads.max(1) {
            let full_tx = full_tx.clone();
            let free_rx = &free_rx;
            let next = &next;
            scope.spawn(move || {
                loop {
                    let k = {
                        let mut g = next.lock().unwrap_or_else(|e| e.into_inner());
                        let k = *g;
                        *g += 1;
                        k
                    };
                    if k >= nchunks {
                        break;
                    }
                    let b = match free_rx.lock().unwrap_or_else(|e| e.into_inner()).recv() {
                        Ok(b) => b,
                        Err(_) => break,
                    };
                    let tr = Instant::now();
                    let r = produce_ref(k, bufs[b]).map(|got| (k, b, got, tr.elapsed().as_secs_f64()));
                    let _ = full_tx.send(r);
                }
            });
        }
        drop(full_tx);

        let mut pending: VecDeque<usize> = VecDeque::new();
        let mut result = Ok(());
        'recv: for msg in full_rx.iter() {
            match msg {
                Ok((k, b, got, rs)) => {
                    st.read_seconds += rs;
                    let r = enqueue(k, bufs[b], got, st).and_then(|_| driver::event_record(events[b], stream));
                    if let Err(e) = r {
                        result = Err(FileError::Cuda(e));
                        break;
                    }
                    pending.push_back(b);
                    // Recycle buffers whose copies are done; keep at most nbuf - threads in flight.
                    while let Some(&ob) = pending.front() {
                        let must = pending.len() > nbuf.saturating_sub(threads);
                        if !must && !driver::event_query(events[ob]).unwrap_or(false) {
                            break;
                        }
                        if let Err(e) = driver::event_synchronize(events[ob]) {
                            result = Err(FileError::Cuda(e));
                            break 'recv;
                        }
                        pending.pop_front();
                        let _ = free_tx.send(ob);
                    }
                }
                Err(e) => {
                    result = Err(e);
                    break;
                }
            }
        }
        drop(free_tx);
        result
    });

    let sync = driver::stream_synchronize(stream);
    result?;
    sync?;
    Ok(())
}

/// Copy host memory (pageable) to device memory through page-locked staging: `threads` workers copy chunks of
/// `src` into `nbuf` staging buffers while the calling thread issues their DMA copies to `dst` and recycles
/// them, so the CPU copy and the DMA overlap. Returns timings (`read_seconds`: the workers' copy time).
pub fn host_to_device(
    src: u64,
    dst: u64,
    nbytes: usize,
    chunk: usize,
    nbuf: usize,
    threads: usize,
    stream: u64,
) -> Result<Stats, FileError> {
    let t0 = Instant::now();
    let mut st = Stats {
        bytes: nbytes,
        ..Default::default()
    };
    if nbytes == 0 {
        return Ok(st);
    }
    let nbuf = nbuf.max(threads + 1);
    // the staging pool is kept for the process (page-locking costs ~1 s per GB): reused by later calls. While it
    // is not ready (a process's first large copy, or another copy holds it), the copy goes through the driver's own pageable
    // path (torch's: page-locking the pool first cost ~120 ms of a process's first 64 MB copy), and the pool is page-locked
    // once, on another thread, for later copies
    let Some(staging) = staging_try_take(chunk, nbuf) else {
        staging_prepare(chunk, nbuf);
        driver::memcpy(dst, src, nbytes, stream).map_err(FileError::Cuda)?;
        driver::stream_synchronize(stream).map_err(FileError::Cuda)?;
        st.copies = 1;
        st.seconds = t0.elapsed().as_secs_f64();
        return Ok(st);
    };
    let nchunks = nbytes.div_ceil(chunk);
    let res = run_staged_pipeline(
        &staging,
        nbuf,
        nchunks,
        threads,
        stream,
        &mut st,
        |k, buf| {
            let n = chunk.min(nbytes - k * chunk);
            // SAFETY: the caller guarantees `src..src+nbytes` is readable host memory; the staging buffer holds
            // `chunk` bytes and is owned by this worker until it is sent back.
            unsafe {
                std::ptr::copy_nonoverlapping((src as usize + k * chunk) as *const u8, buf as *mut u8, n);
            }
            Ok(n)
        },
        |k, buf, n, st| {
            driver::memcpy(dst + (k * chunk) as u64, buf, n, stream)?;
            st.copies += 1;
            Ok(())
        },
    );
    staging_give(chunk, staging);
    res?;
    st.seconds = t0.elapsed().as_secs_f64();
    Ok(st)
}

/// RAII owner for a matched set of page-locked host buffers and CUDA events.
/// Frees any partially initialized buffers/events automatically if allocation fails partway through,
/// or on any early `?` exit after allocation.
struct StagingBuffers {
    bufs: Vec<u64>,
    events: Vec<u64>,
}

impl StagingBuffers {
    fn alloc(chunk: usize, nbuf: usize) -> Result<Self, FileError> {
        let mut guard = Self {
            bufs: Vec::with_capacity(nbuf),
            events: Vec::with_capacity(nbuf),
        };
        for _ in 0..nbuf {
            guard.bufs.push(driver::host_alloc(chunk)?);
        }
        for _ in 0..nbuf {
            guard.events.push(driver::event_create(false)?);
        }
        Ok(guard)
    }

    fn len(&self) -> usize {
        self.bufs.len()
    }
}

impl Drop for StagingBuffers {
    fn drop(&mut self) {
        for e in self.events.drain(..) {
            let _ = driver::event_destroy(e);
        }
        for b in self.bufs.drain(..) {
            let _ = driver::host_free(b);
        }
    }
}

type Staging = (usize, StagingBuffers); // (chunk, page-locked buffers + events)
static STAGING: Mutex<Vec<Staging>> = Mutex::new(Vec::new());

/// The pooled staging buffers for `(chunk, nbuf)` if the pool holds them now, else None (never allocates).
fn staging_try_take(chunk: usize, nbuf: usize) -> Option<StagingBuffers> {
    let mut pool = STAGING.lock().ok()?;
    let i = pool.iter().position(|(c, s)| *c == chunk && s.len() >= nbuf)?;
    Some(pool.swap_remove(i).1)
}

static PREPARED: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());

/// Page-lock a staging pool for `(chunk, nbuf)` on another thread, once per process (later copies take it from the pool).
/// A failure leaves no pool: copies keep the driver's pageable path, which is correct, only not overlapped.
fn staging_prepare(chunk: usize, nbuf: usize) {
    match PREPARED.lock() {
        Ok(mut done) if !done.contains(&(chunk, nbuf)) => done.push((chunk, nbuf)),
        _ => return,
    }
    std::thread::spawn(move || {
        if let Ok(staging) = StagingBuffers::alloc(chunk, nbuf) {
            staging_give(chunk, staging);
        }
    });
}

fn staging_give(chunk: usize, staging: StagingBuffers) {
    if let Ok(mut pool) = STAGING.lock() {
        pool.push((chunk, staging));
    }
    // If the mutex is poisoned, `staging` drops here and frees its events and pinned buffers automatically.
}

/// Read a byte range into host memory at `dst` (pageable or pinned; `nbytes` writable).
pub fn read_into(path: &str, offset: u64, nbytes: usize, dst: u64) -> Result<usize, FileError> {
    let fd = open(path, false)?;
    pread_all(fd.0, dst, nbytes, offset, path)
}

/// Ask the kernel to drop the file's clean pages from the page cache.
pub fn evict(path: &str) -> Result<(), FileError> {
    let fd = open(path, false)?;
    // SAFETY: a valid descriptor; whole-file advice.
    let r = unsafe { libc::posix_fadvise(fd.0, 0, 0, libc::POSIX_FADV_DONTNEED) };
    if r != 0 {
        Err(FileError::Io(format!("posix_fadvise {path}: error {r}")))
    } else {
        Ok(())
    }
}

/// Fraction of the file's pages resident in the page cache (mincore).
pub fn residency(path: &str) -> Result<f64, FileError> {
    let fd = open(path, false)?;
    // SAFETY: fstat on a valid descriptor.
    let mut stat: libc::stat = unsafe { std::mem::zeroed() };
    if unsafe { libc::fstat(fd.0, &mut stat) } != 0 {
        return Err(io("fstat", path));
    }
    if stat.st_size <= 0 {
        return Ok(1.0);
    }
    let len = stat.st_size as usize;
    // SAFETY: a read-only shared mapping, unmapped below; mincore writes one byte per page into `vec`.
    unsafe {
        let p = libc::mmap(std::ptr::null_mut(), len, libc::PROT_READ, libc::MAP_SHARED, fd.0, 0);
        if p == libc::MAP_FAILED {
            return Err(io("mmap", path));
        }
        let pages = len.div_ceil(4096);
        let mut vec = vec![0u8; pages];
        let r = libc::mincore(p, len, vec.as_mut_ptr());
        libc::munmap(p, len);
        if r != 0 {
            return Err(io("mincore", path));
        }
        Ok(vec.iter().filter(|&&b| b & 1 == 1).count() as f64 / pages as f64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checked_span_rejects_offset_overflow() {
        let segs = [Segment {
            offset: u64::MAX - 4,
            nbytes: 16,
            dst: 0,
        }];
        assert!(matches!(checked_span(&segs), Err(FileError::Io(_))));
    }

    #[test]
    fn checked_span_rejects_total_overflow() {
        let segs = [
            Segment {
                offset: 0,
                nbytes: usize::MAX,
                dst: 0,
            },
            Segment {
                offset: 0,
                nbytes: 1,
                dst: 0,
            },
        ];
        assert!(matches!(checked_span(&segs), Err(FileError::Io(_))));
    }

    #[test]
    fn load_zero_byte_segment_returns_ok() {
        let segs = [Segment {
            offset: 4096,
            nbytes: 0,
            dst: 0,
        }];
        let st = load("/nonexistent", &segs, "mmap", 4096, 2, 1, 0).unwrap();
        assert_eq!(st.bytes, 0);
        assert_eq!(st.copies, 0);
    }

    #[test]
    fn load_rejects_unaligned_direct_chunk_and_unknown_method() {
        let segs = [Segment {
            offset: 0,
            nbytes: 16,
            dst: 0,
        }];
        assert!(matches!(
            load("/nonexistent", &segs, "direct", 1000, 2, 1, 0),
            Err(FileError::Io(_))
        ));
        assert!(matches!(
            load("/nonexistent", &segs, "bogus", 4096, 2, 1, 0),
            Err(FileError::Io(_))
        ));
    }
}
