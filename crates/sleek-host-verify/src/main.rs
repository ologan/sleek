// SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//! Standalone non-Python Rust CLI host verifying any Sleek exported `.so`/`.h`/`.manifest.json` kernel
//! directly via `dlopen` + CUDA Driver API (both eager launch and CUDA Graph capture/replay).
//!
//! Supports both the legacy BF16 GEMM flags (`--a/--b/--expected/--m/--n/--k`) and generic
//! multi-family flags (`--input NAME:DTYPE:SHAPE:FILE` and `--output NAME:DTYPE:SHAPE:EXPECTED_FILE`)
//! for `bf16_gemm`, `mx8_gemm`, `mxfp4_gemm` (packed 4-bit `float4_e2m1fn`), `grouped_bf16_gemm`,
//! `grouped_mx8_gemm`, and arbitrary Sleek DSL families.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::process::ExitCode;

use sleek_host_verify::cuda::{CudaContext, DeviceBuf, Stream};
use sleek_host_verify::host::HostKernel;
use sleek_host_verify::manifest::TensorDesc;

struct TensorSpec {
    name: String,
    dtype: String,
    shape: Vec<i64>,
    file: PathBuf,
}

struct Cli {
    so: PathBuf,
    header: PathBuf,
    manifest: PathBuf,
    runtime_libs: Vec<PathBuf>,
    inputs: Vec<TensorSpec>,
    outputs: Vec<TensorSpec>,
    graph: bool,
}

fn dtype_bits(dtype: &str) -> Result<usize, String> {
    match dtype {
        "float4_e2m1fn" => Ok(4),
        "uint8" | "bool" | "float8_e4m3fn" | "float8_e5m2" | "float8_e8m0fnu" => Ok(8),
        "bfloat16" | "float16" | "int16" | "uint16" => Ok(16),
        "float32" | "int32" | "uint32" => Ok(32),
        "float64" | "int64" | "uint64" => Ok(64),
        other => Err(format!("unsupported dtype {other:?}")),
    }
}

fn dtype_itemsize(dtype: &str) -> Result<usize, String> {
    Ok(dtype_bits(dtype)?.div_ceil(8))
}

fn contiguous_strides(shape: &[i64]) -> Vec<i64> {
    let mut strides = vec![1i64; shape.len()];
    for i in (0..shape.len().saturating_sub(1)).rev() {
        strides[i] = strides[i + 1] * shape[i + 1];
    }
    strides
}

fn parse_tensor_spec(raw: &str) -> Result<TensorSpec, String> {
    let parts: Vec<&str> = raw.splitn(4, ':').collect();
    if parts.len() != 4 {
        return Err(format!("expected NAME:DTYPE:SHAPE:FILE, got {raw:?}"));
    }
    let shape: Vec<i64> = parts[2]
        .split('x')
        .map(|s| s.parse::<i64>().map_err(|e| format!("bad dim {s:?}: {e}")))
        .collect::<Result<Vec<_>, _>>()?;
    let _ = dtype_itemsize(parts[1])?;
    Ok(TensorSpec {
        name: parts[0].to_string(),
        dtype: parts[1].to_string(),
        shape,
        file: PathBuf::from(parts[3]),
    })
}

fn parse_cli() -> Result<Cli, String> {
    let mut args = std::env::args().skip(1);
    let mut so = None;
    let mut header = None;
    let mut manifest = None;
    let mut runtime_libs = Vec::new();
    let mut inputs = Vec::new();
    let mut outputs = Vec::new();
    let mut a_bin = None;
    let mut b_bin = None;
    let mut expected_bin = None;
    let mut m = None;
    let mut n = None;
    let mut k = None;
    let mut graph = false;

    while let Some(flag) = args.next() {
        let need = |args: &mut std::iter::Skip<std::env::Args>, f: &str| {
            args.next().ok_or_else(|| format!("missing value for {f}"))
        };
        match flag.as_str() {
            "--so" => so = Some(PathBuf::from(need(&mut args, "--so")?)),
            "--header" => header = Some(PathBuf::from(need(&mut args, "--header")?)),
            "--manifest" => manifest = Some(PathBuf::from(need(&mut args, "--manifest")?)),
            "--runtime-lib" => runtime_libs.push(PathBuf::from(need(&mut args, "--runtime-lib")?)),
            "--input" => inputs.push(parse_tensor_spec(&need(&mut args, "--input")?)?),
            "--output" => outputs.push(parse_tensor_spec(&need(&mut args, "--output")?)?),
            "--a" => a_bin = Some(PathBuf::from(need(&mut args, "--a")?)),
            "--b" => b_bin = Some(PathBuf::from(need(&mut args, "--b")?)),
            "--expected" => expected_bin = Some(PathBuf::from(need(&mut args, "--expected")?)),
            "--m" => m = Some(need(&mut args, "--m")?.parse::<i64>().map_err(|e| e.to_string())?),
            "--n" => n = Some(need(&mut args, "--n")?.parse::<i64>().map_err(|e| e.to_string())?),
            "--k" => k = Some(need(&mut args, "--k")?.parse::<i64>().map_err(|e| e.to_string())?),
            "--graph" => graph = true,
            other => return Err(format!("unknown flag: {other}")),
        }
    }

    if inputs.is_empty() && outputs.is_empty() {
        let m = m.ok_or("--m required (or use --input/--output)")?;
        let n = n.ok_or("--n required (or use --input/--output)")?;
        let k = k.ok_or("--k required (or use --input/--output)")?;
        inputs.push(TensorSpec {
            name: "a".into(),
            dtype: "bfloat16".into(),
            shape: vec![m, k],
            file: a_bin.ok_or("--a required")?,
        });
        inputs.push(TensorSpec {
            name: "b".into(),
            dtype: "bfloat16".into(),
            shape: vec![n, k],
            file: b_bin.ok_or("--b required")?,
        });
        outputs.push(TensorSpec {
            name: "c".into(),
            dtype: "bfloat16".into(),
            shape: vec![m, n],
            file: expected_bin.ok_or("--expected required")?,
        });
    }

    Ok(Cli {
        so: so.ok_or("--so required")?,
        header: header.ok_or("--header required")?,
        manifest: manifest.ok_or("--manifest required")?,
        runtime_libs,
        inputs,
        outputs,
        graph,
    })
}

fn run(cli: Cli) -> Result<(), String> {
    let ctx = CudaContext::init_primary(0)?;
    let rt_refs: Vec<&std::path::Path> = cli.runtime_libs.iter().map(|p| p.as_path()).collect();
    let kernel = HostKernel::load(&ctx, &cli.so, &cli.header, &cli.manifest, &rt_refs)?;

    let mut bufs: Vec<DeviceBuf> = Vec::new();
    let mut tensors = BTreeMap::new();

    for spec in &cli.inputs {
        let bytes = std::fs::read(&spec.file)
            .map_err(|e| format!("read input {} ({}): {e}", spec.name, spec.file.display()))?;
        let itemsize = dtype_itemsize(&spec.dtype)?;
        let db = DeviceBuf::alloc(bytes.len().max(16))?;
        if !bytes.is_empty() {
            db.copy_from_host(&bytes)?;
        }
        tensors.insert(
            spec.name.clone(),
            TensorDesc {
                data_ptr: db.ptr,
                byte_len: bytes.len(),
                dtype: spec.dtype.clone(),
                itemsize,
                shape: spec.shape.clone(),
                strides: contiguous_strides(&spec.shape),
            },
        );
        bufs.push(db);
    }

    let mut out_entries: Vec<(String, usize, Vec<u8>)> = Vec::new();
    for spec in &cli.outputs {
        let expected = std::fs::read(&spec.file)
            .map_err(|e| format!("read expected {} ({}): {e}", spec.name, spec.file.display()))?;
        let bits = dtype_bits(&spec.dtype)?;
        let itemsize = dtype_itemsize(&spec.dtype)?;
        let numel: i64 = spec.shape.iter().product();
        let byte_len = ((numel as usize) * bits).div_ceil(8);
        let db = DeviceBuf::alloc(byte_len.max(16))?;
        db.memset_zero()?;
        tensors.insert(
            spec.name.clone(),
            TensorDesc {
                data_ptr: db.ptr,
                byte_len,
                dtype: spec.dtype.clone(),
                itemsize,
                shape: spec.shape.clone(),
                strides: contiguous_strides(&spec.shape),
            },
        );
        let idx = bufs.len();
        bufs.push(db);
        out_entries.push((spec.name.clone(), idx, expected));
    }

    let stream = Stream::new()?;
    // 1. Eager launch via pure Rust host (manifest checks + direct C entry)
    kernel.launch(&ctx, stream.raw, &tensors)?;
    stream.sync()?;

    for (name, idx, expected) in &out_entries {
        let mut got = vec![0u8; expected.len()];
        bufs[*idx].copy_to_host(&mut got)?;
        let diff = got.iter().zip(expected.iter()).filter(|(x, y)| x != y).count();
        if diff != 0 || got.len() != expected.len() {
            return Err(format!(
                "eager launch byte mismatch on {name}: {diff} differing bytes (got {}, expected {})",
                got.len(),
                expected.len()
            ));
        }
    }

    // 2. Optional CUDA Graph capture + replay inside pure Rust host
    if cli.graph {
        for (_, idx, _) in &out_entries {
            bufs[*idx].memset_zero()?;
        }
        stream.begin_capture()?;
        kernel.launch(&ctx, stream.raw, &tensors)?;
        let exec = stream.end_capture()?;
        exec.launch(&stream)?;
        stream.sync()?;
        for (name, idx, expected) in &out_entries {
            let mut got = vec![0u8; expected.len()];
            bufs[*idx].copy_to_host(&mut got)?;
            let diff = got.iter().zip(expected.iter()).filter(|(x, y)| x != y).count();
            if diff != 0 {
                return Err(format!(
                    "CUDA Graph replay byte mismatch on {name}: {diff} differing bytes"
                ));
            }
        }
    }

    let out_summary: Vec<String> = cli
        .outputs
        .iter()
        .map(|s| {
            let dims = s.shape.iter().map(|d| d.to_string()).collect::<Vec<_>>().join("x");
            format!("{}={}:{}", s.name, s.dtype, dims)
        })
        .collect();
    println!(
        "sleek-host-verify OK: program={} family={} outputs=[{}] eager_diff_bytes=0 graph={}",
        kernel.manifest.program,
        kernel.manifest.family,
        out_summary.join(","),
        cli.graph
    );
    Ok(())
}

fn main() -> ExitCode {
    let cli = match parse_cli() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("usage error: {e}");
            return ExitCode::from(2);
        }
    };
    match run(cli) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("sleek-host-verify FAILED: {e}");
            ExitCode::FAILURE
        }
    }
}
