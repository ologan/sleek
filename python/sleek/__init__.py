# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Sleek: a lean CUDA runtime, typed Blackwell kernel compiler, and static-slab autograd stack.

Core ``sleek.Tensor`` holds device memory (Sleek storage) and host memory (NumPy arrays, optionally pinned) with
views, copies, fills, streams, events, CUDA graphs, and zero-copy DLPack. There is no hidden dynamic tape, no
dispatcher, and no implicit device maths: an operation on a device tensor without a kernel raises ``NoKernelError``,
while opt-in static-slab autograd lives in ``sleek.autograd``. Importing does not touch CUDA.

Importing ``sleek`` loads nothing beyond the standard library: the names below are resolved on first use
(PEP 562), so that ``sleek.dsl``, whose core is pure Python, can be imported without NumPy.
"""
import importlib

__version__ = "0.2.3"
__all__ = ["Tensor", "dtype", "device", "empty", "empty_like", "zeros", "full", "tensor",
           "from_numpy", "from_dlpack", "compile", "CompiledKernel", "CompiledAttention", "compile_ptx_to_cubin", "explain", "attention", "create_block_mask", "PagedKVCache",
           "MLACache", "mla_paged_decode", "SSDWorkspace", "SSDBwdWorkspace", "mamba2_ssd_chunk_scan",
           "mamba2_ssd_chunk_scan_bwd", "mamba2_ssd_step",
           "GDNWorkspace", "GDNBwdWorkspace", "gated_deltanet_chunk_scan",
           "gated_deltanet_chunk_scan_bwd", "gated_deltanet_step",
           "GDPWorkspace", "GDPBwdWorkspace", "gated_deltaproduct_chunk_scan",
           "gated_deltaproduct_chunk_scan_bwd", "gated_deltaproduct_step",
           "SplitKWorkspace", "choose_split_k", "splitk_bf16_gemm", "splitk_fp8_blockwise_gemm",
           "quantize_fp8_1x128", "quantize_fp8_128x128",
           "fp8_blockwise_gemm", "fp8_blockwise_grouped_gemm",
           "tma_reduce_add_rows", "encode_tma_2d_f32",
           "NativeKernel", "kernel", "autograd", "cuda", "io", "arena", "graph", "numa", "ptx", "quant", "dist", "mla", "ssm", "splitk", "blockwise_fp8", "tma_reduce",
           "algorithms", "models", "autotune", "remote",
           "PreparedCall", "NoKernelError", "CudaError", "OutOfMemoryError", "CaptureError", "LocalityMismatchError",
           "bool", "uint8", "uint16", "uint32", "uint64", "int8", "int16", "int32", "int64", "float16", "bfloat16",
           "float32", "float64", "float8_e4m3fn", "float8_e5m2", "float8_e8m0fnu", "float8_e4m3fnuz",
           "float8_e5m2fnuz", "float4_e2m1fn_x2"]

# name -> its module (a literal dict of strings, so that scripts/testsel.py's closure follows the import below to each
# module, exactly the set the eager imports named)
_HOME = {
    "algorithms": "algorithms", "arena": "arena", "attention": "_attention", "autograd": "autograd",
    "autotune": "autotune", "blockwise_fp8": "blockwise_fp8", "compile": "_compile",
    "CompiledAttention": "_compile", "CompiledKernel": "_compile", "compile_ptx_to_cubin": "ptx",
    "create_block_mask": "_attention", "cuda": "cuda", "dist": "dist",
    "encode_tma_2d_f32": "tma_reduce", "explain": "_attention",
    "fp8_blockwise_gemm": "blockwise_fp8", "fp8_blockwise_grouped_gemm": "blockwise_fp8",
    "graph": "graph", "io": "io", "kernel": "kernel_handle", "mla": "mla",
    "MLACache": "mla", "mla_paged_decode": "mla",
    "mamba2_ssd_chunk_scan": "ssm", "mamba2_ssd_chunk_scan_bwd": "ssm", "mamba2_ssd_step": "ssm",
    "SSDWorkspace": "ssm", "SSDBwdWorkspace": "ssm",
    "gated_deltanet_chunk_scan": "ssm", "gated_deltanet_chunk_scan_bwd": "ssm", "gated_deltanet_step": "ssm",
    "GDNWorkspace": "ssm", "GDNBwdWorkspace": "ssm",
    "gated_deltaproduct_chunk_scan": "ssm", "gated_deltaproduct_chunk_scan_bwd": "ssm", "gated_deltaproduct_step": "ssm",
    "GDPWorkspace": "ssm", "GDPBwdWorkspace": "ssm",
    "models": "models", "numa": "numa", "ptx": "ptx", "quant": "quant",
    "quantize_fp8_1x128": "blockwise_fp8", "quantize_fp8_128x128": "blockwise_fp8",
    "remote": "remote", "splitk": "splitk", "SplitKWorkspace": "splitk", "choose_split_k": "splitk",
    "splitk_bf16_gemm": "splitk", "splitk_fp8_blockwise_gemm": "splitk",
    "ssm": "ssm", "tma_reduce": "tma_reduce", "tma_reduce_add_rows": "tma_reduce",
    "bfloat16": "_dtype", "bool": "_dtype", "device": "_dtype",
    "dtype": "_dtype", "float4_e2m1fn_x2": "_dtype", "float8_e4m3fn": "_dtype", "float8_e4m3fnuz": "_dtype",
    "float8_e5m2": "_dtype", "float8_e5m2fnuz": "_dtype", "float8_e8m0fnu": "_dtype", "float16": "_dtype",
    "float32": "_dtype", "float64": "_dtype", "int8": "_dtype", "int16": "_dtype", "int32": "_dtype",
    "int64": "_dtype", "uint8": "_dtype", "uint16": "_dtype", "uint32": "_dtype", "uint64": "_dtype",
    "CaptureError": "_errors", "CudaError": "_errors", "LocalityMismatchError": "_errors",
    "NativeKernel": "ptx",
    "NoKernelError": "_errors", "OutOfMemoryError": "_errors",
    "PagedKVCache": "paged_kv",
    "PreparedCall": "_prepared", "Tensor": "_tensor", "empty": "_tensor", "empty_like": "_tensor",
    "from_dlpack": "_tensor", "from_numpy": "_tensor", "full": "_tensor", "tensor": "_tensor", "zeros": "_tensor",
}


def __getattr__(name):
    home = _HOME.get(name)
    if home is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod = importlib.import_module(f"sleek.{home}")
    value = mod if home == name else getattr(mod, name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
