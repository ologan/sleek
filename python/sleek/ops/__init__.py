# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""``sleek.ops``: unified L3 umbrella over Blackwell feature libraries and explicit basic ops.

Exposes established algorithm-family libraries (``ssm``, ``splitk``, ``blockwise_fp8``,
``tma_reduce``, ``mla``, ``paged_kv``, ``algorithms``) alongside explicit CuTe DSL AOT
basic ops (``cast``, ``copy_strided``, ``gather_rows``). All resolution is lazy (PEP 562)
so importing ``sleek.ops`` loads nothing beyond the standard library.
"""
from __future__ import annotations

import importlib

_HOME: dict[str, str] = {
    # L3 feature subpackages
    "algorithms": "algorithms",
    "blockwise_fp8": "blockwise_fp8",
    "mla": "mla",
    "paged_kv": "paged_kv",
    "splitk": "splitk",
    "ssm": "ssm",
    "tma_reduce": "tma_reduce",
    # Explicit basic device ops (CuTe DSL AOT)
    "cast": "ops._basic",
    "copy_strided": "ops._basic",
    "gather_rows": "ops._basic",
    # Promoted algorithm-family primitives (moved out of top-level sleek.__all__)
    "PagedKVCache": "paged_kv",
    "gather_paged_kv": "paged_kv",
    "paged_kv_decode": "paged_kv",
    "paged_kv_decode_scratch_shapes": "paged_kv",
    "paged_kv_prefill": "paged_kv",
    "resolve_paged_kv_splits": "paged_kv",
    "rope_and_write_paged_kv": "paged_kv",
    "write_and_decode_paged_kv": "paged_kv",
    "MLACache": "mla",
    "mla_paged_decode": "mla",
    "SSDWorkspace": "ssm",
    "SSDBwdWorkspace": "ssm",
    "mamba2_ssd_chunk_scan": "ssm",
    "mamba2_ssd_chunk_scan_bwd": "ssm",
    "mamba2_ssd_step": "ssm",
    "GDNWorkspace": "ssm",
    "GDNBwdWorkspace": "ssm",
    "gated_deltanet_chunk_scan": "ssm",
    "gated_deltanet_chunk_scan_bwd": "ssm",
    "gated_deltanet_step": "ssm",
    "GDPWorkspace": "ssm",
    "GDPBwdWorkspace": "ssm",
    "gated_deltaproduct_chunk_scan": "ssm",
    "gated_deltaproduct_chunk_scan_bwd": "ssm",
    "gated_deltaproduct_step": "ssm",
    "SplitKWorkspace": "splitk",
    "choose_split_k": "splitk",
    "splitk_bf16_gemm": "splitk",
    "splitk_fp8_blockwise_gemm": "splitk",
    "quantize_fp8_1x128": "blockwise_fp8",
    "quantize_fp8_128x128": "blockwise_fp8",
    "fp8_blockwise_gemm": "blockwise_fp8",
    "fp8_blockwise_grouped_gemm": "blockwise_fp8",
    "tma_reduce_add_rows": "tma_reduce",
    "encode_tma_2d_f32": "tma_reduce",
}

__all__ = sorted(_HOME)


def __getattr__(name: str):
    home = _HOME.get(name)
    if home is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod = importlib.import_module(f"sleek.{home}")
    val = mod if home == name else getattr(mod, name)
    globals()[name] = val
    return val


def __dir__():
    return sorted(set(globals()) | set(__all__))
