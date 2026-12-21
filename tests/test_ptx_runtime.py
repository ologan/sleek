# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Unit and GPU tests for public Layer-2 ``sleek.ptx`` and ``sleek.quant`` BF16 helpers."""
from __future__ import annotations

import numpy as np
import pytest
from _helpers import has_cuda, has_torch

import sleek
import sleek.ptx as spx
import sleek.quant as sq


def test_public_ptx_exports_and_no_equivariance():
    assert hasattr(sleek, "ptx")
    assert sleek.NativeKernel is spx.NativeKernel
    assert sleek.compile_ptx_to_cubin is spx.compile_ptx_to_cubin
    assert not hasattr(sleek, "equivariance")
    for name in (
        "NativeKernel",
        "alloc_like",
        "compile_ptx_to_cubin",
        "dtype_name",
        "emit_cta_reduce_sum_256",
        "emit_ld_elem",
        "emit_st_elem",
        "emit_warp_reduce_sum",
        "f32_hex",
        "find_ptxas",
        "get_native_kernel",
        "parse_ptxas_verbose",
        "parse_ptxas_version",
        "resolve_acf_provenance",
        "resolve_stream",
        "resolve_target",
    ):
        assert hasattr(spx, name), f"sleek.ptx missing {name}"


def test_dtype_name_and_quant_bf16_roundtrip():
    assert spx.dtype_name(sleek.bfloat16) == "bfloat16"
    assert spx.dtype_name("bf16") == "bfloat16"
    assert spx.dtype_name("torch.float32") == "float32"
    assert spx.dtype_name("sleek.uint8") == "uint8"
    assert spx.dtype_name(sleek.empty((2,), dtype=sleek.float32, device="cpu")) == "float32"
    with pytest.raises(TypeError):
        spx.dtype_name("not_a_dtype")

    vals = np.array([-3.5, -0.0, 0.0, 1.0, 1.5, 42.25], dtype=np.float32)
    bits = sq.f32_to_bf16_u16(vals)
    assert bits.dtype == np.uint16
    rt = sq.bf16_u16_to_f32(bits)
    assert rt.dtype == np.float32
    np.testing.assert_allclose(rt, vals, rtol=1e-2, atol=1e-5)


@pytest.mark.compile
def test_ptx_compile_and_emitters():
    ptx = "\n".join(
        [
            ".version 8.8",
            ".target sm_100f",
            ".address_size 64",
            ".visible .entry sleek_ptx_smoke(.param .u64 p_in, .param .u64 p_out) {",
            "    .reg .b16 %h0;",
            "    .reg .f32 %v;",
            "    .reg .u64 %pi, %po;",
            "    ld.param.u64 %pi, [p_in];",
            "    ld.param.u64 %po, [p_out];",
            *spx.emit_ld_elem("bfloat16", "%v", "%pi"),
            f"    add.f32 %v, %v, {spx.f32_hex(1.0)};",
            *spx.emit_st_elem("bfloat16", "%v", "%po"),
            "    ret;",
            "}",
        ]
    )
    cubin, stats = spx.compile_ptx_to_cubin(ptx, target="sm_100f", allow_spill=False)
    assert len(cubin) > 0
    assert stats["stack_bytes"] == 0
    assert stats["spill_stores"] == 0 and stats["spill_loads"] == 0


@pytest.mark.gpu
@pytest.mark.skipif(not has_cuda(), reason="CUDA required")
def test_alloc_like_and_native_kernel_gpu():
    ref = sleek.empty((4,), dtype=sleek.bfloat16, device="cuda")
    out_bf16 = spx.alloc_like(ref, (2, 3))
    out_f32 = spx.alloc_like(ref, (2, 3), "float32")
    assert isinstance(out_bf16, sleek.Tensor) and out_bf16.dtype is sleek.bfloat16 and tuple(out_bf16.shape) == (2, 3)
    assert isinstance(out_f32, sleek.Tensor) and out_f32.dtype is sleek.float32 and tuple(out_f32.shape) == (2, 3)

    if has_torch():
        import torch

        t_ref = torch.empty((4,), dtype=torch.bfloat16, device="cuda")
        t_out = spx.alloc_like(t_ref, (3, 5), "float32")
        assert isinstance(t_out, torch.Tensor) and t_out.dtype == torch.float32 and tuple(t_out.shape) == (3, 5)
        assert spx.dtype_name(t_ref) == "bfloat16"
