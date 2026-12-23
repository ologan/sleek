# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Pure-PTX 8.8 GPU token sampler runtime and kernel caches."""
from __future__ import annotations

import math
from typing import Any

import numpy as np

import sleek
from sleek import cuda as sleek_cuda
from sleek.ptx import (
    NativeKernel,
    alloc_like,
    compile_ptx_to_cubin,
    dtype_name,
    get_native_kernel,
    resolve_stream,
    resolve_target,
)

from ._sampler_ptx import (
    _INV_2POW24_HEX,
    _LOG2E_HEX,
    _NEG_INF_HEX,
    _SCALE_2POW24_HEX,
    gpu_sample_greedy_ptx,
    gpu_sample_top_k_p_ptx,
)


def _get_greedy_sampler_kernel(target: str) -> NativeKernel:
    def _compile() -> bytes:
        ptx = gpu_sample_greedy_ptx(target)
        cubin, _stats = compile_ptx_to_cubin(ptx, target=target, allow_spill=False)
        return cubin

    return get_native_kernel("serving_sampler", ("greedy", target), "sleek_gpu_sample_greedy_bf16", _compile)


def _get_topkp_sampler_kernel(target: str) -> NativeKernel:
    def _compile() -> bytes:
        ptx = gpu_sample_top_k_p_ptx(target)
        cubin, _stats = compile_ptx_to_cubin(ptx, target=target, allow_spill=False)
        return cubin

    return get_native_kernel("serving_sampler", ("topkp", target), "sleek_gpu_sample_topkp_bf16", _compile)


class GpuSampler:
    """Pure-PTX 8.8 zero-spill GPU token sampler with pre-allocated device & pinned-host token buffers.

    Eliminates ``[B, V]`` BF16->FP32 CPU logit transfers per decode step; only ``4 * B`` bytes of
    ``int32`` token IDs ever cross PCIe into pinned host memory.
    """

    def __init__(
        self,
        max_batch: int = 8,
        *,
        device: str = "cuda",
        target: str | None = None,
        locality_domain: int | None = None,
    ) -> None:
        if max_batch < 1:
            raise ValueError(f"GpuSampler: max_batch must be >= 1, got {max_batch}")
        self.max_batch = int(max_batch)
        self.device = device
        self.target = target
        self.locality_domain = int(locality_domain) if locality_domain is not None else None
        self.out_tokens_dev = sleek.zeros(
            (self.max_batch,),
            dtype=sleek.int32,
            device=device,
            locality_domain=self.locality_domain,
        )
        self.out_tokens_host = sleek.empty(
            (self.max_batch,),
            dtype=sleek.int32,
            device="cpu",
            pin_memory=True,
        )

    @staticmethod
    def _validate_logits_and_out(
        logits: sleek.Tensor,
        out_tokens: sleek.Tensor | None,
        fn_name: str,
    ) -> tuple[int, int]:
        if len(logits.shape) != 2:
            raise ValueError(f"{fn_name} expects 2-D logits [B, V], got {tuple(logits.shape)}")
        if not getattr(logits, "is_cuda", False):
            raise TypeError(f"{fn_name}: logits must live on CUDA")
        if dtype_name(logits) != "bfloat16":
            raise TypeError(f"{fn_name} expects bfloat16 logits, got {dtype_name(logits)}")
        if hasattr(logits, "is_contiguous") and not logits.is_contiguous():
            raise ValueError(f"{fn_name}: logits must be contiguous")
        B, V = int(logits.shape[0]), int(logits.shape[1])
        if out_tokens is not None:
            if len(out_tokens.shape) != 1 or int(out_tokens.shape[0]) != B:
                raise ValueError(f"{fn_name}: out_tokens shape {tuple(out_tokens.shape)} != ({B},)")
            if not getattr(out_tokens, "is_cuda", False):
                raise TypeError(f"{fn_name}: out_tokens must live on CUDA")
            if dtype_name(out_tokens) != "int32":
                raise TypeError(f"{fn_name}: out_tokens must be int32, got {dtype_name(out_tokens)}")
            if hasattr(out_tokens, "is_contiguous") and not out_tokens.is_contiguous():
                raise ValueError(f"{fn_name}: out_tokens must be contiguous")
        return B, V

    def sample_greedy(
        self,
        logits: sleek.Tensor,
        out_tokens: sleek.Tensor | None = None,
        *,
        stream: sleek_cuda.Stream | int | None = None,
    ) -> sleek.Tensor:
        """Greedy argmax sampling on GPU: ``logits[B, V] (BF16) -> int32[B]`` (CUDAGraph-safe)."""
        B, V = self._validate_logits_and_out(logits, out_tokens, "GpuSampler.sample_greedy")
        if out_tokens is None:
            out_tokens = self.out_tokens_dev[:B] if B <= self.max_batch else alloc_like(logits, (B,), dtype="int32")
        if B == 0:
            return out_tokens
        eff_target = str(resolve_target(self.target))
        eff_stream = resolve_stream(ref=logits, stream=stream)
        nk = _get_greedy_sampler_kernel(eff_target)
        nk.launch(grid=(B, 1, 1), block=(256, 1, 1), args=[logits, out_tokens, int(V)], stream=eff_stream)
        return out_tokens

    def sample_top_k_p(
        self,
        logits: sleek.Tensor,
        *,
        temperature: float = 1.0,
        top_k: int = 0,
        top_p: float = 1.0,
        seed: int = 0,
        step: int = 0,
        out_tokens: sleek.Tensor | None = None,
        stream: sleek_cuda.Stream | int | None = None,
    ) -> sleek.Tensor:
        """Temperature + exact top-k / top-p GPU sampling with deterministic ``lowbias32`` counter RNG."""
        B, V = self._validate_logits_and_out(logits, out_tokens, "GpuSampler.sample_top_k_p")
        temp = float(temperature)
        tk = int(top_k)
        tp = float(top_p)
        if not math.isfinite(temp) or temp < 0.0:
            raise ValueError(
                f"GpuSampler.sample_top_k_p: temperature must be finite and >= 0.0, got {temperature!r}"
            )
        if tk < 0:
            raise ValueError(f"GpuSampler.sample_top_k_p: top_k must be >= 0, got {top_k!r}")
        if not math.isfinite(tp) or tp < 0.0:
            raise ValueError(f"GpuSampler.sample_top_k_p: top_p must be finite and >= 0.0, got {top_p!r}")
        if temp == 0.0 or tk == 1 or tp == 0.0 or not math.isfinite(float(np.float32(1.0 / temp))):
            return self.sample_greedy(logits, out_tokens=out_tokens, stream=stream)
        if out_tokens is None:
            out_tokens = self.out_tokens_dev[:B] if B <= self.max_batch else alloc_like(logits, (B,), dtype="int32")
        if B == 0:
            return out_tokens
        eff_target = str(resolve_target(self.target))
        eff_stream = resolve_stream(ref=logits, stream=stream)
        nk = _get_topkp_sampler_kernel(eff_target)
        nk.launch(
            grid=(B, 1, 1),
            block=(256, 1, 1),
            args=[
                logits,
                out_tokens,
                ("u32", int(V)),
                float(1.0 / temp),
                ("u32", int(tk)),
                float(min(1.0, tp)),
                ("u32", int(seed) & 0xFFFFFFFF),
                ("u32", int(step) & 0xFFFFFFFF),
            ],
            stream=eff_stream,
        )
        return out_tokens

    def readback(
        self,
        count: int,
        *,
        out_tokens_dev: sleek.Tensor | None = None,
        stream: sleek_cuda.Stream | None = None,
    ) -> list[int]:
        """Copy ``count`` int32 token IDs from device into pre-allocated pinned host memory and return Python ints."""
        n = int(count)
        if n <= 0:
            return []
        src = self.out_tokens_dev[:n] if out_tokens_dev is None else out_tokens_dev[:n]
        if n <= self.max_batch:
            dst = self.out_tokens_host[:n]
            if stream is not None:
                with sleek_cuda.stream(stream):
                    dst.copy_(src, non_blocking=True)
                stream.synchronize()
            else:
                dst.copy_(src, non_blocking=False)
            return [int(x) for x in dst.numpy().tolist()]
        if stream is not None:
            stream.synchronize()
        return [int(x) for x in src.cpu().numpy().tolist()]


def sample_active_requests(
    sampler: GpuSampler,
    reqs: list[Any],
    logits_buf: sleek.Tensor,
    stream: sleek_cuda.Stream,
    *,
    greedy_already_done: bool,
) -> list[int]:
    """Sample next token per request on GPU (zero ``[B, V]`` CPU transfers)."""
    n = len(reqs)
    if n == 0:
        return []
    all_greedy = all(r.temperature <= 0.0 or r.top_k == 1 or r.top_p <= 0.0 for r in reqs)
    with sleek_cuda.stream(stream):
        if all_greedy:
            if not greedy_already_done:
                sampler.sample_greedy(
                    logits_buf[:n],
                    out_tokens=sampler.out_tokens_dev[:n],
                    stream=stream,
                )
        else:
            # Sample each row on GPU (identical params could be batched, heterogeneous params run per row)
            for idx, req in enumerate(reqs):
                row_lg = logits_buf[idx : idx + 1]
                row_out = sampler.out_tokens_dev[idx : idx + 1]
                if req.temperature <= 0.0 or req.top_k == 1 or req.top_p <= 0.0:
                    if not greedy_already_done:
                        sampler.sample_greedy(row_lg, out_tokens=row_out, stream=stream)
                else:
                    eff_seed = (
                        (req.request_id * 0x9E3779B1) & 0xFFFFFFFF
                        if req.seed is None
                        else (int(req.seed) & 0xFFFFFFFF)
                    )
                    sampler.sample_top_k_p(
                        row_lg,
                        temperature=req.temperature,
                        top_k=req.top_k,
                        top_p=req.top_p,
                        seed=eff_seed,
                        step=req._decode_step,
                        out_tokens=row_out,
                        stream=stream,
                    )
    return sampler.readback(n, stream=stream)


__all__ = [
    "GpuSampler",
    "_INV_2POW24_HEX",
    "_LOG2E_HEX",
    "_NEG_INF_HEX",
    "_SCALE_2POW24_HEX",
    "_get_greedy_sampler_kernel",
    "_get_topkp_sampler_kernel",
    "gpu_sample_greedy_ptx",
    "gpu_sample_top_k_p_ptx",
    "sample_active_requests",
]
