# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Unified CuTe DSL Layer-2 AOT GPU token sampler, 2-stage batched argmax, and device counter runtime."""
from __future__ import annotations

import ctypes
import math
import threading
from typing import Any

import numpy as np

import sleek
from sleek import _capture, _native
from sleek import cuda as sleek_cuda
from sleek._aot import compile_cute_factory_aot, load_aot_cobject
from sleek._hosted_launch import _struct_type
from sleek._tensor_checks import (
    _allocation_stream,
    _bump_version,
    _check_cuda_tensor,
    _check_not_capturing,
    _check_primary_cuda_device,
    _check_same_cuda_device,
    _check_writable,
    _cuda_device_index,
    _pick_stream_ref,
    _ranges_overlap,
    _record_foreign_stream,
)
from sleek.ptx import (
    alloc_like,
    dtype_name,
    resolve_stream,
    resolve_target,
    supports_pdl,
)

_CUTE_KERNELS_MOD = "sleek.models.serve._cute_kernels"
_ARGMAX_MAX_BLOCKS = 256
_GREEDY_TWO_STAGE_MIN_VOCAB = 4096
_MAX_GRID_Y = 65535
_MAX_INT32 = 0x7FFFFFFF

_RUNNER_LOCK = threading.Lock()
_RUNNER_CACHE: dict[tuple[int, str, str, bool], _AotCObjectRunner] = {}


def _pdl_tag(pdl: bool) -> str:
    return "" if pdl else "_nopdl"


class _AotCObjectRunner:
    """Zero-allocation thread-local C-ABI launcher for Layer-2 CuTe AOT ``_CObject`` kernels."""

    _SCALAR_CT = {
        "int32_t": ctypes.c_int32,
        "uint32_t": ctypes.c_uint32,
        "int64_t": ctypes.c_int64,
        "float": ctypes.c_float,
    }

    def __init__(self, obj: Any, name: str) -> None:
        self.obj = obj
        self.name = name
        self._pdl_safe, self._pdl_reason = _capture.pdl_verdict_for_cobject(obj)
        schema: list[tuple[str, Any, bool, bool]] = []
        # Wrapper params end with `cudaStream_t stream`.
        for p in obj.params[:-1]:
            tname = p.split()[0]
            if "_Tensor_" in p:
                fields = obj.structs[tname]
                fnames = {f[1] for f in fields}
                schema.append(
                    ("tensor", _struct_type(fields), "dynamic_shapes" in fnames, "dynamic_strides" in fnames)
                )
            else:
                ct = self._SCALAR_CT.get(tname)
                if ct is None:
                    raise RuntimeError(f"{name}: unsupported AOT scalar C type {tname!r} in param {p!r}")
                schema.append(("scalar", ct, False, False))
        self._schema = tuple(schema)
        self._n_args = len(schema)
        self._tls = threading.local()

    def _get_tls(self):
        st = getattr(self._tls, "state", None)
        if st is not None:
            return st
        slots = []
        ptrs = []
        for kind, ct, has_sh, has_st in self._schema:
            buf = ct()
            slots.append((buf, kind, has_sh, has_st))
            ptrs.append(ctypes.addressof(buf))
        c_stream = ctypes.c_void_p(0)
        c_ret = ctypes.c_int32(0)
        ptrs.append(ctypes.addressof(c_stream))
        ptrs.append(ctypes.addressof(c_ret))
        arr = (ctypes.c_void_p * len(ptrs))(*ptrs)
        st = (slots, c_stream, c_ret, arr, ctypes.addressof(arr), len(ptrs))
        self._tls.state = st
        return st

    def launch(self, args: tuple[Any, ...], *, stream: Any = None) -> None:
        if len(args) != self._n_args:
            raise RuntimeError(f"{self.name}: expected {self._n_args} args, got {len(args)}")
        slots, c_stream, c_ret, _arr, arr_addr, n_ptrs = self._get_tls()
        capturing = _capture.depth > 0
        if capturing:
            _capture.keep(self.obj)
        for val, (buf, kind, has_sh, has_st) in zip(args, slots, strict=True):
            if kind == "scalar":
                buf.value = val
            else:
                if capturing:
                    _capture.keep(val)
                buf.data = int(val.data_ptr())
                if has_sh:
                    n_el = int(val.numel())
                    buf.dynamic_shapes[0] = n_el if n_el <= 0x7FFFFFFF else 0x7FFFFFFF
                if has_st:
                    st_t = val.stride()
                    for i in range(len(buf.dynamic_strides)):
                        buf.dynamic_strides[i] = int(st_t[i]) if i < len(st_t) else 1
        if stream is None:
            st_handle = int(_native.current_stream_handle())
        elif isinstance(stream, int):
            st_handle = int(stream)
        else:
            st_handle = int(stream.cuda_stream)
        c_stream.value = st_handle
        c_ret.value = 0
        self.obj.entry(arr_addr, n_ptrs)
        if c_ret.value:
            raise RuntimeError(f"{self.name}: AOT kernel launch failed with CUDA error {c_ret.value}")
        if capturing:
            _capture.record_kernel_launch(
                self.name,
                pdl_safe=getattr(self, "_pdl_safe", False),
                reason=getattr(self, "_pdl_reason", "no pdl_lint metadata"),
                stream_handle=st_handle,
            )


def _get_serving_runner(
    kind: str,
    qualname: str,
    factory_kwargs: dict[str, Any],
    export_name: str,
    target: str,
    use_pdl: bool,
) -> _AotCObjectRunner:
    dev_id = int(_native.primary_device_ordinal())
    key = (dev_id, kind, target, use_pdl)
    runner = _RUNNER_CACHE.get(key)
    if runner is not None:
        return runner
    with _RUNNER_LOCK:
        runner = _RUNNER_CACHE.get(key)
        if runner is not None:
            return runner
        if _capture.depth > 0:
            from sleek._errors import CaptureError

            raise CaptureError(
                f"serving sampler kernel {export_name!r} was not warmed before CUDA Graph capture; "
                "warm up outside sleek.cuda.graph(...) first."
            )
        art = compile_cute_factory_aot(
            _CUTE_KERNELS_MOD,
            qualname,
            factory_kwargs=factory_kwargs,
            target=target,
            name=export_name,
            allow_spill=False,
        )
        obj = load_aot_cobject(art)
        runner = _AotCObjectRunner(obj, export_name)
        _RUNNER_CACHE[key] = runner
        return runner


def _get_greedy_sampler_runner(target: str, *, pdl: bool = True) -> _AotCObjectRunner:
    use_pdl = bool(pdl) and supports_pdl(target)
    return _get_serving_runner(
        "gpu_sample_greedy",
        "make_gpu_sample_greedy_kernel",
        {"pdl": use_pdl},
        f"sleek_serving_gpu_sample_greedy{_pdl_tag(use_pdl)}",
        target,
        use_pdl,
    )


def _get_topkp_sampler_runner(target: str, *, pdl: bool = True) -> _AotCObjectRunner:
    use_pdl = bool(pdl) and supports_pdl(target)
    return _get_serving_runner(
        "gpu_sample_top_k_p",
        "make_gpu_sample_top_k_p_kernel",
        {"pdl": use_pdl},
        f"sleek_serving_gpu_sample_top_k_p{_pdl_tag(use_pdl)}",
        target,
        use_pdl,
    )


def _get_argmax_stage1_runner(target: str, *, pdl: bool = True) -> _AotCObjectRunner:
    use_pdl = bool(pdl) and supports_pdl(target)
    return _get_serving_runner(
        "argmax_stage1",
        "make_argmax_stage1_kernel",
        {"pdl": use_pdl},
        f"sleek_serving_argmax_stage1{_pdl_tag(use_pdl)}",
        target,
        use_pdl,
    )


def _get_argmax_stage2_runner(target: str, *, step_mode: bool, pdl: bool = True) -> _AotCObjectRunner:
    use_pdl = bool(pdl) and supports_pdl(target)
    m_tag = "step" if step_mode else "batch"
    return _get_serving_runner(
        f"argmax_stage2_{m_tag}",
        "make_argmax_stage2_kernel",
        {"step_mode": bool(step_mode), "pdl": use_pdl},
        f"sleek_serving_argmax_stage2_{m_tag}{_pdl_tag(use_pdl)}",
        target,
        use_pdl,
    )


def _get_pos_add_i32_runner(target: str, *, pdl: bool = True) -> _AotCObjectRunner:
    use_pdl = bool(pdl) and supports_pdl(target)
    return _get_serving_runner(
        "pos_add_i32",
        "make_pos_add_i32_kernel",
        {"pdl": use_pdl},
        f"sleek_serving_pos_add_i32{_pdl_tag(use_pdl)}",
        target,
        use_pdl,
    )


def argmax_scratch_blocks(vocab_size: int, *, max_blocks: int = _ARGMAX_MAX_BLOCKS) -> int:
    """Return exact Stage-1 partial reduction block count (``<= max_blocks``) for ``vocab_size``.

    Allocating ``part_val[B, nb]`` (FP32) and ``part_idx[B, nb]`` (int32) with
    ``nb = argmax_scratch_blocks(vocab_size)`` sizes scratch buffers cleanly for both vectorized
    (``V % 8 == 0``, 2048 elems/block) and scalar (256 elems/block) Stage-1 scans.
    """
    if isinstance(vocab_size, bool) or not isinstance(vocab_size, (int, np.integer)):
        raise TypeError(f"argmax_scratch_blocks: vocab_size must be an int, got {type(vocab_size).__name__}")
    if isinstance(max_blocks, bool) or not isinstance(max_blocks, (int, np.integer)):
        raise TypeError(f"argmax_scratch_blocks: max_blocks must be an int, got {type(max_blocks).__name__}")
    v = int(vocab_size)
    mb = int(max_blocks)
    if v < 0:
        raise ValueError(f"argmax_scratch_blocks: vocab_size must be >= 0, got {v}")
    if mb < 1:
        raise ValueError(f"argmax_scratch_blocks: max_blocks must be >= 1, got {mb}")
    if v == 0:
        return 0
    nb_need = max(1, (v + 2047) // 2048) if (v & 7) == 0 else max(1, (v + 255) // 256)
    return min(mb, nb_need)


def _resolve_argmax_blocks(
    batch: int,
    vocab: int,
    logits_ptr: int,
    part_val: Any,
    part_idx: Any,
    max_blocks: int,
    fn_name: str,
) -> int:
    if isinstance(max_blocks, bool) or int(max_blocks) < 1:
        raise ValueError(f"{fn_name}: n_blocks must be >= 1, got {max_blocks!r}")
    mb = int(max_blocks)
    max_safe_nb = min(_MAX_INT32 // max(1, int(batch)), _MAX_INT32 // 2048)
    if mb > max_safe_nb:
        raise ValueError(
            f"{fn_name}: n_blocks={mb} exceeds safe int32 limit ({max_safe_nb}) for B={batch}"
        )
    min_req = argmax_scratch_blocks(vocab, max_blocks=mb)
    vec_ok = ((vocab & 7) == 0) and ((logits_ptr & 15) == 0)
    ideal_nb = min(mb, max(1, (vocab + 2047) // 2048)) if vec_ok else min(mb, max(1, (vocab + 255) // 256))
    pv_n = int(part_val.numel())
    pi_n = int(part_idx.numel())
    avail = min(pv_n, pi_n) // batch
    if avail < min_req:
        raise ValueError(
            f"{fn_name}: part_val/part_idx numel ({pv_n}, {pi_n}) < B * required_blocks = {batch * min_req}"
        )
    return min(ideal_nb, avail)


def pos_add_i32(
    pos_dev: Any,
    delta: int,
    *,
    count: int | None = None,
    target: str | None = None,
    stream: Any = None,
    pdl: bool = True,
) -> None:
    """In-place CUDAGraph-safe device update ``pos_dev[:count] += delta`` (signed 32-bit)."""
    fn = "pos_add_i32"
    _check_cuda_tensor("pos_dev", pos_dev, ("int32", "uint32"), fn)
    _check_writable("pos_dev", pos_dev, fn)
    _check_primary_cuda_device(_cuda_device_index(pos_dev), fn)
    if isinstance(delta, bool) or not isinstance(delta, (int, np.integer)):
        raise TypeError(f"{fn}: delta must be an int, got {type(delta).__name__}")
    d = int(delta)
    if d < -0x80000000 or d > 0x7FFFFFFF:
        raise ValueError(f"{fn}: delta={d} out of signed int32 range")
    total = int(pos_dev.numel())
    if count is None:
        n = total
    else:
        if isinstance(count, bool) or not isinstance(count, (int, np.integer)):
            raise TypeError(f"{fn}: count must be an int or None, got {type(count).__name__}")
        n = int(count)
    if n < 0 or n > total:
        raise ValueError(f"{fn}: count={n} out of bounds for pos_dev numel={total}")
    if n > (0x7FFFFFFF - 31):
        raise ValueError(f"{fn}: count={n} exceeds maximum launch count ({0x7FFFFFFF - 31})")
    if n == 0:
        return
    eff_target = str(resolve_target(target))
    eff_stream = resolve_stream(ref=pos_dev, stream=stream)
    use_pdl = bool(pdl) and supports_pdl(eff_target)
    runner = _get_pos_add_i32_runner(eff_target, pdl=use_pdl)
    with _allocation_stream(pos_dev, eff_stream) as foreign_ext:
        runner.launch((pos_dev, d, n), stream=eff_stream)
        _bump_version(pos_dev)
        _record_foreign_stream(pos_dev, foreign_ext)


def argmax_step(
    logits: Any,
    cur_tok: Any,
    pos_dev: Any,
    out_tokens: Any,
    part_val: Any,
    part_idx: Any,
    *,
    max_out: int,
    advance_pos: int = 1,
    n_blocks: int = _ARGMAX_MAX_BLOCKS,
    target: str | None = None,
    stream: Any = None,
    pdl: bool = True,
) -> None:
    """Deterministic 2-stage 128-bit BF16 argmax step for ``B >= 1`` (100% CUDAGraph-safe).

    Supports 1-D ``[max_seq]`` (``B == 1``) & 2-D ``[B, max_seq]`` ``out_tokens``, per-sequence
    ``pos_dev[B]`` (0 extra launches, race-free), and lockstep ``pos_dev[1]`` with ``B > 1``
    (Stage 2 reads ``pos_dev[0]`` read-only and follows with ``pos_add_i32`` when ``advance_pos != 0``
    for guaranteed zero cross-CTA race).
    """
    fn = "argmax_step"
    _check_cuda_tensor("logits", logits, ("bfloat16",), fn)
    _check_cuda_tensor("cur_tok", cur_tok, ("int32",), fn)
    _check_cuda_tensor("pos_dev", pos_dev, ("int32", "uint32"), fn)
    _check_cuda_tensor("out_tokens", out_tokens, ("int32",), fn)
    _check_cuda_tensor("part_val", part_val, ("float32",), fn)
    _check_cuda_tensor("part_idx", part_idx, ("int32",), fn)
    tensors = [
        ("logits", logits),
        ("cur_tok", cur_tok),
        ("pos_dev", pos_dev),
        ("out_tokens", out_tokens),
        ("part_val", part_val),
        ("part_idx", part_idx),
    ]
    dev_idx = _check_same_cuda_device(tensors, fn)
    _check_primary_cuda_device(dev_idx, fn)
    _check_writable("cur_tok", cur_tok, fn)
    _check_writable("out_tokens", out_tokens, fn)
    _check_writable("part_val", part_val, fn)
    _check_writable("part_idx", part_idx, fn)
    if _ranges_overlap(part_val, part_idx):
        raise ValueError(f"{fn}: part_val and part_idx must not overlap")

    if isinstance(advance_pos, bool) or not isinstance(advance_pos, (int, np.integer)):
        raise TypeError(f"{fn}: advance_pos must be an int, got {type(advance_pos).__name__}")
    adv = int(advance_pos)
    if adv < -0x80000000 or adv > 0x7FFFFFFF:
        raise ValueError(f"{fn}: advance_pos={adv} out of signed int32 range")
    if adv != 0:
        _check_writable("pos_dev", pos_dev, fn)

    if len(logits.shape) == 1:
        B, V = 1, int(logits.shape[0])
    elif len(logits.shape) == 2:
        B, V = int(logits.shape[0]), int(logits.shape[1])
    else:
        raise ValueError(f"{fn}: logits must be 1-D [V] or 2-D [B, V], got {tuple(logits.shape)}")
    if B > _MAX_GRID_Y:
        raise ValueError(f"{fn}: batch size B={B} exceeds CUDA gridDim.y limit ({_MAX_GRID_Y})")
    if V > _MAX_INT32:
        raise ValueError(f"{fn}: vocab size V={V} exceeds int32 limit ({_MAX_INT32})")
    if B == 0 or V == 0:
        return
    if int(cur_tok.numel()) < B:
        raise ValueError(f"{fn}: cur_tok numel {int(cur_tok.numel())} < B={B}")

    out_shape = tuple(int(v) for v in out_tokens.shape)
    if len(out_shape) == 1:
        if B != 1:
            raise ValueError(f"{fn}: out_tokens must be 2-D [B, max_seq] when B={B} > 1, got {out_shape}")
        out_stride = out_shape[0]
    elif len(out_shape) == 2:
        if out_shape[0] != B:
            raise ValueError(f"{fn}: out_tokens.shape[0]={out_shape[0]} != B={B}")
        out_stride = out_shape[1]
    else:
        raise ValueError(f"{fn}: out_tokens must be 1-D (B=1) or 2-D [B, max_seq], got {out_shape}")
    if out_stride > _MAX_INT32:
        raise ValueError(f"{fn}: out_stride={out_stride} exceeds int32 limit ({_MAX_INT32})")
    if isinstance(max_out, bool) or int(max_out) < 0 or int(max_out) > out_stride:
        raise ValueError(f"{fn}: max_out={max_out} out of bounds for out_stride={out_stride}")

    pn = int(pos_dev.numel())
    if pn == B:
        pos_per_batch = 1
        adv_s2 = adv
        post_pos_add = False
    elif pn == 1:
        pos_per_batch = 0
        adv_s2 = 0
        post_pos_add = adv != 0
    else:
        raise ValueError(f"{fn}: pos_dev numel {pn} must be 1 or B={B}")

    nb = _resolve_argmax_blocks(B, V, int(logits.data_ptr()), part_val, part_idx, n_blocks, fn)
    eff_target = str(resolve_target(target))
    stream_ref = _pick_stream_ref(tensors)
    eff_stream = resolve_stream(ref=stream_ref, stream=stream)
    use_pdl = bool(pdl) and supports_pdl(eff_target)
    r1 = _get_argmax_stage1_runner(eff_target, pdl=use_pdl)
    r2 = _get_argmax_stage2_runner(eff_target, step_mode=True, pdl=use_pdl)
    with _allocation_stream(stream_ref, eff_stream) as foreign_ext:
        r1.launch((logits, part_val, part_idx, B, V, nb), stream=eff_stream)
        r2.launch(
            (
                part_val,
                part_idx,
                cur_tok,
                pos_dev,
                out_tokens,
                B,
                nb,
                int(max_out),
                adv_s2,
                out_stride,
                pos_per_batch,
            ),
            stream=eff_stream,
        )
        if post_pos_add:
            pos_add_i32(
                pos_dev,
                adv,
                count=1,
                target=eff_target,
                stream=eff_stream,
                pdl=use_pdl,
            )
        _bump_version(cur_tok)
        _bump_version(out_tokens)
        _bump_version(part_val)
        _bump_version(part_idx)
        if adv != 0 and not post_pos_add:
            _bump_version(pos_dev)
        if foreign_ext is not None:
            for _, buf in tensors:
                _record_foreign_stream(buf, foreign_ext)


def argmax_batch(
    logits: Any,
    out_toks: Any,
    part_val: Any,
    part_idx: Any,
    *,
    n_blocks: int = _ARGMAX_MAX_BLOCKS,
    target: str | None = None,
    stream: Any = None,
    pdl: bool = True,
) -> Any:
    """Stateless deterministic 2-stage 128-bit BF16 argmax: ``logits[B, V] -> int32[B]`` (CUDAGraph-safe)."""
    fn = "argmax_batch"
    _check_cuda_tensor("logits", logits, ("bfloat16",), fn)
    _check_cuda_tensor("out_toks", out_toks, ("int32",), fn)
    _check_cuda_tensor("part_val", part_val, ("float32",), fn)
    _check_cuda_tensor("part_idx", part_idx, ("int32",), fn)
    tensors = [
        ("logits", logits),
        ("out_toks", out_toks),
        ("part_val", part_val),
        ("part_idx", part_idx),
    ]
    dev_idx = _check_same_cuda_device(tensors, fn)
    _check_primary_cuda_device(dev_idx, fn)
    _check_writable("out_toks", out_toks, fn)
    _check_writable("part_val", part_val, fn)
    _check_writable("part_idx", part_idx, fn)
    if _ranges_overlap(part_val, part_idx):
        raise ValueError(f"{fn}: part_val and part_idx must not overlap")

    if len(logits.shape) == 1:
        M, V = 1, int(logits.shape[0])
    elif len(logits.shape) == 2:
        M, V = int(logits.shape[0]), int(logits.shape[1])
    else:
        raise ValueError(f"{fn}: logits must be 1-D [V] or 2-D [B, V], got {tuple(logits.shape)}")
    if M > _MAX_GRID_Y:
        raise ValueError(f"{fn}: batch size B={M} exceeds CUDA gridDim.y limit ({_MAX_GRID_Y})")
    if V > _MAX_INT32:
        raise ValueError(f"{fn}: vocab size V={V} exceeds int32 limit ({_MAX_INT32})")
    if len(out_toks.shape) != 1 or int(out_toks.shape[0]) < M:
        raise ValueError(f"{fn}: out_toks must be 1-D with length >= {M}, got {tuple(out_toks.shape)}")
    if M == 0 or V == 0:
        return out_toks

    nb = _resolve_argmax_blocks(M, V, int(logits.data_ptr()), part_val, part_idx, n_blocks, fn)
    eff_target = str(resolve_target(target))
    stream_ref = _pick_stream_ref(tensors)
    eff_stream = resolve_stream(ref=stream_ref, stream=stream)
    use_pdl = bool(pdl) and supports_pdl(eff_target)
    r1 = _get_argmax_stage1_runner(eff_target, pdl=use_pdl)
    r2 = _get_argmax_stage2_runner(eff_target, step_mode=False, pdl=use_pdl)
    with _allocation_stream(stream_ref, eff_stream) as foreign_ext:
        r1.launch((logits, part_val, part_idx, M, V, nb), stream=eff_stream)
        r2.launch((part_val, part_idx, out_toks, M, nb), stream=eff_stream)
        _bump_version(out_toks)
        _bump_version(part_val)
        _bump_version(part_idx)
        if foreign_ext is not None:
            for _, buf in tensors:
                _record_foreign_stream(buf, foreign_ext)
    return out_toks


class GpuSampler:
    """CuTe DSL AOT zero-spill GPU token sampler with pre-allocated device & pinned-host token buffers.

    Eliminates ``[B, V]`` BF16->FP32 CPU logit transfers per decode step; only ``4 * B`` bytes of
    ``int32`` token IDs ever cross PCIe into pinned host memory. For large vocabularies
    (``V >= 4096``), ``sample_greedy`` routes through the 2-stage 128-bit batched argmax using
    pre-allocated ``2 KiB/row`` scratch buffers (100% CUDAGraph-safe).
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
        # Pre-allocated 2-stage argmax scratch (2 KiB/row: 256 FP32 + 256 int32 per batch row)
        self.argmax_part_val = sleek.empty(
            (self.max_batch, _ARGMAX_MAX_BLOCKS),
            dtype=sleek.float32,
            device=device,
            locality_domain=self.locality_domain,
        )
        self.argmax_part_idx = sleek.empty(
            (self.max_batch, _ARGMAX_MAX_BLOCKS),
            dtype=sleek.int32,
            device=device,
            locality_domain=self.locality_domain,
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
        if B > _MAX_GRID_Y:
            raise ValueError(f"{fn_name}: batch size B={B} exceeds CUDA gridDim.y limit ({_MAX_GRID_Y})")
        if V <= 0:
            raise ValueError(f"{fn_name}: vocab size V must be >= 1, got {V}")
        if V > _MAX_INT32:
            raise ValueError(f"{fn_name}: vocab size V={V} exceeds int32 limit")
        dev_items: list[tuple[str, Any]] = [("logits", logits)]
        if out_tokens is not None:
            if len(out_tokens.shape) != 1 or int(out_tokens.shape[0]) != B:
                raise ValueError(f"{fn_name}: out_tokens shape {tuple(out_tokens.shape)} != ({B},)")
            if not getattr(out_tokens, "is_cuda", False):
                raise TypeError(f"{fn_name}: out_tokens must live on CUDA")
            if dtype_name(out_tokens) != "int32":
                raise TypeError(f"{fn_name}: out_tokens must be int32, got {dtype_name(out_tokens)}")
            if hasattr(out_tokens, "is_contiguous") and not out_tokens.is_contiguous():
                raise ValueError(f"{fn_name}: out_tokens must be contiguous")
            _check_writable("out_tokens", out_tokens, fn_name)
            dev_items.append(("out_tokens", out_tokens))
        dev_idx = _check_same_cuda_device(dev_items, fn_name)
        _check_primary_cuda_device(dev_idx, fn_name)
        return B, V

    def sample_greedy(
        self,
        logits: sleek.Tensor,
        out_tokens: sleek.Tensor | None = None,
        *,
        stream: sleek_cuda.Stream | int | None = None,
        pdl: bool = True,
    ) -> sleek.Tensor:
        """Greedy argmax sampling on GPU: ``logits[B, V] (BF16) -> int32[B]`` (CUDAGraph-safe)."""
        fn = "GpuSampler.sample_greedy"
        B, V = self._validate_logits_and_out(logits, out_tokens, fn)
        eff_target = str(resolve_target(self.target))
        stream_ref = _pick_stream_ref([("logits", logits), ("out_tokens", out_tokens)])
        eff_stream = resolve_stream(ref=stream_ref, stream=stream)
        use_pdl = bool(pdl) and supports_pdl(eff_target)

        if out_tokens is None:
            if B <= self.max_batch:
                out_tokens = self.out_tokens_dev[:B]
            else:
                _check_not_capturing(
                    fn,
                    "output token buffer",
                    hint=f"construct GpuSampler(max_batch>={B}) or pass pre-allocated out_tokens before capture",
                )
                with _allocation_stream(logits, eff_stream) as foreign_ext:
                    out_tokens = alloc_like(logits, (B,), dtype="int32")
                    _record_foreign_stream(out_tokens, foreign_ext)
        if B == 0:
            return out_tokens

        if V >= _GREEDY_TWO_STAGE_MIN_VOCAB:
            if B <= self.max_batch:
                part_val = self.argmax_part_val[:B]
                part_idx = self.argmax_part_idx[:B]
            else:
                _check_not_capturing(
                    fn,
                    "argmax scratch buffers",
                    hint=f"construct GpuSampler(max_batch>={B}) before CUDAGraph capture",
                )
                nb = argmax_scratch_blocks(V)
                with _allocation_stream(logits, eff_stream) as foreign_ext:
                    part_val = alloc_like(logits, (B, nb), dtype="float32")
                    part_idx = alloc_like(logits, (B, nb), dtype="int32")
                    _record_foreign_stream(part_val, foreign_ext)
                    _record_foreign_stream(part_idx, foreign_ext)
            return argmax_batch(
                logits,
                out_tokens,
                part_val,
                part_idx,
                target=eff_target,
                stream=eff_stream,
                pdl=use_pdl,
            )

        runner = _get_greedy_sampler_runner(eff_target, pdl=use_pdl)
        with _allocation_stream(stream_ref, eff_stream) as foreign_ext:
            runner.launch((logits, out_tokens, B, int(V)), stream=eff_stream)
            _bump_version(out_tokens)
            if foreign_ext is not None:
                _record_foreign_stream(logits, foreign_ext)
                _record_foreign_stream(out_tokens, foreign_ext)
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
        pdl: bool = True,
    ) -> sleek.Tensor:
        """Temperature + exact top-k / top-p GPU sampling with deterministic ``lowbias32`` counter RNG."""
        fn = "GpuSampler.sample_top_k_p"
        B, V = self._validate_logits_and_out(logits, out_tokens, fn)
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
        if temp == 0.0:
            return self.sample_greedy(logits, out_tokens=out_tokens, stream=stream, pdl=pdl)
        with np.errstate(over="ignore", under="ignore"):
            inv_t_f32 = float(np.float32(1.0 / temp))
        if inv_t_f32 <= 0.0 or inv_t_f32 < float(np.finfo(np.float32).tiny):
            raise ValueError(
                f"GpuSampler.sample_top_k_p: temperature={temperature!r} is too large "
                "(1.0 / temperature underflows in float32)"
            )
        if tk == 1 or tp == 0.0 or not math.isfinite(inv_t_f32):
            return self.sample_greedy(logits, out_tokens=out_tokens, stream=stream, pdl=pdl)
        eff_target = str(resolve_target(self.target))
        stream_ref = _pick_stream_ref([("logits", logits), ("out_tokens", out_tokens)])
        eff_stream = resolve_stream(ref=stream_ref, stream=stream)
        use_pdl = bool(pdl) and supports_pdl(eff_target)
        if out_tokens is None:
            if B <= self.max_batch:
                out_tokens = self.out_tokens_dev[:B]
            else:
                _check_not_capturing(
                    fn,
                    "output token buffer",
                    hint=f"construct GpuSampler(max_batch>={B}) or pass pre-allocated out_tokens before capture",
                )
                with _allocation_stream(logits, eff_stream) as foreign_ext:
                    out_tokens = alloc_like(logits, (B,), dtype="int32")
                    _record_foreign_stream(out_tokens, foreign_ext)
        if B == 0:
            return out_tokens
        eff_tk = 0 if tk >= V else tk
        runner = _get_topkp_sampler_runner(eff_target, pdl=use_pdl)
        with _allocation_stream(stream_ref, eff_stream) as foreign_ext:
            runner.launch(
                (
                    logits,
                    out_tokens,
                    B,
                    int(V),
                    inv_t_f32,
                    int(eff_tk),
                    float(min(1.0, tp)),
                    int(seed) & 0xFFFFFFFF,
                    int(step) & 0xFFFFFFFF,
                ),
                stream=eff_stream,
            )
            _bump_version(out_tokens)
            if foreign_ext is not None:
                _record_foreign_stream(logits, foreign_ext)
                _record_foreign_stream(out_tokens, foreign_ext)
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
    "_CUTE_KERNELS_MOD",
    "_get_serving_runner",
    "_pdl_tag",
    "argmax_batch",
    "argmax_scratch_blocks",
    "argmax_step",
    "pos_add_i32",
    "sample_active_requests",
]
