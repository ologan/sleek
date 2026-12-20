# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Zero-friction AOT compilation and callable wrappers (``sleek.compile``).

Compiles any Sleek ``@kernel`` ``Program``, ``AttentionVariant``, ``ExternalKernel``, or catalog
program name once on CPU into the content-addressed ``.so`` cache, runs ``sleek-ptx`` fence lint
and ``0 B`` local-memory stack preflight, and returns a directly callable object accepting both
``sleek.Tensor`` and ``torch.Tensor`` (zero-copy, with zero ``import torch`` in core Sleek).
"""
from __future__ import annotations

import ctypes
import math
import sys
import threading
from pathlib import Path
from typing import Any

from ._hosted_launch import (
    Launch,
    _CObject,
    _is_foreign_cuda_tensor,
    _launch_mac,
    _torch_current_stream_handle,
    check_arguments,
    extent_refusal,
    known_manifest,
)

_COMPILE_LOCK = threading.Lock()
_BWD_OBJS_CACHE: dict[str, dict[str, _CObject]] = {}


def _resolve_default_target(target: str | None) -> str:
    if target is not None:
        return str(target)
    from . import hosted as _hosted

    eff = _hosted.resolve_target(None, fallback="sm_100f")
    return str(eff or "sm_100f")


def _alloc_like(ref_tensor: Any, shape: tuple[int, ...], dtype_name: str):
    """Allocate a CUDA tensor matching ``ref_tensor``'s framework (``sleek.Tensor`` or ``torch.Tensor``)."""
    if _is_foreign_cuda_tensor(ref_tensor):
        torch = sys.modules["torch"]
        dt_map = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
            "int32": torch.int32,
            "uint8": torch.uint8,
        }
        return torch.empty(shape, dtype=dt_map[dtype_name], device=ref_tensor.device)
    import sleek

    dt_obj = getattr(sleek, dtype_name)
    return sleek.empty(shape, dtype=dt_obj, device="cuda")


def _to_device_like(ref_tensor: Any, np_arr: Any):
    """Move a NumPy array to CUDA matching ``ref_tensor``'s framework (zero ``import torch`` when unused)."""
    if hasattr(np_arr, "is_cuda") and np_arr.is_cuda:
        return np_arr
    import numpy as np

    arr = np.ascontiguousarray(np_arr)
    if _is_foreign_cuda_tensor(ref_tensor):
        torch = sys.modules["torch"]
        return torch.from_numpy(arr).to(device=ref_tensor.device, non_blocking=False)
    import sleek

    return sleek.from_numpy(arr).to("cuda")


def _call_raw_cobject(obj: _CObject, arg_values: list[Any], *, stream: int | None, is_foreign: bool) -> None:
    """Invoke a standalone exported CuTe DSL ``_CObject`` (such as an ``attn_bwd`` stage) with positional args."""
    from . import _native

    keep: list[Any] = []
    ptrs: list[int] = []
    params = obj.params
    # Header params end with `(stream, ret)` or `stream` — match positional args against non-stream params.
    if len(arg_values) > len(params):
        raise RuntimeError(f"sleek.compile: expected at most {len(params)} args, got {len(arg_values)}")

    for p, val in zip(params, arg_values, strict=False):
        tname = p.split()[0]
        if "_Tensor_" in p:
            s = _build_tensor_struct(obj.structs[tname], val)
            keep.append(s)
            keep.append(val)
            ptrs.append(ctypes.addressof(s))
        elif "float" in tname:
            cv = ctypes.c_float(float(val))
            keep.append(cv)
            ptrs.append(ctypes.addressof(cv))
        elif "int64" in tname:
            cv = ctypes.c_int64(int(val))
            keep.append(cv)
            ptrs.append(ctypes.addressof(cv))
        elif "uint32" in tname:
            cv = ctypes.c_uint32(int(val))
            keep.append(cv)
            ptrs.append(ctypes.addressof(cv))
        else:
            cv = ctypes.c_int32(int(val))
            keep.append(cv)
            ptrs.append(ctypes.addressof(cv))

    st_handle = int(stream) if stream is not None else (
        _torch_current_stream_handle() if is_foreign else None
    )
    if st_handle is None:
        st_handle = _native.current_stream_handle()
    c_stream = ctypes.c_void_p(st_handle)
    c_ret = ctypes.c_int32(0)
    keep.extend([c_stream, c_ret])
    ptrs.extend([ctypes.addressof(c_stream), ctypes.addressof(c_ret)])
    arr = (ctypes.c_void_p * len(ptrs))(*ptrs)
    keep.append(arr)
    obj.entry(ctypes.addressof(arr), len(ptrs))
    if c_ret.value:
        raise RuntimeError(f"sleek.compile: kernel stage launch failed with status {c_ret.value}")


def _build_tensor_struct(fields: list[tuple[str, str, int]], t: Any):
    from ._hosted_launch import _struct_type

    s = _struct_type(fields)()
    s.data = int(t.data_ptr())
    fnames = {f[1] for f in fields}
    shp = [int(x) for x in t.shape]
    st = [int(x) for x in t.stride()]
    if "dynamic_shapes" in fnames:
        for i in range(len(s.dynamic_shapes)):
            s.dynamic_shapes[i] = shp[i] if i < len(shp) else 1
    if "dynamic_strides" in fnames:
        # Compact stride_order=(ndim-1, ..., 0): innermost stride (1) is static; outer strides are dynamic.
        dyn = st[:-1] if len(st) > len(s.dynamic_strides) else st
        for i in range(len(s.dynamic_strides)):
            s.dynamic_strides[i] = dyn[i] if i < len(dyn) else 1
    return s


class CompiledKernel:
    """Directly callable CPU-AOT-compiled Sleek kernel (accepts ``sleek.Tensor`` or ``torch.Tensor``)."""

    def __init__(
        self,
        artifact: Any,
        *,
        program: Any = None,
        allow_spill: bool = False,
    ) -> None:
        self.artifact = artifact
        self.program = program
        self.name = str(artifact.name)
        self.target = str(artifact.target)
        self.manifest = known_manifest(artifact.load_manifest())
        self._allow_spill = bool(allow_spill)
        self._obj: _CObject | None = None
        self._obj_lock = threading.Lock()
        self._raster = any(a["name"] == "raster_m" for a in self.manifest.get("launch_arguments", ()))
        self._mac = any(a["name"] == "max_active_clusters" for a in self.manifest.get("launch_arguments", ()))

    def _ensure_loaded(self) -> _CObject:
        if self._obj is None:
            with self._obj_lock:
                if self._obj is None:
                    self._obj = _CObject(
                        self.artifact.so_path,
                        self.artifact.header_path.read_text(encoding="utf-8"),
                    )
        return self._obj

    def inspect(self):
        """Return CPU static ``InspectionReport`` (``REG``, ``STACK``, SASS mix, ``fence_lint``, GLIBC)."""
        from .dsl.inspect import inspect_artifact

        return inspect_artifact(
            self.artifact,
            max_stack_bytes=(-1 if self._allow_spill else 0),
        )

    def refusal(self, **dims) -> str | None:
        """Return why ``dims`` would be refused by the manifest extent contract, or ``None``."""
        return extent_refusal(self.manifest, dims)

    def prepare(self, raster: str = "N", **tensors) -> Launch:
        """Validate every argument against the manifest and return a zero-overhead prepared ``Launch``."""
        self._ensure_loaded()
        _, plan = check_arguments(self.manifest, tensors)
        extra = ([_launch_mac(self.manifest)] if self._mac else []) + ([1 if raster == "M" else 0] if self._raster else [])
        return Launch(self, plan, extra)

    def __call__(self, raster: str = "N", *, stream: int | None = None, **tensors) -> None:
        self.prepare(raster, **tensors)(stream=stream)

    def __repr__(self) -> str:
        return (
            f"CompiledKernel({self.name!r}, target={self.target!r}, "
            f"regs={self.artifact.regs}, stack={self.artifact.stack_bytes}B)"
        )


class CompiledAttention:
    """Directly callable 4-D / 3-D FlashAttention + FlexAttention kernel with lazy ``tcgen05`` backward."""

    def __init__(
        self,
        variant: Any,
        *,
        target: str,
        fwd_kernel: CompiledKernel,
        plan: Any,
        allow_spill: bool = False,
        cache_dir: str | Path | None = None,
    ) -> None:
        self.variant = variant
        self.target = str(target)
        self.fwd_kernel = fwd_kernel
        self.plan = plan
        self.artifact = fwd_kernel.artifact
        self.name = str(fwd_kernel.name)
        self._allow_spill = bool(allow_spill)
        self._cache_dir = cache_dir
        self._bwd_cache: dict[tuple[bool, int | None], tuple[Any, dict[str, _CObject]]] = {}
        self._bwd_lock = threading.Lock()

        # Resolve physical forward tile geometry for BlockMask adaptation
        br, bc, _ = plan["attn.tile_qkv"]
        is_tc = str(plan.get("mma_op", "")).startswith("tcgen05.")
        is_ring = bool(plan.get("tcgen05.attn_ring_pipeline", False))
        cta_group = int(plan.get("tcgen05.attn_cta_group", 1))
        if is_tc and is_ring:
            self.q_block_size = 512 if cta_group == 2 else 256
        elif is_tc:
            self.q_block_size = int(br)
        else:
            self.q_block_size = int(br)
        self.kv_block_size = int(bc)

    def inspect(self):
        return self.fwd_kernel.inspect()

    def _prepare_block_mask_fwd(self, block_mask: Any, *, B: int, Hq: int, T: int, TKV: int, doc_id: Any, ref: Any):
        from .dsl.block_mask import BlockMask, create_block_mask, document_block_mask

        bm = block_mask
        if bm is None:
            if self.variant.doc_mask and doc_id is not None:
                doc_np = doc_id.cpu().numpy() if hasattr(doc_id, "cpu") else doc_id
                bm = document_block_mask(
                    doc_id=doc_np,
                    causal=self.variant.causal,
                    window=int(self.variant.window),
                    q_block_size=self.q_block_size,
                    kv_block_size=self.kv_block_size,
                )
            elif self.variant.mask_mod is not None:
                bm = create_block_mask(
                    self.variant.mask_mod,
                    B=B,
                    H=Hq,
                    Q_LEN=T,
                    KV_LEN=TKV,
                    q_block_size=self.q_block_size,
                    kv_block_size=self.kv_block_size,
                )
            else:
                raise ValueError(
                    f"{self.name}: variant has block_mask=True; pass block_mask=... (or doc_id=... / mask_mod=...)"
                )
        if not isinstance(bm, BlockMask):
            raise TypeError(f"Expected BlockMask, got {type(bm).__name__}")
        bm_adapted = bm.adapt(self.q_block_size, self.kv_block_size)
        bm_b, bm_h, n_qb = bm_adapted.kv_num_blocks.shape
        mkv = bm_adapted.kv_indices.shape[-1]
        nb_flat = bm_adapted.kv_num_blocks.reshape(-1)
        idx_2d = bm_adapted.kv_indices.reshape(-1, mkv)
        bm_b_stride = bm_h if bm_b > 1 else 0
        bm_h_stride = 1 if bm_h > 1 else 0
        return (
            _to_device_like(ref, nb_flat),
            _to_device_like(ref, idx_2d),
            int(bm_b_stride),
            int(bm_h_stride),
            int(n_qb),
        )

    def __call__(
        self,
        q: Any,
        k: Any,
        v: Any,
        *,
        scale: float | None = None,
        window: int | None = None,
        q_offset: int = 0,
        block_mask: Any = None,
        doc_id: Any = None,
        head_bias: Any = None,
        out: Any = None,
        lse: Any = None,
        return_lse: bool = False,
        stream: int | None = None,
    ):
        """Run forward attention on 4-D ``(B, H, T, D)`` (batched) or 3-D ``(T, H, D)`` CUDA tensors."""
        batched = bool(self.variant.batched)
        if batched:
            if q.dim() != 4 or k.dim() != 4 or v.dim() != 4:
                raise ValueError(
                    f"{self.name}: batched=True expects 4-D (B, H, T, D) tensors, got q={tuple(q.shape)}"
                )
            B, Hq, T, D = (int(x) for x in q.shape)
            Bk, Hkv, TKV, Dk = (int(x) for x in k.shape)
            if (Bk, Dk) != (B, D) or tuple(int(x) for x in v.shape) != (B, Hkv, TKV, D):
                raise ValueError(f"{self.name}: incompatible q/k/v shapes {tuple(q.shape)}, {tuple(k.shape)}, {tuple(v.shape)}")
            o_t = out if out is not None else _alloc_like(q, (B, Hq, T, D), "bfloat16")
            lse_t = lse if lse is not None else _alloc_like(q, (B, Hq, T), "float32")
            q_view = q.reshape((B * Hq * T, D))
            k_view = k.reshape((B * Hkv * TKV, D))
            v_view = v.reshape((B * Hkv * TKV, D))
            o_view = o_t.reshape((B * Hq * T, D))
            lse_view = lse_t.reshape((B * Hq, T))
        else:
            if q.dim() == 4:
                if int(q.shape[0]) != 1:
                    raise ValueError(
                        f"{self.name}: compiled with batched=False (3-D); pass B=1 or set AttentionVariant(..., batched=True)"
                    )
                # Accept (1, H, T, D) only if caller transposes or uses batched=True
                raise ValueError(
                    f"{self.name}: compiled with batched=False expecting 3-D (T, H, D); use AttentionVariant(..., batched=True) for 4-D (B, H, T, D)"
                )
            B = 1
            T, Hq, D = (int(x) for x in q.shape)
            TKV, Hkv, _ = (int(x) for x in k.shape)
            o_t = out if out is not None else _alloc_like(q, (T, Hq, D), "bfloat16")
            lse_t = lse if lse is not None else _alloc_like(q, (T, Hq), "float32")
            q_view = q.reshape((T, Hq * D))
            k_view = k.reshape((TKV, Hkv * D))
            v_view = v.reshape((TKV, Hkv * D))
            o_view = o_t.reshape((T, Hq * D))
            lse_view = lse_t

        eff_scale = float(scale) if scale is not None else (1.0 / math.sqrt(float(D)))
        eff_win = int(self.variant.window if window is None else window)
        kwargs: dict[str, Any] = {
            "q": q_view,
            "k": k_view,
            "v": v_view,
            "o": o_view,
            "lse": lse_view,
            "t_len": int(T),
            "tkv": int(TKV),
            "h_q": int(Hq),
            "h_kv": int(Hkv),
            "q_offset": int(q_offset),
            "window": int(eff_win),
            "scale": float(eff_scale),
        }
        if batched:
            kwargs["batch_size"] = int(B)
        if self.variant.block_mask:
            nb_d, idx_d, bm_bs, bm_hs, n_qb = self._prepare_block_mask_fwd(
                block_mask, B=B, Hq=Hq, T=T, TKV=TKV, doc_id=doc_id, ref=q
            )
            kwargs["kv_num_blocks"] = nb_d
            kwargs["kv_indices"] = idx_d
            kwargs["bm_b_stride"] = bm_bs
            kwargs["bm_h_stride"] = bm_hs
            kwargs["n_q_blocks"] = n_qb
        if self.variant.doc_mask:
            if doc_id is None:
                raise ValueError(f"{self.name}: doc_mask=True requires doc_id tensor (shape {(B, T)})")
            did = _to_device_like(q, doc_id)
            kwargs["doc_id"] = did.reshape((B, T)) if did.dim() == 1 else did
        if self.variant.head_bias:
            if head_bias is None:
                raise ValueError(f"{self.name}: head_bias=True requires head_bias tensor (shape {(Hq,)})")
            kwargs["head_bias"] = _to_device_like(q, head_bias).reshape((Hq,))

        self.fwd_kernel(stream=stream, **kwargs)
        return (o_t, lse_t) if return_lse else o_t

    def _ensure_bwd(self, *, nondet_dq: bool = False, cta_group: int | None = None, load_objects: bool = True):
        from .dsl._core.base import EmitError, Where

        if self.target.startswith("sm_12"):
            raise EmitError(
                "E-TARGET",
                f"{self.name}: tcgen05 attention backward requires datacenter Blackwell (sm_100f/sm_103f), not {self.target}",
                Where.here(),
                "run backward on B200 (sm_100f) or B300 (sm_103f), or via sleek.remote.Executor('modal:B200')",
            )
        key = (bool(nondet_dq), cta_group)
        got = self._bwd_cache.get(key)
        if got is not None and (not load_objects or got[1] is not None):
            return got
        with self._bwd_lock:
            got = self._bwd_cache.get(key)
            if got is not None and (not load_objects or got[1] is not None):
                return got
            from .remote.attn_bwd import compile_attention_bwd_aot, preflight_attention_bwd

            bwd_art = got[0] if got is not None else compile_attention_bwd_aot(
                self.variant,
                target=self.target,
                cta_group=cta_group,
                nondet_dq=nondet_dq,
                cache_dir=self._cache_dir,
            )
            pf = preflight_attention_bwd(bwd_art, allow_spill=self._allow_spill)
            if not pf.ok:
                raise RuntimeError(f"sleek.compile: backward preflight failed for {self.name}: {'; '.join(pf.errors)}")
            if not load_objects:
                self._bwd_cache[key] = (bwd_art, None)
                return bwd_art, None
            objs: dict[str, _CObject] = {}
            for st_name in ("preprocess", "main_bwd", "dq_postprocess"):
                st = bwd_art.stages[st_name]
                ck = f"{bwd_art.cache_key}:{st_name}"
                co = _BWD_OBJS_CACHE.get(ck)
                if co is None:
                    co = _CObject(Path(st["so_path"]), Path(st["header_path"]).read_text(encoding="utf-8"))
                    _BWD_OBJS_CACHE[ck] = co
                objs[st_name] = co
            self._bwd_cache[key] = (bwd_art, objs)
            return bwd_art, objs

    def backward(
        self,
        q: Any,
        k: Any,
        v: Any,
        o: Any,
        lse: Any,
        do: Any,
        *,
        scale: float | None = None,
        block_mask: Any = None,
        doc_id: Any = None,
        head_bias: Any = None,
        nondet_dq: bool = False,
        cta_group: int | None = None,
        out: tuple[Any, Any, Any] | None = None,
        scratch: tuple[Any, Any, Any, Any] | None = None,
        stream: int | None = None,
    ):
        """Run verified 3-kernel ``tcgen05`` backward on 4-D ``(B, H, T, D)`` tensors -> ``(dq, dk, dv)``.

        Pass pre-allocated ``out=(dq, dk, dv)`` and ``scratch=(lse_log2, delta, dq_accum, dq_sem)``
        for zero-allocation static-slab / CUDA-graph execution.
        """
        bwd_art, objs = self._ensure_bwd(nondet_dq=nondet_dq, cta_group=cta_group)
        B, Hq, T, D = (int(x) for x in q.shape)
        _, Hkv, TKV, _ = (int(x) for x in k.shape)
        if T != TKV:
            raise ValueError(f"{self.name} backward currently requires T == TKV, got T={T}, TKV={TKV}")
        eff_scale = float(scale) if scale is not None else (1.0 / math.sqrt(float(D)))
        is_foreign = _is_foreign_cuda_tensor(q)

        if scratch is not None:
            lse_log2, delta, dq_accum, dq_sem = scratch
        else:
            lse_log2 = _alloc_like(q, (B, Hq, T), "float32")
            delta = _alloc_like(q, (B, Hq, T), "float32")
            dq_accum = _alloc_like(q, (B, Hq, T, D), "float32")
            qb = (T + 127) // 128
            dq_sem = None
            if not nondet_dq:
                sem_shape = (B, Hq, qb, 2) if bwd_art.cta_group == 2 else (B, Hq, qb)
                dq_sem = _alloc_like(q, sem_shape, "int32")

        if out is not None:
            dq, dk, dv = out
        else:
            dq = _alloc_like(q, (B, Hq, T, D), "bfloat16")
            dk = _alloc_like(q, (B, Hkv, T, D), "bfloat16")
            dv = _alloc_like(q, (B, Hkv, T, D), "bfloat16")

        # Stage 1: preprocess (computes delta, lse_log2 = lse * log2(e), zeroes dq_accum [& dq_sem])
        # Header parameter order: (do, o, lse, delta, lse_log2, dq_accum[, dq_sem], B, T, Hq, Hkv)
        pre_args: list[Any] = [do, o, lse, delta, lse_log2, dq_accum]
        if not nondet_dq:
            pre_args.append(dq_sem)
        pre_args.extend([B, T, Hq, Hkv])
        _call_raw_cobject(objs["preprocess"], pre_args, stream=stream, is_foreign=is_foreign)

        # Stage 2: main 5-MMA tcgen05 backward
        main_args: list[Any] = [q, k, v, do, lse_log2, delta, dq_accum, dk, dv]
        if not nondet_dq:
            main_args.append(dq_sem)
        if self.variant.block_mask:
            from .dsl.block_mask import BlockMask, create_block_mask, document_block_mask

            bwd_kv_blk = 256 if bwd_art.cta_group == 2 else 128
            bm = block_mask
            if bm is None:
                if self.variant.doc_mask and doc_id is not None:
                    doc_np = doc_id.cpu().numpy() if hasattr(doc_id, "cpu") else doc_id
                    bm = document_block_mask(
                        doc_id=doc_np,
                        causal=self.variant.causal,
                        window=int(self.variant.window),
                        q_block_size=128,
                        kv_block_size=bwd_kv_blk,
                    )
                elif self.variant.mask_mod is not None:
                    bm = create_block_mask(
                        self.variant.mask_mod,
                        B=B,
                        H=Hq,
                        Q_LEN=T,
                        KV_LEN=T,
                        q_block_size=128,
                        kv_block_size=bwd_kv_blk,
                    )
                else:
                    raise ValueError(f"{self.name} backward: block_mask=True requires block_mask=...")
            if not isinstance(bm, BlockMask):
                raise TypeError(f"Expected BlockMask, got {type(bm).__name__}")
            bm_bwd = bm.adapt(128, bwd_kv_blk, h_kv=Hkv)
            bm_b, bm_h, n_kvb = bm_bwd.q_num_blocks.shape
            mqb = bm_bwd.q_indices.shape[-1]
            q_nb_d = _to_device_like(q, bm_bwd.q_num_blocks.reshape(-1))
            q_idx_d = _to_device_like(q, bm_bwd.q_indices.reshape(-1, mqb))
            main_args.extend([q_nb_d, q_idx_d])
            if not nondet_dq:
                q_sem_d = _to_device_like(q, bm_bwd.q_sem_ranks.reshape(-1, mqb))
                main_args.append(q_sem_d)
        if self.variant.doc_mask:
            if doc_id is None:
                raise ValueError(f"{self.name} backward: doc_mask=True requires doc_id")
            did = _to_device_like(q, doc_id)
            main_args.append(did.reshape((B, T)) if did.dim() == 1 else did)
        if self.variant.head_bias:
            if head_bias is None:
                raise ValueError(f"{self.name} backward: head_bias=True requires head_bias")
            main_args.append(_to_device_like(q, head_bias).reshape((Hq,)))
        main_args.extend([B, T, Hq, Hkv, eff_scale])
        if self.variant.block_mask:
            bm_b, bm_h, n_kvb = bm_bwd.q_num_blocks.shape
            main_args.extend([bm_h if bm_b > 1 else 0, 1 if bm_h > 1 else 0, int(n_kvb)])
        _call_raw_cobject(objs["main_bwd"], main_args, stream=stream, is_foreign=is_foreign)

        # Stage 3: dq_postprocess (FP32 dq_accum * sm_scale -> BF16 dq)
        post_args = [dq_accum, dq, B, T, Hq, eff_scale]
        _call_raw_cobject(objs["dq_postprocess"], post_args, stream=stream, is_foreign=is_foreign)
        return dq, dk, dv

    def __repr__(self) -> str:
        return (
            f"CompiledAttention({self.name!r}, target={self.target!r}, "
            f"batched={self.variant.batched}, block_mask={self.variant.block_mask}, "
            f"regs={self.artifact.regs}, stack={self.artifact.stack_bytes}B)"
        )


def compile(
    obj: Any,
    *,
    target: str | None = None,
    pins: dict[str, Any] | None = None,
    use_tuned: bool = False,
    tuned_dims: dict[str, int] | None = None,
    tune_cache_dir: str | Path | None = None,
    allow_spill: bool = False,
    fresh: bool = False,
    cache_dir: str | Path | None = None,
    catalog: str | Path | None = None,
) -> CompiledKernel | CompiledAttention:
    """Compile a Sleek ``@kernel`` ``Program``, ``AttentionVariant``, ``ExternalKernel``, or catalog name on CPU.

    Returns a directly callable object backed by Sleek's content-addressed ``.so`` cache, enforcing
    ``sleek-ptx`` fence lint, ``0 B`` local-memory stack preflight (unless ``allow_spill=True``),
    and manifest contracts before every launch. Accepts both ``sleek.Tensor`` and ``torch.Tensor``.
    When ``use_tuned=True``, saved winning schedule pins from ``TuneCache`` are applied automatically
    before explicit ``pins`` overrides.
    """
    from . import CaptureError, _capture
    from .dsl.attention import AttentionVariant
    from .dsl.inspect import inspect_artifact
    from .remote.aot_cache import compile_program_aot

    if _capture.depth > 0:
        raise CaptureError(
            "sleek.compile: cannot compile kernels during CUDA graph capture; "
            "compile and warm up kernels outside sleek.cuda.graph(...)"
        )

    eff_target = _resolve_default_target(target)
    eff_pins: dict[str, Any] | None = dict(pins) if pins else None
    if use_tuned:
        from .dsl._core.plan.core import make_plan as _mp
        from .remote.tune import TuneCache

        probe_prog = obj.program(target=eff_target) if isinstance(obj, AttentionVariant) else obj
        if hasattr(probe_prog, "graph"):
            try:
                old_t = getattr(probe_prog, "target", None)
                probe_prog.target = eff_target
                core_h = str(_mp(probe_prog)["program.core"])
            except Exception:
                core_h = ""
            finally:
                if old_t is not None:
                    probe_prog.target = old_t
            if core_h:
                rec = TuneCache(tune_cache_dir).find_best(
                    core_hash=core_h, target=eff_target, dims=tuned_dims
                )
                if rec and isinstance(rec.get("best_pins"), dict):
                    merged = dict(rec["best_pins"])
                    if eff_pins:
                        merged.update(eff_pins)
                    eff_pins = merged

    if isinstance(obj, AttentionVariant):
        prog = obj.program(target=eff_target)
        art = compile_program_aot(
            prog,
            target=eff_target,
            pins=eff_pins,
            fresh=fresh,
            cache_dir=cache_dir,
            catalog=catalog,
        )
        rep = inspect_artifact(art, max_stack_bytes=(-1 if allow_spill else 0))
        if not rep.preflight_ok:
            raise RuntimeError(f"sleek.compile: preflight failed for {art.name}: {'; '.join(rep.errors)}")
        from .dsl._core.plan.core import make_plan

        plan = make_plan(prog)
        fk = CompiledKernel(art, program=prog, allow_spill=allow_spill)
        return CompiledAttention(
            obj,
            target=eff_target,
            fwd_kernel=fk,
            plan=plan,
            allow_spill=allow_spill,
            cache_dir=cache_dir,
        )

    art = compile_program_aot(
        obj,
        target=eff_target,
        pins=eff_pins,
        fresh=fresh,
        cache_dir=cache_dir,
        catalog=catalog,
    )
    rep = inspect_artifact(art, max_stack_bytes=(-1 if allow_spill else 0))
    if not rep.preflight_ok:
        raise RuntimeError(f"sleek.compile: preflight failed for {art.name}: {'; '.join(rep.errors)}")
    return CompiledKernel(art, program=(obj if not isinstance(obj, str) else None), allow_spill=allow_spill)
