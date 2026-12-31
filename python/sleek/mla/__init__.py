# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Zero-PyTorch Blackwell Multi-Head Latent Attention (MLA) Absorbed Paged Decode & ``MLACache``.

Implements DeepSeek-V3/R1-style absorbed Multi-Head Latent Attention decode in unified CuTe DSL
Layer-2 AOT with ``0 B`` local-memory stack spills across ``sm_120a``, ``sm_100a``, ``sm_100f``,
and ``sm_103f``:

  - ``MLACache``: pre-allocated paged latent KV block pool storing shared
    ``ckv_cache: [num_blocks, block_size, D_latent]`` and ``kpe_cache: [num_blocks, block_size, D_rope]``
    (BF16, shared across all query heads — ``~10-28x`` smaller than GQA KV caches), plus a zero-spill
    ``write_latent(ckv, kpe, slot_mapping)`` scatter kernel (CUDAGraph-safe).
  - ``mla_paged_decode(q_nope, q_pe, ckv_cache, kpe_cache, *, page_table, kv_lens, ...)``:
    8-warp-per-head online-softmax absorbed MLA decode supporting ``D_latent in {128, 256, 512}``,
    ``D_rope in {32, 64}``, ``block_size in {16, 32, 64}``, optional ``scale`` and logit ``softcap``,
    empty-row finite ``0.0`` / ``-inf`` LSE guard, 100% bit-exact determinism, single-pass ``ckv``
    reuse (loads each compressed latent vector once for both QK dot product and V accumulation), and
    zero-recompilation ``CUDAGraph`` replay as ``kv_lens`` grows in-place on GPU.
  - ``precompile_mla_kernels`` / ``list_mla_aot_specs``: parallel CPU precompilation & audit.
"""
from __future__ import annotations

import ctypes
import math
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .. import _capture, _native
from .._aot import AotArtifact, compile_cute_factory_aot, load_aot_cobject, precompile_cute_factories
from .._hosted_launch import _stream_handle_or_none
from ..ptx import (
    alloc_like,
    dtype_name,
    resolve_stream,
    resolve_target,
    supports_pdl,
    supports_v8_256b,
)

__all__ = [
    "MLACache",
    "MLA_AOT_TARGETS",
    "list_mla_aot_specs",
    "mla_paged_decode",
    "precompile_mla_kernels",
]

MLA_AOT_TARGETS: tuple[str, ...] = ("sm_120a", "sm_100f", "sm_100a", "sm_103f", "sm_103a")
_CUTE_MOD = "sleek.mla._cute"
_CUTE_FILE = Path(__file__).resolve().with_name("_cute.py")

_BLOCK_SHIFT: dict[int, int] = {16: 4, 32: 5, 64: 6}
_VALID_D_LATENT = (128, 256, 512)
_VALID_D_ROPE = (32, 64)

_C_PARAM_MAP: dict[str, type] = {
    "uint64_t": ctypes.c_uint64,
    "int64_t": ctypes.c_int64,
    "uint32_t": ctypes.c_uint32,
    "int32_t": ctypes.c_int32,
    "float": ctypes.c_float,
    "double": ctypes.c_double,
    "cudaStream_t": ctypes.c_void_p,
}


def _pdl_tag(pdl: bool) -> str:
    return "" if pdl else "_nopdl"


def _validate_mla_dims(d_latent: int, d_rope: int, block_size: int, fn_name: str) -> None:
    if d_latent not in _VALID_D_LATENT:
        raise ValueError(f"{fn_name}: d_latent must be in {_VALID_D_LATENT}, got {d_latent}")
    if d_rope not in _VALID_D_ROPE:
        raise ValueError(f"{fn_name}: d_rope must be in {_VALID_D_ROPE}, got {d_rope}")
    if block_size not in _BLOCK_SHIFT:
        raise ValueError(f"{fn_name}: block_size must be in {tuple(_BLOCK_SHIFT)}, got {block_size}")


class _ScalarAotRunner:
    """Zero-allocation thread-local C-ABI launcher for Layer-2 CuTe AOT ``_CObject``s."""

    __slots__ = ("_cobj", "_entry", "_arg_types", "_n_user", "_n_total", "_name", "_tls", "_pdl_safe", "_pdl_reason")

    def __init__(self, cobj: Any, name: str) -> None:
        self._cobj = cobj
        self._entry = cobj.entry
        self._name = name
        self._pdl_safe, self._pdl_reason = _capture.pdl_verdict_for_cobject(cobj)
        ctypes_list: list[type] = []
        for raw in cobj.params:
            toks = raw.strip().split()
            cty = " ".join(toks[:-1]) if len(toks) > 1 else toks[0]
            ct = _C_PARAM_MAP.get(cty)
            if ct is None:
                raise RuntimeError(f"{name}: unsupported AOT scalar param {raw!r}")
            ctypes_list.append(ct)
        if not ctypes_list or cobj.params[-1].strip().split()[0] != "cudaStream_t":
            raise RuntimeError(f"{name}: expected trailing cudaStream_t in {cobj.params!r}")
        self._arg_types = tuple(ctypes_list[:-1])
        self._n_user = len(self._arg_types)
        self._n_total = self._n_user + 2
        self._tls = threading.local()

    def _get_tls(self):
        st = getattr(self._tls, "state", None)
        if st is not None:
            return st
        slots = tuple(ct(0) for ct in self._arg_types)
        c_stream = ctypes.c_void_p(0)
        c_ret = ctypes.c_int32(0)
        ptrs = [ctypes.addressof(s) for s in slots]
        ptrs.append(ctypes.addressof(c_stream))
        ptrs.append(ctypes.addressof(c_ret))
        arr = (ctypes.c_void_p * len(ptrs))(*ptrs)
        st = (slots, c_stream, c_ret, arr, ctypes.addressof(arr))
        self._tls.state = st
        return st

    def launch(self, stream: Any, keep_tensors: tuple[Any, ...], *values: Any) -> None:
        if len(values) != self._n_user:
            raise RuntimeError(f"{self._name}: expected {self._n_user} args, got {len(values)}")
        if _capture.depth > 0:
            _capture.keep(self._cobj)
            for t in keep_tensors:
                if t is not None:
                    _capture.keep(t)
        slots, c_stream, c_ret, _arr, arr_addr = self._get_tls()
        for slot, val in zip(slots, values, strict=True):
            slot.value = val
        if stream is None:
            st_h = int(_native.current_stream_handle())
        else:
            h = _stream_handle_or_none(stream)
            st_h = int(_native.current_stream_handle()) if h is None else int(h)
        c_stream.value = st_h
        c_ret.value = 0
        self._entry(arr_addr, self._n_total)
        if c_ret.value:
            raise RuntimeError(f"{self._name}: CuTe AOT launch failed with cudaError {c_ret.value}")
        if _capture.depth > 0:
            _capture.record_kernel_launch(
                self._name,
                pdl_safe=getattr(self, "_pdl_safe", False),
                reason=getattr(self, "_pdl_reason", "no pdl_lint metadata"),
                stream_handle=st_h,
            )


_RUNNER_LOCK = threading.Lock()
_RUNNER_CACHE: dict[tuple[Any, ...], _ScalarAotRunner] = {}


def _get_runner(
    key: tuple[Any, ...],
    qualname: str,
    factory_kwargs: dict[str, Any],
    export_name: str,
    target: str,
) -> _ScalarAotRunner:
    r = _RUNNER_CACHE.get(key)
    if r is not None:
        return r
    if _capture.depth > 0:
        from .._errors import CaptureError

        raise CaptureError(
            f"CuTe AOT kernel {export_name!r} was not warmed before CUDA Graph capture; "
            "warm up outside sleek.cuda.graph() first."
        )
    with _RUNNER_LOCK:
        r = _RUNNER_CACHE.get(key)
        if r is not None:
            return r
        if _capture.depth > 0:
            from .._errors import CaptureError

            raise CaptureError(
                f"CuTe AOT kernel {export_name!r} was not warmed before CUDA Graph capture; "
                "warm up outside sleek.cuda.graph() first."
            )
        art = compile_cute_factory_aot(
            _CUTE_MOD,
            qualname,
            factory_kwargs=factory_kwargs,
            target=target,
            name=export_name,
            allow_spill=False,
            mod_file=_CUTE_FILE,
        )
        obj = load_aot_cobject(art)
        r = _ScalarAotRunner(obj, export_name)
        _RUNNER_CACHE[key] = r
        return r


def _get_mla_decode_runner(target: str, d_latent: int, d_rope: int) -> _ScalarAotRunner:
    use_pdl = supports_pdl(target)
    use_l2 = supports_v8_256b(target)
    return _get_runner(
        ("decode", target, int(d_latent), int(d_rope), use_pdl, use_l2),
        "make_mla_paged_decode_kernel",
        {"d_latent": int(d_latent), "d_rope": int(d_rope), "pdl": use_pdl, "l2_256b": use_l2},
        f"sleek_mla_paged_decode_bf16_dl{int(d_latent)}_dr{int(d_rope)}{_pdl_tag(use_pdl)}",
        target,
    )


def _get_mla_write_runner(target: str) -> _ScalarAotRunner:
    use_pdl = supports_pdl(target)
    return _get_runner(
        ("write", target, use_pdl),
        "make_mla_write_latent_kernel",
        {"pdl": use_pdl},
        f"sleek_mla_write_latent_bf16{_pdl_tag(use_pdl)}",
        target,
    )


def list_mla_aot_specs(
    target: str,
    *,
    d_latents: Sequence[int] = _VALID_D_LATENT,
    d_ropes: Sequence[int] = _VALID_D_ROPE,
    shapes: Sequence[tuple[int, int]] | None = None,
    pdl: bool = True,
    cache_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Return Layer-2 CuTe AOT factory specs for consolidated ``sleek.mla`` kernels on ``target``."""
    eff_pdl = bool(pdl) and supports_pdl(target)
    use_l2 = supports_v8_256b(target)
    tag = _pdl_tag(eff_pdl)

    if shapes is not None:
        pairs = [(int(dl), int(dr)) for dl, dr in shapes]
    else:
        pairs = [(int(dl), int(dr)) for dl in d_latents for dr in d_ropes]
    for dl, dr in pairs:
        _validate_mla_dims(dl, dr, 16, "list_mla_aot_specs")

    specs: list[dict[str, Any]] = []
    write_spec: dict[str, Any] = {
        "mod_name": _CUTE_MOD,
        "qualname": "make_mla_write_latent_kernel",
        "factory_kwargs": {"pdl": eff_pdl},
        "target": str(target),
        "name": f"sleek_mla_write_latent_bf16{tag}",
        "allow_spill": False,
        "mod_file": _CUTE_FILE,
    }
    if cache_dir is not None:
        write_spec["cache_dir"] = cache_dir
    specs.append(write_spec)

    seen: set[tuple[int, int]] = set()
    for dl, dr in pairs:
        if (dl, dr) in seen:
            continue
        seen.add((dl, dr))
        dec_spec: dict[str, Any] = {
            "mod_name": _CUTE_MOD,
            "qualname": "make_mla_paged_decode_kernel",
            "factory_kwargs": {"d_latent": dl, "d_rope": dr, "pdl": eff_pdl, "l2_256b": use_l2},
            "target": str(target),
            "name": f"sleek_mla_paged_decode_bf16_dl{dl}_dr{dr}{tag}",
            "allow_spill": False,
            "mod_file": _CUTE_FILE,
        }
        if cache_dir is not None:
            dec_spec["cache_dir"] = cache_dir
        specs.append(dec_spec)
    return specs


def precompile_mla_kernels(
    target: str | None = None,
    *,
    d_latents: Sequence[int] = _VALID_D_LATENT,
    d_ropes: Sequence[int] = _VALID_D_ROPE,
    shapes: Sequence[tuple[int, int]] | None = None,
    pdl: bool = True,
    cache_dir: str | Path | None = None,
    max_workers: int | None = None,
) -> list[AotArtifact]:
    """Compile (or warm from disk cache) consolidated CuTe DSL MLA kernels on CPU in parallel."""
    eff_target = str(resolve_target(target, fallback="sm_120a") or "sm_120a")
    specs = list_mla_aot_specs(
        eff_target,
        d_latents=d_latents,
        d_ropes=d_ropes,
        shapes=shapes,
        pdl=pdl,
        cache_dir=cache_dir,
    )
    return precompile_cute_factories(specs, max_workers=max_workers)


def _check_cuda_tensor(name: str, t: Any, want_dt: str, fn_name: str) -> None:
    if not getattr(t, "is_cuda", False):
        raise TypeError(f"{fn_name}: {name} must live on CUDA")
    got_dt = dtype_name(t)
    if got_dt != want_dt:
        raise TypeError(f"{fn_name}: {name} must be {want_dt}, got {got_dt}")
    if hasattr(t, "is_contiguous") and not t.is_contiguous():
        raise ValueError(f"{fn_name}: {name} must be contiguous")


def mla_paged_decode(
    q_nope: Any,
    q_pe: Any,
    ckv_cache: Any,
    kpe_cache: Any,
    *,
    page_table: Any,
    kv_lens: Any,
    scale: float | None = None,
    softcap: float = 0.0,
    return_lse: bool = False,
    out: Any = None,
    lse: Any = None,
    target: str | None = None,
    stream: Any = None,
):
    """Run Blackwell zero-spill Absorbed Paged MLA Decode.

    Arguments:
      - ``q_nope``: ``[B, H, D_latent]`` (BF16) query with ``W_UK^T`` absorbed into latent space.
      - ``q_pe``: ``[B, H, D_rope]`` (BF16) decoupled RoPE query.
      - ``ckv_cache``: ``[num_blocks, block_size, D_latent]`` (BF16) shared compressed KV latent pool.
      - ``kpe_cache``: ``[num_blocks, block_size, D_rope]`` (BF16) shared RoPE key pool.
      - ``page_table``: ``[B, max_blocks]`` (int32) logical-to-physical page map.
      - ``kv_lens``: ``[B]`` (int32) per-sequence valid KV token lengths.
      - ``scale``: optional attention logit scale (default ``1 / sqrt(D_latent + D_rope)``).
      - ``softcap``: optional Gemma-style logit softcap ``softcap * tanh(score / softcap)``.
      - ``return_lse``: when ``True``, returns ``(out, lse)`` with ``lse: [B, H]`` FP32.
      - ``out`` / ``lse``: optional pre-allocated output tensors (zero allocations -> CUDAGraph-safe).
    """
    if len(q_nope.shape) != 3 or len(q_pe.shape) != 3:
        raise ValueError(
            f"mla_paged_decode expects 3-D q_nope [B, H, D_latent] and q_pe [B, H, D_rope], "
            f"got q_nope={tuple(q_nope.shape)}, q_pe={tuple(q_pe.shape)}"
        )
    B, H, d_latent = (int(x) for x in q_nope.shape)
    B_pe, H_pe, d_rope = (int(x) for x in q_pe.shape)
    if (B_pe, H_pe) != (B, H):
        raise ValueError(
            f"mla_paged_decode: q_pe leading dims {(B_pe, H_pe)} must match q_nope {(B, H)}"
        )
    if B < 0 or H <= 0:
        raise ValueError(f"mla_paged_decode: B must be >= 0 and H > 0, got B={B}, H={H}")

    if len(ckv_cache.shape) != 3 or len(kpe_cache.shape) != 3:
        raise ValueError(
            f"mla_paged_decode expects 3-D ckv_cache [num_blocks, block_size, D_latent] and "
            f"kpe_cache [num_blocks, block_size, D_rope], got ckv={tuple(ckv_cache.shape)}, "
            f"kpe={tuple(kpe_cache.shape)}"
        )
    num_blocks, block_size, ckv_d = (int(x) for x in ckv_cache.shape)
    kpe_nb, kpe_bs, kpe_d = (int(x) for x in kpe_cache.shape)
    if (kpe_nb, kpe_bs) != (num_blocks, block_size):
        raise ValueError(
            f"mla_paged_decode: ckv_cache pool {(num_blocks, block_size)} != kpe_cache {(kpe_nb, kpe_bs)}"
        )
    if ckv_d != d_latent:
        raise ValueError(f"mla_paged_decode: d_latent mismatch q_nope={d_latent} vs ckv_cache={ckv_d}")
    if kpe_d != d_rope:
        raise ValueError(f"mla_paged_decode: d_rope mismatch q_pe={d_rope} vs kpe_cache={kpe_d}")
    _validate_mla_dims(d_latent, d_rope, block_size, "mla_paged_decode")

    if len(page_table.shape) != 2 or int(page_table.shape[0]) != B:
        raise ValueError(
            f"mla_paged_decode: page_table must have shape (B={B}, max_blocks), got {tuple(page_table.shape)}"
        )
    max_blocks = int(page_table.shape[1])
    if len(kv_lens.shape) != 1 or int(kv_lens.shape[0]) != B:
        raise ValueError(
            f"mla_paged_decode: kv_lens must have shape (B={B},), got {tuple(kv_lens.shape)}"
        )

    for name, t, want_dt in (
        ("q_nope", q_nope, "bfloat16"),
        ("q_pe", q_pe, "bfloat16"),
        ("ckv_cache", ckv_cache, "bfloat16"),
        ("kpe_cache", kpe_cache, "bfloat16"),
        ("page_table", page_table, "int32"),
        ("kv_lens", kv_lens, "int32"),
    ):
        _check_cuda_tensor(name, t, want_dt, "mla_paged_decode")

    sc = float(softcap)
    if not math.isfinite(sc) or sc < 0.0:
        raise ValueError(f"mla_paged_decode: softcap must be finite and >= 0.0, got {softcap!r}")

    out_shape = (B, H, d_latent)
    lse_shape = (B, H)
    if out is None:
        if _capture.depth > 0:
            from .._errors import CaptureError

            raise CaptureError(
                "mla_paged_decode: pre-allocate 'out' (and 'lse' if return_lse=True) before CUDA Graph capture"
            )
        out = alloc_like(q_nope, out_shape, dtype="bfloat16")
    else:
        if tuple(int(x) for x in out.shape) != out_shape:
            raise ValueError(f"mla_paged_decode: out shape {tuple(out.shape)} != expected {out_shape}")
        _check_cuda_tensor("out", out, "bfloat16", "mla_paged_decode")

    lse_tensor: Any = None
    if return_lse:
        if lse is None:
            if _capture.depth > 0:
                from .._errors import CaptureError

                raise CaptureError(
                    "mla_paged_decode: pre-allocate 'out' (and 'lse' if return_lse=True) before CUDA Graph capture"
                )
            lse = alloc_like(q_nope, lse_shape, dtype="float32")
        else:
            if tuple(int(x) for x in lse.shape) != lse_shape:
                raise ValueError(f"mla_paged_decode: lse shape {tuple(lse.shape)} != expected {lse_shape}")
            _check_cuda_tensor("lse", lse, "float32", "mla_paged_decode")
        lse_tensor = lse
    elif lse is not None:
        if tuple(int(x) for x in lse.shape) != lse_shape:
            raise ValueError(f"mla_paged_decode: lse shape {tuple(lse.shape)} != expected {lse_shape}")
        _check_cuda_tensor("lse", lse, "float32", "mla_paged_decode")
        lse_tensor = lse

    if B == 0:
        return (out, lse) if return_lse else out

    eff_target = str(resolve_target(target))
    inv_sc = (1.0 / sc) if sc > 0.0 else 0.0
    eff_scale = float(scale) if scale is not None else (1.0 / math.sqrt(float(d_latent + d_rope)))
    eff_stream = resolve_stream(ref=q_nope, stream=stream)
    bshift = _BLOCK_SHIFT[block_size]
    bmask = block_size - 1

    runner = _get_mla_decode_runner(eff_target, d_latent, d_rope)
    runner.launch(
        eff_stream,
        (q_nope, q_pe, ckv_cache, kpe_cache, page_table, kv_lens, out, lse_tensor),
        int(q_nope.data_ptr()),
        int(q_pe.data_ptr()),
        int(ckv_cache.data_ptr()),
        int(kpe_cache.data_ptr()),
        int(page_table.data_ptr()),
        int(kv_lens.data_ptr()),
        int(out.data_ptr()),
        int(lse_tensor.data_ptr()) if lse_tensor is not None else 0,
        int(H),
        int(max_blocks),
        int(bshift),
        int(bmask),
        float(eff_scale),
        float(sc),
        float(inv_sc),
        int(num_blocks),
        int(H),
        int(B),
    )
    return (out, lse) if return_lse else out


class MLACache:
    """Zero-PyTorch pre-allocated paged latent KV cache for DeepSeek-V3/R1 absorbed MLA decode.

    Stores ``ckv_cache: [num_blocks, block_size, d_latent]`` and ``kpe_cache: [num_blocks, block_size, d_rope]``
    (BF16), shared across all query heads, with a zero-spill CuTe DSL AOT ``write_latent`` scatter kernel.
    """

    def __init__(
        self,
        *,
        num_blocks: int,
        block_size: int,
        d_latent: int = 512,
        d_rope: int = 64,
        dtype: str = "bfloat16",
        device: str = "cuda",
        target: str | None = None,
    ) -> None:
        _validate_mla_dims(d_latent, d_rope, block_size, "MLACache")
        if num_blocks < 1:
            raise ValueError(f"MLACache: num_blocks must be >= 1, got {num_blocks}")
        if str(dtype) != "bfloat16":
            raise ValueError(f"MLACache currently supports dtype='bfloat16', got {dtype!r}")

        import sleek

        self.num_blocks = int(num_blocks)
        self.block_size = int(block_size)
        self.d_latent = int(d_latent)
        self.d_rope = int(d_rope)
        self.dtype = "bfloat16"
        self.target = target
        self.ckv_cache = sleek.zeros(
            (self.num_blocks, self.block_size, self.d_latent),
            dtype=sleek.bfloat16,
            device=device,
        )
        self.kpe_cache = sleek.zeros(
            (self.num_blocks, self.block_size, self.d_rope),
            dtype=sleek.bfloat16,
            device=device,
        )

    @classmethod
    def allocate(
        cls,
        num_blocks: int,
        block_size: int,
        d_latent: int = 512,
        d_rope: int = 64,
        *,
        dtype: str = "bfloat16",
        device: str = "cuda",
        target: str | None = None,
    ) -> MLACache:
        """Allocate a zeroed ``MLACache`` pool on GPU."""
        return cls(
            num_blocks=num_blocks,
            block_size=block_size,
            d_latent=d_latent,
            d_rope=d_rope,
            dtype=dtype,
            device=device,
            target=target,
        )

    @property
    def nbytes(self) -> int:
        return int(self.ckv_cache.numel()) * int(self.ckv_cache.element_size()) + int(
            self.kpe_cache.numel()
        ) * int(self.kpe_cache.element_size())

    def compression_ratio_vs_gqa(self, num_kv_heads: int, head_dim: int = 128) -> float:
        """Return KV-cache memory compression ratio relative to a standard GQA cache of ``(num_kv_heads, head_dim)``."""
        gqa_elems_per_tok = 2 * int(num_kv_heads) * int(head_dim)
        mla_elems_per_tok = self.d_latent + self.d_rope
        return float(gqa_elems_per_tok) / float(mla_elems_per_tok)

    def write_latent(
        self,
        ckv: Any,
        kpe: Any,
        slot_mapping: Any,
        *,
        stream: Any = None,
    ) -> None:
        """Scatter ``N`` latent tokens ``ckv: [N, D_latent]``, ``kpe: [N, D_rope]`` into ``slot_mapping: [N]``.

        Negative slots are skipped safely (padding-safe). Zero allocations — CUDAGraph-safe.
        """
        if len(ckv.shape) != 2 or len(kpe.shape) != 2:
            raise ValueError(
                f"MLACache.write_latent expects 2-D ckv [N, {self.d_latent}] and kpe [N, {self.d_rope}], "
                f"got ckv={tuple(ckv.shape)}, kpe={tuple(kpe.shape)}"
            )
        n_tok, dl = (int(x) for x in ckv.shape)
        n_kpe, dr = (int(x) for x in kpe.shape)
        if n_kpe != n_tok or dl != self.d_latent or dr != self.d_rope:
            raise ValueError(
                f"MLACache.write_latent shape mismatch: expected ({n_tok}, {self.d_latent}) & "
                f"({n_tok}, {self.d_rope}), got ckv={tuple(ckv.shape)}, kpe={tuple(kpe.shape)}"
            )
        if len(slot_mapping.shape) != 1 or int(slot_mapping.shape[0]) != n_tok:
            raise ValueError(
                f"MLACache.write_latent: slot_mapping must have shape ({n_tok},), got {tuple(slot_mapping.shape)}"
            )
        _check_cuda_tensor("ckv", ckv, "bfloat16", "MLACache.write_latent")
        _check_cuda_tensor("kpe", kpe, "bfloat16", "MLACache.write_latent")
        _check_cuda_tensor("slot_mapping", slot_mapping, "int32", "MLACache.write_latent")
        if n_tok == 0:
            return

        eff_target = str(resolve_target(self.target))
        eff_stream = resolve_stream(ref=ckv, stream=stream)
        runner = _get_mla_write_runner(eff_target)
        runner.launch(
            eff_stream,
            (ckv, kpe, self.ckv_cache, self.kpe_cache, slot_mapping),
            int(ckv.data_ptr()),
            int(kpe.data_ptr()),
            int(self.ckv_cache.data_ptr()),
            int(self.kpe_cache.data_ptr()),
            int(slot_mapping.data_ptr()),
            int(self.d_latent),
            int(self.d_rope),
            int(self.num_blocks * self.block_size),
            int(n_tok),
        )

    def explain(self) -> str:
        mib = self.nbytes / float(1 << 20)
        cap_tokens = self.num_blocks * self.block_size
        return (
            f"MLACache(blocks={self.num_blocks}, block_size={self.block_size}, "
            f"capacity={cap_tokens:,} tokens, d_latent={self.d_latent}, d_rope={self.d_rope}, "
            f"dtype={self.dtype}, vram={mib:.2f} MiB)"
        )

    def __repr__(self) -> str:
        return self.explain()
