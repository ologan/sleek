# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""``sleek.models.attention``: Unified 4-target Blackwell causal GQA prefill, KV write, and decode attention."""
from __future__ import annotations

import math
import threading
from dataclasses import dataclass
from typing import Any

import sleek
import sleek.hosted as hosted
from .. import _capture
from .._errors import CaptureError
from .._tensor_checks import (
    _allocation_stream,
    _bump_version,
    _pick_stream_ref,
    _ranges_overlap,
    _record_foreign_stream,
)
from ..ptx import alloc_like, resolve_stream, resolve_target
from ._dsl_ops import (
    _hosted_live_device_arch,
    _try_hosted_tc_kernel as _shared_try_hosted_tc_kernel,
)
from ._attn_cute import (
    ATTENTION_AOT_TARGETS,
    gqa_decode_fused,
    gqa_decode_split_merge,
    gqa_prefill_launch,
    kv_write as _kv_write_cute,
    list_attention_aot_specs,
    precompile_attention_kernels,
)

__all__ = [
    "ATTENTION_AOT_TARGETS",
    "KVCache",
    "decode",
    "decode_fused",
    "hosted_lowp_attention_kernel",
    "kv_write",
    "list_attention_aot_specs",
    "precompile_attention_kernels",
    "prefill",
]

_HOSTED_KERNEL_LOCK = threading.RLock()
_HOSTED_KERNEL_CACHE: dict[tuple[str, str], Any] = {}


def _validate_locality_domain(locality_domain: int | None) -> int | None:
    if locality_domain is None:
        return None
    if isinstance(locality_domain, bool) or not isinstance(locality_domain, int) or not (0 <= locality_domain <= 255):
        raise ValueError(f"locality_domain must be an int in 0..255 or None, got {locality_domain!r}")
    return int(locality_domain)


def _try_hosted_kernel(name: str, htgt: str) -> Any | None:
    """Resolve a verified ``sleek.hosted`` kernel cleanly, returning ``None`` if unavailable or uncached during capture."""
    ckey = (name, htgt)
    with _HOSTED_KERNEL_LOCK:
        if ckey in _HOSTED_KERNEL_CACHE:
            return _HOSTED_KERNEL_CACHE[ckey]
    if _capture.depth > 0:
        kern = hosted.is_cached(name, target=htgt)
        if kern is not None and not isinstance(kern, bool):
            with _HOSTED_KERNEL_LOCK:
                _HOSTED_KERNEL_CACHE[ckey] = kern
            return kern
        return None
    try:
        kern = hosted.kernel(name, target=htgt)
    except (
        hosted.UnverifiedError,
        SystemExit,
        FileNotFoundError,
        OSError,
        RuntimeError,
        LookupError,
        ImportError,
    ):
        with _HOSTED_KERNEL_LOCK:
            _HOSTED_KERNEL_CACHE[ckey] = None
        return None
    with _HOSTED_KERNEL_LOCK:
        _HOSTED_KERNEL_CACHE[ckey] = kern
    return kern


def _try_hosted_tc_kernel(name: str, raw_target: str | None) -> Any | None:
    """Resolve a hosted Tensor-Core attention kernel along ``htgt -> TARGETS[t].parent``."""
    return _shared_try_hosted_tc_kernel(
        name,
        raw_target,
        lookup_fn=_try_hosted_kernel,
    )


@dataclass
class KVCache:
    """Explicit, pre-allocated KV cache for ``num_layers`` transformer blocks (zero dynamic allocation).

    - Legacy ``batch_size=None``: allocates 2D ``(max_seq, num_kv_heads * head_dim)`` per layer
      (``layout="2d"``).
    - Batched ``batch_size >= 1``: allocates 4D ``(batch_size, num_kv_heads, max_seq, head_dim)``
      (``layout="bhsd"``, default — contiguous 256 B token rows) or
      ``(batch_size, max_seq, num_kv_heads, head_dim)`` (``layout="bshd"``).
    """

    k: tuple[sleek.Tensor, ...]
    v: tuple[sleek.Tensor, ...]
    max_seq: int
    num_kv_heads: int
    head_dim: int
    batch_size: int | None = None
    layout: str = "2d"
    locality_domain: int | None = None

    @classmethod
    def allocate(
        cls,
        num_layers: int,
        max_seq: int,
        num_kv_heads: int,
        head_dim: int,
        *,
        batch_size: int | None = None,
        layout: str = "bhsd",
        device: str = "cuda",
        locality_domain: int | None = None,
    ) -> "KVCache":
        if isinstance(num_layers, bool) or not isinstance(num_layers, int) or num_layers < 0:
            raise ValueError(f"KVCache.allocate: num_layers must be >= 0, got {num_layers!r}")
        if isinstance(max_seq, bool) or not isinstance(max_seq, int) or max_seq < 1:
            raise ValueError(f"KVCache.allocate: max_seq must be >= 1, got {max_seq!r}")
        if isinstance(num_kv_heads, bool) or not isinstance(num_kv_heads, int) or num_kv_heads < 1:
            raise ValueError(f"KVCache.allocate: num_kv_heads must be >= 1, got {num_kv_heads!r}")
        if isinstance(head_dim, bool) or not isinstance(head_dim, int) or head_dim < 1:
            raise ValueError(f"KVCache.allocate: head_dim must be >= 1, got {head_dim!r}")
        eff_dom = _validate_locality_domain(locality_domain)

        if batch_size is None:
            shape: tuple[int, ...] = (max_seq, num_kv_heads * head_dim)
            stored_batch: int | None = None
            stored_layout = "2d"
        else:
            if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
                raise ValueError(f"KVCache.allocate: batch_size must be >= 1 or None, got {batch_size!r}")
            norm_layout = str(layout).strip().lower()
            if norm_layout not in ("bhsd", "bshd"):
                raise ValueError(f"KVCache.allocate: layout must be 'bhsd' or 'bshd', got {layout!r}")
            stored_batch = int(batch_size)
            stored_layout = norm_layout
            if norm_layout == "bhsd":
                shape = (stored_batch, num_kv_heads, max_seq, head_dim)
            else:
                shape = (stored_batch, max_seq, num_kv_heads, head_dim)

        ks = tuple(
            sleek.zeros(shape, dtype=sleek.bfloat16, device=device, locality_domain=eff_dom)
            for _ in range(num_layers)
        )
        vs = tuple(
            sleek.zeros(shape, dtype=sleek.bfloat16, device=device, locality_domain=eff_dom)
            for _ in range(num_layers)
        )
        return cls(
            k=ks,
            v=vs,
            max_seq=max_seq,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            batch_size=stored_batch,
            layout=stored_layout,
            locality_domain=eff_dom,
        )


def kv_write(
    k_in: sleek.Tensor,
    v_in: sleek.Tensor,
    pos_dev: sleek.Tensor,
    k_cache: sleek.Tensor,
    v_cache: sleek.Tensor,
    *,
    pos_offset: int = 0,
    kv_layout: str = "bhsd",
    target: str | None = None,
    stream: Any = None,
    pdl: bool = True,
) -> None:
    """Write ``k_in``/``v_in`` into ``k_cache``/``v_cache`` at ``pos_dev[b or 0] + pos_offset``.

    Supports 2D/3D ``B == 1`` caches (including multi-token ``T >= 1`` verify writes) and 4D
    batched ``B >= 1`` caches (``kv_layout="bhsd"`` or ``"bshd"``), lockstep ``pos_dev[1]`` or
    per-sequence ``pos_dev[B]``, with zero dummy ``cos_sin`` table for NoPE models.
    """
    _kv_write_cute(
        k_in,
        v_in,
        pos_dev,
        k_cache,
        v_cache,
        pos_offset=pos_offset,
        kv_layout=kv_layout,
        target=target,
        stream=stream,
        pdl=pdl,
    )


def prefill(
    q: sleek.Tensor,
    k: sleek.Tensor,
    v: sleek.Tensor,
    out: sleek.Tensor,
    *,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    q_offset: int = 0,
    window: int = 0,
    scale: float | None = None,
    lse: sleek.Tensor | None = None,
    use_tc: bool = True,
    pos_dev: sleek.Tensor | None = None,
    use_hosted_tc: bool | None = None,
    kv_layout: str = "bhsd",
    target: str | None = None,
    stream: Any = None,
    pdl: bool = True,
) -> sleek.Tensor:
    """Causal GQA prefill / multi-token verify attention (2D/3D ``B=1`` or 4D batched ``B>=1``).

    - 2D/3D ``B=1`` caches: ``q[T, H_q*D]`` (or ``[T, H_q, D]``), ``k/v[TKV, H_kv*D]`` (or ``[TKV, H_kv, D]``).
    - 4D batched ``B>=1`` caches: ``q[B, T, H_q*D]`` (or ``[B, T, H_q, D]``), ``k/v`` in ``"bhsd"``
      ``[B, H_kv, TKV, D]`` or ``"bshd"`` ``[B, TKV, H_kv, D]``, supporting lockstep ``pos_dev[1]``,
      per-sequence ``pos_dev[B]``, or scalar ``q_offset``.
    - When ``pos_dev is None``, ``k.ndim == 2``, ``use_hosted_tc`` (defaulting to ``use_tc``) is True,
      and ``head_dim in (64, 128)`` with ``T >= 16`` (or explicit ``lse`` / ``window != 0``),
      dispatches the verified Tensor-Core FlashAttention kernel (``attn_prefill_tc_gqa_d64`` /
      ``d128``) along the ``htgt -> TARGETS[t].parent`` chain with capture-safe fallback to the
      portable CuTe DSL Layer-2 AOT kernel when ``window == 0``.
    - When ``k.ndim == 4``, ``pos_dev is not None`` (100% ``CUDAGraph``-safe), ``T < 16`` (without
      ``lse``/``window``), ``head_dim not in (64, 128)``, or ``use_tc=False``, dispatches directly
      to the portable CuTe DSL Layer-2 AOT kernel (``window == 0`` only).
    """
    fn = "sleek.models.attention.prefill"
    for arg_name, arg_val in (
        ("num_heads", num_heads),
        ("num_kv_heads", num_kv_heads),
        ("head_dim", head_dim),
        ("q_offset", q_offset),
    ):
        if isinstance(arg_val, bool) or not isinstance(arg_val, int):
            raise ValueError(f"{fn}: {arg_name} must be an int, got {arg_val!r}")
    if head_dim <= 0:
        raise ValueError(f"{fn}: head_dim must be > 0, got {head_dim}")
    if num_heads <= 0 or num_kv_heads <= 0 or (num_heads % num_kv_heads) != 0:
        raise ValueError(f"{fn}: num_heads={num_heads} must be a positive multiple of num_kv_heads={num_kv_heads}")
    if q_offset < 0 or q_offset > 0x7FFFFFFF:
        raise ValueError(f"{fn}: q_offset must be in [0, {0x7FFFFFFF}], got {q_offset}")
    if pos_dev is not None and q_offset != 0:
        raise ValueError(f"{fn}: q_offset must be 0 when pos_dev is provided, got q_offset={q_offset}")
    if isinstance(window, bool) or not isinstance(window, int) or window < 0:
        raise ValueError(f"{fn}: window must be a non-negative int, got {window!r}")
    if pos_dev is not None and window != 0:
        raise ValueError(f"prefill with pos_dev does not support sliding window={window}")

    t_len = int(q.shape[1]) if (k.ndim == 4 and q.ndim >= 2) else (int(q.shape[0]) if q.ndim >= 1 else 0)
    sc = (1.0 / math.sqrt(head_dim)) if scale is None else float(scale)
    eff_use_tc = bool(use_tc) if use_hosted_tc is None else bool(use_hosted_tc)

    want_hosted_tc = (
        pos_dev is None
        and eff_use_tc
        and t_len > 0
        and head_dim in (64, 128)
        and k.ndim == 2
        and q.ndim == 2
        and v.ndim == 2
        and out.ndim == 2
        and (t_len >= 16 or window != 0 or lse is not None)
    )
    if want_hosted_tc:
        for src_name, src_t in (("q", q), ("k", k), ("v", v)):
            if _ranges_overlap(out, src_t):
                raise ValueError(f"{fn}: out must not alias or overlap {src_name} in memory")
        if lse is not None:
            for other_name, other_t in (("out", out), ("q", q), ("k", k), ("v", v)):
                if _ranges_overlap(lse, other_t):
                    raise ValueError(f"{fn}: lse must not alias or overlap {other_name} in memory")
        kname = "attn_prefill_tc_gqa_d64" if head_dim == 64 else "attn_prefill_tc_gqa_d128"
        hk = _try_hosted_tc_kernel(kname, target)
        if hk is None and _capture.depth > 0 and (window != 0 or lse is not None):
            raise CaptureError(
                "sleek.models.attention.prefill: hosted TC FlashAttention kernel must be warmed outside "
                "CUDA Graph capture when window != 0 or lse is provided"
            )
        if hk is not None:
            if lse is None and _capture.depth > 0:
                if window != 0:
                    raise CaptureError(
                        "sleek.models.attention.prefill: 'lse' must be pre-allocated during CUDA Graph capture "
                        "when sliding window != 0"
                    )
                hk = None
        if hk is not None:
            k_rows = int(k.shape[0])
            tkv = min(k_rows, int(q_offset) + t_len)
            k_in = k[:tkv] if k_rows > tkv else k
            v_in = v[:tkv] if int(v.shape[0]) > tkv else v
            stream_ref = _pick_stream_ref([("q", q), ("k", k), ("v", v), ("out", out), ("lse", lse)])
            eff_stream = resolve_stream(ref=stream_ref, stream=stream)
            with _allocation_stream(stream_ref, eff_stream) as foreign_ext:
                if lse is None:
                    lse_in = alloc_like(stream_ref, (t_len, num_heads), dtype="float32")
                else:
                    lse_in = lse[:t_len] if int(lse.shape[0]) > t_len else lse
                hk(
                    q=q,
                    k=k_in,
                    v=v_in,
                    o=out,
                    lse=lse_in,
                    t_len=t_len,
                    tkv=tkv,
                    h_q=int(num_heads),
                    h_kv=int(num_kv_heads),
                    q_offset=int(q_offset),
                    window=int(window),
                    scale=sc,
                    stream=eff_stream,
                )
                _bump_version(out)
                if lse is not None:
                    _bump_version(lse)
                if foreign_ext is not None:
                    seen_ids: set[int] = set()
                    for t in (q, k_in, v_in, out, lse_in, k, v, lse):
                        if t is not None and id(t) not in seen_ids:
                            seen_ids.add(id(t))
                            _record_foreign_stream(t, foreign_ext)
            return out

    if window != 0:
        raise ValueError(
            f"portable CuTe DSL prefill does not support sliding window={window}; "
            "use use_tc=True with head_dim in (64, 128) on a target with hosted TC FlashAttention"
        )
    if lse is not None:
        raise ValueError(
            "portable CuTe DSL prefill does not write 'lse'; "
            "use use_tc=True with head_dim in (64, 128) on a target with hosted TC FlashAttention"
        )
    return gqa_prefill_launch(
        q,
        k,
        v,
        out,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        q_offset=q_offset,
        pos_dev=pos_dev,
        scale=sc,
        kv_layout=kv_layout,
        target=target,
        stream=stream,
        pdl=pdl,
    )


def decode_fused(
    q: sleek.Tensor,
    k_cur: sleek.Tensor,
    v_cur: sleek.Tensor,
    k_cache: sleek.Tensor,
    v_cache: sleek.Tensor,
    pos_dev: sleek.Tensor,
    out: sleek.Tensor,
    *,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    scale: float | None = None,
    kv_layout: str = "bhsd",
    target: str | None = None,
    stream: Any = None,
    pdl: bool = True,
) -> sleek.Tensor:
    """Single-launch batched (``B >= 1``) fused KV-write + 1-pass 16-subwarp GQA decode (``head_dim in {64, 128}``).

    100% ``CUDAGraph``-capturable with zero global scratch buffers; supports 2D/3D ``B == 1``
    and 4D ``"bhsd"``/``"bshd"`` caches, plus lockstep ``pos_dev[1]`` and per-sequence ``pos_dev[B]``.
    """
    return gqa_decode_fused(
        q,
        k_cur,
        v_cur,
        k_cache,
        v_cache,
        pos_dev,
        out,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        scale=scale,
        kv_layout=kv_layout,
        target=target,
        stream=stream,
        pdl=pdl,
    )


def decode(
    q: sleek.Tensor,
    k_cache: sleek.Tensor,
    v_cache: sleek.Tensor,
    pos_dev: sleek.Tensor,
    part_o: sleek.Tensor,
    part_ml: sleek.Tensor,
    out: sleek.Tensor,
    *,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    n_splits: int = 8,
    scale: float | None = None,
    kv_layout: str = "bhsd",
    target: str | None = None,
    stream: Any = None,
    pdl: bool = True,
) -> sleek.Tensor:
    """Portable 4-target split-KV GQA decode attention (100% ``CUDAGraph``-capturable).

    Supports legacy 2D/3D ``B == 1`` caches and 4D batched ``B >= 1`` caches (``"bhsd"``/``"bshd"``),
    lockstep ``pos_dev[1]`` and per-sequence ``pos_dev[B]``, and arbitrary ``head_dim <= 128``.
    """
    return gqa_decode_split_merge(
        q,
        k_cache,
        v_cache,
        pos_dev,
        part_o,
        part_ml,
        out,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        n_splits=n_splits,
        scale=scale,
        kv_layout=kv_layout,
        target=target,
        stream=stream,
        pdl=pdl,
    )


_LOWP_DYN_CAT_TEMPLATE = '''from sleek.dsl import lowp_attention_program

def _prog():
    return lowp_attention_program({prog_name!r}, {op_name!r})

PROGRAMS = {{{prog_name!r}: _prog}}
def names(): return ({prog_name!r},)
def program(n): return PROGRAMS[n]()
'''


def hosted_lowp_attention_kernel(op_name: str):
    """Build/verify/load a general D=64 low-precision attention DSL program through ``sleek.hosted``
    (refuses compile inside CUDAGraph; non-catalog specializations undergo ``fence_lint`` + float64 GPU oracle
    verification via ``hosted.verify_local_kernel``).
    """
    import hashlib
    import os

    digest = hashlib.sha256((_LOWP_DYN_CAT_TEMPLATE + "\0" + op_name).encode("utf-8")).hexdigest()[:16]
    prog_name = f"attn_lowp_dyn_{digest}"
    cat_dir = hosted.store().root / "dyn_catalogs"
    cat_path = cat_dir / f"{prog_name}.py"
    eff_target = resolve_target(None, fallback=None, sm10_family=True, device_arch_fn=_hosted_live_device_arch)
    k = (prog_name, str(cat_path), eff_target)
    with hosted._lock:
        already = hosted._KERNELS.get(k)
    if already is not None:
        return already
    if _capture.depth > 0:
        raise sleek.CaptureError(
            f"sleek.models.attention: dynamic specialization {op_name!r} first seen during CUDA Graph capture; "
            "warm up eagerly before capture"
        )
    txt = _LOWP_DYN_CAT_TEMPLATE.format(prog_name=prog_name, op_name=op_name)
    if not cat_path.exists() or cat_path.read_text(encoding="utf-8") != txt:
        cat_dir.mkdir(parents=True, exist_ok=True)
        tmp = cat_path.with_name(f"{cat_path.name}.{os.getpid()}.{threading.get_ident()}")
        tmp.write_text(txt, encoding="utf-8")
        os.replace(tmp, cat_path)
    return hosted.verify_local_kernel(
        prog_name, str(cat_path), check_summary=f"dynamic lowp attention oracle ({op_name})"
    )
