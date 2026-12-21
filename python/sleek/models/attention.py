# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""``sleek.models.attention``: Causal GQA prefill and split-KV CUDA-Graph decode attention."""
from __future__ import annotations

import math
from dataclasses import dataclass

import sleek
import sleek.hosted as hosted


@dataclass
class KVCache:
    """Explicit, pre-allocated KV cache for ``num_layers`` transformer blocks (zero dynamic allocation)."""
    k: tuple[sleek.Tensor, ...]
    v: tuple[sleek.Tensor, ...]
    max_seq: int
    num_kv_heads: int
    head_dim: int

    @classmethod
    def allocate(cls, num_layers: int, max_seq: int, num_kv_heads: int, head_dim: int,
                 *, device: str = "cuda") -> "KVCache":
        kv_dim = num_kv_heads * head_dim
        ks = tuple(sleek.zeros((max_seq, kv_dim), dtype=sleek.bfloat16, device=device) for _ in range(num_layers))
        vs = tuple(sleek.zeros((max_seq, kv_dim), dtype=sleek.bfloat16, device=device) for _ in range(num_layers))
        return cls(k=ks, v=vs, max_seq=max_seq, num_kv_heads=num_kv_heads, head_dim=head_dim)


def prefill(q: sleek.Tensor, k: sleek.Tensor, v: sleek.Tensor, out: sleek.Tensor, *,
            num_heads: int, num_kv_heads: int, head_dim: int,
            q_offset: int = 0, window: int = 0, scale: float | None = None,
            lse: sleek.Tensor | None = None, use_tc: bool = True) -> sleek.Tensor:
    """Causal GQA prefill attention: ``q[T, H_q*D], k[TKV, H_kv*D], v[TKV, H_kv*D] -> out[T, H_q*D]``.

    When ``use_tc=True`` (default) and ``head_dim in (64, 128)``, dispatches the Tensor-Core
    warp-MMA FlashAttention kernel (``attn_prefill_tc_gqa_d64`` / ``d128``) with online softmax,
    LSE output, and optional sliding window (``window`` keys including query's own position,
    FlashAttention ``left = window - 1``; ``window == 0`` means full causal).
    Set ``use_tc=False`` to switch back to the scalar warp-per-(row, head) kernel (``window == 0`` only).
    """
    t_len = int(q.shape[0])
    tkv = int(k.shape[0])
    sc = (1.0 / math.sqrt(head_dim)) if scale is None else float(scale)
    if use_tc and head_dim in (64, 128):
        if lse is None:
            lse = sleek.empty((t_len, num_heads), dtype=sleek.float32, device=q.device)
        kname = "attn_prefill_tc_gqa_d64" if head_dim == 64 else "attn_prefill_tc_gqa_d128"
        kern = hosted.kernel(kname)
        kern(q=q, k=k, v=v, o=out, lse=lse, t_len=t_len, tkv=tkv, h_q=num_heads, h_kv=num_kv_heads,
             q_offset=int(q_offset), window=int(window), scale=sc)
        return out
    if window != 0:
        raise ValueError(f"scalar prefill switch-back does not support sliding window={window}; use use_tc=True with head_dim in (64, 128)")
    kern = hosted.kernel("attn_prefill_gqa")
    kern(q=q, k=k, v=v, o=out, t_len=t_len, tkv=tkv, h_q=num_heads, h_kv=num_kv_heads,
         head_dim=head_dim, q_offset=int(q_offset), scale=sc)
    return out


def decode(q: sleek.Tensor, k_cache: sleek.Tensor, v_cache: sleek.Tensor, pos_dev: sleek.Tensor,
           part_o: sleek.Tensor, part_ml: sleek.Tensor, out: sleek.Tensor, *,
           num_heads: int, num_kv_heads: int, head_dim: int,
           n_splits: int = 8, scale: float | None = None) -> sleek.Tensor:
    """Split-KV GQA decode attention (100% CUDA-Graph capturable; reads live ``pos_dev[0]`` on device)."""
    sc = (1.0 / math.sqrt(head_dim)) if scale is None else float(scale)
    k_split = hosted.kernel("attn_decode_gqa_split")
    k_merge = hosted.kernel("attn_decode_gqa_merge")
    k_split(q=q, k_cache=k_cache, v_cache=v_cache, pos_dev=pos_dev, part_o=part_o, part_ml=part_ml,
            h_q=num_heads, h_kv=num_kv_heads, head_dim=head_dim, n_splits=int(n_splits), scale=sc)
    k_merge(part_o=part_o, part_ml=part_ml, o=out, h_q=num_heads, head_dim=head_dim, n_splits=int(n_splits))
    return out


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
    import threading
    from sleek import _capture

    digest = hashlib.sha256((_LOWP_DYN_CAT_TEMPLATE + "\0" + op_name).encode("utf-8")).hexdigest()[:16]
    prog_name = f"attn_lowp_dyn_{digest}"
    cat_dir = hosted.store().root / "dyn_catalogs"
    cat_path = cat_dir / f"{prog_name}.py"
    eff_target = hosted.resolve_target(None)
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

