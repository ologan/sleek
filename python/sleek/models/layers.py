# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Stateless, explicit-kernel transformer layer primitives shared by ``sleek.models`` inference and training.

Design rules:
  - Never silently switch kernels based on input shape (no hidden ``if M == 1: gemv else: gemm``).
    Prefill calls ``linear_gemm_bf16``; decode calls ``linear_gemv_bf16`` / fused ``rms_*_gemv_bf16``.
  - Separate ``rms_norm_infer`` (inference BF16 weight, no ``rstd`` output) from ``rms_norm_train``
    (training FP32 owner ``gamma``, saves ``rstd`` for backward).
  - Zero PyTorch dependency; supports optional ``LaunchCache`` + ``kernel_fn`` injection so both
    standalone ``sleek.models`` and ``external training``'s local lock catalog share the exact same dispatch.
"""
from __future__ import annotations

from typing import Any, Callable

import sleek
import sleek.hosted as hosted

from ._adapter_cute import (
    ADAPTER_AOT_TARGETS,
    ADAPTER_FORMATS,
    fused_res_adaln_adapter,
    list_adapter_aot_specs,
    precompile_adapter_kernels,
)
from ._dsl_ops import (
    BF16_GEMV_EPILOGUES,
    adaln_rmsnorm_bf16,
    bf16_gemv_dsl,
    clear_dsl_op_cache,
    copy_col_slice_bf16,
    embed_gather_bf16 as _dsl_embed_gather_bf16,
    gated_rmsnorm_bf16,
    linear_bf16,
    list_model_dsl_programs,
    loop_state_update_bf16,
    precompile_model_dsl_ops,
    relu2_bf16,
    res_add_adaln_rmsnorm_bf16,
    res_add_rmsnorm_bf16,
    residual_gate_add_bf16,
    rms_norm_bf16,
    row_bias_add_bf16 as _dsl_row_bias_add_bf16,
    row_mul_bf16,
    select_bf16_gemv_schedule,
    silu_bf16,
)

__all__ = [
    "ADAPTER_AOT_TARGETS",
    "ADAPTER_FORMATS",
    "BF16_GEMV_EPILOGUES",
    "RMS_NORM_TRAIN_WIDTHS",
    "adaln_rmsnorm_bf16",
    "argmax_step_bf16",
    "bf16_gemv_dsl",
    "clear_dsl_op_cache",
    "copy_col_slice_bf16",
    "embed_gather_bf16",
    "embedding_publish_bf16",
    "embedding_train_backward_ordered",
    "embedding_train_backward_publish",
    "embedding_train_forward",
    "fused_res_adaln_adapter",
    "gated_rmsnorm_bf16",
    "hosted_row_bias_add_kernel",
    "linear_bf16",
    "linear_gemm_bf16",
    "linear_gemv_bf16",
    "linear_gemv_residual_bf16",
    "list_adapter_aot_specs",
    "list_model_dsl_programs",
    "loop_state_update_bf16",
    "precompile_adapter_kernels",
    "precompile_model_dsl_ops",
    "relu2_bf16",
    "res_add_adaln_rmsnorm_bf16",
    "res_add_rmsnorm_bf16",
    "residual_add_bf16",
    "residual_gate_add_bf16",
    "rms_linear_gemv_bf16",
    "rms_norm_bf16",
    "rms_norm_infer",
    "rms_norm_train",
    "rms_norm_train_site",
    "rms_swiglu_gemv_bf16",
    "rope_kv_write_bf16",
    "row_bias_add_bf16",
    "row_mul_bf16",
    "select_bf16_gemv_schedule",
    "silu_bf16",
    "swiglu_bf16",
]

RMS_NORM_TRAIN_WIDTHS = (256, 320, 384, 512, 1024, 1536, 2048)


def _run(
    prog: str,
    kwargs: dict,
    *,
    kernel_fn: Callable[[str], hosted.Kernel] = hosted.kernel,
    cache: hosted.LaunchCache | None = None,
    tag: tuple | None = None,
) -> None:
    if cache is not None and tag is not None:
        cache.run(tag, lambda: kernel_fn(prog).prepare(**kwargs))
    else:
        kernel_fn(prog)(**kwargs)


# --------------------------------------------------------------------------- Inference BF16 Primitives
def embed_gather_bf16(
    tokens: sleek.Tensor,
    table: sleek.Tensor,
    out: sleek.Tensor | None = None,
    *,
    t_len: int | None = None,
    cols: int | None = None,
    kernel_fn: Callable[[str], hosted.Kernel] = hosted.kernel,
    cache: hosted.LaunchCache | None = None,
    tag: tuple | None = None,
    target: str | None = None,
    stream: Any = None,
    pdl: bool = True,
) -> Any:
    """Gather BF16 embedding rows by int32 token IDs (OOB-clamped DSL kernel or legacy hosted cache)."""
    if cache is not None or kernel_fn is not hosted.kernel or t_len is not None or cols is not None:
        if out is None:
            raise ValueError("embed_gather_bf16: 'out' is required when using hosted cache/kernel_fn/t_len/cols")
        _run(
            "embed_gather_bf16",
            dict(
                tokens=tokens,
                table=table,
                out=out,
                t_len=int(tokens.shape[0] if t_len is None else t_len),
                cols=int(table.shape[1] if cols is None else cols),
            ),
            kernel_fn=kernel_fn, cache=cache, tag=tag,
        )
        return out
    return _dsl_embed_gather_bf16(tokens, table, out, target=target, stream=stream, pdl=pdl)


def rms_norm_infer(
    x: sleek.Tensor,
    weight: sleek.Tensor,
    out: sleek.Tensor,
    *,
    eps: float,
    t_len: int | None = None,
    cols: int | None = None,
    kernel_fn: Callable[[str], hosted.Kernel] = hosted.kernel,
    cache: hosted.LaunchCache | None = None,
    tag: tuple | None = None,
) -> None:
    """Inference RMSNorm: BF16 weight, no ``rstd`` output (Proposal 3.1: distinct from ``rms_norm_train``)."""
    _run(
        "rms_norm_bf16",
        dict(
            x=x,
            weight=weight,
            out=out,
            t_len=int(x.shape[0] if t_len is None else t_len),
            cols=int(x.shape[1] if cols is None else cols),
            eps=float(eps),
        ),
        kernel_fn=kernel_fn, cache=cache, tag=tag,
    )


def linear_gemm_bf16(
    x: sleek.Tensor,
    w: sleek.Tensor,
    y: sleek.Tensor,
    *,
    kernel_fn: Callable[[str], hosted.Kernel] = hosted.kernel,
    cache: hosted.LaunchCache | None = None,
    tag: tuple | None = None,
) -> None:
    """Explicit BF16 GEMM ``y = x @ w.T`` for prefill / batched rows (Proposal 3.1: never switches on M==1)."""
    _run("bf16_gemm", dict(a=x, b=w, c=y), kernel_fn=kernel_fn, cache=cache, tag=tag)


def linear_gemv_bf16(
    x: sleek.Tensor,
    w: sleek.Tensor,
    y: sleek.Tensor,
    *,
    n_dim: int | None = None,
    k_dim: int | None = None,
    kernel_fn: Callable[[str], hosted.Kernel] = hosted.kernel,
    cache: hosted.LaunchCache | None = None,
    tag: tuple | None = None,
) -> None:
    """Explicit single-token BF16 GEMV ``y[1, N] = x[1, K] @ w[N, K].T`` (1 warp/CTA, direct L1)."""
    _run(
        "bf16_gemv",
        dict(
            x=x,
            w=w,
            y=y,
            n_dim=int(w.shape[0] if n_dim is None else n_dim),
            k_dim=int(w.shape[1] if k_dim is None else k_dim),
        ),
        kernel_fn=kernel_fn, cache=cache, tag=tag,
    )


def rms_linear_gemv_bf16(
    x: sleek.Tensor,
    rms_w: sleek.Tensor,
    w: sleek.Tensor,
    y: sleek.Tensor,
    *,
    eps: float,
    n_dim: int | None = None,
    k_dim: int | None = None,
    kernel_fn: Callable[[str], hosted.Kernel] = hosted.kernel,
    cache: hosted.LaunchCache | None = None,
    tag: tuple | None = None,
) -> None:
    """Fused RMSNorm + single-token BF16 GEMV (bit-identical to ``rms_norm_infer`` + ``linear_gemv_bf16``)."""
    _run(
        "rms_gemv_bf16",
        dict(
            x=x,
            rms_w=rms_w,
            w=w,
            y=y,
            n_dim=int(w.shape[0] if n_dim is None else n_dim),
            k_dim=int(w.shape[1] if k_dim is None else k_dim),
            eps=float(eps),
        ),
        kernel_fn=kernel_fn, cache=cache, tag=tag,
    )


def rms_swiglu_gemv_bf16(
    x: sleek.Tensor,
    rms_w: sleek.Tensor,
    w_gu: sleek.Tensor,
    y: sleek.Tensor,
    *,
    eps: float,
    inter_dim: int | None = None,
    k_dim: int | None = None,
    kernel_fn: Callable[[str], hosted.Kernel] = hosted.kernel,
    cache: hosted.LaunchCache | None = None,
    tag: tuple | None = None,
) -> None:
    """Fused RMSNorm + packed gate/up GEMV + SwiGLU (bit-identical to unfused 15-kernel MLP)."""
    _run(
        "rms_swiglu_gemv_bf16",
        dict(
            x=x,
            rms_w=rms_w,
            w_gu=w_gu,
            y=y,
            inter_dim=int(w_gu.shape[0] // 2 if inter_dim is None else inter_dim),
            k_dim=int(w_gu.shape[1] if k_dim is None else k_dim),
            eps=float(eps),
        ),
        kernel_fn=kernel_fn, cache=cache, tag=tag,
    )


def linear_gemv_residual_bf16(
    x: sleek.Tensor,
    w: sleek.Tensor,
    residual: sleek.Tensor,
    y: sleek.Tensor,
    *,
    n_dim: int | None = None,
    k_dim: int | None = None,
    kernel_fn: Callable[[str], hosted.Kernel] = hosted.kernel,
    cache: hosted.LaunchCache | None = None,
    tag: tuple | None = None,
) -> None:
    """Fused single-token BF16 GEMV + residual add (bit-identical to ``linear_gemv_bf16`` + ``residual_add_bf16``)."""
    _run(
        "gemv_residual_bf16",
        dict(
            x=x,
            w=w,
            residual=residual,
            y=y,
            n_dim=int(w.shape[0] if n_dim is None else n_dim),
            k_dim=int(w.shape[1] if k_dim is None else k_dim),
        ),
        kernel_fn=kernel_fn, cache=cache, tag=tag,
    )


def rope_kv_write_bf16(
    q_in: sleek.Tensor,
    k_in: sleek.Tensor,
    v_in: sleek.Tensor,
    cos_sin: sleek.Tensor,
    pos_dev: sleek.Tensor,
    q_out: sleek.Tensor,
    k_cache: sleek.Tensor,
    v_cache: sleek.Tensor,
    *,
    h_q: int,
    h_kv: int,
    head_dim: int,
    interleaved: bool = False,
    t_len: int | None = None,
    kernel_fn: Callable[[str], hosted.Kernel] = hosted.kernel,
    cache: hosted.LaunchCache | None = None,
    tag: tuple | None = None,
) -> None:
    """Apply rotary position embeddings to Q/K and write K/V into the static KV cache."""
    _run(
        "rope_kv_write_bf16",
        dict(
            q_in=q_in,
            k_in=k_in,
            v_in=v_in,
            cos_sin=cos_sin,
            pos_dev=pos_dev,
            q_out=q_out,
            k_cache=k_cache,
            v_cache=v_cache,
            t_len=int(q_in.shape[0] if t_len is None else t_len),
            h_q=int(h_q),
            h_kv=int(h_kv),
            head_dim=int(head_dim),
            interleaved=1 if interleaved else 0,
        ),
        kernel_fn=kernel_fn, cache=cache, tag=tag,
    )


def swiglu_bf16(
    gate: sleek.Tensor,
    up: sleek.Tensor,
    out: sleek.Tensor,
    *,
    t_len: int | None = None,
    cols: int | None = None,
    kernel_fn: Callable[[str], hosted.Kernel] = hosted.kernel,
    cache: hosted.LaunchCache | None = None,
    tag: tuple | None = None,
) -> None:
    """Elementwise SwiGLU ``silu(gate) * up`` in FP32, rounded once to BF16."""
    _run(
        "swiglu_bf16",
        dict(
            gate=gate,
            up=up,
            out=out,
            t_len=int(gate.shape[0] if t_len is None else t_len),
            cols=int(gate.shape[1] if cols is None else cols),
        ),
        kernel_fn=kernel_fn, cache=cache, tag=tag,
    )


def residual_add_bf16(
    a: sleek.Tensor,
    b: sleek.Tensor,
    out: sleek.Tensor,
    *,
    t_len: int | None = None,
    cols: int | None = None,
    kernel_fn: Callable[[str], hosted.Kernel] = hosted.kernel,
    cache: hosted.LaunchCache | None = None,
    tag: tuple | None = None,
) -> None:
    """Elementwise residual add ``BF16(F32(a) + F32(b))``."""
    _run(
        "residual_add_bf16",
        dict(
            a=a,
            b=b,
            out=out,
            t_len=int(a.shape[0] if t_len is None else t_len),
            cols=int(a.shape[1] if cols is None else cols),
        ),
        kernel_fn=kernel_fn, cache=cache, tag=tag,
    )


_ROW_BIAS_ADD_CAT_TEMPLATE = '''from sleek.dsl import BF16, dims, dt, f32, kernel, round_to

def _prog():
    R, C = dims(R=16, C=64)

    @kernel(name={prog_name!r})
    def fn(x: BF16[R, C], bias: BF16[C]):
        return {{"y": BF16(round_to(f32(x) + f32(bias), dt.bf16))}}

    return fn

PROGRAMS = {{{prog_name!r}: _prog}}
def names(): return ({prog_name!r},)
def program(n): return PROGRAMS[n]()
'''


_ROW_BIAS_ADD_KERNEL: hosted.Kernel | None = None


def hosted_row_bias_add_kernel() -> hosted.Kernel:
    """Build/verify/load the dynamic BF16 2-D row-bias addition kernel via ``sleek.hosted`` (Layer-3 clean)."""
    global _ROW_BIAS_ADD_KERNEL
    if _ROW_BIAS_ADD_KERNEL is not None:
        return _ROW_BIAS_ADD_KERNEL
    import os
    import threading
    from sleek import _capture

    prog_name = "model_row_bias_add_bf16"
    cat_dir = hosted.store().root / "dyn_catalogs"
    cat_path = cat_dir / f"{prog_name}.py"
    if _capture.depth > 0:
        raise sleek.CaptureError(
            "sleek.models.layers: row_bias_add_bf16 first seen during CUDA Graph capture; "
            "warm up eagerly before capture"
        )
    txt = _ROW_BIAS_ADD_CAT_TEMPLATE.format(prog_name=prog_name)
    if not cat_path.exists() or cat_path.read_text(encoding="utf-8") != txt:
        cat_dir.mkdir(parents=True, exist_ok=True)
        tmp = cat_path.with_name(f"{cat_path.name}.{os.getpid()}.{threading.get_ident()}")
        tmp.write_text(txt, encoding="utf-8")
        os.replace(tmp, cat_path)
    kern = hosted.verify_local_kernel(
        prog_name, str(cat_path), check_summary="sleek.models BF16 row-bias add oracle"
    )
    _ROW_BIAS_ADD_KERNEL = kern
    return kern


def row_bias_add_bf16(
    x: sleek.Tensor,
    bias: sleek.Tensor,
    out: sleek.Tensor | None = None,
    *,
    cache: hosted.LaunchCache | None = None,
    tag: tuple | None = None,
    target: str | None = None,
    stream: Any = None,
    pdl: bool = True,
) -> Any:
    """Broadcast 1-D bias add ``out[r, c] = BF16(F32(x[r, c]) + F32(bias[c]))`` (CUDAGraph-safe)."""
    if cache is not None and tag is not None:
        if out is None:
            raise ValueError("row_bias_add_bf16: 'out' is required when using hosted LaunchCache")
        kern = hosted_row_bias_add_kernel()
        cache.run(tag, lambda: kern.prepare(x=x, bias=bias, y=out))
        return out
    return _dsl_row_bias_add_bf16(x, bias, out, target=target, stream=stream, pdl=pdl)


def argmax_step_bf16(
    logits: sleek.Tensor,
    cur_tok: sleek.Tensor,
    pos_dev: sleek.Tensor,
    out_tokens: sleek.Tensor,
    *,
    vocab_size: int,
    max_out: int,
    kernel_fn: Callable[[str], hosted.Kernel] = hosted.kernel,
    cache: hosted.LaunchCache | None = None,
    tag: tuple | None = None,
) -> None:
    """Device-side argmax + pos_dev increment for CUDAGraph-capturable greedy decode."""
    _run(
        "argmax_step_bf16",
        dict(
            logits=logits,
            cur_tok=cur_tok,
            pos_dev=pos_dev,
            out_tokens=out_tokens,
            vocab_size=int(vocab_size),
            max_out=int(max_out),
        ),
        kernel_fn=kernel_fn, cache=cache, tag=tag,
    )


# --------------------------------------------------------------------------- Training Primitives (shared with external training)
def rms_norm_train_site(c: int) -> str:
    """Program name for training RMSNorm at feature width ``c``."""
    return "rms_norm" if c == 768 else (f"rms_norm_c{c}" if c in RMS_NORM_TRAIN_WIDTHS else "rms_norm_any")


def rms_norm_train(
    x: sleek.Tensor,
    gamma: sleek.Tensor,
    out: sleek.Tensor,
    rstd: sleek.Tensor,
    *,
    eps: float,
    kernel_fn: Callable[[str], hosted.Kernel] = hosted.kernel,
    cache: hosted.LaunchCache | None = None,
    tag: tuple | None = None,
) -> None:
    """Training RMSNorm (Proposal 3.1: distinct from ``rms_norm_infer``): FP32 owner ``gamma``, writes ``rstd``."""
    site = rms_norm_train_site(int(x.shape[1]))
    _run(
        site,
        dict(x=x, gamma=gamma, y=out, rstd=rstd, eps=float(eps)),
        kernel_fn=kernel_fn, cache=cache, tag=tag,
    )


def embedding_train_forward(
    ids: sleek.Tensor,
    table: sleek.Tensor,
    out: sleek.Tensor,
    *,
    kernel_fn: Callable[[str], hosted.Kernel] = hosted.kernel,
    cache: hosted.LaunchCache | None = None,
    tag: tuple | None = None,
) -> None:
    """Training embedding gather ``out[i] = table[ids[i]]`` (int64 token IDs)."""
    site = "embedding_gather" if int(table.shape[1]) == 768 else "embedding_gather_any"
    _run(site, dict(ids=ids, E=table, out=out), kernel_fn=kernel_fn, cache=cache, tag=tag)


def embedding_train_backward_ordered(
    offsets: sleek.Tensor,
    positions: sleek.Tensor,
    dx: sleek.Tensor,
    d_table: sleek.Tensor,
    *,
    kernel_fn: Callable[[str], hosted.Kernel] = hosted.kernel,
    cache: hosted.LaunchCache | None = None,
    tag: tuple | None = None,
) -> None:
    """Deterministic atomic-free ordered embedding backward scatter into FP32 ``d_table``."""
    site = "embedding_ordered_scatter" if int(dx.shape[1]) == 768 else "embedding_ordered_scatter_any"
    _run(
        site,
        dict(offsets=offsets, pos=positions, dx=dx, dE=d_table, dE_out=d_table),
        kernel_fn=kernel_fn, cache=cache, tag=tag,
    )


def embedding_train_backward_publish(
    offsets: sleek.Tensor,
    positions: sleek.Tensor,
    dx: sleek.Tensor,
    d_table: sleek.Tensor,
    *,
    kernel_fn: Callable[[str], hosted.Kernel] = hosted.kernel,
    cache: hosted.LaunchCache | None = None,
    tag: tuple | None = None,
) -> None:
    """Deterministic atomic-free ordered embedding backward publish into BF16 ``d_table``."""
    site = "embedding_ordered_publish" if int(dx.shape[1]) == 768 else "embedding_ordered_publish_any"
    _run(
        site,
        dict(offsets=offsets, pos=positions, dx=dx, dE=d_table),
        kernel_fn=kernel_fn, cache=cache, tag=tag,
    )


def embedding_publish_bf16(
    src: sleek.Tensor,
    dst: sleek.Tensor,
    *,
    kernel_fn: Callable[[str], hosted.Kernel] = hosted.kernel,
    cache: hosted.LaunchCache | None = None,
    tag: tuple | None = None,
) -> None:
    """Single-rounding FP32 -> BF16 weight/gradient table publish."""
    site = "embedding_publish" if int(src.shape[1]) == 768 else "embedding_publish_any"
    _run(site, dict(src=src, dst=dst), kernel_fn=kernel_fn, cache=cache, tag=tag)

