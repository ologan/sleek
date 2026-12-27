# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""PyTorch custom_op wrappers for FP8 blockwise quantizers and dense/grouped GEMMs."""
from __future__ import annotations

import math
from typing import Any

from .._batch_invariant import (
    batch_invariant_extra_kwargs,
    enable_batch_invariance,
    is_batch_invariant_enabled,
    resolve_blockwise_batch_invariant,
)
from .._common import (
    _allow_meta_device,
    _check_cuda_same_device,
    _register_forward_only_autograd,
    _resolve_torch_stream,
    torch,
)
from ._common import (
    _FP8_E4M3_DT,
    _check_fp8_input_dtype,
    _ensure_primitive_custom_ops,
    _normalize_gemm_out_dtype,
    _validate_encoded_pos_int,
    _validate_opt_pos_int,
)

_VALID_BLOCKWISE_BACKENDS = ("auto", "tcgen05", "warp_mma")


def _validate_blockwise_backend(backend: str, fn_name: str) -> str:
    if not isinstance(backend, str) or backend not in _VALID_BLOCKWISE_BACKENDS:
        raise ValueError(
            f"{fn_name}: backend must be one of {_VALID_BLOCKWISE_BACKENDS}, got {backend!r}"
        )
    return backend


def _ceil_div_128(n: int) -> int:
    return (n + 127) // 128


def _pad_2d_to_128(t: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
    """Zero-pad a 2-D tensor ``[R, C]`` to ``[rows, cols]`` (FP8/uint8/BF16/FP32 safe)."""
    r, c = int(t.shape[0]), int(t.shape[1])
    if r == rows and c == cols:
        return t.contiguous()
    out = t.new_zeros((rows, cols))
    out[:r, :c] = t
    return out


def _pad_3d_to_128(t: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
    """Zero-pad a 3-D tensor ``[E, R, C]`` to ``[E, rows, cols]`` (FP8/uint8/BF16/FP32 safe)."""
    e, r, c = int(t.shape[0]), int(t.shape[1]), int(t.shape[2])
    if r == rows and c == cols:
        return t.contiguous()
    out = t.new_zeros((e, rows, cols))
    out[:, :r, :c] = t
    return out


def _fp8_as_f32(t: torch.Tensor) -> torch.Tensor:
    """Interpret ``float8_e4m3fn`` or raw ``uint8`` E4M3FN storage as ``float32``."""
    if t.dtype == torch.uint8:
        if _FP8_E4M3_DT is None:
            raise RuntimeError("sleek.torch FP8 blockwise backward requires torch.float8_e4m3fn support")
        return t.view(_FP8_E4M3_DT).to(torch.float32)
    return t.to(torch.float32)


def _expand_scale_a(scale_a: torch.Tensor, k: int) -> torch.Tensor:
    return scale_a.repeat_interleave(128, dim=1)[:, :k]


def _expand_scale_b_2d(scale_b: torch.Tensor, n: int, k: int) -> torch.Tensor:
    return scale_b.repeat_interleave(128, dim=0)[:n, :].repeat_interleave(128, dim=1)[:, :k]


def _expand_scale_b_3d(scale_b: torch.Tensor, n: int, k: int) -> torch.Tensor:
    return scale_b.repeat_interleave(128, dim=1)[:, :n, :].repeat_interleave(128, dim=2)[:, :, :k]


def _cast_fp8_grad(g_f32: torch.Tensor, target_dtype: torch.dtype) -> torch.Tensor:
    if _FP8_E4M3_DT is not None and target_dtype == _FP8_E4M3_DT:
        return g_f32.clamp(-448.0, 448.0).to(target_dtype)
    return g_f32.to(target_dtype)


def _fp8_blockwise_gemm_bwd_impl(
    grad_out: torch.Tensor,
    a_fp8: torch.Tensor,
    scale_a: torch.Tensor,
    b_fp8: torch.Tensor,
    scale_b: torch.Tensor,
    *,
    need_a: bool,
    need_sa: bool,
    need_b: bool,
    need_sb: bool,
    quant_1x128_fn: Any,
    quant_128x128_fn: Any,
    gemm_fn: Any,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute ``(da_fp8, dscale_a, db_fp8, dscale_b)`` for ``C = (a_fp8 * scale_a) @ (b_fp8 * scale_b)^T``.

    Uses transposed FP8 blockwise quantization + GEMM with explicit zero-padding on any
    ``M % 128 != 0``, ``N % 128 != 0``, or ``K % 128 != 0`` tail (preventing ``pytorch/ao#5223``
    tail corruption).
    """
    m, k = int(a_fp8.shape[0]), int(a_fp8.shape[1])
    n = int(b_fp8.shape[0])
    k_blocks = _ceil_div_128(k)
    n_blocks = _ceil_div_128(n)
    m_blocks = _ceil_div_128(m)
    k_pad = k_blocks * 128
    n_pad = n_blocks * 128
    m_pad = m_blocks * 128
    dev = scale_a.device

    dc_f32 = grad_out.to(torch.float32).contiguous()

    da_fp8 = torch.empty((0,), dtype=a_fp8.dtype, device=dev)
    dscale_a = torch.empty((0,), dtype=torch.float32, device=dev)
    if need_a or need_sa:
        # dA_deq = dC @ B = dC @ (B^T)^T where B^T preserves exact 128x128 block scales.
        dc_pad = _pad_2d_to_128(dc_f32, m, n_pad)
        dc_q, dc_s = quant_1x128_fn(dc_pad)
        b_pad = _pad_2d_to_128(b_fp8, n_pad, k_pad)
        b_t = b_pad.transpose(0, 1).contiguous()
        sb_t = scale_b.transpose(0, 1).contiguous()
        da_deq_pad = gemm_fn(dc_q, dc_s, b_t, sb_t)
        da_deq = da_deq_pad[:, :k].to(torch.float32)
        if need_a:
            sa_exp = _expand_scale_a(scale_a, k)
            da_fp8 = _cast_fp8_grad(da_deq * sa_exp, a_fp8.dtype)
        if need_sa:
            a_f32 = _fp8_as_f32(a_fp8)
            prod_a = _pad_2d_to_128(da_deq * a_f32, m, k_pad)
            dscale_a = prod_a.reshape(m, k_blocks, 128).sum(dim=-1)

    db_fp8 = torch.empty((0,), dtype=b_fp8.dtype, device=dev)
    dscale_b = torch.empty((0,), dtype=torch.float32, device=dev)
    if need_b or need_sb:
        # dB_deq = dC^T @ A = dC^T @ (A^T)^T with zero-padded M_pad & K_pad tails.
        dc_t_pad = _pad_2d_to_128(dc_f32.transpose(0, 1).contiguous(), n, m_pad)
        dc_t_q, dc_t_s = quant_1x128_fn(dc_t_pad)
        a_deq = _fp8_as_f32(a_fp8) * _expand_scale_a(scale_a, k)
        a_t_pad = _pad_2d_to_128(a_deq.transpose(0, 1).contiguous(), k_pad, m_pad)
        a_t_q, a_t_s = quant_128x128_fn(a_t_pad)
        db_deq_pad = gemm_fn(dc_t_q, dc_t_s, a_t_q, a_t_s)
        db_deq = db_deq_pad[:, :k].to(torch.float32)
        if need_b:
            sb_exp = _expand_scale_b_2d(scale_b, n, k)
            db_fp8 = _cast_fp8_grad(db_deq * sb_exp, b_fp8.dtype)
        if need_sb:
            b_f32 = _fp8_as_f32(b_fp8)
            prod_b = _pad_2d_to_128(db_deq * b_f32, n_pad, k_pad)
            dscale_b = prod_b.reshape(n_blocks, 128, k_blocks, 128).sum(dim=(1, 3))

    return da_fp8, dscale_a, db_fp8, dscale_b


def _fp8_blockwise_grouped_gemm_bwd_impl(
    grad_out: torch.Tensor,
    a_fp8: torch.Tensor,
    scale_a: torch.Tensor,
    b_fp8_experts: torch.Tensor,
    scale_b_experts: torch.Tensor,
    expert_offsets: torch.Tensor,
    *,
    need_a: bool,
    need_sa: bool,
    need_b: bool,
    need_sb: bool,
    quant_1x128_fn: Any,
    quant_128x128_fn: Any,
    gemm_fn: Any,
    grouped_gemm_fn: Any,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute ``(da_fp8, dscale_a, db_fp8_experts, dscale_b_experts)`` for ragged MoE FP8 grouped GEMM.

    Guarantees:
      - Empty experts (``expert_offsets[e] == expert_offsets[e + 1]``, i.e. ``split_size == 0``)
        receive bit-exact zero gradients (fixing ``pytorch/pytorch#172439``).
      - Arbitrary ``K % 128 != 0`` and ``N % 128 != 0`` tails are zero-padded cleanly before kernel
        dispatch and sliced back (fixing ``pytorch/ao#5223``).
      - Zero host syncs under active CUDA graph capture.
    """
    m_total, k = int(a_fp8.shape[0]), int(a_fp8.shape[1])
    num_experts, n = int(b_fp8_experts.shape[0]), int(b_fp8_experts.shape[1])
    k_blocks = _ceil_div_128(k)
    n_blocks = _ceil_div_128(n)
    k_pad = k_blocks * 128
    n_pad = n_blocks * 128
    dev = scale_a.device

    dc_f32 = grad_out.to(torch.float32).contiguous()

    da_fp8 = torch.empty((0,), dtype=a_fp8.dtype, device=dev)
    dscale_a = torch.empty((0,), dtype=torch.float32, device=dev)
    if need_a or need_sa:
        dc_pad = _pad_2d_to_128(dc_f32, m_total, n_pad)
        dc_q, dc_s = quant_1x128_fn(dc_pad)
        b_pad = _pad_3d_to_128(b_fp8_experts, n_pad, k_pad)
        b_t = b_pad.transpose(1, 2).contiguous()
        sb_t = scale_b_experts.transpose(1, 2).contiguous()
        da_deq_pad = grouped_gemm_fn(dc_q, dc_s, b_t, sb_t, expert_offsets)
        da_deq = da_deq_pad[:, :k].to(torch.float32)
        if need_a:
            sa_exp = _expand_scale_a(scale_a, k)
            da_fp8 = _cast_fp8_grad(da_deq * sa_exp, a_fp8.dtype)
        if need_sa:
            a_f32 = _fp8_as_f32(a_fp8)
            prod_a = _pad_2d_to_128(da_deq * a_f32, m_total, k_pad)
            dscale_a = prod_a.reshape(m_total, k_blocks, 128).sum(dim=-1)

    db_fp8 = torch.empty((0,), dtype=b_fp8_experts.dtype, device=dev)
    dscale_b = torch.empty((0,), dtype=torch.float32, device=dev)
    if need_b or need_sb:
        db_deq = torch.zeros((num_experts, n, k), dtype=torch.float32, device=dev)
        a_deq = _fp8_as_f32(a_fp8) * _expand_scale_a(scale_a, k)
        capturing = bool(a_fp8.is_cuda and torch.cuda.is_current_stream_capturing())
        if capturing:
            row_idx = torch.arange(m_total, device=dev, dtype=expert_offsets.dtype).unsqueeze(0)
            starts = expert_offsets[:-1].unsqueeze(1)
            ends = expert_offsets[1:].unsqueeze(1)
            mask = ((row_idx >= starts) & (row_idx < ends)).to(torch.float32)
            # Empty experts (starts == ends) have all-zero masks -> exact 0.0 gradients.
            db_deq = torch.einsum("em,mn,mk->enk", mask, dc_f32, a_deq)
        else:
            offs = [int(v) for v in expert_offsets.tolist()]
            if offs[0] < 0 or offs[-1] > m_total or any(offs[i] > offs[i + 1] for i in range(num_experts)):
                raise ValueError(
                    f"sleek.torch.fp8_blockwise_grouped_gemm_bwd: expert_offsets must be monotonic within "
                    f"[0, {m_total}], got {offs}"
                )
            for e in range(num_experts):
                s0, s1 = offs[e], offs[e + 1]
                m_e = s1 - s0
                if m_e == 0:
                    # Empty expert (split_size == 0): preserve bit-exact 0.0 gradient (pytorch/pytorch#172439).
                    continue
                m_e_pad = _ceil_div_128(m_e) * 128
                dc_e_t_pad = _pad_2d_to_128(dc_f32[s0:s1].transpose(0, 1).contiguous(), n, m_e_pad)
                dc_e_q, dc_e_s = quant_1x128_fn(dc_e_t_pad)
                a_e_t_pad = _pad_2d_to_128(a_deq[s0:s1].transpose(0, 1).contiguous(), k_pad, m_e_pad)
                a_e_q, a_e_s = quant_128x128_fn(a_e_t_pad)
                db_e_pad = gemm_fn(dc_e_q, dc_e_s, a_e_q, a_e_s)
                db_deq[e] = db_e_pad[:, :k].to(torch.float32)

        zero_f32 = torch.zeros((), dtype=torch.float32, device=dev)
        if need_b:
            sb_exp = _expand_scale_b_3d(scale_b_experts, n, k)
            # Guard against 0.0 * non-finite scale poisoning empty experts.
            db_scaled = torch.where(db_deq == 0.0, zero_f32, db_deq * sb_exp)
            db_fp8 = _cast_fp8_grad(db_scaled, b_fp8_experts.dtype)
        if need_sb:
            b_f32 = _fp8_as_f32(b_fp8_experts)
            prod_b = _pad_3d_to_128(torch.where(db_deq == 0.0, zero_f32, db_deq * b_f32), n_pad, k_pad)
            dscale_b = prod_b.reshape(num_experts, n_blocks, 128, k_blocks, 128).sum(dim=(2, 4))

    return da_fp8, dscale_a, db_fp8, dscale_b


def _validate_quantize_fp8_1x128(x: torch.Tensor, eps: float, *, allow_meta: bool) -> float:
    fn = "sleek.torch.quantize_fp8_1x128"
    if _FP8_E4M3_DT is None:
        raise RuntimeError(f"{fn} requires torch.float8_e4m3fn support")
    _check_cuda_same_device((("x", x),), fn, allow_meta=allow_meta)
    if len(x.shape) != 2:
        raise ValueError(f"{fn} expects 2-D [M, K], got {tuple(x.shape)}")
    if x.shape[0] <= 0 or x.shape[1] <= 0:
        raise ValueError(f"{fn} requires M >= 1 and K >= 1, got {tuple(x.shape)}")
    if x.dtype not in (torch.bfloat16, torch.float32):
        raise TypeError(f"{fn} expects bfloat16 or float32 x, got {x.dtype}")
    if isinstance(eps, torch.SymFloat):
        return eps
    eff_eps = float(eps)
    if not torch.compiler.is_compiling() and (not math.isfinite(eff_eps) or eff_eps <= 0.0):
        raise ValueError(f"{fn}: eps must be finite and > 0, got {eps!r}")
    return eff_eps


def _validate_quantize_fp8_128x128(w: torch.Tensor, eps: float, *, allow_meta: bool) -> float:
    fn = "sleek.torch.quantize_fp8_128x128"
    if _FP8_E4M3_DT is None:
        raise RuntimeError(f"{fn} requires torch.float8_e4m3fn support")
    _check_cuda_same_device((("w", w),), fn, allow_meta=allow_meta)
    if len(w.shape) not in (2, 3):
        raise ValueError(f"{fn} expects 2-D [N, K] or 3-D [E, N, K], got {tuple(w.shape)}")
    if (len(w.shape) == 3 and w.shape[0] <= 0) or w.shape[-2] <= 0 or w.shape[-1] <= 0:
        raise ValueError(f"{fn} requires positive dims, got {tuple(w.shape)}")
    if w.dtype not in (torch.bfloat16, torch.float32):
        raise TypeError(f"{fn} expects bfloat16 or float32 w, got {w.dtype}")
    if isinstance(eps, torch.SymFloat):
        return eps
    eff_eps = float(eps)
    if not torch.compiler.is_compiling() and (not math.isfinite(eff_eps) or eff_eps <= 0.0):
        raise ValueError(f"{fn}: eps must be finite and > 0, got {eps!r}")
    return eff_eps


def _validate_fp8_blockwise_gemm(
    a_fp8: torch.Tensor,
    scale_a: torch.Tensor,
    b_fp8: torch.Tensor,
    scale_b: torch.Tensor,
    out_dtype: str,
    backend: str,
    ab_stages: int,
    acc_stages: int,
    *,
    allow_meta: bool,
) -> tuple[int | None, int | None]:
    fn = "sleek.torch.fp8_blockwise_gemm"
    _check_cuda_same_device(
        (("a_fp8", a_fp8), ("scale_a", scale_a), ("b_fp8", b_fp8), ("scale_b", scale_b)),
        fn,
        allow_meta=allow_meta,
    )
    if len(a_fp8.shape) != 2 or len(b_fp8.shape) != 2:
        raise ValueError(
            f"{fn} expects 2-D a_fp8 [M, K] and b_fp8 [N, K], got a={tuple(a_fp8.shape)}, b={tuple(b_fp8.shape)}"
        )
    M, K = a_fp8.shape
    N, Kb = b_fp8.shape
    if M <= 0 or N <= 0 or K <= 0 or K != Kb:
        raise ValueError(
            f"{fn}: incompatible shapes a={tuple(a_fp8.shape)}, b={tuple(b_fp8.shape)} "
            "(M, N, K must be > 0 and K must match)"
        )
    k_blocks = (K + 127) // 128
    n_blocks = (N + 127) // 128
    if len(scale_a.shape) != 2 or scale_a.shape[0] != M or scale_a.shape[1] != k_blocks:
        raise ValueError(f"{fn}: scale_a shape {tuple(scale_a.shape)} != expected {(M, k_blocks)}")
    if len(scale_b.shape) != 2 or scale_b.shape[0] != n_blocks or scale_b.shape[1] != k_blocks:
        raise ValueError(f"{fn}: scale_b shape {tuple(scale_b.shape)} != expected {(n_blocks, k_blocks)}")
    _check_fp8_input_dtype("a_fp8", a_fp8, fn)
    _check_fp8_input_dtype("b_fp8", b_fp8, fn)
    if scale_a.dtype != torch.float32 or scale_b.dtype != torch.float32:
        raise TypeError(
            f"{fn} requires float32 scales, got scale_a={scale_a.dtype}, scale_b={scale_b.dtype}"
        )
    if out_dtype not in ("bfloat16", "float32"):
        raise TypeError(f"{fn}: out_dtype must be 'bfloat16' or 'float32', got {out_dtype!r}")
    _validate_blockwise_backend(backend, fn)
    eff_ab = _validate_encoded_pos_int(ab_stages, "ab_stages", fn)
    eff_acc = _validate_encoded_pos_int(acc_stages, "acc_stages", fn)
    return eff_ab, eff_acc


def _validate_fp8_blockwise_grouped_gemm(
    a_fp8: torch.Tensor,
    scale_a: torch.Tensor,
    b_fp8_experts: torch.Tensor,
    scale_b_experts: torch.Tensor,
    expert_offsets: torch.Tensor,
    out_dtype: str,
    backend: str,
    ab_stages: int,
    acc_stages: int,
    *,
    allow_meta: bool,
) -> tuple[int | None, int | None]:
    fn = "sleek.torch.fp8_blockwise_grouped_gemm"
    _check_cuda_same_device(
        (
            ("a_fp8", a_fp8),
            ("scale_a", scale_a),
            ("b_fp8_experts", b_fp8_experts),
            ("scale_b_experts", scale_b_experts),
            ("expert_offsets", expert_offsets),
        ),
        fn,
        allow_meta=allow_meta,
    )
    if len(a_fp8.shape) != 2 or len(b_fp8_experts.shape) != 3:
        raise ValueError(
            f"{fn} expects a_fp8 [M_total, K] and b_fp8_experts [E, N, K], "
            f"got a={tuple(a_fp8.shape)}, b={tuple(b_fp8_experts.shape)}"
        )
    M, K = a_fp8.shape
    E, N, Kb = b_fp8_experts.shape
    if M <= 0 or E <= 0 or N <= 0 or K <= 0 or K != Kb:
        raise ValueError(
            f"{fn}: incompatible shapes a={tuple(a_fp8.shape)}, b={tuple(b_fp8_experts.shape)} "
            "(M, E, N, K must be > 0 and K must match)"
        )
    k_blocks = (K + 127) // 128
    n_blocks = (N + 127) // 128
    if len(scale_a.shape) != 2 or scale_a.shape[0] != M or scale_a.shape[1] != k_blocks:
        raise ValueError(f"{fn}: scale_a shape {tuple(scale_a.shape)} != expected {(M, k_blocks)}")
    if (
        len(scale_b_experts.shape) != 3
        or scale_b_experts.shape[0] != E
        or scale_b_experts.shape[1] != n_blocks
        or scale_b_experts.shape[2] != k_blocks
    ):
        raise ValueError(
            f"{fn}: scale_b_experts shape {tuple(scale_b_experts.shape)} != expected {(E, n_blocks, k_blocks)}"
        )
    if len(expert_offsets.shape) != 1 or expert_offsets.shape[0] != E + 1:
        raise ValueError(
            f"{fn}: expert_offsets must have shape ({E + 1},), got {tuple(expert_offsets.shape)}"
        )
    _check_fp8_input_dtype("a_fp8", a_fp8, fn)
    _check_fp8_input_dtype("b_fp8_experts", b_fp8_experts, fn)
    if scale_a.dtype != torch.float32 or scale_b_experts.dtype != torch.float32:
        raise TypeError(
            f"{fn} requires float32 scales, got scale_a={scale_a.dtype}, scale_b_experts={scale_b_experts.dtype}"
        )
    if expert_offsets.dtype != torch.int32:
        raise TypeError(f"{fn} requires int32 expert_offsets, got {expert_offsets.dtype}")
    if out_dtype not in ("bfloat16", "float32"):
        raise TypeError(f"{fn}: out_dtype must be 'bfloat16' or 'float32', got {out_dtype!r}")
    _validate_blockwise_backend(backend, fn)
    eff_ab = _validate_encoded_pos_int(ab_stages, "ab_stages", fn)
    eff_acc = _validate_encoded_pos_int(acc_stages, "acc_stages", fn)
    return eff_ab, eff_acc


def _register_fp8_ops() -> None:
    from ...blockwise_fp8 import (
        fp8_blockwise_gemm as _core_fp8_blockwise_gemm,
        fp8_blockwise_grouped_gemm as _core_fp8_blockwise_grouped_gemm,
        quantize_fp8_1x128 as _core_quantize_fp8_1x128,
        quantize_fp8_128x128 as _core_quantize_fp8_128x128,
    )

    @torch.library.custom_op("sleek::quantize_fp8_1x128", mutates_args=())
    def _quantize_fp8_1x128_op(
        x: torch.Tensor,
        eps: float,
        target: str,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        eff_eps = _validate_quantize_fp8_1x128(x, eps, allow_meta=False)
        m, k = int(x.shape[0]), int(x.shape[1])
        k_blocks = _ceil_div_128(k)
        k_pad = k_blocks * 128
        x_in = _pad_2d_to_128(x, m, k_pad) if (k % 128) != 0 else x
        out_fp8_pad = torch.empty((m, k_pad), dtype=torch.float8_e4m3fn, device=x.device)
        out_scale = torch.empty((m, k_blocks), dtype=torch.float32, device=x.device)
        _core_quantize_fp8_1x128(
            x_in,
            out_fp8=out_fp8_pad,
            out_scale=out_scale,
            eps=eff_eps,
            target=target or None,
            stream=_resolve_torch_stream(x),
        )
        out_fp8 = out_fp8_pad if k_pad == k else out_fp8_pad[:, :k].contiguous()
        return out_fp8, out_scale

    @_quantize_fp8_1x128_op.register_fake
    def _quantize_fp8_1x128_fake(
        x: torch.Tensor,
        eps: float,
        target: str,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _validate_quantize_fp8_1x128(x, eps, allow_meta=True)
        return (
            x.new_empty(x.shape, dtype=torch.float8_e4m3fn),
            x.new_empty((x.shape[0], (x.shape[1] + 127) // 128), dtype=torch.float32),
        )

    _register_forward_only_autograd(
        _quantize_fp8_1x128_op,
        "sleek.torch.quantize_fp8_1x128 supports forward/inference only and does not support autograd backward",
    )

    # ---- 3. FP8 128x128 Weight Quantizer (2-D & 3-D) ----
    @torch.library.custom_op("sleek::quantize_fp8_128x128", mutates_args=())
    def _quantize_fp8_128x128_op(
        w: torch.Tensor,
        eps: float,
        target: str,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        eff_eps = _validate_quantize_fp8_128x128(w, eps, allow_meta=False)
        n, k = int(w.shape[-2]), int(w.shape[-1])
        n_blocks, k_blocks = _ceil_div_128(n), _ceil_div_128(k)
        n_pad, k_pad = n_blocks * 128, k_blocks * 128
        padded = (n_pad != n) or (k_pad != k)
        if padded:
            w_in = _pad_2d_to_128(w, n_pad, k_pad) if len(w.shape) == 2 else _pad_3d_to_128(w, n_pad, k_pad)
        else:
            w_in = w
        pad_shape = (*w.shape[:-2], n_pad, k_pad)
        scale_shape = (*w.shape[:-2], n_blocks, k_blocks)
        out_fp8_pad = torch.empty(pad_shape, dtype=torch.float8_e4m3fn, device=w.device)
        out_scale = torch.empty(scale_shape, dtype=torch.float32, device=w.device)
        _core_quantize_fp8_128x128(
            w_in,
            out_fp8=out_fp8_pad,
            out_scale=out_scale,
            eps=eff_eps,
            target=target or None,
            stream=_resolve_torch_stream(w),
        )
        if not padded:
            return out_fp8_pad, out_scale
        out_fp8 = out_fp8_pad[:n, :k].contiguous() if len(w.shape) == 2 else out_fp8_pad[:, :n, :k].contiguous()
        return out_fp8, out_scale

    @_quantize_fp8_128x128_op.register_fake
    def _quantize_fp8_128x128_fake(
        w: torch.Tensor,
        eps: float,
        target: str,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _validate_quantize_fp8_128x128(w, eps, allow_meta=True)
        return (
            w.new_empty(w.shape, dtype=torch.float8_e4m3fn),
            w.new_empty(
                (*w.shape[:-2], (w.shape[-2] + 127) // 128, (w.shape[-1] + 127) // 128),
                dtype=torch.float32,
            ),
        )

    _register_forward_only_autograd(
        _quantize_fp8_128x128_op,
        "sleek.torch.quantize_fp8_128x128 supports forward/inference only and does not support autograd backward",
    )

    # ---- 4. FP8 Blockwise Dense GEMM (+ Differentiable Autograd Backward) ----
    @torch.library.custom_op("sleek::fp8_blockwise_gemm", mutates_args=())
    def _fp8_blockwise_gemm_op(
        a_fp8: torch.Tensor,
        scale_a: torch.Tensor,
        b_fp8: torch.Tensor,
        scale_b: torch.Tensor,
        out_dtype: str,
        backend: str,
        ab_stages: int,
        acc_stages: int,
        target: str,
    ) -> torch.Tensor:
        eff_ab, eff_acc = _validate_fp8_blockwise_gemm(
            a_fp8, scale_a, b_fp8, scale_b, out_dtype, backend, ab_stages, acc_stages, allow_meta=False
        )
        m, k = int(a_fp8.shape[0]), int(a_fp8.shape[1])
        n = int(b_fp8.shape[0])
        k_pad = _ceil_div_128(k) * 128
        n_pad = _ceil_div_128(n) * 128
        a_in = _pad_2d_to_128(a_fp8, m, k_pad) if k_pad != k else a_fp8
        b_in = _pad_2d_to_128(b_fp8, n_pad, k_pad) if (n_pad != n or k_pad != k) else b_fp8
        eff_dt = torch.bfloat16 if out_dtype == "bfloat16" else torch.float32
        out_pad = torch.empty((m, n_pad), dtype=eff_dt, device=scale_a.device)
        bi_extra = batch_invariant_extra_kwargs(_core_fp8_blockwise_gemm, is_batch_invariant_enabled())
        _core_fp8_blockwise_gemm(
            a_in,
            scale_a,
            b_in,
            scale_b,
            out=out_pad,
            out_dtype=out_dtype,
            backend=backend,
            ab_stages=eff_ab,
            acc_stages=eff_acc,
            target=target or None,
            stream=_resolve_torch_stream(a_fp8),
            **bi_extra,
        )
        return out_pad if n_pad == n else out_pad[:, :n].contiguous()

    @_fp8_blockwise_gemm_op.register_fake
    def _fp8_blockwise_gemm_fake(
        a_fp8: torch.Tensor,
        scale_a: torch.Tensor,
        b_fp8: torch.Tensor,
        scale_b: torch.Tensor,
        out_dtype: str,
        backend: str,
        ab_stages: int,
        acc_stages: int,
        target: str,
    ) -> torch.Tensor:
        _validate_fp8_blockwise_gemm(
            a_fp8, scale_a, b_fp8, scale_b, out_dtype, backend, ab_stages, acc_stages, allow_meta=True
        )
        eff_dt = torch.bfloat16 if out_dtype == "bfloat16" else torch.float32
        return scale_a.new_empty((a_fp8.shape[0], b_fp8.shape[0]), dtype=eff_dt)

    @torch.library.custom_op("sleek::fp8_blockwise_gemm_bwd", mutates_args=())
    def _fp8_blockwise_gemm_bwd_op(
        grad_out: torch.Tensor,
        a_fp8: torch.Tensor,
        scale_a: torch.Tensor,
        b_fp8: torch.Tensor,
        scale_b: torch.Tensor,
        need_a: bool,
        need_sa: bool,
        need_b: bool,
        need_sb: bool,
        backend: str,
        ab_stages: int,
        acc_stages: int,
        target: str,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        eff_ab, eff_acc = _validate_fp8_blockwise_gemm(
            a_fp8, scale_a, b_fp8, scale_b, "float32", backend, ab_stages, acc_stages, allow_meta=False
        )
        _check_cuda_same_device(
            (("grad_out", grad_out), ("a_fp8", a_fp8)),
            "sleek.torch.fp8_blockwise_gemm_bwd",
            allow_meta=False,
        )
        if len(grad_out.shape) != 2 or grad_out.shape[0] != a_fp8.shape[0] or grad_out.shape[1] != b_fp8.shape[0]:
            raise ValueError(
                f"sleek.torch.fp8_blockwise_gemm_bwd: grad_out shape {tuple(grad_out.shape)} != "
                f"expected {(int(a_fp8.shape[0]), int(b_fp8.shape[0]))}"
            )
        stream = _resolve_torch_stream(a_fp8)
        tgt = target or None
        bi_extra = batch_invariant_extra_kwargs(_core_fp8_blockwise_gemm, is_batch_invariant_enabled())

        def _q1x128(x_pad: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            q = torch.empty(x_pad.shape, dtype=torch.float8_e4m3fn, device=x_pad.device)
            s = torch.empty((int(x_pad.shape[0]), int(x_pad.shape[1]) // 128), dtype=torch.float32, device=x_pad.device)
            _core_quantize_fp8_1x128(x_pad, out_fp8=q, out_scale=s, eps=1e-12, target=tgt, stream=stream)
            return q, s

        def _q128x128(w_pad: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            q = torch.empty(w_pad.shape, dtype=torch.float8_e4m3fn, device=w_pad.device)
            s = torch.empty(
                (int(w_pad.shape[0]) // 128, int(w_pad.shape[1]) // 128),
                dtype=torch.float32,
                device=w_pad.device,
            )
            _core_quantize_fp8_128x128(w_pad, out_fp8=q, out_scale=s, eps=1e-12, target=tgt, stream=stream)
            return q, s

        def _gemm(aq: torch.Tensor, sa: torch.Tensor, bq: torch.Tensor, sb: torch.Tensor) -> torch.Tensor:
            out = torch.empty((int(aq.shape[0]), int(bq.shape[0])), dtype=torch.float32, device=sa.device)
            _core_fp8_blockwise_gemm(
                aq,
                sa,
                bq,
                sb,
                out=out,
                out_dtype="float32",
                backend=backend,
                ab_stages=eff_ab,
                acc_stages=eff_acc,
                target=tgt,
                stream=stream,
                **bi_extra,
            )
            return out

        return _fp8_blockwise_gemm_bwd_impl(
            grad_out,
            a_fp8,
            scale_a,
            b_fp8,
            scale_b,
            need_a=bool(need_a),
            need_sa=bool(need_sa),
            need_b=bool(need_b),
            need_sb=bool(need_sb),
            quant_1x128_fn=_q1x128,
            quant_128x128_fn=_q128x128,
            gemm_fn=_gemm,
        )

    @_fp8_blockwise_gemm_bwd_op.register_fake
    def _fp8_blockwise_gemm_bwd_fake(
        grad_out: torch.Tensor,
        a_fp8: torch.Tensor,
        scale_a: torch.Tensor,
        b_fp8: torch.Tensor,
        scale_b: torch.Tensor,
        need_a: bool,
        need_sa: bool,
        need_b: bool,
        need_sb: bool,
        backend: str,
        ab_stages: int,
        acc_stages: int,
        target: str,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        _validate_fp8_blockwise_gemm(
            a_fp8, scale_a, b_fp8, scale_b, "float32", backend, ab_stages, acc_stages, allow_meta=True
        )
        _check_cuda_same_device(
            (("grad_out", grad_out), ("a_fp8", a_fp8)),
            "sleek.torch.fp8_blockwise_gemm_bwd",
            allow_meta=True,
        )
        if len(grad_out.shape) != 2 or grad_out.shape[0] != a_fp8.shape[0] or grad_out.shape[1] != b_fp8.shape[0]:
            raise ValueError(
                f"sleek.torch.fp8_blockwise_gemm_bwd: grad_out shape {tuple(grad_out.shape)} != "
                f"expected {(a_fp8.shape[0], b_fp8.shape[0])}"
            )
        return (
            a_fp8.new_empty(a_fp8.shape) if need_a else a_fp8.new_empty((0,)),
            scale_a.new_empty(scale_a.shape) if need_sa else scale_a.new_empty((0,)),
            b_fp8.new_empty(b_fp8.shape) if need_b else b_fp8.new_empty((0,)),
            scale_b.new_empty(scale_b.shape) if need_sb else scale_b.new_empty((0,)),
        )

    _register_forward_only_autograd(
        _fp8_blockwise_gemm_bwd_op,
        "sleek.torch.fp8_blockwise_gemm_bwd does not support higher-order (double) backward",
    )

    def _fp8_blockwise_gemm_setup_context(ctx: Any, inputs: tuple[Any, ...], output: torch.Tensor) -> None:
        del output
        a_fp8, scale_a, b_fp8, scale_b, _out_dtype, backend, ab_stages, acc_stages, target = inputs
        ctx.save_for_backward(a_fp8, scale_a, b_fp8, scale_b)
        ctx.backend = str(backend)
        ctx.ab_stages = int(ab_stages)
        ctx.acc_stages = int(acc_stages)
        ctx.target = str(target)

    def _fp8_blockwise_gemm_backward(ctx: Any, grad_out: torch.Tensor | None):
        a_fp8, scale_a, b_fp8, scale_b = ctx.saved_tensors
        needs = ctx.needs_input_grad
        need_a, need_sa, need_b, need_sb = bool(needs[0]), bool(needs[1]), bool(needs[2]), bool(needs[3])
        if grad_out is None or not (need_a or need_sa or need_b or need_sb):
            return (None,) * 9
        da, dsa, db, dsb = torch.ops.sleek.fp8_blockwise_gemm_bwd(
            grad_out.contiguous(),
            a_fp8,
            scale_a,
            b_fp8,
            scale_b,
            need_a,
            need_sa,
            need_b,
            need_sb,
            ctx.backend,
            ctx.ab_stages,
            ctx.acc_stages,
            ctx.target,
        )
        return (
            da if need_a else None,
            dsa if need_sa else None,
            db if need_b else None,
            dsb if need_sb else None,
            *(None,) * 5,
        )

    _fp8_blockwise_gemm_op.register_autograd(
        _fp8_blockwise_gemm_backward,
        setup_context=_fp8_blockwise_gemm_setup_context,
    )

    # ---- 5. FP8 Blockwise Ragged MoE Grouped GEMM (+ Differentiable Autograd Backward) ----
    @torch.library.custom_op("sleek::fp8_blockwise_grouped_gemm", mutates_args=())
    def _fp8_blockwise_grouped_gemm_op(
        a_fp8: torch.Tensor,
        scale_a: torch.Tensor,
        b_fp8_experts: torch.Tensor,
        scale_b_experts: torch.Tensor,
        expert_offsets: torch.Tensor,
        out_dtype: str,
        backend: str,
        ab_stages: int,
        acc_stages: int,
        target: str,
    ) -> torch.Tensor:
        eff_ab, eff_acc = _validate_fp8_blockwise_grouped_gemm(
            a_fp8,
            scale_a,
            b_fp8_experts,
            scale_b_experts,
            expert_offsets,
            out_dtype,
            backend,
            ab_stages,
            acc_stages,
            allow_meta=False,
        )
        m, k = int(a_fp8.shape[0]), int(a_fp8.shape[1])
        n = int(b_fp8_experts.shape[1])
        k_pad = _ceil_div_128(k) * 128
        n_pad = _ceil_div_128(n) * 128
        a_in = _pad_2d_to_128(a_fp8, m, k_pad) if k_pad != k else a_fp8
        b_in = _pad_3d_to_128(b_fp8_experts, n_pad, k_pad) if (n_pad != n or k_pad != k) else b_fp8_experts
        eff_dt = torch.bfloat16 if out_dtype == "bfloat16" else torch.float32
        out_pad = torch.empty((m, n_pad), dtype=eff_dt, device=scale_a.device)
        bi_extra = batch_invariant_extra_kwargs(_core_fp8_blockwise_grouped_gemm, is_batch_invariant_enabled())
        _core_fp8_blockwise_grouped_gemm(
            a_in,
            scale_a,
            b_in,
            scale_b_experts,
            expert_offsets,
            out=out_pad,
            out_dtype=out_dtype,
            backend=backend,
            ab_stages=eff_ab,
            acc_stages=eff_acc,
            target=target or None,
            stream=_resolve_torch_stream(a_fp8),
            **bi_extra,
        )
        return out_pad if n_pad == n else out_pad[:, :n].contiguous()

    @_fp8_blockwise_grouped_gemm_op.register_fake
    def _fp8_blockwise_grouped_gemm_fake(
        a_fp8: torch.Tensor,
        scale_a: torch.Tensor,
        b_fp8_experts: torch.Tensor,
        scale_b_experts: torch.Tensor,
        expert_offsets: torch.Tensor,
        out_dtype: str,
        backend: str,
        ab_stages: int,
        acc_stages: int,
        target: str,
    ) -> torch.Tensor:
        _validate_fp8_blockwise_grouped_gemm(
            a_fp8,
            scale_a,
            b_fp8_experts,
            scale_b_experts,
            expert_offsets,
            out_dtype,
            backend,
            ab_stages,
            acc_stages,
            allow_meta=True,
        )
        eff_dt = torch.bfloat16 if out_dtype == "bfloat16" else torch.float32
        return scale_a.new_empty((a_fp8.shape[0], b_fp8_experts.shape[1]), dtype=eff_dt)

    @torch.library.custom_op("sleek::fp8_blockwise_grouped_gemm_bwd", mutates_args=())
    def _fp8_blockwise_grouped_gemm_bwd_op(
        grad_out: torch.Tensor,
        a_fp8: torch.Tensor,
        scale_a: torch.Tensor,
        b_fp8_experts: torch.Tensor,
        scale_b_experts: torch.Tensor,
        expert_offsets: torch.Tensor,
        need_a: bool,
        need_sa: bool,
        need_b: bool,
        need_sb: bool,
        backend: str,
        ab_stages: int,
        acc_stages: int,
        target: str,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        eff_ab, eff_acc = _validate_fp8_blockwise_grouped_gemm(
            a_fp8,
            scale_a,
            b_fp8_experts,
            scale_b_experts,
            expert_offsets,
            "float32",
            backend,
            ab_stages,
            acc_stages,
            allow_meta=False,
        )
        _check_cuda_same_device(
            (("grad_out", grad_out), ("a_fp8", a_fp8)),
            "sleek.torch.fp8_blockwise_grouped_gemm_bwd",
            allow_meta=False,
        )
        if (
            len(grad_out.shape) != 2
            or grad_out.shape[0] != a_fp8.shape[0]
            or grad_out.shape[1] != b_fp8_experts.shape[1]
        ):
            raise ValueError(
                f"sleek.torch.fp8_blockwise_grouped_gemm_bwd: grad_out shape {tuple(grad_out.shape)} != "
                f"expected {(int(a_fp8.shape[0]), int(b_fp8_experts.shape[1]))}"
            )
        stream = _resolve_torch_stream(a_fp8)
        tgt = target or None
        bi_enabled = is_batch_invariant_enabled()
        bi_gemm = batch_invariant_extra_kwargs(_core_fp8_blockwise_gemm, bi_enabled)
        bi_grp = batch_invariant_extra_kwargs(_core_fp8_blockwise_grouped_gemm, bi_enabled)

        def _q1x128(x_pad: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            q = torch.empty(x_pad.shape, dtype=torch.float8_e4m3fn, device=x_pad.device)
            s = torch.empty((int(x_pad.shape[0]), int(x_pad.shape[1]) // 128), dtype=torch.float32, device=x_pad.device)
            _core_quantize_fp8_1x128(x_pad, out_fp8=q, out_scale=s, eps=1e-12, target=tgt, stream=stream)
            return q, s

        def _q128x128(w_pad: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            q = torch.empty(w_pad.shape, dtype=torch.float8_e4m3fn, device=w_pad.device)
            s = torch.empty(
                (int(w_pad.shape[0]) // 128, int(w_pad.shape[1]) // 128),
                dtype=torch.float32,
                device=w_pad.device,
            )
            _core_quantize_fp8_128x128(w_pad, out_fp8=q, out_scale=s, eps=1e-12, target=tgt, stream=stream)
            return q, s

        def _gemm(aq: torch.Tensor, sa: torch.Tensor, bq: torch.Tensor, sb: torch.Tensor) -> torch.Tensor:
            out = torch.empty((int(aq.shape[0]), int(bq.shape[0])), dtype=torch.float32, device=sa.device)
            _core_fp8_blockwise_gemm(
                aq,
                sa,
                bq,
                sb,
                out=out,
                out_dtype="float32",
                backend=backend,
                ab_stages=eff_ab,
                acc_stages=eff_acc,
                target=tgt,
                stream=stream,
                **bi_gemm,
            )
            return out

        def _grp_gemm(
            aq: torch.Tensor,
            sa: torch.Tensor,
            bq: torch.Tensor,
            sb: torch.Tensor,
            offs: torch.Tensor,
        ) -> torch.Tensor:
            out = torch.empty((int(aq.shape[0]), int(bq.shape[1])), dtype=torch.float32, device=sa.device)
            _core_fp8_blockwise_grouped_gemm(
                aq,
                sa,
                bq,
                sb,
                offs,
                out=out,
                out_dtype="float32",
                backend=backend,
                ab_stages=eff_ab,
                acc_stages=eff_acc,
                target=tgt,
                stream=stream,
                **bi_grp,
            )
            return out

        return _fp8_blockwise_grouped_gemm_bwd_impl(
            grad_out,
            a_fp8,
            scale_a,
            b_fp8_experts,
            scale_b_experts,
            expert_offsets,
            need_a=bool(need_a),
            need_sa=bool(need_sa),
            need_b=bool(need_b),
            need_sb=bool(need_sb),
            quant_1x128_fn=_q1x128,
            quant_128x128_fn=_q128x128,
            gemm_fn=_gemm,
            grouped_gemm_fn=_grp_gemm,
        )

    @_fp8_blockwise_grouped_gemm_bwd_op.register_fake
    def _fp8_blockwise_grouped_gemm_bwd_fake(
        grad_out: torch.Tensor,
        a_fp8: torch.Tensor,
        scale_a: torch.Tensor,
        b_fp8_experts: torch.Tensor,
        scale_b_experts: torch.Tensor,
        expert_offsets: torch.Tensor,
        need_a: bool,
        need_sa: bool,
        need_b: bool,
        need_sb: bool,
        backend: str,
        ab_stages: int,
        acc_stages: int,
        target: str,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        _validate_fp8_blockwise_grouped_gemm(
            a_fp8,
            scale_a,
            b_fp8_experts,
            scale_b_experts,
            expert_offsets,
            "float32",
            backend,
            ab_stages,
            acc_stages,
            allow_meta=True,
        )
        _check_cuda_same_device(
            (("grad_out", grad_out), ("a_fp8", a_fp8)),
            "sleek.torch.fp8_blockwise_grouped_gemm_bwd",
            allow_meta=True,
        )
        if (
            len(grad_out.shape) != 2
            or grad_out.shape[0] != a_fp8.shape[0]
            or grad_out.shape[1] != b_fp8_experts.shape[1]
        ):
            raise ValueError(
                f"sleek.torch.fp8_blockwise_grouped_gemm_bwd: grad_out shape {tuple(grad_out.shape)} != "
                f"expected {(a_fp8.shape[0], b_fp8_experts.shape[1])}"
            )
        return (
            a_fp8.new_empty(a_fp8.shape) if need_a else a_fp8.new_empty((0,)),
            scale_a.new_empty(scale_a.shape) if need_sa else scale_a.new_empty((0,)),
            b_fp8_experts.new_empty(b_fp8_experts.shape) if need_b else b_fp8_experts.new_empty((0,)),
            scale_b_experts.new_empty(scale_b_experts.shape) if need_sb else scale_b_experts.new_empty((0,)),
        )

    _register_forward_only_autograd(
        _fp8_blockwise_grouped_gemm_bwd_op,
        "sleek.torch.fp8_blockwise_grouped_gemm_bwd does not support higher-order (double) backward",
    )

    def _fp8_blockwise_grouped_gemm_setup_context(ctx: Any, inputs: tuple[Any, ...], output: torch.Tensor) -> None:
        del output
        (
            a_fp8,
            scale_a,
            b_fp8_experts,
            scale_b_experts,
            expert_offsets,
            _out_dtype,
            backend,
            ab_stages,
            acc_stages,
            target,
        ) = inputs
        ctx.save_for_backward(a_fp8, scale_a, b_fp8_experts, scale_b_experts, expert_offsets)
        ctx.backend = str(backend)
        ctx.ab_stages = int(ab_stages)
        ctx.acc_stages = int(acc_stages)
        ctx.target = str(target)

    def _fp8_blockwise_grouped_gemm_backward(ctx: Any, grad_out: torch.Tensor | None):
        a_fp8, scale_a, b_fp8_experts, scale_b_experts, expert_offsets = ctx.saved_tensors
        needs = ctx.needs_input_grad
        need_a, need_sa, need_b, need_sb = bool(needs[0]), bool(needs[1]), bool(needs[2]), bool(needs[3])
        if grad_out is None or not (need_a or need_sa or need_b or need_sb):
            return (None,) * 10
        da, dsa, db, dsb = torch.ops.sleek.fp8_blockwise_grouped_gemm_bwd(
            grad_out.contiguous(),
            a_fp8,
            scale_a,
            b_fp8_experts,
            scale_b_experts,
            expert_offsets,
            need_a,
            need_sa,
            need_b,
            need_sb,
            ctx.backend,
            ctx.ab_stages,
            ctx.acc_stages,
            ctx.target,
        )
        return (
            da if need_a else None,
            dsa if need_sa else None,
            db if need_b else None,
            dsb if need_sb else None,
            *(None,) * 6,
        )

    _fp8_blockwise_grouped_gemm_op.register_autograd(
        _fp8_blockwise_grouped_gemm_backward,
        setup_context=_fp8_blockwise_grouped_gemm_setup_context,
    )


def quantize_fp8_1x128(
    x: torch.Tensor,
    *,
    eps: float = 1e-12,
    target: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Row-wise ``1x128`` FP8 E4M3FN activation quantizer returning ``(x_fp8, scale_a)``."""
    eff_eps = _validate_quantize_fp8_1x128(x, eps, allow_meta=_allow_meta_device())
    _ensure_primitive_custom_ops()
    return torch.ops.sleek.quantize_fp8_1x128(x.contiguous(), eff_eps, str(target or ""))


def quantize_fp8_128x128(
    w: torch.Tensor,
    *,
    eps: float = 1e-12,
    target: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Block-wise ``128x128`` FP8 E4M3FN weight quantizer for 2-D ``[N, K]`` or 3-D ``[E, N, K]`` weights."""
    eff_eps = _validate_quantize_fp8_128x128(w, eps, allow_meta=_allow_meta_device())
    _ensure_primitive_custom_ops()
    return torch.ops.sleek.quantize_fp8_128x128(w.contiguous(), eff_eps, str(target or ""))


def fp8_blockwise_gemm(
    a_fp8: torch.Tensor,
    scale_a: torch.Tensor,
    b_fp8: torch.Tensor,
    scale_b: torch.Tensor,
    *,
    out_dtype: torch.dtype | str = torch.bfloat16,
    backend: str = "auto",
    ab_stages: int | None = None,
    acc_stages: int | None = None,
    batch_invariant: bool | None = None,
    target: str | None = None,
) -> torch.Tensor:
    """DeepSeek-V3 FP8 blockwise dense GEMM ``C = A @ B^T`` with ``1x128`` x ``128x128`` FP32 scales.

    Supports autograd backward (``loss.backward()``), arbitrary ``K % 128 != 0`` / ``N % 128 != 0``
    tails (zero-padded safely), ``torch.compile(fullgraph=True)``, and ``enable_batch_invariance()``.
    """
    from ...blockwise_fp8 import fp8_blockwise_gemm as _core_fp8_blockwise_gemm

    fn = "sleek.torch.fp8_blockwise_gemm"
    eff_out = _normalize_gemm_out_dtype(out_dtype)
    eff_backend = _validate_blockwise_backend(backend, fn)
    eff_backend, eff_bi = resolve_blockwise_batch_invariant(
        eff_backend,
        batch_invariant=batch_invariant,
        core_fn=_core_fp8_blockwise_gemm,
        fn_name=fn,
    )
    enc_ab = _validate_opt_pos_int(ab_stages, "ab_stages", fn)
    enc_acc = _validate_opt_pos_int(acc_stages, "acc_stages", fn)
    _validate_fp8_blockwise_gemm(
        a_fp8,
        scale_a,
        b_fp8,
        scale_b,
        eff_out,
        eff_backend,
        enc_ab,
        enc_acc,
        allow_meta=_allow_meta_device(),
    )
    _ensure_primitive_custom_ops()
    call_args = (
        a_fp8.contiguous(),
        scale_a.contiguous(),
        b_fp8.contiguous(),
        scale_b.contiguous(),
        eff_out,
        eff_backend,
        enc_ab,
        enc_acc,
        str(target or ""),
    )
    if batch_invariant is not None and eff_bi != is_batch_invariant_enabled():
        with enable_batch_invariance(eff_bi):
            return torch.ops.sleek.fp8_blockwise_gemm(*call_args)
    return torch.ops.sleek.fp8_blockwise_gemm(*call_args)


def fp8_blockwise_grouped_gemm(
    a_fp8: torch.Tensor,
    scale_a: torch.Tensor,
    b_fp8_experts: torch.Tensor,
    scale_b_experts: torch.Tensor,
    expert_offsets: torch.Tensor,
    *,
    out_dtype: torch.dtype | str = torch.bfloat16,
    backend: str = "auto",
    ab_stages: int | None = None,
    acc_stages: int | None = None,
    batch_invariant: bool | None = None,
    target: str | None = None,
) -> torch.Tensor:
    """Ragged MoE grouped FP8 blockwise GEMM over ``[E, N, K]`` experts with ``[E + 1]`` CSR ``expert_offsets``.

    Supports autograd backward (``loss.backward()``) with bit-exact zero gradients on empty
    (``split_size == 0``) experts, arbitrary ``K % 128 != 0`` / ``N % 128 != 0`` tails,
    ``torch.compile(fullgraph=True)``, and ``enable_batch_invariance()``.
    """
    from ...blockwise_fp8 import fp8_blockwise_grouped_gemm as _core_fp8_blockwise_grouped_gemm

    fn = "sleek.torch.fp8_blockwise_grouped_gemm"
    eff_out = _normalize_gemm_out_dtype(out_dtype)
    eff_backend = _validate_blockwise_backend(backend, fn)
    eff_backend, eff_bi = resolve_blockwise_batch_invariant(
        eff_backend,
        batch_invariant=batch_invariant,
        core_fn=_core_fp8_blockwise_grouped_gemm,
        fn_name=fn,
    )
    enc_ab = _validate_opt_pos_int(ab_stages, "ab_stages", fn)
    enc_acc = _validate_opt_pos_int(acc_stages, "acc_stages", fn)
    _validate_fp8_blockwise_grouped_gemm(
        a_fp8,
        scale_a,
        b_fp8_experts,
        scale_b_experts,
        expert_offsets,
        eff_out,
        eff_backend,
        enc_ab,
        enc_acc,
        allow_meta=_allow_meta_device(),
    )
    _ensure_primitive_custom_ops()
    call_args = (
        a_fp8.contiguous(),
        scale_a.contiguous(),
        b_fp8_experts.contiguous(),
        scale_b_experts.contiguous(),
        expert_offsets.contiguous(),
        eff_out,
        eff_backend,
        enc_ab,
        enc_acc,
        str(target or ""),
    )
    if batch_invariant is not None and eff_bi != is_batch_invariant_enabled():
        with enable_batch_invariance(eff_bi):
            return torch.ops.sleek.fp8_blockwise_grouped_gemm(*call_args)
    return torch.ops.sleek.fp8_blockwise_grouped_gemm(*call_args)
