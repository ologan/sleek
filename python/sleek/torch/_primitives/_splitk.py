# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""PyTorch custom_op wrappers for Blackwell Split-K BF16 and FP8 blockwise decode GEMMs."""
from __future__ import annotations

from typing import Any

import numpy as np

from ...ptx import dtype_name as _sleek_dtype_name
from ...splitk import SplitKWorkspace, choose_split_k
from .._batch_invariant import (
    batch_invariant_extra_kwargs,
    enable_batch_invariance,
    is_batch_invariant_enabled,
    resolve_splitk_batch_invariant,
)
from .._common import (
    _allow_meta_device,
    _check_cuda_same_device,
    _register_forward_only_autograd,
    _resolve_torch_stream,
    torch,
)
from ._common import (
    _any_requires_grad,
    _as_torch_tensor,
    _check_fp8_input_dtype,
    _check_no_byte_overlap,
    _ensure_primitive_custom_ops,
    _is_sleek_tensor,
    _normalize_gemm_out_dtype,
)

_VALID_SPLITK_MODES = ("deterministic", "tma_reduce")
_MAX_SPLITK_GRID_Z = 65535


def _validate_splitk_mode(mode: Any, fn_name: str) -> str:
    if not isinstance(mode, str):
        raise ValueError(f"{fn_name}: mode must be one of {_VALID_SPLITK_MODES}, got {mode!r}")
    norm = mode.strip().lower()
    if norm not in _VALID_SPLITK_MODES:
        raise ValueError(f"{fn_name}: mode must be one of {_VALID_SPLITK_MODES}, got {mode!r}")
    return norm


def _encode_split_k(split_k: str | int, fn_name: str) -> int:
    if isinstance(split_k, str):
        if split_k.strip().lower() != "auto":
            raise ValueError(f"{fn_name}: split_k must be 'auto' or an integer >= 1, got {split_k!r}")
        return -1
    if isinstance(split_k, bool):
        raise TypeError(f"{fn_name}: split_k must be 'auto' or an integer >= 1, got bool ({split_k!r})")
    if not isinstance(split_k, (int, torch.SymInt)):
        if not torch.compiler.is_compiling() and isinstance(split_k, np.integer):
            split_k = int(split_k)
        else:
            raise TypeError(
                f"{fn_name}: split_k must be 'auto' or an integer >= 1, got {type(split_k).__name__} ({split_k!r})"
            )
    if split_k <= 0 or split_k > _MAX_SPLITK_GRID_Z:
        if torch.compiler.is_compiling() or isinstance(split_k, torch.SymInt):
            raise ValueError(f"{fn_name}: split_k must be in 1..{_MAX_SPLITK_GRID_Z}")
        raise ValueError(f"{fn_name}: split_k must be in 1..{_MAX_SPLITK_GRID_Z}, got {split_k!r}")
    return split_k


def _validate_encoded_split_k(split_k: int, k_blocks: int, k_step: int, fn_name: str) -> int | str:
    if isinstance(split_k, bool) or not isinstance(split_k, (int, torch.SymInt)):
        raise TypeError(f"{fn_name}: split_k must be -1 ('auto') or an integer >= 1, got {split_k!r}")
    if split_k == -1:
        return "auto"
    if split_k <= 0 or split_k > _MAX_SPLITK_GRID_Z:
        if torch.compiler.is_compiling() or isinstance(split_k, torch.SymInt):
            raise ValueError(f"{fn_name}: split_k must be -1 ('auto') or in 1..{_MAX_SPLITK_GRID_Z}")
        raise ValueError(f"{fn_name}: split_k must be -1 ('auto') or in 1..{_MAX_SPLITK_GRID_Z}, got {split_k!r}")
    if split_k > k_blocks:
        if (
            torch.compiler.is_compiling()
            or isinstance(split_k, torch.SymInt)
            or isinstance(k_blocks, torch.SymInt)
        ):
            raise ValueError(
                f"{fn_name}: split_k exceeds available K-blocks (K//{k_step}); "
                f"use split_k <= K//{k_step} or split_k='auto'"
            )
        raise ValueError(
            f"{fn_name}: split_k={split_k} exceeds available K-blocks ({k_blocks} = K//{k_step}); "
            f"use split_k <= {k_blocks} or split_k='auto'"
        )
    return split_k


def _validate_splitk_bf16_gemm(
    a: torch.Tensor,
    b: torch.Tensor,
    split_k: int,
    mode: str,
    out_dtype: str,
    *,
    allow_meta: bool,
    check_contiguous: bool,
) -> tuple[int | str, str]:
    fn = "sleek.torch.splitk_bf16_gemm"
    _check_cuda_same_device((("a", a), ("b", b)), fn, allow_meta=allow_meta)
    if check_contiguous:
        if not a.is_contiguous():
            raise ValueError(f"{fn}: a must be contiguous")
        if not b.is_contiguous():
            raise ValueError(f"{fn}: b must be contiguous")
    if len(a.shape) != 2 or len(b.shape) != 2:
        raise ValueError(
            f"{fn}: expects 2-D a [M, K] and b [N, K], got a={tuple(a.shape)}, b={tuple(b.shape)}"
        )
    M, K = a.shape
    N, Kb = b.shape
    if M <= 0 or N <= 0 or K <= 0 or K != Kb:
        if torch.compiler.is_compiling() or any(isinstance(v, torch.SymInt) for v in (M, N, K, Kb)):
            raise ValueError(f"{fn}: incompatible shapes for a [M, K] and b [N, K]")
        raise ValueError(f"{fn}: incompatible shapes a={(M, K)}, b={(N, Kb)}")
    if (N % 16) != 0:
        if torch.compiler.is_compiling() or isinstance(N, torch.SymInt):
            raise ValueError(f"{fn}: N must be divisible by 16")
        raise ValueError(f"{fn}: N must be divisible by 16, got N={N}")
    if (K % 64) != 0:
        if torch.compiler.is_compiling() or isinstance(K, torch.SymInt):
            raise ValueError(f"{fn}: K must be divisible by 64")
        raise ValueError(f"{fn}: K must be divisible by 64, got K={K}")
    if a.dtype != torch.bfloat16:
        raise TypeError(f"{fn}: a must have dtype bfloat16, got {a.dtype}")
    if b.dtype != torch.bfloat16:
        raise TypeError(f"{fn}: b must have dtype bfloat16, got {b.dtype}")
    eff_mode = _validate_splitk_mode(mode, fn)
    if out_dtype not in ("bfloat16", "float32"):
        raise TypeError(f"{fn}: out_dtype must be 'bfloat16' or 'float32', got {out_dtype!r}")
    eff_sk = _validate_encoded_split_k(split_k, K // 64, 64, fn)
    if check_contiguous and not allow_meta and not torch.compiler.is_compiling():
        if (int(a.data_ptr()) % 16) != 0 or (int(b.data_ptr()) % 16) != 0:
            raise ValueError(f"{fn}: a and b pointers must be 16-byte aligned")
    return eff_sk, eff_mode


def _validate_splitk_fp8_blockwise_gemm(
    a_fp8: torch.Tensor,
    scale_a: torch.Tensor,
    b_fp8: torch.Tensor,
    scale_b: torch.Tensor,
    split_k: int,
    mode: str,
    out_dtype: str,
    *,
    allow_meta: bool,
    check_contiguous: bool,
) -> tuple[int | str, str]:
    fn = "sleek.torch.splitk_fp8_blockwise_gemm"
    tensors = (("a_fp8", a_fp8), ("scale_a", scale_a), ("b_fp8", b_fp8), ("scale_b", scale_b))
    _check_cuda_same_device(tensors, fn, allow_meta=allow_meta)
    if check_contiguous:
        for name, t in tensors:
            if not t.is_contiguous():
                raise ValueError(f"{fn}: {name} must be contiguous")
    if len(a_fp8.shape) != 2 or len(b_fp8.shape) != 2:
        raise ValueError(
            f"{fn}: expects 2-D a_fp8 [M, K] and b_fp8 [N, K], got a={tuple(a_fp8.shape)}, b={tuple(b_fp8.shape)}"
        )
    M, K = a_fp8.shape
    N, Kb = b_fp8.shape
    if M <= 0 or N <= 0 or K <= 0 or K != Kb or (N % 128) != 0 or (K % 128) != 0:
        if torch.compiler.is_compiling() or any(isinstance(v, torch.SymInt) for v in (M, N, K, Kb)):
            raise ValueError(
                f"{fn}: incompatible shapes for a_fp8 [M, K] and b_fp8 [N, K] "
                "(M, N, K must be > 0, N and K divisible by 128, and K must match)"
            )
        raise ValueError(
            f"{fn}: incompatible shapes a={tuple(a_fp8.shape)}, b={tuple(b_fp8.shape)} "
            "(M, N, K must be > 0, N and K divisible by 128, and K must match)"
        )
    k_blocks = K // 128
    n_blocks = N // 128
    if len(scale_a.shape) != 2 or scale_a.shape[0] != M or scale_a.shape[1] != k_blocks:
        if torch.compiler.is_compiling() or any(isinstance(v, torch.SymInt) for v in (*scale_a.shape, M, k_blocks)):
            raise ValueError(f"{fn}: scale_a shape mismatch (expected [M, K//128])")
        raise ValueError(f"{fn}: scale_a shape {tuple(scale_a.shape)} != expected {(M, k_blocks)}")
    if len(scale_b.shape) != 2 or scale_b.shape[0] != n_blocks or scale_b.shape[1] != k_blocks:
        if torch.compiler.is_compiling() or any(isinstance(v, torch.SymInt) for v in (*scale_b.shape, n_blocks, k_blocks)):
            raise ValueError(f"{fn}: scale_b shape mismatch (expected [N//128, K//128])")
        raise ValueError(f"{fn}: scale_b shape {tuple(scale_b.shape)} != expected {(n_blocks, k_blocks)}")
    _check_fp8_input_dtype("a_fp8", a_fp8, fn)
    _check_fp8_input_dtype("b_fp8", b_fp8, fn)
    if scale_a.dtype != torch.float32 or scale_b.dtype != torch.float32:
        raise TypeError(
            f"{fn} requires float32 scales, got scale_a={scale_a.dtype}, scale_b={scale_b.dtype}"
        )
    eff_mode = _validate_splitk_mode(mode, fn)
    if out_dtype not in ("bfloat16", "float32"):
        raise TypeError(f"{fn}: out_dtype must be 'bfloat16' or 'float32', got {out_dtype!r}")
    eff_sk = _validate_encoded_split_k(split_k, k_blocks, 128, fn)
    if check_contiguous and not allow_meta and not torch.compiler.is_compiling():
        if (int(a_fp8.data_ptr()) % 16) != 0 or (int(b_fp8.data_ptr()) % 16) != 0:
            raise ValueError(f"{fn}: a_fp8 and b_fp8 pointers must be 16-byte aligned")
    return eff_sk, eff_mode


def _validate_splitk_workspace(
    workspace: Any,
    *,
    ref: torch.Tensor,
    M: int,
    N: int,
    K: int,
    enc_sk: int,
    mode: str,
    out_dtype: str,
    precision: str,
    target: str,
    allow_meta: bool,
    fn_name: str,
) -> Any:
    if not isinstance(workspace, SplitKWorkspace):
        raise TypeError(f"{fn_name}: workspace must be a SplitKWorkspace, got {type(workspace).__name__}")

    ws_grad_err = (
        f"{fn_name}: workspace buffers cannot require grad under autograd; "
        "wrap in torch.no_grad() or omit workspace"
    )

    # Under torch.compile, Split-K ops always route to the functional custom_op (workspace buffers
    # are not reused). Validate writability and actual partials.shape without DLPack/torch conversion
    # so both sleek.Tensor- and torch.Tensor-backed SplitKWorkspace objects trace with 0 graph breaks.
    if torch.compiler.is_compiling():
        if getattr(workspace.partials, "_ro", False):
            raise RuntimeError(f"{fn_name}: workspace.partials is read-only and cannot be mutated")
        ws_shape = workspace.partials.shape
        if len(ws_shape) != 3 or ws_shape[1] != M or ws_shape[2] != N:
            raise ValueError(f"{fn_name}: workspace dimensions do not match inputs (M, N)")
        req_slices = enc_sk if (mode == "deterministic" and enc_sk != -1) else 1
        if ws_shape[0] < req_slices:
            raise ValueError(
                f"{fn_name}: workspace split_k is smaller than required split_k for mode={mode!r}"
            )
        if (
            torch.is_grad_enabled()
            and isinstance(workspace.partials, torch.Tensor)
            and workspace.partials.requires_grad
        ):
            raise RuntimeError(ws_grad_err)
        return None

    partials = workspace.partials
    if getattr(partials, "_ro", False):
        raise RuntimeError(f"{fn_name}: workspace.partials is read-only and cannot be mutated")

    # Validate sleek.Tensor workspaces directly without torch.from_dlpack (avoids DLPack stream-0
    # synchronization barriers that would break torch.cuda.graph capture and non-default streams).
    if _is_sleek_tensor(partials):
        ws_partials = partials
        ws_dev = getattr(ws_partials, "device", None)
        ws_dev_type = getattr(ws_dev, "type", None)
        ref_dev = ref.device
        if ref_dev.type == "meta":
            if not (allow_meta and ws_dev_type == "meta"):
                raise ValueError(
                    f"{fn_name}: all tensor arguments must be on the same device, "
                    f"got ref.device={ref_dev!r} vs workspace.partials.device={ws_dev!r}"
                )
        else:
            if not getattr(ws_partials, "is_cuda", False):
                if allow_meta and ws_dev_type == "meta":
                    raise ValueError(
                        f"{fn_name}: all tensor arguments must be on the same device, "
                        f"got ref.device={ref_dev!r} vs workspace.partials.device={ws_dev!r}"
                    )
                raise ValueError(
                    f"{fn_name}: workspace.partials must live on a CUDA device, got device={ws_dev!r}"
                )
            ref_idx = ref_dev.index if ref_dev.index is not None else int(torch.cuda.current_device())
            ws_idx = getattr(ws_dev, "index", None)
            if ws_idx is None:
                from ... import cuda as _sleek_cuda

                ws_idx = int(_sleek_cuda.current_device())
            if int(ws_idx) != int(ref_idx):
                raise ValueError(
                    f"{fn_name}: all tensor arguments must be on the same device, "
                    f"got ref.device={ref_dev!r} vs workspace.partials.device=cuda:{int(ws_idx)}"
                )
        ws_dt = _sleek_dtype_name(ws_partials)
        if ws_dt != "float32":
            raise TypeError(f"{fn_name}: workspace.partials must have dtype float32, got {ws_partials.dtype}")
        if not ws_partials.is_contiguous():
            raise ValueError(f"{fn_name}: workspace.partials must be contiguous")
    else:
        ws_partials = _as_torch_tensor(partials)
        if torch.is_grad_enabled() and ws_partials.requires_grad:
            raise RuntimeError(ws_grad_err)
        _check_cuda_same_device((("ref", ref), ("workspace.partials", ws_partials)), fn_name, allow_meta=allow_meta)
        if ws_partials.dtype != torch.float32:
            raise TypeError(f"{fn_name}: workspace.partials must have dtype float32, got {ws_partials.dtype}")
        if not ws_partials.is_contiguous():
            raise ValueError(f"{fn_name}: workspace.partials must be contiguous")

    if not allow_meta:
        eff_sk = (
            choose_split_k(int(M), int(N), int(K), precision=precision, target=target or None)
            if enc_sk == -1
            else int(enc_sk)
        )
        need_slices = 0
        if eff_sk > 1:
            if mode == "deterministic":
                need_slices = eff_sk
            elif out_dtype == "bfloat16":
                need_slices = 1
        req_slices: int | torch.SymInt = max(1, need_slices)
    else:
        req_slices = enc_sk if (mode == "deterministic" and enc_sk != -1) else 1

    if (
        len(ws_partials.shape) != 3
        or ws_partials.shape[1] != M
        or ws_partials.shape[2] != N
        or ws_partials.shape[0] < req_slices
    ):
        raise ValueError(
            f"{fn_name}: workspace.partials shape {tuple(ws_partials.shape)} incompatible with "
            f"required (>= {req_slices}, {M}, {N})"
        )
    if not allow_meta and (int(ws_partials.data_ptr()) % 16) != 0:
        raise ValueError(f"{fn_name}: workspace.partials pointer must be 16-byte aligned")
    return ws_partials


def _register_splitk_ops() -> None:
    from ...splitk import (
        splitk_bf16_gemm as _core_splitk_bf16_gemm,
        splitk_fp8_blockwise_gemm as _core_splitk_fp8_blockwise_gemm,
    )

    @torch.library.custom_op("sleek::splitk_bf16_gemm", mutates_args=())
    def _splitk_bf16_gemm_op(
        a: torch.Tensor,
        b: torch.Tensor,
        split_k: int,
        mode: str,
        out_dtype: str,
        target: str = "",
    ) -> torch.Tensor:
        eff_sk, eff_mode = _validate_splitk_bf16_gemm(
            a, b, split_k, mode, out_dtype, allow_meta=False, check_contiguous=True
        )
        eff_dt = torch.bfloat16 if out_dtype == "bfloat16" else torch.float32
        out = torch.empty((int(a.shape[0]), int(b.shape[0])), dtype=eff_dt, device=a.device)
        bi_extra = batch_invariant_extra_kwargs(_core_splitk_bf16_gemm, is_batch_invariant_enabled())
        _core_splitk_bf16_gemm(
            a,
            b,
            split_k=("auto" if eff_sk == "auto" else int(eff_sk)),
            mode=eff_mode,
            out_dtype=out_dtype,
            out=out,
            target=target or None,
            stream=_resolve_torch_stream(a),
            **bi_extra,
        )
        return out

    @_splitk_bf16_gemm_op.register_fake
    def _splitk_bf16_gemm_fake(
        a: torch.Tensor,
        b: torch.Tensor,
        split_k: int,
        mode: str,
        out_dtype: str,
        target: str = "",
    ) -> torch.Tensor:
        _validate_splitk_bf16_gemm(
            a, b, split_k, mode, out_dtype, allow_meta=True, check_contiguous=True
        )
        eff_dt = torch.bfloat16 if out_dtype == "bfloat16" else torch.float32
        return a.new_empty((a.shape[0], b.shape[0]), dtype=eff_dt)

    _register_forward_only_autograd(
        _splitk_bf16_gemm_op,
        "sleek.torch.splitk_bf16_gemm supports forward/inference only and does not support autograd backward",
    )

    @torch.library.custom_op("sleek::splitk_fp8_blockwise_gemm", mutates_args=())
    def _splitk_fp8_blockwise_gemm_op(
        a_fp8: torch.Tensor,
        scale_a: torch.Tensor,
        b_fp8: torch.Tensor,
        scale_b: torch.Tensor,
        split_k: int,
        mode: str,
        out_dtype: str,
        target: str = "",
    ) -> torch.Tensor:
        eff_sk, eff_mode = _validate_splitk_fp8_blockwise_gemm(
            a_fp8, scale_a, b_fp8, scale_b, split_k, mode, out_dtype, allow_meta=False, check_contiguous=True
        )
        eff_dt = torch.bfloat16 if out_dtype == "bfloat16" else torch.float32
        out = torch.empty((int(a_fp8.shape[0]), int(b_fp8.shape[0])), dtype=eff_dt, device=scale_a.device)
        bi_extra = batch_invariant_extra_kwargs(_core_splitk_fp8_blockwise_gemm, is_batch_invariant_enabled())
        _core_splitk_fp8_blockwise_gemm(
            a_fp8,
            scale_a,
            b_fp8,
            scale_b,
            split_k=("auto" if eff_sk == "auto" else int(eff_sk)),
            mode=eff_mode,
            out_dtype=out_dtype,
            out=out,
            target=target or None,
            stream=_resolve_torch_stream(a_fp8),
            **bi_extra,
        )
        return out

    @_splitk_fp8_blockwise_gemm_op.register_fake
    def _splitk_fp8_blockwise_gemm_fake(
        a_fp8: torch.Tensor,
        scale_a: torch.Tensor,
        b_fp8: torch.Tensor,
        scale_b: torch.Tensor,
        split_k: int,
        mode: str,
        out_dtype: str,
        target: str = "",
    ) -> torch.Tensor:
        _validate_splitk_fp8_blockwise_gemm(
            a_fp8, scale_a, b_fp8, scale_b, split_k, mode, out_dtype, allow_meta=True, check_contiguous=True
        )
        eff_dt = torch.bfloat16 if out_dtype == "bfloat16" else torch.float32
        return scale_a.new_empty((a_fp8.shape[0], b_fp8.shape[0]), dtype=eff_dt)

    _register_forward_only_autograd(
        _splitk_fp8_blockwise_gemm_op,
        "sleek.torch.splitk_fp8_blockwise_gemm supports forward/inference only and does not support autograd backward",
    )


def splitk_bf16_gemm(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    split_k: str | int = "auto",
    mode: str = "deterministic",
    out_dtype: torch.dtype | str = torch.bfloat16,
    workspace: SplitKWorkspace | None = None,
    batch_invariant: bool | None = None,
    target: str | None = None,
) -> torch.Tensor:
    """Blackwell zero-spill Split-K BF16 GEMM ``a @ b.T`` (``torch.compile(fullgraph=True)`` & ``CUDAGraph`` safe).

    Arguments:
      - ``a``: ``[M, K]`` CUDA ``bfloat16`` (arbitrary ``M >= 1``, ``K % 64 == 0``).
      - ``b``: ``[N, K]`` CUDA ``bfloat16`` (``N % 16 == 0``).
      - ``split_k``: ``"auto"`` (SM-saturation heuristic) or integer ``1 <= split_k <= K // 64``.
      - ``mode``: ``"deterministic"`` (0-bit deterministic ascending FP32 reduction, default) or
        ``"tma_reduce"`` (single-kernel 2-D hardware TMA reduce-store).
      - ``out_dtype``: ``torch.bfloat16`` / ``"bfloat16"`` (default) or ``torch.float32`` / ``"float32"``.
      - ``workspace``: optional pre-allocated ``SplitKWorkspace`` (``torch.Tensor``- or ``sleek.Tensor``-backed)
        reused for zero-allocation scratch in eager and ``CUDAGraph`` inference; ignored under
        ``torch.compile`` / ``FakeTensorMode`` or active autograd where the functional ``custom_op`` runs.
      - ``batch_invariant``: optional per-call override for ``sleek.torch.enable_batch_invariance()``.
    """
    fn = "sleek.torch.splitk_bf16_gemm"
    eff_out = _normalize_gemm_out_dtype(out_dtype)
    split_k, mode, eff_bi = resolve_splitk_batch_invariant(
        split_k, mode, batch_invariant=batch_invariant, fn_name=fn
    )
    enc_sk = _encode_split_k(split_k, fn)
    allow_meta = _allow_meta_device()
    _eff_sk, eff_mode = _validate_splitk_bf16_gemm(
        a, b, enc_sk, mode, eff_out, allow_meta=allow_meta, check_contiguous=False
    )
    tgt = str(target or "")
    ws_partials: Any = None
    if workspace is not None:
        ws_partials = _validate_splitk_workspace(
            workspace,
            ref=a,
            M=a.shape[0],
            N=b.shape[0],
            K=a.shape[1],
            enc_sk=enc_sk,
            mode=eff_mode,
            out_dtype=eff_out,
            precision="bf16",
            target=tgt,
            allow_meta=allow_meta,
            fn_name=fn,
        )

    if ws_partials is not None and not allow_meta:
        _check_no_byte_overlap(
            (("workspace.partials", ws_partials),),
            (("a", a), ("b", b)),
            fn,
        )

    ac = a.contiguous()
    bc = b.contiguous()
    if not allow_meta and not torch.compiler.is_compiling():
        if (int(ac.data_ptr()) % 16) != 0 or (int(bc.data_ptr()) % 16) != 0:
            raise ValueError(f"{fn}: a and b pointers must be 16-byte aligned")

    if ws_partials is not None and not allow_meta:
        _check_no_byte_overlap(
            (("workspace.partials", ws_partials),),
            (("a", ac), ("b", bc)),
            fn,
        )

    if (
        ws_partials is not None
        and not allow_meta
        and not (torch.is_grad_enabled() and _any_requires_grad(ac, bc))
    ):
        from ...splitk import splitk_bf16_gemm as _core_splitk_bf16_gemm

        M_dim, N_dim = int(ac.shape[0]), int(bc.shape[0])
        ws_eff = (
            workspace
            if (workspace is not None and ws_partials is workspace.partials)
            else SplitKWorkspace(
                M=M_dim,
                N=N_dim,
                split_k=int(ws_partials.shape[0]),
                partials=ws_partials,
            )
        )
        eff_dt = torch.bfloat16 if eff_out == "bfloat16" else torch.float32
        out = torch.empty((M_dim, N_dim), dtype=eff_dt, device=ac.device)
        bi_extra = batch_invariant_extra_kwargs(_core_splitk_bf16_gemm, eff_bi)
        _core_splitk_bf16_gemm(
            ac,
            bc,
            split_k=("auto" if enc_sk == -1 else int(enc_sk)),
            mode=eff_mode,
            out_dtype=eff_out,
            out=out,
            workspace=ws_eff,
            target=tgt or None,
            stream=_resolve_torch_stream(ac),
            **bi_extra,
        )
        return out

    _ensure_primitive_custom_ops()
    if batch_invariant is not None and eff_bi != is_batch_invariant_enabled():
        with enable_batch_invariance(eff_bi):
            return torch.ops.sleek.splitk_bf16_gemm(ac, bc, enc_sk, eff_mode, eff_out, tgt)
    return torch.ops.sleek.splitk_bf16_gemm(ac, bc, enc_sk, eff_mode, eff_out, tgt)


def splitk_fp8_blockwise_gemm(
    a_fp8: torch.Tensor,
    scale_a: torch.Tensor,
    b_fp8: torch.Tensor,
    scale_b: torch.Tensor,
    *,
    split_k: str | int = "auto",
    mode: str = "deterministic",
    out_dtype: torch.dtype | str = torch.bfloat16,
    workspace: SplitKWorkspace | None = None,
    batch_invariant: bool | None = None,
    target: str | None = None,
) -> torch.Tensor:
    """Blackwell zero-spill DeepSeek ``1x128 x 128x128`` FP8 Blockwise Split-K GEMM ``A @ B^T``.

    Arguments:
      - ``a_fp8``: ``[M, K]`` CUDA ``float8_e4m3fn`` or ``uint8`` (arbitrary ``M >= 1``, ``K % 128 == 0``).
      - ``scale_a``: ``[M, K // 128]`` CUDA ``float32``.
      - ``b_fp8``: ``[N, K]`` CUDA ``float8_e4m3fn`` or ``uint8`` (``N % 128 == 0``).
      - ``scale_b``: ``[N // 128, K // 128]`` CUDA ``float32``.
      - ``split_k``: ``"auto"`` (SM-saturation heuristic) or integer ``1 <= split_k <= K // 128``.
      - ``mode``: ``"deterministic"`` (0-bit deterministic ascending FP32 reduction, default) or
        ``"tma_reduce"`` (single-kernel 2-D hardware TMA reduce-store).
      - ``out_dtype``: ``torch.bfloat16`` / ``"bfloat16"`` (default) or ``torch.float32`` / ``"float32"``.
      - ``workspace``: optional pre-allocated ``SplitKWorkspace`` (``torch.Tensor``- or ``sleek.Tensor``-backed)
        reused for zero-allocation scratch in eager and ``CUDAGraph`` inference; ignored under
        ``torch.compile`` / ``FakeTensorMode`` or active autograd where the functional ``custom_op`` runs.
      - ``batch_invariant``: optional per-call override for ``sleek.torch.enable_batch_invariance()``.
    """
    fn = "sleek.torch.splitk_fp8_blockwise_gemm"
    eff_out = _normalize_gemm_out_dtype(out_dtype)
    split_k, mode, eff_bi = resolve_splitk_batch_invariant(
        split_k, mode, batch_invariant=batch_invariant, fn_name=fn
    )
    enc_sk = _encode_split_k(split_k, fn)
    allow_meta = _allow_meta_device()
    _eff_sk, eff_mode = _validate_splitk_fp8_blockwise_gemm(
        a_fp8, scale_a, b_fp8, scale_b, enc_sk, mode, eff_out, allow_meta=allow_meta, check_contiguous=False
    )
    tgt = str(target or "")
    ws_partials: Any = None
    if workspace is not None:
        ws_partials = _validate_splitk_workspace(
            workspace,
            ref=scale_a,
            M=a_fp8.shape[0],
            N=b_fp8.shape[0],
            K=a_fp8.shape[1],
            enc_sk=enc_sk,
            mode=eff_mode,
            out_dtype=eff_out,
            precision="fp8",
            target=tgt,
            allow_meta=allow_meta,
            fn_name=fn,
        )

    if ws_partials is not None and not allow_meta:
        _check_no_byte_overlap(
            (("workspace.partials", ws_partials),),
            (("a_fp8", a_fp8), ("scale_a", scale_a), ("b_fp8", b_fp8), ("scale_b", scale_b)),
            fn,
        )

    ac = a_fp8.contiguous()
    sac = scale_a.contiguous()
    bc = b_fp8.contiguous()
    sbc = scale_b.contiguous()
    if not allow_meta and not torch.compiler.is_compiling():
        if (int(ac.data_ptr()) % 16) != 0 or (int(bc.data_ptr()) % 16) != 0:
            raise ValueError(f"{fn}: a_fp8 and b_fp8 pointers must be 16-byte aligned")

    if ws_partials is not None and not allow_meta:
        _check_no_byte_overlap(
            (("workspace.partials", ws_partials),),
            (("a_fp8", ac), ("scale_a", sac), ("b_fp8", bc), ("scale_b", sbc)),
            fn,
        )

    if (
        ws_partials is not None
        and not allow_meta
        and not (torch.is_grad_enabled() and _any_requires_grad(ac, sac, bc, sbc))
    ):
        from ...splitk import splitk_fp8_blockwise_gemm as _core_splitk_fp8_blockwise_gemm

        M_dim, N_dim = int(ac.shape[0]), int(bc.shape[0])
        ws_eff = (
            workspace
            if (workspace is not None and ws_partials is workspace.partials)
            else SplitKWorkspace(
                M=M_dim,
                N=N_dim,
                split_k=int(ws_partials.shape[0]),
                partials=ws_partials,
            )
        )
        eff_dt = torch.bfloat16 if eff_out == "bfloat16" else torch.float32
        out = torch.empty((M_dim, N_dim), dtype=eff_dt, device=sac.device)
        bi_extra = batch_invariant_extra_kwargs(_core_splitk_fp8_blockwise_gemm, eff_bi)
        _core_splitk_fp8_blockwise_gemm(
            ac,
            sac,
            bc,
            sbc,
            split_k=("auto" if enc_sk == -1 else int(enc_sk)),
            mode=eff_mode,
            out_dtype=eff_out,
            out=out,
            workspace=ws_eff,
            target=tgt or None,
            stream=_resolve_torch_stream(ac),
            **bi_extra,
        )
        return out

    _ensure_primitive_custom_ops()
    if batch_invariant is not None and eff_bi != is_batch_invariant_enabled():
        with enable_batch_invariance(eff_bi):
            return torch.ops.sleek.splitk_fp8_blockwise_gemm(ac, sac, bc, sbc, enc_sk, eff_mode, eff_out, tgt)
    return torch.ops.sleek.splitk_fp8_blockwise_gemm(ac, sac, bc, sbc, enc_sk, eff_mode, eff_out, tgt)
