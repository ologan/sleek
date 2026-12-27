# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""PyTorch custom_op wrappers for differentiable Mamba-2 SSD chunk scan, backward, and decode step."""
from __future__ import annotations

import math
from typing import Any

from ...ptx import dtype_name as _sleek_dtype_name
from ...ssm import SSDBwdWorkspace, SSDWorkspace
from .._batch_invariant import (
    batch_invariant_extra_kwargs,
    enable_batch_invariance,
    is_batch_invariant_enabled,
    resolve_batch_invariant,
)
from .._common import (
    _allow_meta_device,
    _check_cuda_same_device,
    _register_forward_only_autograd,
    _resolve_torch_stream,
    torch,
)
from ._common import (
    _F32_OVERFLOW_THRESHOLD,
    _any_requires_grad,
    _as_torch_tensor,
    _check_no_byte_overlap,
    _ensure_primitive_custom_ops,
    _is_sleek_tensor,
    _NoSyncDLPackProxy,
    _tensor_byte_range,
    _tensor_storage_byte_range,
    _ws_buf_dtype_name,
)

_VALID_SSM_CHUNK_SIZES = (32, 64)
_VALID_SSM_HEADDIMS = (32, 64, 128)
_VALID_SSM_DSTATES = (16, 32, 64, 128)
_MAMBA2_STEP_AUTOGRAD_ERR = (
    "sleek.torch.mamba2_ssd_step mutates state in-place and does not support autograd; "
    "wrap in torch.no_grad() or a custom autograd.Function"
)
_MAMBA2_WS_AUTOGRAD_ERR = (
    "sleek.torch.mamba2_ssd_chunk_scan: workspace buffers cannot require grad under autograd; "
    "wrap in torch.no_grad() or omit workspace"
)
_MAMBA2_BWD_WS_AUTOGRAD_ERR = (
    "sleek.torch.mamba2_ssd_chunk_scan_bwd: workspace/bwd_workspace buffers cannot require grad under autograd; "
    "wrap in torch.no_grad() or omit workspace/bwd_workspace"
)


def _validate_ssm_dt_limit(
    dt_limit_lo: float, dt_limit_hi: float, fn_name: str
) -> tuple[float, float]:
    if isinstance(dt_limit_lo, torch.SymFloat) or isinstance(dt_limit_hi, torch.SymFloat):
        lo = dt_limit_lo if isinstance(dt_limit_lo, torch.SymFloat) else float(dt_limit_lo)
        hi = dt_limit_hi if isinstance(dt_limit_hi, torch.SymFloat) else float(dt_limit_hi)
        return lo, hi
    lo = float(dt_limit_lo)
    hi = float(dt_limit_hi)
    if not torch.compiler.is_compiling():
        if math.isnan(lo) or math.isnan(hi) or lo > hi:
            raise ValueError(
                f"{fn_name}: dt_limit must satisfy lo <= hi with no NaNs, got {(lo, hi)!r}"
            )
        if math.isinf(lo) and lo > 0.0:
            raise ValueError(f"{fn_name}: dt_limit lower bound cannot be +inf, got {(lo, hi)!r}")
        if math.isinf(hi) and hi < 0.0:
            raise ValueError(f"{fn_name}: dt_limit upper bound cannot be -inf, got {(lo, hi)!r}")
        if (not math.isinf(lo) and abs(lo) >= _F32_OVERFLOW_THRESHOLD) or (
            not math.isinf(hi) and abs(hi) >= _F32_OVERFLOW_THRESHOLD
        ):
            raise ValueError(
                f"{fn_name}: finite dt_limit bounds overflow float32 range, got {(lo, hi)!r}"
            )
    return lo, hi


def _unpack_dt_limit(dt_limit: Any, fn_name: str) -> tuple[float, float]:
    if not isinstance(dt_limit, (tuple, list)) or len(dt_limit) != 2:
        raise ValueError(f"{fn_name}: dt_limit must be a 2-tuple (lo, hi), got {dt_limit!r}")
    return _validate_ssm_dt_limit(dt_limit[0], dt_limit[1], fn_name)


def _validate_mamba2_ssd_chunk_scan(
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B_ssm: torch.Tensor,
    C_ssm: torch.Tensor,
    chunk_size: int,
    D: torch.Tensor | None,
    z: torch.Tensor | None,
    dt_bias: torch.Tensor | None,
    dt_limit_lo: float,
    dt_limit_hi: float,
    initial_states: torch.Tensor | None,
    *,
    allow_meta: bool,
    check_contiguous: bool,
) -> tuple[float, float]:
    fn = "sleek.torch.mamba2_ssd_chunk_scan"
    tensors = (
        ("x", x),
        ("dt", dt),
        ("A", A),
        ("B_ssm", B_ssm),
        ("C_ssm", C_ssm),
        ("D", D),
        ("z", z),
        ("dt_bias", dt_bias),
        ("initial_states", initial_states),
    )
    _check_cuda_same_device(tensors, fn, allow_meta=allow_meta)
    if check_contiguous:
        for name, t in tensors:
            if t is not None and not t.is_contiguous():
                raise ValueError(f"{fn}: {name} must be contiguous")

    if (
        isinstance(chunk_size, bool)
        or not isinstance(chunk_size, (int, torch.SymInt))
        or (chunk_size != 32 and chunk_size != 64)
    ):
        raise ValueError(f"{fn}: chunk_size must be in {_VALID_SSM_CHUNK_SIZES}, got {chunk_size!r}")

    if len(x.shape) != 4:
        raise ValueError(f"{fn}: x must be 4-D [B, T, H, P], got {tuple(x.shape)}")
    B, T, H, P = x.shape
    if len(dt.shape) != 3 or dt.shape[0] != B or dt.shape[1] != T or dt.shape[2] != H:
        raise ValueError(f"{fn}: dt must have shape {(B, T, H)}, got {tuple(dt.shape)}")
    if len(A.shape) != 1 or A.shape[0] != H:
        raise ValueError(f"{fn}: A must have shape ({H},), got {tuple(A.shape)}")
    if len(B_ssm.shape) != 4 or len(C_ssm.shape) != 4:
        raise ValueError(
            f"{fn}: B_ssm and C_ssm must be 4-D [B, T, G, N], "
            f"got B={tuple(B_ssm.shape)}, C={tuple(C_ssm.shape)}"
        )
    Bb, Tb, G, N = B_ssm.shape
    if Bb != B or Tb != T or tuple(C_ssm.shape) != (B, T, G, N):
        raise ValueError(
            f"{fn}: B_ssm/C_ssm shape mismatch with x={(B, T, H, P)}: "
            f"B={tuple(B_ssm.shape)}, C={tuple(C_ssm.shape)}"
        )
    if B <= 0 or T <= 0 or H <= 0 or G <= 0:
        raise ValueError(f"{fn}: B, T, H, G must all be >= 1, got B={B}, T={T}, H={H}, G={G}")
    if (H % G) != 0:
        raise ValueError(f"{fn}: nheads ({H}) must be divisible by ngroups ({G})")
    if P != 32 and P != 64 and P != 128:
        raise ValueError(f"{fn}: headdim P must be in {_VALID_SSM_HEADDIMS}, got {P}")
    if N != 16 and N != 32 and N != 64 and N != 128:
        raise ValueError(f"{fn}: dstate N must be in {_VALID_SSM_DSTATES}, got {N}")

    if x.dtype != torch.bfloat16:
        raise TypeError(f"{fn}: x must have dtype bfloat16, got {x.dtype}")
    if dt.dtype not in (torch.float32, torch.bfloat16):
        raise TypeError(f"{fn}: dt must have dtype float32 or bfloat16, got {dt.dtype}")
    if A.dtype != torch.float32:
        raise TypeError(f"{fn}: A must have dtype float32, got {A.dtype}")
    if B_ssm.dtype != torch.bfloat16:
        raise TypeError(f"{fn}: B_ssm must have dtype bfloat16, got {B_ssm.dtype}")
    if C_ssm.dtype != torch.bfloat16:
        raise TypeError(f"{fn}: C_ssm must have dtype bfloat16, got {C_ssm.dtype}")

    if D is not None:
        if len(D.shape) != 1 or D.shape[0] != H:
            raise ValueError(f"{fn}: D must have shape ({H},), got {tuple(D.shape)}")
        if D.dtype not in (torch.float32, torch.bfloat16):
            raise TypeError(f"{fn}: D must have dtype float32 or bfloat16, got {D.dtype}")
    if z is not None:
        if len(z.shape) != 4 or tuple(z.shape) != (B, T, H, P):
            raise ValueError(f"{fn}: z must have shape {(B, T, H, P)}, got {tuple(z.shape)}")
        if z.dtype != torch.bfloat16:
            raise TypeError(f"{fn}: z must have dtype bfloat16, got {z.dtype}")
    if dt_bias is not None:
        if len(dt_bias.shape) != 1 or dt_bias.shape[0] != H:
            raise ValueError(f"{fn}: dt_bias must have shape ({H},), got {tuple(dt_bias.shape)}")
        if dt_bias.dtype not in (torch.float32, torch.bfloat16):
            raise TypeError(f"{fn}: dt_bias must have dtype float32 or bfloat16, got {dt_bias.dtype}")
    if initial_states is not None:
        if len(initial_states.shape) != 4 or tuple(initial_states.shape) != (B, H, P, N):
            raise ValueError(
                f"{fn}: initial_states must have shape {(B, H, P, N)}, got {tuple(initial_states.shape)}"
            )
        if initial_states.dtype != torch.float32:
            raise TypeError(f"{fn}: initial_states must have dtype float32, got {initial_states.dtype}")

    return _validate_ssm_dt_limit(dt_limit_lo, dt_limit_hi, fn)


def _validate_ssd_workspace(
    workspace: Any,
    x: torch.Tensor,
    B_ssm: torch.Tensor,
    chunk_size: int,
    *,
    allow_meta: bool,
    fn_name: str = "sleek.torch.mamba2_ssd_chunk_scan",
    grad_err: str = _MAMBA2_WS_AUTOGRAD_ERR,
) -> tuple[Any, Any, Any, Any] | None:
    if not isinstance(workspace, SSDWorkspace):
        raise TypeError(f"{fn_name}: workspace must be an SSDWorkspace, got {type(workspace).__name__}")

    B, T, H, P = x.shape
    G, N = B_ssm.shape[2], B_ssm.shape[3]
    nchunks = (T + chunk_size - 1) // chunk_size

    raw_bufs = (
        ("workspace.dt_eff", workspace.dt_eff, (B, nchunks, H, chunk_size), 4),
        ("workspace.dA_cumsum", workspace.dA_cumsum, (B, nchunks, H, chunk_size), 4),
        ("workspace.chunk_states", workspace.chunk_states, (B, nchunks, H, P, N), 16),
        ("workspace.cb", workspace.cb, (B, nchunks, G, chunk_size, chunk_size), 8),
    )

    if torch.is_grad_enabled() and any(
        isinstance(buf, torch.Tensor) and buf.requires_grad for _, buf, _, _ in raw_bufs
    ):
        raise RuntimeError(grad_err)
    for name, buf, _, _ in raw_bufs:
        if buf is None or not hasattr(buf, "shape"):
            raise ValueError(f"{fn_name}: {name} must be a valid tensor buffer")
        if getattr(buf, "_ro", False):
            raise RuntimeError(f"{fn_name}: {name} is read-only and cannot be mutated")

    # Under torch.compile / FakeTensorMode, mamba2_ssd_chunk_scan(_bwd) routes to the functional
    # custom_op (workspace buffers are not reused). Validate actual underlying buffer .shape and
    # dtype (not just spoofable metadata fields) without DLPack/torch conversion so both
    # sleek.Tensor- and torch.Tensor-backed SSDWorkspace objects trace with 0 graph breaks.
    if torch.compiler.is_compiling() or allow_meta:
        for name, buf, want_shape, _ in raw_bufs:
            got_dt = _ws_buf_dtype_name(buf)
            if got_dt != "float32":
                raise TypeError(f"{fn_name}: {name} must have dtype float32, got {getattr(buf, 'dtype', got_dt)}")
            got_shape = buf.shape
            if len(got_shape) != len(want_shape) or any(
                g != w for g, w in zip(got_shape, want_shape, strict=True)
            ):
                if torch.compiler.is_compiling():
                    raise ValueError(
                        f"{fn_name}: workspace dimensions do not match inputs ({name} shape mismatch)"
                    )
                raise ValueError(
                    f"{fn_name}: workspace dimensions do not match inputs: "
                    f"{name} shape {tuple(got_shape)} != expected {tuple(want_shape)}"
                )
        return None

    # Validate sleek.Tensor workspaces directly without torch.from_dlpack (avoids DLPack stream-0
    # synchronization barriers that would break torch.cuda.graph capture and non-default streams).
    checked_bufs: list[tuple[str, Any]] = []
    ref_dev = x.device
    ref_idx: int | None = None
    for name, buf, want_shape, req_align in raw_bufs:
        if _is_sleek_tensor(buf):
            ws_dev = getattr(buf, "device", None)
            if not getattr(buf, "is_cuda", False):
                raise ValueError(f"{fn_name}: {name} must live on a CUDA device, got device={ws_dev!r}")
            if ref_idx is None:
                ref_idx = ref_dev.index if ref_dev.index is not None else int(torch.cuda.current_device())
            ws_idx = getattr(ws_dev, "index", None)
            if ws_idx is None:
                from ... import cuda as _sleek_cuda

                ws_idx = int(_sleek_cuda.current_device())
            if int(ws_idx) != int(ref_idx):
                raise ValueError(
                    f"{fn_name}: all tensor arguments must be on the same device, "
                    f"got x.device={ref_dev!r} vs {name}.device=cuda:{int(ws_idx)}"
                )
            ws_dt = _sleek_dtype_name(buf)
            if ws_dt != "float32":
                raise TypeError(f"{fn_name}: {name} must have dtype float32, got {buf.dtype}")
            if not buf.is_contiguous():
                raise ValueError(f"{fn_name}: {name} must be contiguous")
            ws_buf = buf
        else:
            ws_buf = _as_torch_tensor(buf)
            if torch.is_grad_enabled() and ws_buf.requires_grad:
                raise RuntimeError(grad_err)
            _check_cuda_same_device((("x", x), (name, ws_buf)), fn_name, allow_meta=False)
            if ws_buf.dtype != torch.float32:
                raise TypeError(f"{fn_name}: {name} must have dtype float32, got {ws_buf.dtype}")
            if not ws_buf.is_contiguous():
                raise ValueError(f"{fn_name}: {name} must be contiguous")
        want_ints = tuple(int(v) for v in want_shape)
        if tuple(int(v) for v in ws_buf.shape) != want_ints:
            raise ValueError(f"{fn_name}: {name} shape {tuple(ws_buf.shape)} != expected {want_ints}")
        if (int(ws_buf.data_ptr()) % req_align) != 0:
            raise ValueError(f"{fn_name}: {name} pointer must be {req_align}-byte aligned")
        checked_bufs.append((name, ws_buf))

    for i in range(len(checked_bufs)):
        n1, b1 = checked_bufs[i]
        s1, e1 = _tensor_byte_range(b1)
        for j in range(i + 1, len(checked_bufs)):
            n2, b2 = checked_bufs[j]
            s2, e2 = _tensor_byte_range(b2)
            if s1 < e2 and s2 < e1:
                raise ValueError(f"{fn_name}: {n1} and {n2} must not alias or overlap in memory")

    return (
        checked_bufs[0][1],
        checked_bufs[1][1],
        checked_bufs[2][1],
        checked_bufs[3][1],
    )


def _validate_mamba2_ssd_chunk_scan_bwd(
    dout: torch.Tensor,
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B_ssm: torch.Tensor,
    C_ssm: torch.Tensor,
    chunk_size: int,
    D: torch.Tensor | None,
    z: torch.Tensor | None,
    dt_bias: torch.Tensor | None,
    dt_limit_lo: float,
    dt_limit_hi: float,
    initial_states: torch.Tensor | None,
    dfinal_states: torch.Tensor | None,
    *,
    allow_meta: bool,
    check_contiguous: bool,
) -> tuple[float, float]:
    fn = "sleek.torch.mamba2_ssd_chunk_scan_bwd"
    lo, hi = _validate_mamba2_ssd_chunk_scan(
        x,
        dt,
        A,
        B_ssm,
        C_ssm,
        chunk_size,
        D,
        z,
        dt_bias,
        dt_limit_lo,
        dt_limit_hi,
        initial_states,
        allow_meta=allow_meta,
        check_contiguous=check_contiguous,
    )
    _check_cuda_same_device(
        (("x", x), ("dout", dout), ("dfinal_states", dfinal_states)),
        fn,
        allow_meta=allow_meta,
    )
    if check_contiguous:
        if not dout.is_contiguous():
            raise ValueError(f"{fn}: dout must be contiguous")
        if dfinal_states is not None and not dfinal_states.is_contiguous():
            raise ValueError(f"{fn}: dfinal_states must be contiguous")

    B, T, H, P = x.shape
    N = B_ssm.shape[3]
    if len(dout.shape) != 4 or tuple(dout.shape) != (B, T, H, P):
        raise ValueError(f"{fn}: dout must have shape {(B, T, H, P)}, got {tuple(dout.shape)}")
    if dout.dtype != torch.bfloat16:
        raise TypeError(f"{fn}: dout must have dtype bfloat16, got {dout.dtype}")
    if dfinal_states is not None:
        if len(dfinal_states.shape) != 4 or tuple(dfinal_states.shape) != (B, H, P, N):
            raise ValueError(
                f"{fn}: dfinal_states must have shape {(B, H, P, N)}, got {tuple(dfinal_states.shape)}"
            )
        if dfinal_states.dtype != torch.float32:
            raise TypeError(f"{fn}: dfinal_states must have dtype float32, got {dfinal_states.dtype}")
    if check_contiguous and not allow_meta and not torch.compiler.is_compiling():
        for nm, buf in (("dout", dout), ("x", x), ("B_ssm", B_ssm), ("C_ssm", C_ssm)):
            if (int(buf.data_ptr()) % 4) != 0:
                raise ValueError(f"{fn}: {nm} pointer must be 4-byte aligned")
        if z is not None and (int(z.data_ptr()) % 4) != 0:
            raise ValueError(f"{fn}: z pointer must be 4-byte aligned")
    return lo, hi


def _validate_ssd_bwd_workspace(
    bwd_workspace: Any,
    x: torch.Tensor,
    dt: torch.Tensor,
    B_ssm: torch.Tensor,
    chunk_size: int,
    *,
    has_D: bool,
    has_z: bool,
    has_initial_states: bool,
    allow_meta: bool,
) -> list[tuple[str, Any]] | None:
    fn = "sleek.torch.mamba2_ssd_chunk_scan_bwd"
    if not isinstance(bwd_workspace, SSDBwdWorkspace):
        raise TypeError(
            f"{fn}: bwd_workspace must be an SSDBwdWorkspace, got {type(bwd_workspace).__name__}"
        )

    B, T, H, P = x.shape
    G, N = B_ssm.shape[2], B_ssm.shape[3]
    nchunks = (T + chunk_size - 1) // chunk_size
    want_dt = "float32" if dt.dtype == torch.float32 else "bfloat16"

    named_bufs = bwd_workspace._named_buffers()
    if torch.is_grad_enabled() and any(
        isinstance(buf, torch.Tensor) and buf.requires_grad for _, buf in named_bufs
    ):
        raise RuntimeError(_MAMBA2_BWD_WS_AUTOGRAD_ERR)
    if any(getattr(buf, "_ro", False) for _, buf in named_bufs):
        raise RuntimeError(f"{fn}: bwd_workspace contains a read-only buffer and cannot be mutated")

    if torch.compiler.is_compiling() or allow_meta:
        pn_blocks = (P * N) // 512
        n_tiles = 2 if N == 128 else 1
        p_tiles = 2 if P == 128 else 1
        m_tiles = 2 if chunk_size == 64 else 1
        d_tiles = m_tiles * p_tiles

        required: list[tuple[str, Any, tuple[Any, ...], str]] = [
            ("bwd_workspace.dstates", bwd_workspace.dstates, (B, nchunks, H, P, N), "float32"),
            ("bwd_workspace.dcb", bwd_workspace.dcb, (B, nchunks, G, chunk_size, chunk_size), "float32"),
            ("bwd_workspace.ddA_sp_partials", bwd_workspace.ddA_sp_partials, (B, nchunks, H, pn_blocks), "float32"),
            ("bwd_workspace.ddA_intra_0", bwd_workspace.ddA_intra_0, (B, nchunks, H, chunk_size), "float32"),
            ("bwd_workspace.ddt_intra_0", bwd_workspace.ddt_intra_0, (B, nchunks, H, chunk_size), "float32"),
            (
                "bwd_workspace.ddA_inter_partials",
                bwd_workspace.ddA_inter_partials,
                (B, nchunks, H, n_tiles, chunk_size),
                "float32",
            ),
            (
                "bwd_workspace.ddt_state_partials",
                bwd_workspace.ddt_state_partials,
                (B, nchunks, H, n_tiles, chunk_size),
                "float32",
            ),
            ("bwd_workspace.dA_chunk_partials", bwd_workspace.dA_chunk_partials, (B, nchunks, H), "float32"),
            (
                "bwd_workspace.ddt_bias_chunk_partials",
                bwd_workspace.ddt_bias_chunk_partials,
                (B, nchunks, H),
                "float32",
            ),
            ("bwd_workspace.dx", bwd_workspace.dx, (B, T, H, P), "bfloat16"),
            ("bwd_workspace.ddt", bwd_workspace.ddt, (B, T, H), want_dt),
            ("bwd_workspace.dA", bwd_workspace.dA, (H,), "float32"),
            ("bwd_workspace.dB", bwd_workspace.dB, (B, T, G, N), "bfloat16"),
            ("bwd_workspace.dC", bwd_workspace.dC, (B, T, G, N), "bfloat16"),
            ("bwd_workspace.ddt_bias", bwd_workspace.ddt_bias, (H,), "float32"),
        ]
        if chunk_size == 64 or bwd_workspace.ddA_intra_1 is not None or bwd_workspace.ddt_intra_1 is not None:
            if chunk_size == 64 and (
                bwd_workspace.ddA_intra_1 is None or bwd_workspace.ddt_intra_1 is None
            ):
                raise ValueError(
                    f"{fn}: chunk_size=64 requires bwd_workspace.ddA_intra_1 and bwd_workspace.ddt_intra_1"
                )
            if bwd_workspace.ddA_intra_1 is not None:
                required.append(
                    ("bwd_workspace.ddA_intra_1", bwd_workspace.ddA_intra_1, (B, nchunks, H, chunk_size), "float32")
                )
            if bwd_workspace.ddt_intra_1 is not None:
                required.append(
                    ("bwd_workspace.ddt_intra_1", bwd_workspace.ddt_intra_1, (B, nchunks, H, 32), "float32")
                )
        if has_D or bwd_workspace.dD is not None or bwd_workspace.dD_partials is not None:
            if has_D and (bwd_workspace.dD is None or bwd_workspace.dD_partials is None):
                raise ValueError(f"{fn}: D was provided but bwd_workspace was allocated with has_D=False")
            if bwd_workspace.dD_partials is not None:
                required.append(
                    ("bwd_workspace.dD_partials", bwd_workspace.dD_partials, (B, nchunks, H, d_tiles), "float32")
                )
            if bwd_workspace.dD is not None:
                required.append(("bwd_workspace.dD", bwd_workspace.dD, (H,), "float32"))
        if has_z or bwd_workspace.y_pre is not None or bwd_workspace.dy_pre is not None or bwd_workspace.dz is not None:
            if has_z and (
                bwd_workspace.y_pre is None or bwd_workspace.dy_pre is None or bwd_workspace.dz is None
            ):
                raise ValueError(f"{fn}: z was provided but bwd_workspace was allocated with has_z=False")
            if bwd_workspace.y_pre is not None:
                required.append(("bwd_workspace.y_pre", bwd_workspace.y_pre, (B, T, H, P), "bfloat16"))
            if bwd_workspace.dy_pre is not None:
                required.append(("bwd_workspace.dy_pre", bwd_workspace.dy_pre, (B, T, H, P), "bfloat16"))
            if bwd_workspace.dz is not None:
                required.append(("bwd_workspace.dz", bwd_workspace.dz, (B, T, H, P), "bfloat16"))
        if has_initial_states or bwd_workspace.dinitial_states is not None:
            if has_initial_states and bwd_workspace.dinitial_states is None:
                raise ValueError(
                    f"{fn}: initial_states was provided but bwd_workspace.dinitial_states is None"
                )
            if bwd_workspace.dinitial_states is not None:
                required.append(
                    ("bwd_workspace.dinitial_states", bwd_workspace.dinitial_states, (B, H, P, N), "float32")
                )

        for name, buf, want_shape, want_buf_dt in required:
            if buf is None or not hasattr(buf, "shape"):
                raise ValueError(f"{fn}: {name} must be a valid tensor buffer")
            if getattr(buf, "_ro", False):
                raise RuntimeError(f"{fn}: {name} is read-only and cannot be mutated")
            got_dt = _ws_buf_dtype_name(buf)
            if got_dt != want_buf_dt:
                raise TypeError(
                    f"{fn}: {name} must have dtype {want_buf_dt}, got {getattr(buf, 'dtype', got_dt)}"
                )
            got_shape = buf.shape
            if len(got_shape) != len(want_shape) or any(
                g != w for g, w in zip(got_shape, want_shape, strict=True)
            ):
                if torch.compiler.is_compiling():
                    raise ValueError(
                        f"{fn}: bwd_workspace dimensions do not match inputs ({name} shape mismatch)"
                    )
                raise ValueError(
                    f"{fn}: bwd_workspace dimensions do not match inputs: "
                    f"{name} shape {tuple(got_shape)} != expected {tuple(want_shape)}"
                )
        return None

    bwd_workspace.validate(
        int(B),
        int(T),
        int(H),
        int(G),
        int(P),
        int(N),
        chunk_size=int(chunk_size),
        dt_dtype=want_dt,
        has_D=has_D,
        has_z=has_z,
        has_initial_states=has_initial_states,
    )
    ref_idx = x.device.index if x.device.index is not None else int(torch.cuda.current_device())
    for name, buf in named_bufs:
        if isinstance(buf, torch.Tensor):
            _check_cuda_same_device((("x", x), (name, buf)), fn, allow_meta=False)
        else:
            b_dev = getattr(buf, "device", None)
            b_idx = getattr(b_dev, "index", None)
            if b_idx is None:
                from ... import cuda as _sleek_cuda

                b_idx = int(_sleek_cuda.current_device())
            if int(b_idx) != int(ref_idx):
                raise ValueError(
                    f"{fn}: all tensor arguments must be on the same device, "
                    f"got x.device={x.device!r} vs {name}.device=cuda:{int(b_idx)}"
                )
    return named_bufs


def _validate_mamba2_ssd_step(
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B_ssm: torch.Tensor,
    C_ssm: torch.Tensor,
    state: torch.Tensor,
    D: torch.Tensor | None,
    z: torch.Tensor | None,
    dt_bias: torch.Tensor | None,
    dt_limit_lo: float,
    dt_limit_hi: float,
    *,
    allow_meta: bool,
    check_contiguous: bool,
) -> tuple[float, float]:
    fn = "sleek.torch.mamba2_ssd_step"
    if torch.is_grad_enabled() and _any_requires_grad(x, dt, A, B_ssm, C_ssm, state, D, z, dt_bias):
        raise RuntimeError(_MAMBA2_STEP_AUTOGRAD_ERR)
    tensors = (
        ("x", x),
        ("dt", dt),
        ("A", A),
        ("B_ssm", B_ssm),
        ("C_ssm", C_ssm),
        ("state", state),
        ("D", D),
        ("z", z),
        ("dt_bias", dt_bias),
    )
    _check_cuda_same_device(tensors, fn, allow_meta=allow_meta)
    if not state.is_contiguous():
        raise ValueError(f"{fn}: state must be contiguous (mutated in-place)")
    if check_contiguous:
        for name, t in tensors:
            if t is not None and not t.is_contiguous():
                raise ValueError(f"{fn}: {name} must be contiguous")

    if len(x.shape) != 3:
        raise ValueError(f"{fn}: x must be 3-D [B, H, P], got {tuple(x.shape)}")
    B, H, P = x.shape
    if len(dt.shape) != 2 or dt.shape[0] != B or dt.shape[1] != H:
        raise ValueError(f"{fn}: dt must have shape {(B, H)}, got {tuple(dt.shape)}")
    if len(A.shape) != 1 or A.shape[0] != H:
        raise ValueError(f"{fn}: A must have shape ({H},), got {tuple(A.shape)}")
    if len(B_ssm.shape) != 3 or len(C_ssm.shape) != 3:
        raise ValueError(
            f"{fn}: B_ssm and C_ssm must be 3-D [B, G, N], "
            f"got B={tuple(B_ssm.shape)}, C={tuple(C_ssm.shape)}"
        )
    Bb, G, N = B_ssm.shape
    if Bb != B or tuple(C_ssm.shape) != (B, G, N):
        raise ValueError(
            f"{fn}: B_ssm/C_ssm shape mismatch with x={(B, H, P)}: "
            f"B={tuple(B_ssm.shape)}, C={tuple(C_ssm.shape)}"
        )
    if len(state.shape) != 4 or tuple(state.shape) != (B, H, P, N):
        raise ValueError(f"{fn}: state must have shape {(B, H, P, N)}, got {tuple(state.shape)}")
    if B <= 0 or H <= 0 or G <= 0:
        raise ValueError(f"{fn}: B, H, G must all be >= 1, got B={B}, H={H}, G={G}")
    if (H % G) != 0:
        raise ValueError(f"{fn}: nheads ({H}) must be divisible by ngroups ({G})")
    if P != 32 and P != 64 and P != 128:
        raise ValueError(f"{fn}: headdim P must be in {_VALID_SSM_HEADDIMS}, got {P}")
    if N != 16 and N != 32 and N != 64 and N != 128:
        raise ValueError(f"{fn}: dstate N must be in {_VALID_SSM_DSTATES}, got {N}")

    if x.dtype != torch.bfloat16:
        raise TypeError(f"{fn}: x must have dtype bfloat16, got {x.dtype}")
    if dt.dtype not in (torch.float32, torch.bfloat16):
        raise TypeError(f"{fn}: dt must have dtype float32 or bfloat16, got {dt.dtype}")
    if A.dtype != torch.float32:
        raise TypeError(f"{fn}: A must have dtype float32, got {A.dtype}")
    if B_ssm.dtype != torch.bfloat16:
        raise TypeError(f"{fn}: B_ssm must have dtype bfloat16, got {B_ssm.dtype}")
    if C_ssm.dtype != torch.bfloat16:
        raise TypeError(f"{fn}: C_ssm must have dtype bfloat16, got {C_ssm.dtype}")
    if state.dtype != torch.float32:
        raise TypeError(f"{fn}: state must have dtype float32, got {state.dtype}")

    if D is not None:
        if len(D.shape) != 1 or D.shape[0] != H:
            raise ValueError(f"{fn}: D must have shape ({H},), got {tuple(D.shape)}")
        if D.dtype not in (torch.float32, torch.bfloat16):
            raise TypeError(f"{fn}: D must have dtype float32 or bfloat16, got {D.dtype}")
    if z is not None:
        if len(z.shape) != 3 or tuple(z.shape) != (B, H, P):
            raise ValueError(f"{fn}: z must have shape {(B, H, P)}, got {tuple(z.shape)}")
        if z.dtype != torch.bfloat16:
            raise TypeError(f"{fn}: z must have dtype bfloat16, got {z.dtype}")
    if dt_bias is not None:
        if len(dt_bias.shape) != 1 or dt_bias.shape[0] != H:
            raise ValueError(f"{fn}: dt_bias must have shape ({H},), got {tuple(dt_bias.shape)}")
        if dt_bias.dtype not in (torch.float32, torch.bfloat16):
            raise TypeError(f"{fn}: dt_bias must have dtype float32 or bfloat16, got {dt_bias.dtype}")

    if not allow_meta and check_contiguous:
        _check_no_byte_overlap(
            (("state", state),),
            (
                ("x", x),
                ("dt", dt),
                ("A", A),
                ("B_ssm", B_ssm),
                ("C_ssm", C_ssm),
                ("D", D),
                ("z", z),
                ("dt_bias", dt_bias),
            ),
            fn,
        )

    return _validate_ssm_dt_limit(dt_limit_lo, dt_limit_hi, fn)


def _register_ssm_ops() -> None:
    from ...ssm import (
        mamba2_ssd_chunk_scan as _core_mamba2_ssd_chunk_scan,
        mamba2_ssd_chunk_scan_bwd as _core_mamba2_ssd_chunk_scan_bwd,
        mamba2_ssd_step as _core_mamba2_ssd_step,
    )

    @torch.library.custom_op("sleek::mamba2_ssd_chunk_scan", mutates_args=())
    def _mamba2_ssd_chunk_scan_op(
        x: torch.Tensor,
        dt: torch.Tensor,
        A: torch.Tensor,
        B_ssm: torch.Tensor,
        C_ssm: torch.Tensor,
        chunk_size: int,
        D: torch.Tensor | None,
        z: torch.Tensor | None,
        dt_bias: torch.Tensor | None,
        dt_softplus: bool,
        dt_limit_lo: float,
        dt_limit_hi: float,
        initial_states: torch.Tensor | None,
        target: str,
    ) -> torch.Tensor:
        lo, hi = _validate_mamba2_ssd_chunk_scan(
            x,
            dt,
            A,
            B_ssm,
            C_ssm,
            chunk_size,
            D,
            z,
            dt_bias,
            dt_limit_lo,
            dt_limit_hi,
            initial_states,
            allow_meta=False,
            check_contiguous=True,
        )
        out = torch.empty(x.shape, dtype=torch.bfloat16, device=x.device)
        bi_extra = batch_invariant_extra_kwargs(_core_mamba2_ssd_chunk_scan, is_batch_invariant_enabled())
        _core_mamba2_ssd_chunk_scan(
            x,
            dt,
            A,
            B_ssm,
            C_ssm,
            chunk_size=int(chunk_size),
            D=D,
            z=z,
            dt_bias=dt_bias,
            dt_softplus=bool(dt_softplus),
            dt_limit=(lo, hi),
            initial_states=initial_states,
            return_final_states=False,
            out=out,
            target=target or None,
            stream=_resolve_torch_stream(x),
            **bi_extra,
        )
        return out

    @_mamba2_ssd_chunk_scan_op.register_fake
    def _mamba2_ssd_chunk_scan_fake(
        x: torch.Tensor,
        dt: torch.Tensor,
        A: torch.Tensor,
        B_ssm: torch.Tensor,
        C_ssm: torch.Tensor,
        chunk_size: int,
        D: torch.Tensor | None,
        z: torch.Tensor | None,
        dt_bias: torch.Tensor | None,
        dt_softplus: bool,
        dt_limit_lo: float,
        dt_limit_hi: float,
        initial_states: torch.Tensor | None,
        target: str,
    ) -> torch.Tensor:
        _validate_mamba2_ssd_chunk_scan(
            x,
            dt,
            A,
            B_ssm,
            C_ssm,
            chunk_size,
            D,
            z,
            dt_bias,
            dt_limit_lo,
            dt_limit_hi,
            initial_states,
            allow_meta=True,
            check_contiguous=True,
        )
        return x.new_empty(x.shape, dtype=torch.bfloat16)

    @torch.library.custom_op("sleek::mamba2_ssd_chunk_scan_bwd", mutates_args=())
    def _mamba2_ssd_chunk_scan_bwd_op(
        dout: torch.Tensor,
        x: torch.Tensor,
        dt: torch.Tensor,
        A: torch.Tensor,
        B_ssm: torch.Tensor,
        C_ssm: torch.Tensor,
        chunk_size: int,
        D: torch.Tensor | None,
        z: torch.Tensor | None,
        dt_bias: torch.Tensor | None,
        dt_softplus: bool,
        dt_limit_lo: float,
        dt_limit_hi: float,
        initial_states: torch.Tensor | None,
        dfinal_states: torch.Tensor | None,
        target: str = "",
    ) -> tuple[
        torch.Tensor, torch.Tensor, torch.Tensor,
        torch.Tensor, torch.Tensor, torch.Tensor,
        torch.Tensor, torch.Tensor, torch.Tensor,
    ]:
        lo, hi = _validate_mamba2_ssd_chunk_scan_bwd(
            dout,
            x,
            dt,
            A,
            B_ssm,
            C_ssm,
            chunk_size,
            D,
            z,
            dt_bias,
            dt_limit_lo,
            dt_limit_hi,
            initial_states,
            dfinal_states,
            allow_meta=False,
            check_contiguous=True,
        )
        bi_extra = batch_invariant_extra_kwargs(_core_mamba2_ssd_chunk_scan_bwd, is_batch_invariant_enabled())
        res = _core_mamba2_ssd_chunk_scan_bwd(
            dout,
            x,
            dt,
            A,
            B_ssm,
            C_ssm,
            chunk_size=int(chunk_size),
            D=D,
            z=z,
            dt_bias=dt_bias,
            dt_softplus=bool(dt_softplus),
            dt_limit=(lo, hi),
            initial_states=initial_states,
            dfinal_states=dfinal_states,
            target=target or None,
            stream=_resolve_torch_stream(x),
            **bi_extra,
        )
        dD_out = (
            res["dD"]
            if res["dD"] is not None
            else torch.empty((0,), dtype=torch.float32, device=x.device)
        )
        dz_out = (
            res["dz"]
            if res["dz"] is not None
            else torch.empty((0,), dtype=torch.bfloat16, device=x.device)
        )
        ddt_bias_out = (
            res["ddt_bias"]
            if res["ddt_bias"] is not None
            else torch.empty((0,), dtype=torch.float32, device=x.device)
        )
        dinit_out = (
            res["dinitial_states"]
            if res["dinitial_states"] is not None
            else torch.empty((0,), dtype=torch.float32, device=x.device)
        )
        return (
            res["dx"],
            res["ddt"],
            res["dA"],
            res["dB"],
            res["dC"],
            dD_out,
            dz_out,
            ddt_bias_out,
            dinit_out,
        )

    @_mamba2_ssd_chunk_scan_bwd_op.register_fake
    def _mamba2_ssd_chunk_scan_bwd_fake(
        dout: torch.Tensor,
        x: torch.Tensor,
        dt: torch.Tensor,
        A: torch.Tensor,
        B_ssm: torch.Tensor,
        C_ssm: torch.Tensor,
        chunk_size: int,
        D: torch.Tensor | None,
        z: torch.Tensor | None,
        dt_bias: torch.Tensor | None,
        dt_softplus: bool,
        dt_limit_lo: float,
        dt_limit_hi: float,
        initial_states: torch.Tensor | None,
        dfinal_states: torch.Tensor | None,
        target: str = "",
    ) -> tuple[
        torch.Tensor, torch.Tensor, torch.Tensor,
        torch.Tensor, torch.Tensor, torch.Tensor,
        torch.Tensor, torch.Tensor, torch.Tensor,
    ]:
        _validate_mamba2_ssd_chunk_scan_bwd(
            dout,
            x,
            dt,
            A,
            B_ssm,
            C_ssm,
            chunk_size,
            D,
            z,
            dt_bias,
            dt_limit_lo,
            dt_limit_hi,
            initial_states,
            dfinal_states,
            allow_meta=True,
            check_contiguous=True,
        )
        B, _T, H, P = x.shape
        N = B_ssm.shape[3]
        dx = x.new_empty(x.shape, dtype=torch.bfloat16)
        ddt = dt.new_empty(dt.shape, dtype=dt.dtype)
        dA = A.new_empty(A.shape, dtype=torch.float32)
        dB = B_ssm.new_empty(B_ssm.shape, dtype=torch.bfloat16)
        dC = C_ssm.new_empty(C_ssm.shape, dtype=torch.bfloat16)
        dD = (
            x.new_empty((H,), dtype=torch.float32)
            if D is not None
            else x.new_empty((0,), dtype=torch.float32)
        )
        dz = (
            x.new_empty(x.shape, dtype=torch.bfloat16)
            if z is not None
            else x.new_empty((0,), dtype=torch.bfloat16)
        )
        ddt_bias = (
            x.new_empty((H,), dtype=torch.float32)
            if dt_bias is not None
            else x.new_empty((0,), dtype=torch.float32)
        )
        dinit = (
            x.new_empty((B, H, P, N), dtype=torch.float32)
            if initial_states is not None
            else x.new_empty((0,), dtype=torch.float32)
        )
        return dx, ddt, dA, dB, dC, dD, dz, ddt_bias, dinit

    _register_forward_only_autograd(
        _mamba2_ssd_chunk_scan_bwd_op,
        "sleek.torch.mamba2_ssd_chunk_scan_bwd does not support higher-order (double) backward",
    )

    def _mamba2_ssd_setup_context(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
        del output
        (
            x,
            dt,
            A,
            B_ssm,
            C_ssm,
            chunk_size,
            D,
            z,
            dt_bias,
            dt_softplus,
            dt_limit_lo,
            dt_limit_hi,
            initial_states,
            target,
        ) = inputs
        ctx.save_for_backward(x, dt, A, B_ssm, C_ssm, D, z, dt_bias, initial_states)
        ctx.chunk_size = chunk_size
        ctx.dt_softplus = bool(dt_softplus)
        ctx.dt_limit_lo = dt_limit_lo
        ctx.dt_limit_hi = dt_limit_hi
        ctx.target = str(target)

    def _mamba2_ssd_backward_common(
        ctx: Any,
        dout: torch.Tensor | None,
        dfinal_states: torch.Tensor | None,
    ):
        x, dt, A, B_ssm, C_ssm, D, z, dt_bias, initial_states = ctx.saved_tensors
        needs = ctx.needs_input_grad
        if not (
            needs[0]
            or needs[1]
            or needs[2]
            or needs[3]
            or needs[4]
            or needs[6]
            or needs[7]
            or needs[8]
            or needs[12]
        ):
            return (None,) * 14
        if dout is None and dfinal_states is None:
            return (None,) * 14
        dout_c = dout.contiguous() if dout is not None else torch.zeros_like(x)
        dfin_c = dfinal_states.contiguous() if dfinal_states is not None else None
        if not _allow_meta_device():
            if dout_c.device.type == "cuda" and (int(dout_c.data_ptr()) % 4) != 0:
                dout_c = dout_c.clone()
            if dfin_c is not None and dfin_c.device.type == "cuda" and (int(dfin_c.data_ptr()) % 4) != 0:
                dfin_c = dfin_c.clone()
            if x.device.type == "cuda" and (int(x.data_ptr()) % 4) != 0:
                x = x.clone()
        dx, ddt, dA, dB, dC, dD_out, dz_out, ddt_bias_out, dinit_out = (
            torch.ops.sleek.mamba2_ssd_chunk_scan_bwd(
                dout_c,
                x,
                dt,
                A,
                B_ssm,
                C_ssm,
                ctx.chunk_size,
                D,
                z,
                dt_bias,
                ctx.dt_softplus,
                ctx.dt_limit_lo,
                ctx.dt_limit_hi,
                initial_states,
                dfin_c,
                ctx.target,
            )
        )
        grad_D: torch.Tensor | None = None
        if D is not None and needs[6]:
            grad_D = dD_out if dD_out.dtype == D.dtype else dD_out.to(D.dtype)
        grad_z: torch.Tensor | None = dz_out if (z is not None and needs[7]) else None
        grad_dt_bias: torch.Tensor | None = None
        if dt_bias is not None and needs[8]:
            grad_dt_bias = (
                ddt_bias_out if ddt_bias_out.dtype == dt_bias.dtype else ddt_bias_out.to(dt_bias.dtype)
            )
        grad_init: torch.Tensor | None = (
            dinit_out if (initial_states is not None and needs[12]) else None
        )
        return (
            dx if needs[0] else None,
            ddt if needs[1] else None,
            dA if needs[2] else None,
            dB if needs[3] else None,
            dC if needs[4] else None,
            None,  # chunk_size
            grad_D,
            grad_z,
            grad_dt_bias,
            None,  # dt_softplus
            None,  # dt_limit_lo
            None,  # dt_limit_hi
            grad_init,
            None,  # target
        )

    def _mamba2_ssd_chunk_scan_backward(ctx: Any, grad_out: torch.Tensor | None):
        return _mamba2_ssd_backward_common(ctx, grad_out, None)

    def _mamba2_ssd_chunk_scan_states_backward(
        ctx: Any,
        grad_out: torch.Tensor | None,
        grad_final_states: torch.Tensor | None,
    ):
        return _mamba2_ssd_backward_common(ctx, grad_out, grad_final_states)

    _mamba2_ssd_chunk_scan_op.register_autograd(
        _mamba2_ssd_chunk_scan_backward,
        setup_context=_mamba2_ssd_setup_context,
    )

    @torch.library.custom_op("sleek::mamba2_ssd_chunk_scan_states", mutates_args=())
    def _mamba2_ssd_chunk_scan_states_op(
        x: torch.Tensor,
        dt: torch.Tensor,
        A: torch.Tensor,
        B_ssm: torch.Tensor,
        C_ssm: torch.Tensor,
        chunk_size: int,
        D: torch.Tensor | None,
        z: torch.Tensor | None,
        dt_bias: torch.Tensor | None,
        dt_softplus: bool,
        dt_limit_lo: float,
        dt_limit_hi: float,
        initial_states: torch.Tensor | None,
        target: str,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        lo, hi = _validate_mamba2_ssd_chunk_scan(
            x,
            dt,
            A,
            B_ssm,
            C_ssm,
            chunk_size,
            D,
            z,
            dt_bias,
            dt_limit_lo,
            dt_limit_hi,
            initial_states,
            allow_meta=False,
            check_contiguous=True,
        )
        B, _T, H, P = x.shape
        N = B_ssm.shape[3]
        out = torch.empty(x.shape, dtype=torch.bfloat16, device=x.device)
        final_states = torch.empty((int(B), int(H), int(P), int(N)), dtype=torch.float32, device=x.device)
        bi_extra = batch_invariant_extra_kwargs(_core_mamba2_ssd_chunk_scan, is_batch_invariant_enabled())
        _core_mamba2_ssd_chunk_scan(
            x,
            dt,
            A,
            B_ssm,
            C_ssm,
            chunk_size=int(chunk_size),
            D=D,
            z=z,
            dt_bias=dt_bias,
            dt_softplus=bool(dt_softplus),
            dt_limit=(lo, hi),
            initial_states=initial_states,
            return_final_states=True,
            out=out,
            final_states_out=final_states,
            target=target or None,
            stream=_resolve_torch_stream(x),
            **bi_extra,
        )
        return out, final_states

    @_mamba2_ssd_chunk_scan_states_op.register_fake
    def _mamba2_ssd_chunk_scan_states_fake(
        x: torch.Tensor,
        dt: torch.Tensor,
        A: torch.Tensor,
        B_ssm: torch.Tensor,
        C_ssm: torch.Tensor,
        chunk_size: int,
        D: torch.Tensor | None,
        z: torch.Tensor | None,
        dt_bias: torch.Tensor | None,
        dt_softplus: bool,
        dt_limit_lo: float,
        dt_limit_hi: float,
        initial_states: torch.Tensor | None,
        target: str,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _validate_mamba2_ssd_chunk_scan(
            x,
            dt,
            A,
            B_ssm,
            C_ssm,
            chunk_size,
            D,
            z,
            dt_bias,
            dt_limit_lo,
            dt_limit_hi,
            initial_states,
            allow_meta=True,
            check_contiguous=True,
        )
        return (
            x.new_empty(x.shape, dtype=torch.bfloat16),
            x.new_empty((x.shape[0], x.shape[2], x.shape[3], B_ssm.shape[3]), dtype=torch.float32),
        )

    _mamba2_ssd_chunk_scan_states_op.register_autograd(
        _mamba2_ssd_chunk_scan_states_backward,
        setup_context=_mamba2_ssd_setup_context,
    )

    @torch.library.custom_op("sleek::mamba2_ssd_step", mutates_args=("state",))
    def _mamba2_ssd_step_op(
        x: torch.Tensor,
        dt: torch.Tensor,
        A: torch.Tensor,
        B_ssm: torch.Tensor,
        C_ssm: torch.Tensor,
        state: torch.Tensor,
        D: torch.Tensor | None,
        z: torch.Tensor | None,
        dt_bias: torch.Tensor | None,
        dt_softplus: bool,
        dt_limit_lo: float,
        dt_limit_hi: float,
        target: str,
    ) -> torch.Tensor:
        lo, hi = _validate_mamba2_ssd_step(
            x,
            dt,
            A,
            B_ssm,
            C_ssm,
            state,
            D,
            z,
            dt_bias,
            dt_limit_lo,
            dt_limit_hi,
            allow_meta=False,
            check_contiguous=True,
        )
        out = torch.empty(x.shape, dtype=torch.bfloat16, device=x.device)
        _core_mamba2_ssd_step(
            x,
            dt,
            A,
            B_ssm,
            C_ssm,
            state,
            D=D,
            z=z,
            dt_bias=dt_bias,
            dt_softplus=bool(dt_softplus),
            dt_limit=(lo, hi),
            out=out,
            target=target or None,
            stream=_resolve_torch_stream(x),
        )
        return out

    @_mamba2_ssd_step_op.register_fake
    def _mamba2_ssd_step_fake(
        x: torch.Tensor,
        dt: torch.Tensor,
        A: torch.Tensor,
        B_ssm: torch.Tensor,
        C_ssm: torch.Tensor,
        state: torch.Tensor,
        D: torch.Tensor | None,
        z: torch.Tensor | None,
        dt_bias: torch.Tensor | None,
        dt_softplus: bool,
        dt_limit_lo: float,
        dt_limit_hi: float,
        target: str,
    ) -> torch.Tensor:
        _validate_mamba2_ssd_step(
            x,
            dt,
            A,
            B_ssm,
            C_ssm,
            state,
            D,
            z,
            dt_bias,
            dt_limit_lo,
            dt_limit_hi,
            allow_meta=True,
            check_contiguous=True,
        )
        return x.new_empty(x.shape, dtype=torch.bfloat16)

    # Non-functional (mutates_args=("state",)) custom_ops cannot use register_autograd in PyTorch;
    # register an explicit Autograd dispatch kernel that fails loudly before mutating state.
    @torch.library.impl("sleek::mamba2_ssd_step", "Autograd")
    def _mamba2_ssd_step_autograd(
        x: torch.Tensor,
        dt: torch.Tensor,
        A: torch.Tensor,
        B_ssm: torch.Tensor,
        C_ssm: torch.Tensor,
        state: torch.Tensor,
        D: torch.Tensor | None,
        z: torch.Tensor | None,
        dt_bias: torch.Tensor | None,
        dt_softplus: bool,
        dt_limit_lo: float,
        dt_limit_hi: float,
        target: str,
    ) -> torch.Tensor:
        if torch.is_grad_enabled() and _any_requires_grad(x, dt, A, B_ssm, C_ssm, state, D, z, dt_bias):
            raise RuntimeError(_MAMBA2_STEP_AUTOGRAD_ERR)
        with torch._C._AutoDispatchBelowAutograd():
            return torch.ops.sleek.mamba2_ssd_step(
                x,
                dt,
                A,
                B_ssm,
                C_ssm,
                state,
                D,
                z,
                dt_bias,
                dt_softplus,
                dt_limit_lo,
                dt_limit_hi,
                target,
            )


def mamba2_ssd_chunk_scan(
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B_ssm: torch.Tensor,
    C_ssm: torch.Tensor,
    *,
    chunk_size: int = 64,
    D: torch.Tensor | None = None,
    z: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    dt_softplus: bool = False,
    dt_limit: tuple[float, float] = (0.0, float("inf")),
    initial_states: torch.Tensor | None = None,
    return_final_states: bool = False,
    workspace: SSDWorkspace | None = None,
    batch_invariant: bool | None = None,
    target: str | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Differentiable Blackwell zero-spill Tensor-Core Mamba-2 SSD chunked scan (``loss.backward()``, ``torch.compile(fullgraph=True)``, & ``CUDAGraph`` safe).

    Arguments:
      - ``x``: ``[B, T, H, P]`` (``bfloat16``) input sequence.
      - ``dt``: ``[B, T, H]`` (``float32`` or ``bfloat16``) discretization step sizes.
      - ``A``: ``[H]`` (``float32``) diagonal state transition parameters.
      - ``B_ssm``: ``[B, T, G, N]`` (``bfloat16``) input projections (``H % G == 0``).
      - ``C_ssm``: ``[B, T, G, N]`` (``bfloat16``) output projections.
      - ``chunk_size``: SSD chunk length (``32`` or ``64``).
      - ``D``: optional ``[H]`` (``float32`` or ``bfloat16``) residual skip connection.
      - ``z``: optional ``[B, T, H, P]`` (``bfloat16``) SiLU output gate.
      - ``dt_bias``: optional ``[H]`` (``float32`` or ``bfloat16``) bias added before softplus/clamp.
      - ``dt_softplus``: apply numerically stable ``softplus`` to ``dt`` (after ``dt_bias``).
      - ``dt_limit``: ``(lo, hi)`` clamping bounds applied when ``dt_limit != (0.0, inf)``.
      - ``initial_states``: optional ``[B, H, P, N]`` (``float32``) entering recurrent state.
      - ``return_final_states``: when ``True``, returns ``(out, final_states)``.
      - ``workspace``: optional pre-allocated ``SSDWorkspace`` (``torch.Tensor``- or ``sleek.Tensor``-backed)
        reused for zero-allocation scratch in eager and ``CUDAGraph`` inference; ignored under
        ``torch.compile`` (where functional custom ops allocate scratch per call) and when autograd
        is active on any input (routing through the differentiable ``custom_op`` so gradients always flow).
    """
    fn = "sleek.torch.mamba2_ssd_chunk_scan"
    lo, hi = _unpack_dt_limit(dt_limit, fn)
    allow_meta = _allow_meta_device()
    _validate_mamba2_ssd_chunk_scan(
        x,
        dt,
        A,
        B_ssm,
        C_ssm,
        chunk_size,
        D,
        z,
        dt_bias,
        lo,
        hi,
        initial_states,
        allow_meta=allow_meta,
        check_contiguous=False,
    )
    ws_bufs: tuple[Any, Any, Any, Any] | None = None
    if workspace is not None:
        ws_bufs = _validate_ssd_workspace(
            workspace,
            x,
            B_ssm,
            chunk_size,
            allow_meta=allow_meta,
            fn_name=fn,
            grad_err=_MAMBA2_WS_AUTOGRAD_ERR,
        )

    if ws_bufs is not None and not allow_meta:
        _check_no_byte_overlap(
            (
                ("workspace.dt_eff", ws_bufs[0]),
                ("workspace.dA_cumsum", ws_bufs[1]),
                ("workspace.chunk_states", ws_bufs[2]),
                ("workspace.cb", ws_bufs[3]),
            ),
            (
                ("x", x),
                ("dt", dt),
                ("A", A),
                ("B_ssm", B_ssm),
                ("C_ssm", C_ssm),
                ("D", D),
                ("z", z),
                ("dt_bias", dt_bias),
                ("initial_states", initial_states),
            ),
            fn,
        )

    xc = x.contiguous()
    dtc = dt.contiguous()
    Ac = A.contiguous()
    Bc = B_ssm.contiguous()
    Cc = C_ssm.contiguous()
    Dc = D.contiguous() if D is not None else None
    zc = z.contiguous() if z is not None else None
    dtbc = dt_bias.contiguous() if dt_bias is not None else None
    initc = initial_states.contiguous() if initial_states is not None else None
    tgt = str(target or "")

    if ws_bufs is not None and not allow_meta:
        _check_no_byte_overlap(
            (
                ("workspace.dt_eff", ws_bufs[0]),
                ("workspace.dA_cumsum", ws_bufs[1]),
                ("workspace.chunk_states", ws_bufs[2]),
                ("workspace.cb", ws_bufs[3]),
            ),
            (
                ("x", xc),
                ("dt", dtc),
                ("A", Ac),
                ("B_ssm", Bc),
                ("C_ssm", Cc),
                ("D", Dc),
                ("z", zc),
                ("dt_bias", dtbc),
                ("initial_states", initc),
            ),
            fn,
        )

    # Reuse caller-supplied SSDWorkspace directly in eager & CUDAGraph inference (zero scratch allocs).
    # Under torch.compile / FakeTensorMode or active autograd, route through the functional custom_op
    # so Dynamo traces cleanly with 0 graph breaks and differentiable autograd hooks attach reliably.
    eff_bi = resolve_batch_invariant(batch_invariant, fn_name=fn)
    if (
        ws_bufs is not None
        and not allow_meta
        and not (
            torch.is_grad_enabled()
            and _any_requires_grad(xc, dtc, Ac, Bc, Cc, Dc, zc, dtbc, initc)
        )
    ):
        from ...ssm import mamba2_ssd_chunk_scan as _core_mamba2_ssd_chunk_scan

        B_dim, T_dim, H_dim, P_dim = (int(v) for v in xc.shape)
        G_dim, N_dim = int(Bc.shape[2]), int(Bc.shape[3])
        ws_eff = (
            workspace
            if (
                workspace is not None
                and ws_bufs[0] is workspace.dt_eff
                and ws_bufs[1] is workspace.dA_cumsum
                and ws_bufs[2] is workspace.chunk_states
                and ws_bufs[3] is workspace.cb
            )
            else SSDWorkspace(
                batch_size=B_dim,
                seq_len=T_dim,
                nheads=H_dim,
                ngroups=G_dim,
                headdim=P_dim,
                dstate=N_dim,
                chunk_size=int(chunk_size),
                dt_eff=ws_bufs[0],
                dA_cumsum=ws_bufs[1],
                chunk_states=ws_bufs[2],
                cb=ws_bufs[3],
            )
        )
        out = torch.empty(xc.shape, dtype=torch.bfloat16, device=xc.device)
        fin = (
            torch.empty((B_dim, H_dim, P_dim, N_dim), dtype=torch.float32, device=xc.device)
            if return_final_states
            else None
        )
        bi_extra = batch_invariant_extra_kwargs(_core_mamba2_ssd_chunk_scan, eff_bi)
        _core_mamba2_ssd_chunk_scan(
            xc,
            dtc,
            Ac,
            Bc,
            Cc,
            chunk_size=int(chunk_size),
            D=Dc,
            z=zc,
            dt_bias=dtbc,
            dt_softplus=bool(dt_softplus),
            dt_limit=(lo, hi),
            initial_states=initc,
            return_final_states=bool(return_final_states),
            out=out,
            final_states_out=fin,
            workspace=ws_eff,
            target=tgt or None,
            stream=_resolve_torch_stream(xc),
            **bi_extra,
        )
        return (out, fin) if return_final_states else out

    _ensure_primitive_custom_ops()
    args = (
        xc,
        dtc,
        Ac,
        Bc,
        Cc,
        chunk_size,
        Dc,
        zc,
        dtbc,
        bool(dt_softplus),
        lo,
        hi,
        initc,
        tgt,
    )
    if batch_invariant is not None and eff_bi != is_batch_invariant_enabled():
        with enable_batch_invariance(eff_bi):
            if return_final_states:
                return torch.ops.sleek.mamba2_ssd_chunk_scan_states(*args)
            return torch.ops.sleek.mamba2_ssd_chunk_scan(*args)
    if return_final_states:
        return torch.ops.sleek.mamba2_ssd_chunk_scan_states(*args)
    return torch.ops.sleek.mamba2_ssd_chunk_scan(*args)


def mamba2_ssd_chunk_scan_bwd(
    dout: torch.Tensor,
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B_ssm: torch.Tensor,
    C_ssm: torch.Tensor,
    *,
    chunk_size: int = 64,
    D: torch.Tensor | None = None,
    z: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    dt_softplus: bool = False,
    dt_limit: tuple[float, float] = (0.0, float("inf")),
    initial_states: torch.Tensor | None = None,
    dfinal_states: torch.Tensor | None = None,
    workspace: SSDWorkspace | None = None,
    bwd_workspace: SSDBwdWorkspace | None = None,
    target: str | None = None,
) -> dict[str, torch.Tensor | None]:
    """Blackwell zero-spill Tensor-Core analytic backward for ``mamba2_ssd_chunk_scan``.

    Returns a dict of exact PyTorch gradients: ``"dx"``, ``"ddt"``, ``"dA"``, ``"dB"``, ``"dC"``,
    and optional ``"dD"`` (``float32``), ``"dz"`` (``bfloat16``), ``"ddt_bias"`` (``float32``),
    ``"dinitial_states"`` (``float32``). Safe for ``torch.compile(fullgraph=True)`` and
    ``torch.cuda.CUDAGraph`` capture/replay.
    """
    fn = "sleek.torch.mamba2_ssd_chunk_scan_bwd"
    lo, hi = _unpack_dt_limit(dt_limit, fn)
    allow_meta = _allow_meta_device()
    _validate_mamba2_ssd_chunk_scan_bwd(
        dout,
        x,
        dt,
        A,
        B_ssm,
        C_ssm,
        chunk_size,
        D,
        z,
        dt_bias,
        lo,
        hi,
        initial_states,
        dfinal_states,
        allow_meta=allow_meta,
        check_contiguous=False,
    )
    ws_bufs: tuple[Any, Any, Any, Any] | None = None
    if workspace is not None:
        ws_bufs = _validate_ssd_workspace(
            workspace,
            x,
            B_ssm,
            chunk_size,
            allow_meta=allow_meta,
            fn_name=fn,
            grad_err=_MAMBA2_BWD_WS_AUTOGRAD_ERR,
        )
    bws_bufs: list[tuple[str, Any]] | None = None
    if bwd_workspace is not None:
        bws_bufs = _validate_ssd_bwd_workspace(
            bwd_workspace,
            x,
            dt,
            B_ssm,
            chunk_size,
            has_D=(D is not None),
            has_z=(z is not None),
            has_initial_states=(initial_states is not None),
            allow_meta=allow_meta,
        )

    written_ws: list[tuple[str, Any]] = []
    if (ws_bufs is not None or bws_bufs is not None) and not allow_meta:
        if ws_bufs is not None:
            written_ws.extend(
                [
                    ("workspace.dt_eff", ws_bufs[0]),
                    ("workspace.dA_cumsum", ws_bufs[1]),
                    ("workspace.chunk_states", ws_bufs[2]),
                    ("workspace.cb", ws_bufs[3]),
                ]
            )
        if bws_bufs is not None:
            written_ws.extend(bws_bufs)
        for i in range(len(written_ws)):
            wn1, wb1 = written_ws[i]
            s1, e1 = _tensor_storage_byte_range(wb1)
            if s1 == e1:
                continue
            for j in range(i + 1, len(written_ws)):
                wn2, wb2 = written_ws[j]
                s2, e2 = _tensor_storage_byte_range(wb2)
                if s2 == e2:
                    continue
                if s1 < e2 and s2 < e1:
                    raise ValueError(f"{fn}: {wn1} and {wn2} must not alias or overlap in memory")
        _check_no_byte_overlap(
            tuple(written_ws),
            (
                ("dout", dout),
                ("x", x),
                ("dt", dt),
                ("A", A),
                ("B_ssm", B_ssm),
                ("C_ssm", C_ssm),
                ("D", D),
                ("z", z),
                ("dt_bias", dt_bias),
                ("initial_states", initial_states),
                ("dfinal_states", dfinal_states),
            ),
            fn,
        )

    doutc = dout.contiguous()
    xc = x.contiguous()
    dtc = dt.contiguous()
    Ac = A.contiguous()
    Bc = B_ssm.contiguous()
    Cc = C_ssm.contiguous()
    Dc = D.contiguous() if D is not None else None
    zc = z.contiguous() if z is not None else None
    dtbc = dt_bias.contiguous() if dt_bias is not None else None
    initc = initial_states.contiguous() if initial_states is not None else None
    dfinc = dfinal_states.contiguous() if dfinal_states is not None else None
    tgt = str(target or "")

    if not allow_meta and not torch.compiler.is_compiling():
        for nm, buf in (("dout", doutc), ("x", xc), ("B_ssm", Bc), ("C_ssm", Cc)):
            if (int(buf.data_ptr()) % 4) != 0:
                raise ValueError(f"{fn}: {nm} pointer must be 4-byte aligned")
        if zc is not None and (int(zc.data_ptr()) % 4) != 0:
            raise ValueError(f"{fn}: z pointer must be 4-byte aligned")

    if written_ws:
        _check_no_byte_overlap(
            tuple(written_ws),
            (
                ("dout", doutc),
                ("x", xc),
                ("dt", dtc),
                ("A", Ac),
                ("B_ssm", Bc),
                ("C_ssm", Cc),
                ("D", Dc),
                ("z", zc),
                ("dt_bias", dtbc),
                ("initial_states", initc),
                ("dfinal_states", dfinc),
            ),
            fn,
        )

    if (
        (ws_bufs is not None or bws_bufs is not None)
        and not allow_meta
        and not (
            torch.is_grad_enabled()
            and _any_requires_grad(doutc, xc, dtc, Ac, Bc, Cc, Dc, zc, dtbc, initc, dfinc)
        )
    ):
        from ...ssm import mamba2_ssd_chunk_scan_bwd as _core_mamba2_ssd_chunk_scan_bwd

        B_dim, T_dim, H_dim, P_dim = (int(v) for v in xc.shape)
        G_dim, N_dim = int(Bc.shape[2]), int(Bc.shape[3])
        ws_eff = (
            workspace
            if (
                workspace is not None
                and ws_bufs is not None
                and ws_bufs[0] is workspace.dt_eff
                and ws_bufs[1] is workspace.dA_cumsum
                and ws_bufs[2] is workspace.chunk_states
                and ws_bufs[3] is workspace.cb
            )
            else (
                SSDWorkspace(
                    batch_size=B_dim,
                    seq_len=T_dim,
                    nheads=H_dim,
                    ngroups=G_dim,
                    headdim=P_dim,
                    dstate=N_dim,
                    chunk_size=int(chunk_size),
                    dt_eff=ws_bufs[0],
                    dA_cumsum=ws_bufs[1],
                    chunk_states=ws_bufs[2],
                    cb=ws_bufs[3],
                )
                if ws_bufs is not None
                else None
            )
        )
        raw_res = _core_mamba2_ssd_chunk_scan_bwd(
            doutc,
            xc,
            dtc,
            Ac,
            Bc,
            Cc,
            chunk_size=int(chunk_size),
            D=Dc,
            z=zc,
            dt_bias=dtbc,
            dt_softplus=bool(dt_softplus),
            dt_limit=(lo, hi),
            initial_states=initc,
            dfinal_states=dfinc,
            workspace=ws_eff,
            bwd_workspace=bwd_workspace,
            target=tgt or None,
            stream=_resolve_torch_stream(xc),
        )
        return {
            k: (
                v
                if (v is None or isinstance(v, torch.Tensor))
                else (
                    torch.from_dlpack(_NoSyncDLPackProxy(v))
                    if _is_sleek_tensor(v)
                    else _as_torch_tensor(v)
                )
            )
            for k, v in raw_res.items()
        }

    _ensure_primitive_custom_ops()
    dx, ddt, dA, dB, dC, dD_out, dz_out, ddt_bias_out, dinit_out = (
        torch.ops.sleek.mamba2_ssd_chunk_scan_bwd(
            doutc,
            xc,
            dtc,
            Ac,
            Bc,
            Cc,
            chunk_size,
            Dc,
            zc,
            dtbc,
            bool(dt_softplus),
            lo,
            hi,
            initc,
            dfinc,
            tgt,
        )
    )
    return {
        "dx": dx,
        "ddt": ddt,
        "dA": dA,
        "dB": dB,
        "dC": dC,
        "dD": dD_out if Dc is not None else None,
        "dz": dz_out if zc is not None else None,
        "ddt_bias": ddt_bias_out if dtbc is not None else None,
        "dinitial_states": dinit_out if initc is not None else None,
    }


def mamba2_ssd_step(
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B_ssm: torch.Tensor,
    C_ssm: torch.Tensor,
    state: torch.Tensor,
    *,
    D: torch.Tensor | None = None,
    z: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    dt_softplus: bool = False,
    dt_limit: tuple[float, float] = (0.0, float("inf")),
    target: str | None = None,
) -> torch.Tensor:
    """Single-token fused Mamba-2 SSD recurrent decode updating ``state`` IN-PLACE (``torch.compile`` & ``CUDAGraph`` safe).

    Forward/inference-only in-place primitive (does not support autograd; wrap in ``torch.no_grad()`` or
    a custom ``torch.autograd.Function`` when operating on tensors with ``requires_grad=True``).
    """
    fn = "sleek.torch.mamba2_ssd_step"
    if torch.is_grad_enabled() and _any_requires_grad(x, dt, A, B_ssm, C_ssm, state, D, z, dt_bias):
        raise RuntimeError(_MAMBA2_STEP_AUTOGRAD_ERR)
    lo, hi = _unpack_dt_limit(dt_limit, fn)
    allow_meta = _allow_meta_device()
    _validate_mamba2_ssd_step(
        x,
        dt,
        A,
        B_ssm,
        C_ssm,
        state,
        D,
        z,
        dt_bias,
        lo,
        hi,
        allow_meta=allow_meta,
        check_contiguous=False,
    )
    xc = x.contiguous()
    dtc = dt.contiguous()
    Ac = A.contiguous()
    Bc = B_ssm.contiguous()
    Cc = C_ssm.contiguous()
    Dc = D.contiguous() if D is not None else None
    zc = z.contiguous() if z is not None else None
    dtbc = dt_bias.contiguous() if dt_bias is not None else None
    if not allow_meta:
        _check_no_byte_overlap(
            (("state", state),),
            (
                ("x", xc),
                ("dt", dtc),
                ("A", Ac),
                ("B_ssm", Bc),
                ("C_ssm", Cc),
                ("D", Dc),
                ("z", zc),
                ("dt_bias", dtbc),
            ),
            fn,
        )
    _ensure_primitive_custom_ops()
    return torch.ops.sleek.mamba2_ssd_step(
        xc,
        dtc,
        Ac,
        Bc,
        Cc,
        state,
        Dc,
        zc,
        dtbc,
        bool(dt_softplus),
        lo,
        hi,
        str(target or ""),
    )
