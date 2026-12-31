# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Clean-room Blackwell Fused Chunked Linear Cross-Entropy & Log-Probs kernels & CPU reference.

Eliminates materializing full ``[M, V]`` logits and ``[M, V]`` ``d_logits`` during LLM training:
  - Streams token chunks ``B_c`` through ONE static ``[B_c, V]`` BF16/FP16 scratch slice,
  - Single-pass CTA-per-row online LSE forward (``chunk_xent_fwd``) supporting ``ignore_index``,
    ``label_smoothing``, PaLM/Chameleon ``z_loss``, Gemma/Grok ``softcap``, and ``valid_vocab``,
  - Device-resident mean reducer (``xent_reduce_mean``) computing ``(loss, inv_valid)`` without
    host syncs (100% ``CUDAGraph``-safe even when valid-token counts vary per batch),
  - Single-pass in-place backward (``chunk_xent_bwd_inplace``) overwriting the same ``[B_c, V]``
    scratch buffer with ``d_logits_c``, paired with Sleek BF16/FP16 GEMM ``d_hidden_c`` and
    in-place accumulating ``d_weight += d_logits_c^T @ h_c`` (zero extra ``[V, D]`` scratch),
  - Online LSE + Shannon entropy chunked ``linear_logprobs`` forward & in-place backward.

All 5 GPU kernels are authored as unified CuTe DSL factories in
``sleek.autograd._cute_linear_xent`` and compiled/loaded via Layer-2
``sleek._aot.compile_cute_factory_aot`` + ``sleek._aot.load_aot_cobject`` with zero-allocation
thread-local C-ABI launching and zero top-level ``cutlass`` or ``torch`` imports.
"""
from __future__ import annotations

import contextlib
import ctypes
import math
import re
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .._aot import AotArtifact, compile_cute_factory_aot, dsl_ptx_for, load_aot_cobject
from ..ptx import (
    compile_ptx_to_cubin,
    resolve_stream,
    resolve_target,
    supports_pdl,
    supports_v8_256b,
)
from ._kernels._common import cached_cubin

_DEFAULT_SCRATCH_BYTES = 64 << 20  # 64 MiB target scratch for [B_c, V] BF16 (e.g. B_c=256 at V=128K)

_CUTE_MOD_NAME = "sleek.autograd._cute_linear_xent"
_CUTE_MOD_FILE = Path(__file__).resolve().with_name("_cute_linear_xent.py")
_ENTRY_RE = re.compile(r"(?m)^[^\n]*\.entry\s+([A-Za-z0-9_.$]+)\s*\(")

_PARAM_CTYPE: dict[str, type] = {
    "int64_t": ctypes.c_int64,
    "uint64_t": ctypes.c_uint64,
    "int32_t": ctypes.c_int32,
    "uint32_t": ctypes.c_uint32,
    "float": ctypes.c_float,
    "double": ctypes.c_double,
    "cudaStream_t": ctypes.c_void_p,
}


def _extract_ptx_entry_name(ptx: str, fallback: str) -> str:
    m = _ENTRY_RE.search(ptx)
    return m.group(1) if m is not None else fallback


def _parse_param_kinds(params: list[str]) -> tuple[tuple[str, type], ...]:
    out: list[tuple[str, type]] = []
    for raw in params:
        tokens = raw.strip().split()
        if not tokens:
            continue
        c_ty = " ".join(tokens[:-1]) if len(tokens) > 1 else tokens[0]
        ct = _PARAM_CTYPE.get(c_ty)
        if ct is None:
            raise RuntimeError(f"Unsupported Layer-2 CuTe AOT C parameter type: {raw!r}")
        out.append((c_ty, ct))
    return tuple(out)


def _unwrap_stream_handle(s: Any) -> int | None:
    if s is None:
        return None
    if isinstance(s, int) and not isinstance(s, bool):
        return int(s)
    cs = getattr(s, "cuda_stream", None)
    if cs is not None:
        return int(cs)
    h = getattr(s, "handle", None)
    if h is not None:
        return int(h)
    return int(s)


def _current_stream_or_zero(ref: Any = None, stream: Any = None) -> int:
    raw_s = resolve_stream(ref=ref, stream=stream)
    h = _unwrap_stream_handle(raw_s)
    if h is not None:
        return h
    from .. import _native

    return int(_native.current_stream_handle())


def _gemm_stream_ctx(eff_stream: Any):
    if eff_stream is None:
        return contextlib.nullcontext()
    from .. import cuda

    if isinstance(eff_stream, cuda.Stream):
        return cuda.stream(eff_stream)
    return contextlib.nullcontext()


def _data_ptr(t: Any) -> int:
    if t is None:
        return 0
    if isinstance(t, int) and not isinstance(t, bool):
        return int(t)
    dp = getattr(t, "data_ptr", None)
    if callable(dp):
        return int(dp())
    if isinstance(t, tuple) and len(t) == 2:
        return int(t[1])
    raise TypeError(f"Expected tensor with data_ptr() or int pointer, got {type(t).__name__}")


class _LinearXentAotKernel:
    """Zero-allocation TLS C-ABI launcher for a Layer-2 CuTe-AOT linear-xent/logprobs kernel."""

    __slots__ = (
        "artifact",
        "name",
        "target",
        "pdl",
        "max_regs",
        "_cobj",
        "_entry",
        "_param_specs",
        "_n_user_args",
        "_n_total_args",
        "_tls",
        "_rows_arg_idx",
        "_capture",
        "_pdl_safe",
        "_pdl_reason",
    )

    def __init__(
        self,
        artifact: AotArtifact,
        cobj: Any,
        *,
        pdl: bool = True,
        max_regs: int | None = None,
        rows_arg_idx: int | None = None,
    ) -> None:
        from .. import _capture

        self.artifact = artifact
        self.name = artifact.name
        self.target = artifact.target
        self.pdl = bool(pdl)
        self.max_regs = max_regs
        self._cobj = cobj
        self._entry = cobj.entry
        specs = _parse_param_kinds(list(cobj.params))
        if not specs or specs[-1][0] != "cudaStream_t":
            raise RuntimeError(f"Expected trailing cudaStream_t param in {artifact.name}, got {cobj.params!r}")
        self._param_specs = specs
        self._n_user_args = len(specs) - 1
        self._n_total_args = len(specs) + 1
        self._tls = threading.local()
        self._rows_arg_idx = rows_arg_idx
        self._capture = _capture
        self._pdl_safe, self._pdl_reason = _capture.pdl_verdict_for_cobject(cobj, artifact)

    def _get_tls_slot(self):
        slot = getattr(self._tls, "slot", None)
        if slot is not None:
            return slot
        holders = tuple(ct() for _, ct in self._param_specs)
        ret = ctypes.c_int32(0)
        n_total = self._n_total_args
        arr = (ctypes.c_void_p * n_total)()
        for i, h in enumerate(holders):
            arr[i] = ctypes.addressof(h)
        arr[n_total - 1] = ctypes.addressof(ret)
        addr = ctypes.addressof(arr)
        slot = (holders, ret, arr, addr)
        self._tls.slot = slot
        return slot

    def call(
        self,
        *args: Any,
        stream: Any = None,
        ref: Any = None,
        keep_tensors: tuple[Any, ...] = (),
    ) -> None:
        """Invoke the compiled AOT wrapper directly with zero heap allocations."""
        if len(args) != self._n_user_args:
            raise TypeError(
                f"{self.name}: expected {self._n_user_args} arguments before stream, got {len(args)}"
            )
        if self._rows_arg_idx is not None and int(args[self._rows_arg_idx]) <= 0:
            return
        if self._capture.depth > 0:
            self._capture.keep(self._cobj)
            if keep_tensors:
                for t in keep_tensors:
                    if t is not None:
                        self._capture.keep(t)
            elif ref is not None:
                self._capture.keep(ref)
        holders, ret, _arr, addr = self._get_tls_slot()
        for i, val in enumerate(args):
            holders[i].value = val
        if isinstance(stream, int) and not isinstance(stream, bool):
            stream_h = stream
        else:
            stream_h = _current_stream_or_zero(ref=ref, stream=stream)
        holders[self._n_user_args].value = stream_h
        ret.value = 0
        self._entry(addr, self._n_total_args)
        if ret.value:
            raise RuntimeError(f"CuTe AOT kernel {self.name} launch failed with error {ret.value}")
        if self._capture.depth > 0:
            self._capture.record_kernel_launch(
                self.name,
                pdl_safe=getattr(self, "_pdl_safe", False),
                reason=getattr(self, "_pdl_reason", "no pdl_lint metadata"),
                stream_handle=stream_h,
            )

    def launch(
        self,
        grid: tuple[int, ...],
        block: tuple[int, ...],
        args: list[Any],
        *,
        stream: Any = None,
        pdl: bool = False,
        **kwargs: Any,
    ) -> None:
        """Compatibility ``.launch(grid, block, args, stream=..., pdl=...)`` shim."""
        del grid, block, pdl, kwargs
        vals: list[Any] = []
        ref_t: Any = None
        capturing = self._capture.depth > 0
        kept: list[Any] = []
        for a in args:
            if isinstance(a, tuple) and len(a) == 2:
                vals.append(a[1])
            elif hasattr(a, "data_ptr") and callable(a.data_ptr):
                if ref_t is None:
                    ref_t = a
                if capturing:
                    kept.append(a)
                vals.append(int(a.data_ptr()))
            else:
                vals.append(a)
        self.call(*vals, stream=stream, ref=ref_t, keep_tensors=tuple(kept) if capturing else ())


def _validate_target_and_logits(dt_targets: str, dt_logits: str, kernel_name: str) -> None:
    if dt_targets not in ("int32", "int64"):
        raise TypeError(f"{kernel_name} targets must be int32 or int64, got {dt_targets!r}")
    if dt_logits not in ("bfloat16", "float16"):
        raise ValueError(f"{kernel_name} expects dt_logits in ('bfloat16', 'float16'), got {dt_logits!r}")


def _bwd_max_regs(target: str) -> int:
    return 64 if "107" in str(target) else 48


def _compile_lx_artifact(
    qualname: str,
    *,
    factory_kwargs: dict[str, Any],
    target: str,
    name: str,
    max_regs: int | None = None,
    allow_spill: bool = False,
) -> AotArtifact:
    return compile_cute_factory_aot(
        _CUTE_MOD_NAME,
        qualname,
        factory_kwargs=factory_kwargs,
        target=str(target),
        max_regs=max_regs,
        name=name,
        allow_spill=bool(allow_spill),
        mod_file=_CUTE_MOD_FILE,
        frontend_next=True,
    )


def _generate_lx_ptx(
    qualname: str,
    *,
    factory_kwargs: dict[str, Any],
    target: str,
    name: str,
    max_regs: int | None = None,
    allow_spill: bool = False,
) -> tuple[str, str]:
    art = _compile_lx_artifact(
        qualname,
        factory_kwargs=factory_kwargs,
        target=target,
        name=name,
        max_regs=max_regs,
        allow_spill=allow_spill,
    )
    ptx = dsl_ptx_for(art)
    kname = _extract_ptx_entry_name(ptx, name)
    return kname, ptx


def _compile_lx_cubin(
    qualname: str,
    *,
    factory_kwargs: dict[str, Any],
    target: str,
    name: str,
    max_regs: int | None = None,
    allow_spill: bool = False,
) -> tuple[str, bytes, dict[str, int], str]:
    from sleek_ptx.sass_stats import extract_device_elfs

    art = _compile_lx_artifact(
        qualname,
        factory_kwargs=factory_kwargs,
        target=target,
        name=name,
        max_regs=max_regs,
        allow_spill=allow_spill,
    )
    ptx = dsl_ptx_for(art)
    kname = _extract_ptx_entry_name(ptx, name)
    elfs = extract_device_elfs(art.so_path)
    if elfs and art.regs is not None and art.stack_bytes is not None:
        stack_b = int(art.stack_bytes)
        if not allow_spill and stack_b > 0:
            raise RuntimeError(
                f"CuTe AOT kernel {kname} on {target} spilled {stack_b} B of local stack (allow_spill=False)"
            )
        stats: dict[str, int] = {
            "regs": int(art.regs),
            "stack_bytes": stack_b,
            "spill_loads": 0 if stack_b == 0 else int((art.insn_counts or {}).get("LDL", 0)),
            "spill_stores": 0 if stack_b == 0 else int((art.insn_counts or {}).get("STL", 0)),
            "cmem_bytes": 0,
            "smem_bytes": 0,
        }
        return kname, elfs[0], stats, ptx

    extra = (f"--maxrregcount={int(max_regs)}",) if max_regs is not None else ()
    cubin, stats = compile_ptx_to_cubin(
        ptx,
        str(target),
        allow_spill=allow_spill,
        extra_flags=extra,
    )
    return kname, cubin, stats, ptx


def _load_lx_kernel(
    qualname: str,
    *,
    factory_kwargs: dict[str, Any],
    target: str,
    name: str,
    pdl: bool = True,
    max_regs: int | None = None,
    allow_spill: bool = False,
    rows_arg_idx: int | None = None,
) -> _LinearXentAotKernel:
    from .. import _capture
    from .._errors import CaptureError

    if _capture.depth > 0:
        raise CaptureError(
            f"CuTe AOT kernel {name!r} was not warmed before CUDA Graph capture; "
            "warm up outside sleek.cuda.graph() first."
        )
    art = _compile_lx_artifact(
        qualname,
        factory_kwargs=factory_kwargs,
        target=target,
        name=name,
        max_regs=max_regs,
        allow_spill=allow_spill,
    )
    cobj = load_aot_cobject(art)
    return _LinearXentAotKernel(
        art,
        cobj,
        pdl=pdl,
        max_regs=max_regs,
        rows_arg_idx=rows_arg_idx,
    )


# ---------------------------------------------------------------------------
# Chunking & Pure-NumPy Exact FP64 References
# ---------------------------------------------------------------------------


def choose_chunk_size(m: int, v: int, chunk_size: int | str = "auto") -> int:
    """Choose chunk size ``B_c`` keeping ``[B_c, V]`` BF16 scratch bounded and GEMM-aligned."""
    m_i = int(m)
    v_i = int(v)
    if m_i <= 0 or v_i <= 0:
        raise ValueError(f"linear_cross_entropy requires M > 0 and V > 0, got M={m_i}, V={v_i}")
    if isinstance(chunk_size, str):
        if chunk_size != "auto":
            raise ValueError(f"chunk_size must be a positive int or 'auto', got {chunk_size!r}")
        raw = max(1, _DEFAULT_SCRATCH_BYTES // max(1, v_i * 2))
        if raw >= m_i:
            return m_i
        # Prefer multiples of 64 (or 32/16 for huge vocab) for Tensor Core efficiency
        for align in (128, 64, 32, 16):
            if raw >= align:
                cand = (raw // align) * align
                return min(m_i, max(align, cand))
        return min(m_i, max(1, raw))
    bc = int(chunk_size)
    if bc <= 0:
        raise ValueError(f"chunk_size must be > 0, got {bc}")
    return min(m_i, bc)


def linear_cross_entropy_fwd_numpy(
    hidden: np.ndarray,
    weight: np.ndarray,
    targets: np.ndarray,
    *,
    ignore_index: int = -100,
    label_smoothing: float = 0.0,
    z_loss: float = 0.0,
    softcap: float = 0.0,
    valid_vocab: int | None = None,
) -> tuple[float, np.ndarray, np.ndarray, float]:
    """Exact FP64 NumPy forward returning ``(mean_loss, lse, valid_mask, inv_valid)``."""
    h = np.asarray(hidden, dtype=np.float64)
    w = np.asarray(weight, dtype=np.float64)
    tg = np.asarray(targets, dtype=np.int64).reshape(-1)
    m = h.shape[0]
    v = w.shape[0]
    vv = v if valid_vocab is None else int(valid_vocab)
    if vv <= 0 or vv > v:
        raise ValueError(f"linear_cross_entropy: valid_vocab ({vv}) must be in [1, {v}]")
    w_eff = w if vv == v else w[:vv]
    raw = h @ w_eff.T
    if softcap > 0.0:
        z = float(softcap) * np.tanh(raw / float(softcap))
    else:
        z = raw
    mx = np.max(z, axis=-1, keepdims=True)
    lse = (mx[:, 0] + np.log(np.sum(np.exp(z - mx), axis=-1))).astype(np.float64)
    valid = (tg != int(ignore_index)) & (tg >= 0) & (tg < vv)
    safe_tg = np.where(valid, tg, 0)
    z_tgt = z[np.arange(m), safe_tg]
    eps_ls = float(label_smoothing)
    if eps_ls > 0.0:
        mean_z = np.mean(z, axis=-1)
        nll = (1.0 - eps_ls) * (lse - z_tgt) + eps_ls * (lse - mean_z)
    else:
        nll = lse - z_tgt
    if z_loss > 0.0:
        nll = nll + float(z_loss) * (lse * lse)
    row_loss = np.where(valid, nll, 0.0)
    n_valid = float(np.sum(valid))
    inv_valid = (1.0 / n_valid) if n_valid > 0.0 else 0.0
    mean_loss = float(np.sum(row_loss) * inv_valid)
    return mean_loss, lse, valid, inv_valid


def linear_cross_entropy_bwd_numpy(
    hidden: np.ndarray,
    weight: np.ndarray,
    targets: np.ndarray,
    d_loss: float,
    *,
    ignore_index: int = -100,
    label_smoothing: float = 0.0,
    z_loss: float = 0.0,
    softcap: float = 0.0,
    valid_vocab: int | None = None,
    need_dh: bool = True,
    need_dw: bool = True,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Exact FP64 NumPy backward matching chunked fused linear cross-entropy."""
    h = np.asarray(hidden, dtype=np.float64)
    w = np.asarray(weight, dtype=np.float64)
    tg = np.asarray(targets, dtype=np.int64).reshape(-1)
    v = w.shape[0]
    vv = v if valid_vocab is None else int(valid_vocab)
    if vv <= 0 or vv > v:
        raise ValueError(f"linear_cross_entropy: valid_vocab ({vv}) must be in [1, {v}]")
    w_eff = w if vv == v else w[:vv]
    raw = h @ w_eff.T
    if softcap > 0.0:
        t_val = np.tanh(raw / float(softcap))
        z = float(softcap) * t_val
        dz_draw = 1.0 - t_val * t_val
    else:
        z = raw
        dz_draw = None
    mx = np.max(z, axis=-1, keepdims=True)
    ex = np.exp(z - mx)
    s = np.sum(ex, axis=-1, keepdims=True)
    lse = mx[:, 0] + np.log(s[:, 0])
    p = ex / s

    valid = (tg != int(ignore_index)) & (tg >= 0) & (tg < vv)
    n_valid = float(np.sum(valid))
    scale = (float(d_loss) / n_valid) if n_valid > 0.0 else 0.0
    eps_ls = float(label_smoothing)
    zl = float(z_loss)

    dl_dz = p * (1.0 + 2.0 * zl * lse[:, None])
    if eps_ls > 0.0:
        dl_dz = dl_dz - (eps_ls / float(vv))
    valid_rows = np.nonzero(valid)[0]
    if valid_rows.size > 0:
        dl_dz[valid_rows, tg[valid_rows]] -= 1.0 - eps_ls
    if dz_draw is not None:
        dl_dz = dl_dz * dz_draw
    dl_dz = np.where(valid[:, None], dl_dz * scale, 0.0)

    dh = (dl_dz @ w_eff) if need_dh else None
    if need_dw:
        if vv == v:
            dw: np.ndarray | None = dl_dz.T @ h
        else:
            dw = np.zeros((v, h.shape[1]), dtype=np.float64)
            dw[:vv] = dl_dz.T @ h
    else:
        dw = None
    return dh, dw


# ---------------------------------------------------------------------------
# Layer-2 CuTe DSL AOT Spec Builders & Compilation Entrypoints (XEnt)
# ---------------------------------------------------------------------------


def _xent_fwd_spec(target: str, dt_targets: str, dt_logits: str, pdl: bool = True) -> tuple[dict[str, Any], str]:
    _validate_target_and_logits(dt_targets, dt_logits, "chunk_xent_fwd")
    use_v8 = supports_v8_256b(target)
    use_pdl = bool(pdl) and supports_pdl(target)
    lg_tag = "_f16" if dt_logits == "float16" else ""
    pdl_tag = "" if use_pdl else "_nopdl"
    name = f"sleek_chunk_xent_fwd_{dt_targets}{lg_tag}_v{8 if use_v8 else 4}{pdl_tag}"
    return {
        "dt_targets": str(dt_targets),
        "dt_logits": str(dt_logits),
        "use_v8": use_v8,
        "pdl": use_pdl,
    }, name


def _xent_reduce_spec(target: str, pdl: bool = True) -> tuple[dict[str, Any], str]:
    use_pdl = bool(pdl) and supports_pdl(target)
    return {"pdl": use_pdl}, ("sleek_xent_reduce_mean" if use_pdl else "sleek_xent_reduce_mean_nopdl")


def _xent_bwd_spec(target: str, dt_targets: str, dt_logits: str, pdl: bool = True) -> tuple[dict[str, Any], str]:
    _validate_target_and_logits(dt_targets, dt_logits, "chunk_xent_bwd")
    use_v8 = supports_v8_256b(target)
    use_pdl = bool(pdl) and supports_pdl(target)
    lg_tag = "_f16" if dt_logits == "float16" else ""
    pdl_tag = "" if use_pdl else "_nopdl"
    name = f"sleek_chunk_xent_bwd_ip_{dt_targets}{lg_tag}_v{8 if use_v8 else 4}{pdl_tag}"
    return {
        "dt_targets": str(dt_targets),
        "dt_logits": str(dt_logits),
        "use_v8": use_v8,
        "pdl": use_pdl,
    }, name


def generate_chunk_xent_fwd_ptx(
    *, target: str, dt_targets: str, dt_logits: str = "bfloat16", pdl: bool = True
) -> tuple[str, str]:
    """Generate CuTe-DSL-compiled PTX for single-pass vectorized CTA-per-row online LSE + NLL + PDL."""
    kw, name = _xent_fwd_spec(str(target), dt_targets, dt_logits, pdl=pdl)
    return _generate_lx_ptx("make_chunk_xent_fwd", factory_kwargs=kw, target=str(target), name=name, max_regs=48)


def generate_xent_reduce_mean_ptx(*, target: str, pdl: bool = True) -> tuple[str, str]:
    """Generate CuTe-DSL-compiled PTX for 1-CTA vectorized ``v4.f32`` device mean reducer + PDL."""
    kw, name = _xent_reduce_spec(str(target), pdl=pdl)
    return _generate_lx_ptx("make_xent_reduce_mean", factory_kwargs=kw, target=str(target), name=name, max_regs=48)


def generate_chunk_xent_bwd_inplace_ptx(
    *, target: str, dt_targets: str, dt_logits: str = "bfloat16", pdl: bool = True
) -> tuple[str, str]:
    """Generate CuTe-DSL-compiled PTX for single-pass vectorized in-place CTA-per-row backward + PDL."""
    kw, name = _xent_bwd_spec(str(target), dt_targets, dt_logits, pdl=pdl)
    return _generate_lx_ptx(
        "make_chunk_xent_bwd_inplace",
        factory_kwargs=kw,
        target=str(target),
        name=name,
        max_regs=_bwd_max_regs(target),
    )


@cached_cubin(maxsize=64)
def compile_chunk_xent_fwd_cubin(
    target: str, dt_targets: str, allow_spill: bool = False, dt_logits: str = "bfloat16", *, pdl: bool = True
) -> tuple[str, bytes, dict[str, int], str]:
    kw, name = _xent_fwd_spec(str(target), dt_targets, dt_logits, pdl=pdl)
    return _compile_lx_cubin(
        "make_chunk_xent_fwd",
        factory_kwargs=kw,
        target=str(target),
        name=name,
        max_regs=48,
        allow_spill=allow_spill,
    )


@cached_cubin(maxsize=16)
def compile_xent_reduce_mean_cubin(
    target: str, allow_spill: bool = False, *, pdl: bool = True
) -> tuple[str, bytes, dict[str, int], str]:
    kw, name = _xent_reduce_spec(str(target), pdl=pdl)
    return _compile_lx_cubin(
        "make_xent_reduce_mean",
        factory_kwargs=kw,
        target=str(target),
        name=name,
        max_regs=48,
        allow_spill=allow_spill,
    )


@cached_cubin(maxsize=64)
def compile_chunk_xent_bwd_cubin(
    target: str, dt_targets: str, allow_spill: bool = False, dt_logits: str = "bfloat16", *, pdl: bool = True
) -> tuple[str, bytes, dict[str, int], str]:
    kw, name = _xent_bwd_spec(str(target), dt_targets, dt_logits, pdl=pdl)
    return _compile_lx_cubin(
        "make_chunk_xent_bwd_inplace",
        factory_kwargs=kw,
        target=str(target),
        name=name,
        max_regs=_bwd_max_regs(target),
        allow_spill=allow_spill,
    )


@cached_cubin(maxsize=64)
def _get_chunk_xent_fwd_cached(
    target: str, dt_targets: str, allow_spill: bool, dt_logits: str, pdl: bool = True
) -> _LinearXentAotKernel:
    kw, name = _xent_fwd_spec(target, dt_targets, dt_logits, pdl=pdl)
    return _load_lx_kernel(
        "make_chunk_xent_fwd",
        factory_kwargs=kw,
        target=target,
        name=name,
        pdl=bool(kw["pdl"]),
        max_regs=48,
        allow_spill=allow_spill,
        rows_arg_idx=5,
    )


@cached_cubin(maxsize=16)
def _get_xent_reduce_cached(target: str, allow_spill: bool, pdl: bool = True) -> _LinearXentAotKernel:
    kw, name = _xent_reduce_spec(target, pdl=pdl)
    return _load_lx_kernel(
        "make_xent_reduce_mean",
        factory_kwargs=kw,
        target=target,
        name=name,
        pdl=bool(kw["pdl"]),
        max_regs=48,
        allow_spill=allow_spill,
        rows_arg_idx=None,
    )


@cached_cubin(maxsize=64)
def _get_chunk_xent_bwd_cached(
    target: str, dt_targets: str, allow_spill: bool, dt_logits: str, pdl: bool = True
) -> _LinearXentAotKernel:
    kw, name = _xent_bwd_spec(target, dt_targets, dt_logits, pdl=pdl)
    return _load_lx_kernel(
        "make_chunk_xent_bwd_inplace",
        factory_kwargs=kw,
        target=target,
        name=name,
        pdl=bool(kw["pdl"]),
        max_regs=_bwd_max_regs(target),
        allow_spill=allow_spill,
        rows_arg_idx=5,
    )


def get_chunk_xent_kernels(
    target: str | None,
    dt_targets: str,
    allow_spill: bool = False,
    *,
    dt_logits: str = "bfloat16",
    pdl: bool = True,
) -> tuple[_LinearXentAotKernel, _LinearXentAotKernel, _LinearXentAotKernel]:
    """Return compiled cached ``(fwd_k, reduce_k, bwd_k)`` Layer-2 CuTe-AOT launchers for ``target``."""
    tgt = str(resolve_target(target))
    use_pdl = bool(pdl)
    return (
        _get_chunk_xent_fwd_cached(tgt, str(dt_targets), bool(allow_spill), str(dt_logits), use_pdl),
        _get_xent_reduce_cached(tgt, bool(allow_spill), use_pdl),
        _get_chunk_xent_bwd_cached(tgt, str(dt_targets), bool(allow_spill), str(dt_logits), use_pdl),
    )


def run_linear_cross_entropy_fwd(
    hidden: Any,
    weight: Any,
    targets: Any,
    *,
    buf: Any,
    row_loss: Any,
    valid: Any,
    lse: Any,
    loss_out: Any,
    inv_valid: Any,
    k_fwd_gemm: Any,
    nk_fwd: Any,
    nk_red: Any,
    spans: Sequence[tuple[int, int]],
    vocab_size: int,
    valid_vocab: int | None = None,
    ignore_index: int = -100,
    label_smoothing: float = 0.0,
    z_loss: float = 0.0,
    softcap: float = 0.0,
    recompute_logits: bool = True,
    stream: Any = None,
    pdl: bool = False,
) -> None:
    """Shared zero-PyTorch chunked Linear+Cross-Entropy forward runner (used by ``_gpu_lower`` & ``sleek.torch``)."""
    m = int(hidden.shape[0])
    v = int(vocab_size)
    vv = v if valid_vocab is None else int(valid_vocab)
    if v <= 0 or vv <= 0 or vv > v:
        raise ValueError(
            f"linear_cross_entropy: valid_vocab ({vv}) must be in [1, {v}] with vocab_size > 0"
        )
    ign = int(ignore_index)
    ls = float(label_smoothing)
    zl = float(z_loss)
    sc = float(softcap)
    use_pdl = bool(pdl)
    recomp = bool(recompute_logits)
    from .. import _capture

    capturing = _capture.depth > 0
    fast_fwd = hasattr(nk_fwd, "call")
    fast_red = hasattr(nk_red, "call")
    stream_h = _current_stream_or_zero(ref=hidden, stream=stream) if (fast_fwd or fast_red) else 0
    eff_stream = resolve_stream(ref=hidden, stream=stream)
    with _gemm_stream_ctx(eff_stream):
        for s, e in spans:
            rows = e - s
            lg_c = buf[:rows] if recomp else buf[s:e]
            k_fwd_gemm(a=hidden[s:e], b=weight, c=lg_c)
            tg_c = targets[s:e]
            rl_c = row_loss[s:e]
            lse_c = lse[s:e]
            val_c = valid[s:e]
            if fast_fwd:
                nk_fwd.call(
                    _data_ptr(lg_c),
                    _data_ptr(tg_c),
                    _data_ptr(rl_c),
                    _data_ptr(lse_c),
                    _data_ptr(val_c),
                    rows,
                    v,
                    vv,
                    ign,
                    ls,
                    zl,
                    sc,
                    stream=stream_h,
                    keep_tensors=(lg_c, tg_c, rl_c, lse_c, val_c, buf, targets, row_loss, lse, valid)
                    if capturing
                    else (),
                )
            else:
                nk_fwd.launch(
                    (rows, 1, 1),
                    (256, 1, 1),
                    [
                        lg_c,
                        tg_c,
                        rl_c,
                        lse_c,
                        val_c,
                        ("u32", rows),
                        ("u32", v),
                        ("u32", vv),
                        ("i32", ign),
                        ("f32", ls),
                        ("f32", zl),
                        ("f32", sc),
                    ],
                    stream=eff_stream,
                    pdl=use_pdl,
                )
        if fast_red:
            nk_red.call(
                _data_ptr(row_loss),
                _data_ptr(valid),
                _data_ptr(loss_out),
                _data_ptr(inv_valid),
                m,
                stream=stream_h,
                keep_tensors=(row_loss, valid, loss_out, inv_valid) if capturing else (),
            )
        else:
            nk_red.launch(
                (1, 1, 1),
                (256, 1, 1),
                [row_loss, valid, loss_out, inv_valid, ("u32", m)],
                stream=eff_stream,
                pdl=use_pdl,
            )


def run_linear_cross_entropy_bwd(
    hidden: Any,
    weight: Any,
    targets: Any,
    *,
    buf: Any,
    lse: Any,
    inv_valid: Any,
    d_loss: Any,
    d_hidden: Any | None,
    d_weight: Any | None,
    k_fwd_gemm: Any | None,
    nk_bwd: Any,
    k_dh: Any | None,
    k_dw: Any | None,
    k_dw_acc: Any | None,
    spans: Sequence[tuple[int, int]],
    vocab_size: int,
    valid_vocab: int | None = None,
    ignore_index: int = -100,
    label_smoothing: float = 0.0,
    z_loss: float = 0.0,
    softcap: float = 0.0,
    recompute_logits: bool = True,
    stream: Any = None,
    pdl: bool = False,
) -> None:
    """Shared zero-PyTorch chunked Linear+Cross-Entropy backward runner (used by ``_gpu_lower`` & ``sleek.torch``)."""
    v = int(vocab_size)
    vv = v if valid_vocab is None else int(valid_vocab)
    if v <= 0 or vv <= 0 or vv > v:
        raise ValueError(
            f"linear_cross_entropy: valid_vocab ({vv}) must be in [1, {v}] with vocab_size > 0"
        )
    ign = int(ignore_index)
    ls = float(label_smoothing)
    zl = float(z_loss)
    sc = float(softcap)
    use_pdl = bool(pdl)
    recomp = bool(recompute_logits)
    from .. import _capture

    capturing = _capture.depth > 0
    fast_bwd = hasattr(nk_bwd, "call")
    stream_h = _current_stream_or_zero(ref=hidden, stream=stream) if fast_bwd else 0
    eff_stream = resolve_stream(ref=hidden, stream=stream)
    dl_ptr = _data_ptr(d_loss) if fast_bwd else 0
    iv_ptr = _data_ptr(inv_valid) if fast_bwd else 0
    w_T = weight.T if (k_dh is not None and d_hidden is not None) else None
    with _gemm_stream_ctx(eff_stream):
        for ci, (s, e) in enumerate(spans):
            rows = e - s
            h_c = hidden[s:e]
            if recomp:
                lg_c = buf[:rows]
                assert k_fwd_gemm is not None
                k_fwd_gemm(a=h_c, b=weight, c=lg_c)
            else:
                lg_c = buf[s:e]
            tg_c = targets[s:e]
            lse_c = lse[s:e]
            if fast_bwd:
                nk_bwd.call(
                    _data_ptr(lg_c),
                    _data_ptr(tg_c),
                    _data_ptr(lse_c),
                    dl_ptr,
                    iv_ptr,
                    rows,
                    v,
                    vv,
                    ign,
                    ls,
                    zl,
                    sc,
                    stream=stream_h,
                    keep_tensors=(lg_c, tg_c, lse_c, d_loss, inv_valid, buf, targets, lse) if capturing else (),
                )
            else:
                nk_bwd.launch(
                    (rows, 1, 1),
                    (256, 1, 1),
                    [
                        lg_c,
                        tg_c,
                        lse_c,
                        d_loss,
                        inv_valid,
                        ("u32", rows),
                        ("u32", v),
                        ("u32", vv),
                        ("i32", ign),
                        ("f32", ls),
                        ("f32", zl),
                        ("f32", sc),
                    ],
                    stream=eff_stream,
                    pdl=use_pdl,
                )
            if k_dh is not None and d_hidden is not None:
                k_dh(a=lg_c, b=w_T, c=d_hidden[s:e])
            if d_weight is not None and k_dw is not None:
                if ci == 0:
                    k_dw(a=lg_c.T, b=h_c.T, c=d_weight)
                else:
                    assert k_dw_acc is not None
                    k_dw_acc(a=lg_c.T, b=h_c.T, c=d_weight, c_out=d_weight)


def estimate_chunk_scratch_bytes(m: int, v: int, chunk_size: int | str = "auto") -> int:
    """Return total scratch bytes ``[B_c, V]`` BF16 + ``3*M + 1`` FP32 scalars vs ``2*2*M*V`` naive."""
    bc = choose_chunk_size(m, v, chunk_size)
    return bc * int(v) * 2 + (3 * int(m) + 1) * 4


def chunk_spans(m: int, bc: int) -> list[tuple[int, int]]:
    return [(s, min(int(m), s + bc)) for s in range(0, int(m), bc)]


def bytes_saved_vs_materialized(m: int, v: int, chunk_size: int | str = "auto") -> int:
    """Estimated VRAM saved vs materializing ``[M, V]`` BF16 logits + ``[M, V]`` BF16 ``d_logits``."""
    naive = 2 * int(m) * int(v) * 2
    chunked = estimate_chunk_scratch_bytes(m, v, chunk_size)
    return max(0, naive - chunked)


# ---------------------------------------------------------------------------
# Generic Chunked Linear Log-Probs + Online-LSE Entropy Primitive
# ---------------------------------------------------------------------------


def linear_logprobs_fwd_numpy(
    hidden: np.ndarray,
    weight: np.ndarray,
    targets: np.ndarray,
    *,
    ignore_index: int = -100,
    temperature: float = 1.0,
    softcap: float = 0.0,
    valid_vocab: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact FP64 NumPy forward returning ``(logp, entropy, lse, valid_mask)`` without ``[M, V]`` output.

    Applies optional logit ``softcap`` (``cap * tanh(raw / cap)``) followed by ``1 / temperature``.
    Rows where ``targets == ignore_index`` or outside ``[0, valid_vocab)`` return ``0.0`` for both
    ``logp`` and ``entropy``.
    """
    temp = float(temperature)
    if not (temp > 0.0 and math.isfinite(temp)):
        raise ValueError(f"linear_logprobs: temperature must be finite and > 0, got {temp}")
    sc = float(softcap)
    if sc < 0.0 or not math.isfinite(sc):
        raise ValueError(f"linear_logprobs: softcap must be finite and >= 0, got {sc}")
    h = np.asarray(hidden, dtype=np.float64)
    w = np.asarray(weight, dtype=np.float64)
    tg = np.asarray(targets, dtype=np.int64).reshape(-1)
    m = h.shape[0]
    v = w.shape[0]
    vv = v if valid_vocab is None else int(valid_vocab)
    if vv <= 0 or vv > v:
        raise ValueError(f"linear_logprobs: valid_vocab ({vv}) must be in [1, {v}]")
    w_eff = w if vv == v else w[:vv]
    raw = h @ w_eff.T
    z_cap = (sc * np.tanh(raw / sc)) if sc > 0.0 else raw
    z = z_cap * (1.0 / temp)
    mx = np.max(z, axis=-1, keepdims=True)
    shifted = z - mx
    ex = np.exp(shifted)
    s = np.sum(ex, axis=-1, keepdims=True)
    log_s = np.log(s[:, 0])
    lse = mx[:, 0] + log_s
    p = ex / s
    entropy = log_s - np.sum(p * shifted, axis=-1)
    valid = (tg != int(ignore_index)) & (tg >= 0) & (tg < vv)
    safe_tg = np.where(valid, tg, 0)
    z_tgt = z[np.arange(m), safe_tg]
    logp = np.where(valid, z_tgt - lse, 0.0)
    entropy = np.where(valid, entropy, 0.0)
    return logp, entropy, lse, valid


def linear_logprobs_bwd_numpy(
    hidden: np.ndarray,
    weight: np.ndarray,
    targets: np.ndarray,
    d_logp: np.ndarray | None,
    d_entropy: np.ndarray | None = None,
    *,
    ignore_index: int = -100,
    temperature: float = 1.0,
    softcap: float = 0.0,
    valid_vocab: int | None = None,
    need_dh: bool = True,
    need_dw: bool = True,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Exact FP64 NumPy analytic backward for ``linear_logprobs`` given ``(d_logp, d_entropy)``."""
    temp = float(temperature)
    if not (temp > 0.0 and math.isfinite(temp)):
        raise ValueError(f"linear_logprobs: temperature must be finite and > 0, got {temp}")
    sc = float(softcap)
    if sc < 0.0 or not math.isfinite(sc):
        raise ValueError(f"linear_logprobs: softcap must be finite and >= 0, got {sc}")
    h = np.asarray(hidden, dtype=np.float64)
    w = np.asarray(weight, dtype=np.float64)
    tg = np.asarray(targets, dtype=np.int64).reshape(-1)
    m = h.shape[0]
    v = w.shape[0]
    vv = v if valid_vocab is None else int(valid_vocab)
    if vv <= 0 or vv > v:
        raise ValueError(f"linear_logprobs: valid_vocab ({vv}) must be in [1, {v}]")
    w_eff = w if vv == v else w[:vv]
    raw = h @ w_eff.T
    if sc > 0.0:
        t_val = np.tanh(raw / sc)
        z_cap = sc * t_val
        dz_cap_draw: np.ndarray | None = 1.0 - t_val * t_val
    else:
        z_cap = raw
        dz_cap_draw = None
    inv_temp = 1.0 / temp
    z = z_cap * inv_temp

    mx = np.max(z, axis=-1, keepdims=True)
    shifted = z - mx
    ex = np.exp(shifted)
    s = np.sum(ex, axis=-1, keepdims=True)
    log_s = np.log(s[:, 0])
    lse = mx[:, 0] + log_s
    p = ex / s
    entropy = log_s - np.sum(p * shifted, axis=-1)

    valid = (tg != int(ignore_index)) & (tg >= 0) & (tg < vv)
    g_lp = np.asarray(d_logp, dtype=np.float64).reshape(m) if d_logp is not None else np.zeros((m,), dtype=np.float64)
    g_h = (
        np.asarray(d_entropy, dtype=np.float64).reshape(m)
        if d_entropy is not None
        else np.zeros((m,), dtype=np.float64)
    )

    # dL/dz_{t,v} = g_lp_t * 1[v == y_t] - p_{t,v} * (g_lp_t + g_h_t * (z_{t,v} - lse_t + H_t))
    log_p = z - lse[:, None]
    dl_dz = -p * (g_lp[:, None] + g_h[:, None] * (log_p + entropy[:, None]))
    valid_rows = np.nonzero(valid)[0]
    if valid_rows.size > 0:
        dl_dz[valid_rows, tg[valid_rows]] += g_lp[valid_rows]
    dl_dz = np.where(valid[:, None], dl_dz, 0.0)

    dl_draw = dl_dz * inv_temp
    if dz_cap_draw is not None:
        dl_draw = dl_draw * dz_cap_draw

    dh = (dl_draw @ w_eff) if need_dh else None
    if need_dw:
        if vv == v:
            dw: np.ndarray | None = dl_draw.T @ h
        else:
            dw = np.zeros((v, h.shape[1]), dtype=np.float64)
            dw[:vv] = dl_draw.T @ h
    else:
        dw = None
    return dh, dw


def _logprobs_fwd_spec(target: str, dt_targets: str, dt_logits: str, pdl: bool = True) -> tuple[dict[str, Any], str]:
    _validate_target_and_logits(dt_targets, dt_logits, "chunk_logprobs_fwd")
    use_v8 = supports_v8_256b(target)
    use_pdl = bool(pdl) and supports_pdl(target)
    lg_tag = "_f16" if dt_logits == "float16" else ""
    pdl_tag = "" if use_pdl else "_nopdl"
    name = f"sleek_chunk_logprobs_fwd_{dt_targets}{lg_tag}_v{8 if use_v8 else 4}{pdl_tag}"
    return {
        "dt_targets": str(dt_targets),
        "dt_logits": str(dt_logits),
        "use_v8": use_v8,
        "pdl": use_pdl,
    }, name


def _logprobs_bwd_spec(target: str, dt_targets: str, dt_logits: str, pdl: bool = True) -> tuple[dict[str, Any], str]:
    _validate_target_and_logits(dt_targets, dt_logits, "chunk_logprobs_bwd")
    use_v8 = supports_v8_256b(target)
    use_pdl = bool(pdl) and supports_pdl(target)
    lg_tag = "_f16" if dt_logits == "float16" else ""
    pdl_tag = "" if use_pdl else "_nopdl"
    name = f"sleek_chunk_logprobs_bwd_ip_{dt_targets}{lg_tag}_v{8 if use_v8 else 4}{pdl_tag}"
    return {
        "dt_targets": str(dt_targets),
        "dt_logits": str(dt_logits),
        "use_v8": use_v8,
        "pdl": use_pdl,
    }, name


def generate_chunk_logprobs_fwd_ptx(
    *, target: str, dt_targets: str, dt_logits: str = "bfloat16", pdl: bool = True
) -> tuple[str, str]:
    """Generate CuTe-DSL-compiled PTX for single-pass online LSE + Shannon entropy + logp + PDL."""
    kw, name = _logprobs_fwd_spec(str(target), dt_targets, dt_logits, pdl=pdl)
    return _generate_lx_ptx("make_chunk_logprobs_fwd", factory_kwargs=kw, target=str(target), name=name)


def generate_chunk_logprobs_bwd_inplace_ptx(
    *, target: str, dt_targets: str, dt_logits: str = "bfloat16", pdl: bool = True
) -> tuple[str, str]:
    """Generate CuTe-DSL-compiled PTX for single-pass vectorized in-place logp + entropy backward + PDL."""
    kw, name = _logprobs_bwd_spec(str(target), dt_targets, dt_logits, pdl=pdl)
    return _generate_lx_ptx("make_chunk_logprobs_bwd_inplace", factory_kwargs=kw, target=str(target), name=name)


@cached_cubin(maxsize=64)
def compile_chunk_logprobs_fwd_cubin(
    target: str, dt_targets: str, allow_spill: bool = False, dt_logits: str = "bfloat16", *, pdl: bool = True
) -> tuple[str, bytes, dict[str, int], str]:
    kw, name = _logprobs_fwd_spec(str(target), dt_targets, dt_logits, pdl=pdl)
    return _compile_lx_cubin(
        "make_chunk_logprobs_fwd",
        factory_kwargs=kw,
        target=str(target),
        name=name,
        allow_spill=allow_spill,
    )


@cached_cubin(maxsize=64)
def compile_chunk_logprobs_bwd_cubin(
    target: str, dt_targets: str, allow_spill: bool = False, dt_logits: str = "bfloat16", *, pdl: bool = True
) -> tuple[str, bytes, dict[str, int], str]:
    kw, name = _logprobs_bwd_spec(str(target), dt_targets, dt_logits, pdl=pdl)
    return _compile_lx_cubin(
        "make_chunk_logprobs_bwd_inplace",
        factory_kwargs=kw,
        target=str(target),
        name=name,
        allow_spill=allow_spill,
    )


@cached_cubin(maxsize=64)
def _get_chunk_logprobs_fwd_cached(
    target: str, dt_targets: str, allow_spill: bool, dt_logits: str, pdl: bool = True
) -> _LinearXentAotKernel:
    kw, name = _logprobs_fwd_spec(target, dt_targets, dt_logits, pdl=pdl)
    return _load_lx_kernel(
        "make_chunk_logprobs_fwd",
        factory_kwargs=kw,
        target=target,
        name=name,
        pdl=bool(kw["pdl"]),
        allow_spill=allow_spill,
        rows_arg_idx=5,
    )


@cached_cubin(maxsize=64)
def _get_chunk_logprobs_bwd_cached(
    target: str, dt_targets: str, allow_spill: bool, dt_logits: str, pdl: bool = True
) -> _LinearXentAotKernel:
    kw, name = _logprobs_bwd_spec(target, dt_targets, dt_logits, pdl=pdl)
    return _load_lx_kernel(
        "make_chunk_logprobs_bwd_inplace",
        factory_kwargs=kw,
        target=target,
        name=name,
        pdl=bool(kw["pdl"]),
        allow_spill=allow_spill,
        rows_arg_idx=6,
    )


def get_chunk_logprobs_kernels(
    target: str | None,
    dt_targets: str,
    allow_spill: bool = False,
    *,
    dt_logits: str = "bfloat16",
    pdl: bool = True,
) -> tuple[_LinearXentAotKernel, _LinearXentAotKernel]:
    """Return cached ``(fwd_k, bwd_k)`` Layer-2 CuTe-AOT launchers for ``linear_logprobs``."""
    tgt = str(resolve_target(target))
    use_pdl = bool(pdl)
    return (
        _get_chunk_logprobs_fwd_cached(tgt, str(dt_targets), bool(allow_spill), str(dt_logits), use_pdl),
        _get_chunk_logprobs_bwd_cached(tgt, str(dt_targets), bool(allow_spill), str(dt_logits), use_pdl),
    )


def run_linear_logprobs_fwd(
    hidden: Any,
    weight: Any,
    targets: Any,
    *,
    buf: Any,
    logp: Any,
    lse: Any,
    entropy: Any | None,
    k_fwd_gemm: Any,
    nk_fwd: Any,
    spans: Sequence[tuple[int, int]],
    vocab_size: int,
    valid_vocab: int | None = None,
    ignore_index: int = -100,
    temperature: float = 1.0,
    softcap: float = 0.0,
    stream: Any = None,
    pdl: bool = False,
) -> None:
    """Zero-PyTorch chunked Linear Log-Probs (+ optional Entropy) forward runner (CUDAGraph-safe)."""
    v = int(vocab_size)
    vv = v if valid_vocab is None else int(valid_vocab)
    if vv <= 0 or vv > v:
        raise ValueError(f"linear_logprobs: valid_vocab ({vv}) must be in [1, {v}]")
    ign = int(ignore_index)
    inv_t = 1.0 / float(temperature)
    sc = float(softcap)
    use_pdl = bool(pdl)
    write_ent = 1 if entropy is not None else 0
    from .. import _capture

    capturing = _capture.depth > 0
    fast_fwd = hasattr(nk_fwd, "call")
    stream_h = _current_stream_or_zero(ref=hidden, stream=stream) if fast_fwd else 0
    eff_stream = resolve_stream(ref=hidden, stream=stream)
    null_ptr = ("u64", 0)
    with _gemm_stream_ctx(eff_stream):
        for s, e in spans:
            rows = e - s
            lg_c = buf[:rows]
            k_fwd_gemm(a=hidden[s:e], b=weight, c=lg_c)
            tg_c = targets[s:e]
            lp_c = logp[s:e]
            lse_c = lse[s:e]
            ent_c = entropy[s:e] if entropy is not None else None
            if fast_fwd:
                nk_fwd.call(
                    _data_ptr(lg_c),
                    _data_ptr(tg_c),
                    _data_ptr(lp_c),
                    _data_ptr(lse_c),
                    _data_ptr(ent_c) if ent_c is not None else 0,
                    rows,
                    v,
                    vv,
                    ign,
                    inv_t,
                    sc,
                    write_ent,
                    stream=stream_h,
                    keep_tensors=(lg_c, tg_c, lp_c, lse_c, ent_c, buf, targets, logp, lse, entropy)
                    if capturing
                    else (),
                )
            else:
                nk_fwd.launch(
                    (rows, 1, 1),
                    (256, 1, 1),
                    [
                        lg_c,
                        tg_c,
                        lp_c,
                        lse_c,
                        ent_c if ent_c is not None else null_ptr,
                        ("u32", rows),
                        ("u32", v),
                        ("u32", vv),
                        ("i32", ign),
                        ("f32", inv_t),
                        ("f32", sc),
                        ("u32", write_ent),
                    ],
                    stream=eff_stream,
                    pdl=use_pdl,
                )


def run_linear_logprobs_bwd(
    hidden: Any,
    weight: Any,
    targets: Any,
    *,
    buf: Any,
    lse: Any,
    entropy: Any | None,
    d_logp: Any | None,
    d_entropy: Any | None,
    d_hidden: Any | None,
    d_weight: Any | None,
    k_fwd_gemm: Any,
    nk_bwd: Any,
    k_dh: Any | None,
    k_dw: Any | None,
    k_dw_acc: Any | None,
    spans: Sequence[tuple[int, int]],
    vocab_size: int,
    valid_vocab: int | None = None,
    ignore_index: int = -100,
    temperature: float = 1.0,
    softcap: float = 0.0,
    stream: Any = None,
    pdl: bool = False,
) -> None:
    """Zero-PyTorch chunked Linear Log-Probs (+ optional Entropy) backward runner (CUDAGraph-safe)."""
    v = int(vocab_size)
    vv = v if valid_vocab is None else int(valid_vocab)
    if vv <= 0 or vv > v:
        raise ValueError(f"linear_logprobs: valid_vocab ({vv}) must be in [1, {v}]")
    ign = int(ignore_index)
    inv_t = 1.0 / float(temperature)
    sc = float(softcap)
    use_pdl = bool(pdl)
    has_dlp = 1 if d_logp is not None else 0
    has_dent = 1 if (d_entropy is not None and entropy is not None) else 0
    from .. import _capture

    capturing = _capture.depth > 0
    fast_bwd = hasattr(nk_bwd, "call")
    stream_h = _current_stream_or_zero(ref=hidden, stream=stream) if fast_bwd else 0
    eff_stream = resolve_stream(ref=hidden, stream=stream)
    null_ptr = ("u64", 0)
    w_T = weight.T if (k_dh is not None and d_hidden is not None) else None
    with _gemm_stream_ctx(eff_stream):
        for ci, (s, e) in enumerate(spans):
            rows = e - s
            h_c = hidden[s:e]
            lg_c = buf[:rows]
            k_fwd_gemm(a=h_c, b=weight, c=lg_c)
            tg_c = targets[s:e]
            lse_c = lse[s:e]
            ent_c = entropy[s:e] if has_dent else None
            dlp_c = d_logp[s:e] if has_dlp else None
            dent_c = d_entropy[s:e] if has_dent else None
            if fast_bwd:
                nk_bwd.call(
                    _data_ptr(lg_c),
                    _data_ptr(tg_c),
                    _data_ptr(lse_c),
                    _data_ptr(ent_c) if has_dent else 0,
                    _data_ptr(dlp_c) if has_dlp else 0,
                    _data_ptr(dent_c) if has_dent else 0,
                    rows,
                    v,
                    vv,
                    ign,
                    inv_t,
                    sc,
                    has_dlp,
                    has_dent,
                    stream=stream_h,
                    keep_tensors=(
                        lg_c, tg_c, lse_c, ent_c, dlp_c, dent_c, buf, targets, lse, entropy, d_logp, d_entropy
                    )
                    if capturing
                    else (),
                )
            else:
                nk_bwd.launch(
                    (rows, 1, 1),
                    (256, 1, 1),
                    [
                        lg_c,
                        tg_c,
                        lse_c,
                        ent_c if has_dent else null_ptr,
                        dlp_c if has_dlp else null_ptr,
                        dent_c if has_dent else null_ptr,
                        ("u32", rows),
                        ("u32", v),
                        ("u32", vv),
                        ("i32", ign),
                        ("f32", inv_t),
                        ("f32", sc),
                        ("u32", has_dlp),
                        ("u32", has_dent),
                    ],
                    stream=eff_stream,
                    pdl=use_pdl,
                )
            if k_dh is not None and d_hidden is not None:
                k_dh(a=lg_c, b=w_T, c=d_hidden[s:e])
            if d_weight is not None and k_dw is not None:
                if ci == 0:
                    k_dw(a=lg_c.T, b=h_c.T, c=d_weight)
                else:
                    assert k_dw_acc is not None
                    k_dw_acc(a=lg_c.T, b=h_c.T, c=d_weight, c_out=d_weight)


__all__ = [
    "choose_chunk_size",
    "chunk_spans",
    "estimate_chunk_scratch_bytes",
    "bytes_saved_vs_materialized",
    "linear_cross_entropy_fwd_numpy",
    "linear_cross_entropy_bwd_numpy",
    "linear_logprobs_fwd_numpy",
    "linear_logprobs_bwd_numpy",
    "generate_chunk_xent_fwd_ptx",
    "generate_xent_reduce_mean_ptx",
    "generate_chunk_xent_bwd_inplace_ptx",
    "generate_chunk_logprobs_fwd_ptx",
    "generate_chunk_logprobs_bwd_inplace_ptx",
    "compile_chunk_xent_fwd_cubin",
    "compile_xent_reduce_mean_cubin",
    "compile_chunk_xent_bwd_cubin",
    "compile_chunk_logprobs_fwd_cubin",
    "compile_chunk_logprobs_bwd_cubin",
    "get_chunk_xent_kernels",
    "get_chunk_logprobs_kernels",
    "run_linear_cross_entropy_fwd",
    "run_linear_cross_entropy_bwd",
    "run_linear_logprobs_fwd",
    "run_linear_logprobs_bwd",
]
