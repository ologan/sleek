# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Tier-1 ``NativeKernel`` escape hatch and typed ``Sig``/``In``/``Out`` launch wrapper."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

from ._helpers import dtype_name, resolve_stream

if TYPE_CHECKING:
    from .. import cuda

def _resolve_stream_fn():
    import sys

    pkg = sys.modules.get("sleek.ptx")
    fn = getattr(pkg, "resolve_stream", None) if pkg is not None else None
    return fn if callable(fn) else resolve_stream


class NativeKernel:
    """Direct PTX/cubin CUDA kernel (Tier 1) that integrates natively with ``ParameterizedGraph``."""

    def __init__(self, image: str | bytes, name: str) -> None:
        from .. import _native

        self._nk = _native.NativeKernel(image, str(name))
        self.name = str(name)
        self._ptx: str | None = image if isinstance(image, str) else None
        self._pdl_ptx_cache: tuple[int, str, bool, str] | None = None

    def _audit_pdl_safety(self) -> tuple[bool, str]:
        """Fail-closed static PDL safety check on this kernel's PTX or lint metadata."""
        ptx_src = getattr(self, "ptx", None)
        if not (isinstance(ptx_src, str) and ptx_src.strip()):
            ptx_src = getattr(self, "ptx_src", None)
        if not (isinstance(ptx_src, str) and ptx_src.strip()):
            ptx_src = getattr(self, "_ptx", None)
        if isinstance(ptx_src, str) and ptx_src.strip():
            cached = getattr(self, "_pdl_ptx_cache", None)
            if cached is not None and cached[0] == id(ptx_src) and cached[1] == ptx_src:
                return (cached[2], cached[3])
            try:
                import sleek_ptx
            except Exception as exc:
                return (False, f"sleek_ptx unavailable: {exc}")
            rep = sleek_ptx.pdl_lint_text(ptx_src)
            verdict = str(rep.get("verdict") or "inactive").strip().lower()
            if (
                verdict == "pass"
                and rep.get("entry_wait_ok") is True
                and not rep.get("violations")
                and not rep.get("drain_violations")
                and not rep.get("inactive_entries")
            ):
                res = (True, "")
            else:
                viols = list(rep.get("violations") or ()) + list(rep.get("drain_violations") or ())
                if viols:
                    first = viols[0]
                    detail = first.get("reason") if isinstance(first, dict) else str(first)
                    reason = f"pdl_lint={verdict} ({detail})"
                elif rep.get("inactive_entries"):
                    inactive = ", ".join(str(x) for x in rep["inactive_entries"])
                    reason = f"pdl_lint={verdict} (inactive entries: {inactive})"
                else:
                    reason = f"pdl_lint={verdict}"
                res = (False, reason)
            self._pdl_ptx_cache = (id(ptx_src), ptx_src, res[0], res[1])
            return res
        lint = getattr(self, "lint", None)
        if isinstance(lint, dict) and "pdl_lint" in lint:
            from .. import _capture

            ok, reason = _capture.eval_pdl_lint_dict(
                lint,
                missing_reason="cubin/unverified (no PTX or pdl_lint metadata)",
            )
            if not ok:
                return (False, reason)
            has_drain = (
                isinstance(lint.get("drain_violations"), (list, tuple))
                and len(lint["drain_violations"]) == 0
            ) or (lint.get("pdl_drain_ok") is True)
            if not has_drain and not (
                isinstance(lint.get("pdl_wait_count"), int)
                and not isinstance(lint.get("pdl_wait_count"), bool)
                and lint["pdl_wait_count"] >= 1
            ):
                return (False, "lint missing SLK-PDL-003 drain proof")
            return (True, "")
        return (False, "cubin/unverified (no PTX or pdl_lint metadata)")

    @property
    def func(self) -> int:
        return int(self._nk.func)

    def param_layout(self) -> list[tuple[int, int]]:
        """Exact ``[(offset, size), ...]`` from ``cuFuncGetParamInfo``."""
        return [(int(o), int(s)) for o, s in self._nk.param_layout()]

    def launch(
        self,
        grid: tuple[int, int, int],
        block: tuple[int, int, int],
        args: Sequence[Any],
        *,
        smem: int = 0,
        stream: cuda.Stream | int | Any | None = None,
        pdl: bool = False,
        cluster: tuple[int, int, int] | None = None,
    ) -> None:
        """Launch eagerly on ``stream`` (``Stream``, ``int``, foreign stream, or current stream)."""
        eff_cluster: tuple[int, int, int] | None = None
        if cluster is not None:
            if len(cluster) != 3:
                raise ValueError(f"NativeKernel.launch: cluster must be a 3-tuple (cx, cy, cz), got {cluster!r}")
            eff_cluster = (int(cluster[0]), int(cluster[1]), int(cluster[2]))
        specs: list[tuple[str, Any]] = []
        keep: list[Any] = []
        first_ref: Any = None
        for a in args:
            if isinstance(a, tuple) and len(a) == 2 and isinstance(a[0], str):
                k, v = a
                if hasattr(v, "data_ptr"):
                    if first_ref is None:
                        first_ref = v
                    keep.append(v)
                    specs.append((k, int(v.data_ptr())))
                else:
                    specs.append((k, v))
            elif hasattr(a, "data_ptr"):
                if first_ref is None:
                    first_ref = a
                keep.append(a)
                specs.append(("u64", int(a.data_ptr())))
            elif isinstance(a, bool):
                specs.append(("i32", int(a)))
            elif isinstance(a, int):
                specs.append(("i32", int(a)))
            elif isinstance(a, float):
                specs.append(("f32", float(a)))
            elif isinstance(a, (bytes, bytearray)):
                specs.append(("bytes", bytes(a)))
            else:
                raise TypeError(f"Unsupported NativeKernel argument type: {type(a).__name__}")
        from .. import _capture

        if _capture.depth:
            _capture.keep(self, *keep)
        stream_ref = first_ref
        if stream is None and len(keep) > 1:
            from .._hosted_launch import _is_torch_tensor

            if not (_is_torch_tensor(stream_ref) and getattr(stream_ref, "is_cuda", True)):
                for t in keep[1:]:
                    if _is_torch_tensor(t) and getattr(t, "is_cuda", True):
                        stream_ref = t
                        break
        eff_stream = _resolve_stream_fn()(ref=stream_ref, stream=stream)
        raw_s = None if eff_stream is None else eff_stream._s
        self._nk.launch(
            (int(grid[0]), int(grid[1]), int(grid[2])),
            (int(block[0]), int(block[1]), int(block[2])),
            specs,
            int(smem),
            raw_s,
            bool(pdl),
            eff_cluster,
        )
        if _capture.depth > 0:
            pdl_ok, pdl_reason = self._audit_pdl_safety()
            _capture.record_kernel_launch(
                self.name,
                pdl_safe=pdl_ok,
                reason=pdl_reason,
                stream_handle=None if eff_stream is None else int(eff_stream.cuda_stream),
            )

    def __repr__(self) -> str:
        return repr(self._nk)




# ---------------------------------------------------------------------------
# Typed NativeKernel Escape-Hatch Ergonomics (Sig / In / Out / Param / grid)
# ---------------------------------------------------------------------------
# NOTE: This is strictly an argument-validation and .param-header helper over
# the existing NativeKernel escape hatch. It writes NO verification records,
# defines NO new verification classes, and provides NO unverified hosted door.


def _validate_align(align: int) -> int:
    if isinstance(align, bool) or not isinstance(align, int) or align <= 0 or (align & (align - 1)) != 0:
        raise ValueError(f"align must be a positive power of 2 int, got {align!r}")
    return align


def _tensor_storage_span(t: Any) -> tuple[int, int]:
    """Return conservative ``[lo, hi)`` byte span covering strided views."""
    base = int(t.data_ptr())
    eb = int(t.element_size())
    shape = tuple(int(d) for d in getattr(t, "shape", ()))
    if not shape or any(d == 0 for d in shape):
        return base, base
    strides_fn = getattr(t, "stride", None)
    if callable(strides_fn):
        strides = tuple(int(s) for s in strides_fn())
        if len(strides) == len(shape):
            lo_off = 0
            hi_off = 0
            for d, s in zip(shape, strides, strict=True):
                if d > 1:
                    delta = (d - 1) * s
                    if delta < 0:
                        lo_off += delta
                    else:
                        hi_off += delta
            return base + lo_off * eb, base + (hi_off + 1) * eb
    return base, base + int(t.numel()) * eb


class In:
    """Read-only CUDA tensor parameter specification for :class:`TypedPtxKernel`."""

    def __init__(self, dtype: Any, *, align: int = 16, contiguous: bool = True) -> None:
        self.dtype = dtype
        self.align = _validate_align(align)
        self.contiguous = bool(contiguous)
        self.readonly = True

    def ptx_type(self) -> str:
        return ".u64"


class Out:
    """Writable CUDA tensor parameter specification for :class:`TypedPtxKernel`."""

    def __init__(
        self,
        dtype: Any,
        *,
        like: str | None = None,
        align: int = 16,
        contiguous: bool = True,
        no_alias: tuple[str, ...] = (),
    ) -> None:
        self.dtype = dtype
        self.like = like
        self.align = _validate_align(align)
        self.contiguous = bool(contiguous)
        self.no_alias = tuple(no_alias)
        self.readonly = False

    def ptx_type(self) -> str:
        return ".u64"


class ScalarParam:
    """Scalar parameter specification (``u32``, ``i32``, ``u64``, ``f32``) for :class:`TypedPtxKernel`."""

    def __init__(self, ptx_kind: str, *, numel_of: str | None = None) -> None:
        if ptx_kind not in ("u32", "i32", "u64", "f32", "f64"):
            raise ValueError(f"Unsupported scalar PTX param kind {ptx_kind!r}; expected u32/i32/u64/f32/f64")
        self.ptx_kind = ptx_kind
        self.numel_of = numel_of

    def numel(self, ref_param: str) -> "ScalarParam":
        return ScalarParam(self.ptx_kind, numel_of=ref_param)

    def ptx_type(self) -> str:
        return f".{self.ptx_kind}"


u32 = ScalarParam("u32")
i32 = ScalarParam("i32")
u64 = ScalarParam("u64")
f32 = ScalarParam("f32")
f64 = ScalarParam("f64")


class _GridSpec:
    """Declarative launch-grid specification builders."""

    @staticmethod
    def elementwise(count_param: str, *, block: int = 256) -> Callable[[dict[str, Any]], tuple[tuple[int, int, int], tuple[int, int, int]]]:
        blk = int(block)
        if blk <= 0 or blk > 1024:
            raise ValueError(f"block must be in 1..1024, got {blk}")

        def _compute(bound: dict[str, Any]) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
            n = int(bound[count_param])
            return (((n + blk - 1) // blk, 1, 1), (blk, 1, 1))

        return _compute


grid = _GridSpec()


class Sig:
    """Ordered PTX ``.param`` signature generating headers and validating launch args with fix hints."""

    def __init__(self, **params: In | Out | ScalarParam) -> None:
        self.params: dict[str, In | Out | ScalarParam] = dict(params)

    def param_header_lines(self) -> list[str]:
        return [f"    .param {spec.ptx_type()} p_{name}" for name, spec in self.params.items()]

    def validate_and_bind(self, args: tuple[Any, ...], kwargs: dict[str, Any], *, fn_name: str) -> tuple[dict[str, Any], list[Any], Any]:
        names = list(self.params)
        bound: dict[str, Any] = {}
        explicit_names = [n for n, sp in self.params.items() if not (isinstance(sp, ScalarParam) and sp.numel_of is not None)]
        if len(args) > len(explicit_names):
            raise TypeError(f"{fn_name}: expected at most {len(explicit_names)} positional args ({explicit_names}), got {len(args)}")
        for name, val in zip(explicit_names, args, strict=False):
            bound[name] = val
        for k, v in kwargs.items():
            if k not in self.params:
                raise TypeError(f"{fn_name}: unexpected argument {k!r}; valid parameters: {names}")
            if k in bound:
                raise TypeError(f"{fn_name}: multiple values for argument {k!r}")
            bound[k] = v

        # Derive .numel() scalar parameters automatically
        for name, spec in self.params.items():
            if isinstance(spec, ScalarParam) and spec.numel_of is not None and name not in bound:
                ref = bound.get(spec.numel_of)
                if ref is None:
                    raise TypeError(f"{fn_name}: cannot derive {name!r} from missing tensor {spec.numel_of!r}")
                bound[name] = int(ref.numel())

        ref_tensor: Any = None
        ref_dev_idx: int | None = None
        seen_out_ptrs: list[tuple[str, int, int]] = []
        launch_args: list[Any] = []
        for name, spec in self.params.items():
            if name not in bound:
                raise TypeError(f"{fn_name}: missing required argument {name!r}")
            val = bound[name]
            if isinstance(spec, (In, Out)):
                if not getattr(val, "is_cuda", False):
                    raise TypeError(f"{fn_name}: {name} must reside on CUDA. Fix: move it with {name}.to('cuda')")
                dev = getattr(val, "device", None)
                if isinstance(dev, str):
                    dev_idx: int | None = None
                    if ":" in dev:
                        tail = dev.rsplit(":", 1)[1]
                        dev_idx = int(tail) if tail.isdigit() else None
                else:
                    raw_idx = getattr(dev, "index", None)
                    dev_idx = int(raw_idx) if isinstance(raw_idx, int) and not isinstance(raw_idx, bool) else None
                if ref_dev_idx is not None and dev_idx is not None and int(dev_idx) != ref_dev_idx:
                    raise ValueError(
                        f"{fn_name}: {name} is on cuda:{dev_idx}, expected cuda:{ref_dev_idx}"
                    )
                if ref_dev_idx is None and dev_idx is not None:
                    ref_dev_idx = int(dev_idx)
                want_dt = dtype_name(spec.dtype)
                got_dt = dtype_name(val)
                if got_dt != want_dt:
                    raise TypeError(
                        f"{fn_name}: {name} expected {want_dt}, got {got_dt}. "
                        f"Fix: convert explicitly via sleek.ops.cast({name}, sleek.{want_dt}) or {name}.cpu().to(sleek.{want_dt})"
                    )
                if spec.contiguous and hasattr(val, "is_contiguous") and not val.is_contiguous():
                    raise ValueError(
                        f"{fn_name}: {name} expected contiguous tensor, got strided {tuple(val.stride())}. "
                        f"Fix: call sleek.ops.copy_strided({name}) or {name}.contiguous()"
                    )
                ptr = int(val.data_ptr())
                if spec.align > 1 and (ptr & (spec.align - 1)) != 0:
                    raise ValueError(f"{fn_name}: {name} data_ptr {hex(ptr)} is not {spec.align}-byte aligned")
                if isinstance(spec, Out):
                    if getattr(val, "_ro", False):
                        raise ValueError(f"{fn_name}: output {name} is read-only. Fix: pass a writable output buffer")
                    if spec.like is not None:
                        ref_like = bound[spec.like]
                        if tuple(val.shape) != tuple(ref_like.shape):
                            raise ValueError(
                                f"{fn_name}: output {name} shape {tuple(val.shape)} != {spec.like} shape {tuple(ref_like.shape)}"
                            )
                    lo, hi = _tensor_storage_span(val)
                    for prev_n, prev_lo, prev_hi in seen_out_ptrs:
                        if prev_lo < hi and lo < prev_hi:
                            raise ValueError(f"{fn_name}: output {name} aliases output {prev_n}")
                    for alias_n in spec.no_alias:
                        if alias_n in bound:
                            other = bound[alias_n]
                            if hasattr(other, "data_ptr") and hasattr(other, "numel"):
                                o_lo, o_hi = _tensor_storage_span(other)
                                if o_lo < hi and lo < o_hi:
                                    raise ValueError(f"{fn_name}: output {name} must not alias {alias_n}")
                    seen_out_ptrs.append((name, lo, hi))
                if ref_tensor is None:
                    ref_tensor = val
                launch_args.append(val)
            else:
                launch_args.append((spec.ptx_kind, float(val) if spec.ptx_kind in ("f32", "f64") else int(val)))
        return bound, launch_args, ref_tensor


class TypedPtxKernel:
    """Ergonomic escape-hatch launcher wrapping :class:`NativeKernel` with :class:`Sig` checks.

    Compiles with ``lint=True`` and ``allow_spill=False`` by default, caches via
    :func:`sleek.ptx.get_native_kernel`, and resolves the active stream automatically.
    """

    def __init__(
        self,
        body_fn: Callable[[str], str],
        *,
        name: str | None = None,
        sig: Sig | dict[str, In | Out | ScalarParam],
        launch: Callable[[dict[str, Any]], tuple[tuple[int, int, int], tuple[int, int, int]]],
        namespace: str = "typed_ptx",
        shared_mem: int = 0,
        lint: bool = True,
        allow_spill: bool = False,
    ) -> None:
        self._body_fn = body_fn
        self.name = name or body_fn.__name__
        self.sig = sig if isinstance(sig, Sig) else Sig(**sig)
        self._launch = launch
        self.namespace = namespace
        self.shared_mem = int(shared_mem)
        self.lint = bool(lint)
        self.allow_spill = bool(allow_spill)

    def _compile_for(self, target: str) -> NativeKernel:
        import hashlib

        from ._ptxas import compile_ptx_to_cubin, get_native_kernel

        ptx_src = self._body_fn(target)
        body_sha = hashlib.sha256(ptx_src.encode("utf-8")).hexdigest()[:24]

        def _build() -> bytes:
            cubin, _ = compile_ptx_to_cubin(
                ptx_src,
                target=target,
                allow_spill=self.allow_spill,
                lint=self.lint,
            )
            return cubin

        return get_native_kernel(
            self.namespace,
            (self.name, self._body_fn.__module__, self._body_fn.__qualname__, body_sha, target, self.lint, self.allow_spill),
            self.name,
            _build,
        )

    def __call__(self, *args: Any, target: str | None = None, stream: Any = None, **kwargs: Any) -> Any:
        from .._hosted_launch import _is_torch_tensor, _record_torch_tensors_stream
        from ..target import resolve_target

        bound, launch_args, ref_tensor = self.sig.validate_and_bind(args, kwargs, fn_name=self.name)
        eff_target = str(resolve_target(target))
        tensor_objs = [bound[n] for n, sp in self.sig.params.items() if isinstance(sp, (In, Out))]
        stream_ref = ref_tensor
        if stream is None and len(tensor_objs) > 1:
            if not (_is_torch_tensor(stream_ref) and getattr(stream_ref, "is_cuda", True)):
                for t in tensor_objs[1:]:
                    if _is_torch_tensor(t) and getattr(t, "is_cuda", True):
                        stream_ref = t
                        break
        nk = self._compile_for(eff_target)
        g, b = self._launch(bound)
        eff_stream = _resolve_stream_fn()(ref=stream_ref, stream=stream)
        if tensor_objs:
            stream_h = _stream_handle_or_none(eff_stream)
            if stream_h is None:
                from .. import _native

                stream_h = int(_native.current_stream_handle())
            _record_torch_tensors_stream(tuple(tensor_objs), stream_h, device=getattr(stream_ref, "device", None))
        nk.launch(grid=g, block=b, args=launch_args, smem=self.shared_mem, stream=eff_stream)
        outs = [bound[n] for n, sp in self.sig.params.items() if isinstance(sp, Out)]
        return outs[0] if len(outs) == 1 else tuple(outs) if outs else None


def _stream_handle_or_none(stream_obj: Any) -> int | None:
    """Extract integer CUDA stream handle from ``sleek.cuda.Stream``, ``_native.Stream``, or torch stream."""
    if stream_obj is None:
        return None
    cs = getattr(stream_obj, "cuda_stream", None)
    if cs is not None:
        return int(cs)
    raw_s = getattr(stream_obj, "_s", None)
    if raw_s is not None:
        rh = getattr(raw_s, "handle", None)
        if rh is not None:
            return int(rh)
    h = getattr(stream_obj, "handle", None)
    return int(h) if h is not None else None


def typed_ptx(
    fn: Callable[[str], str] | None = None,
    *,
    name: str | None = None,
    sig: Sig | dict[str, In | Out | ScalarParam],
    launch: Callable[[dict[str, Any]], tuple[tuple[int, int, int], tuple[int, int, int]]],
    namespace: str = "typed_ptx",
    shared_mem: int = 0,
    lint: bool = True,
    allow_spill: bool = False,
):
    """Decorator wrapping a raw-PTX body in :class:`TypedPtxKernel` (escape hatch over ``NativeKernel``)."""

    def _wrap(f: Callable[[str], str]) -> TypedPtxKernel:
        return TypedPtxKernel(
            f,
            name=name,
            sig=sig,
            launch=launch,
            namespace=namespace,
            shared_mem=shared_mem,
            lint=lint,
            allow_spill=allow_spill,
        )

    return _wrap(fn) if fn is not None else _wrap
