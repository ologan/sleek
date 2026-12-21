# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""``sleek.torch.wrap_kernel``: wrap any ``@kernel`` / ``CompiledKernel`` as a differentiable ``torch.library.custom_op``."""
from __future__ import annotations

import keyword
from typing import Any, Callable, Sequence

from .._compile import CompiledKernel, compile as _sleek_compile
from ._common import _SLEEK_TO_TORCH_DT, torch


def _match_bwd_name(arg_name: str, candidates: Sequence[str], *, single_aliases: tuple[str, ...]) -> str | None:
    for c in candidates:
        if arg_name in (f"d_{c}", f"d{c}", f"grad_{c}"):
            return c
    if len(candidates) == 1 and arg_name in single_aliases:
        return candidates[0]
    return None


def _format_sig(arg_defs: Sequence[dict[str, Any]]) -> str:
    return ", ".join(
        f"{a['name']}: {'int' if a['dtype'] in ('int32', 'uint32', 'int64') else 'float'}"
        if a["kind"] == "number"
        else f"{a['name']}: torch.Tensor"
        for a in arg_defs
    )


def _synthesize_custom_op(
    op_name: str,
    arg_defs: Sequence[dict[str, Any]],
    ck: CompiledKernel,
    *,
    out_names: Sequence[str] | None = None,
    alloc_fn: Callable[[dict[str, Any]], dict[str, torch.Tensor]] | None = None,
    mutates_args: tuple[str, ...] = (),
):
    """Synthesize and register a typed ``torch.library.custom_op`` + ``register_fake`` for ``ck``."""
    sig = _format_sig(arg_defs)
    arg_names = [a["name"] for a in arg_defs]
    arg_dict = "{" + ", ".join(f"{n!r}: {n}" for n in arg_names) + "}"
    ns_exec: dict[str, Any] = {"torch": torch, "_ck": ck}
    if alloc_fn is None:
        body = (
            f"def _impl({sig}) -> None:\n"
            f"    _ck(**{arg_dict})\n"
            f"def _fake({sig}) -> None:\n"
            f"    return None\n"
        )
    else:
        assert out_names is not None
        req = tuple(out_names)
        ret_type = "torch.Tensor" if len(req) == 1 else f"tuple[{', '.join('torch.Tensor' for _ in req)}]"
        ret_expr = f"_outs[{req[0]!r}]" if len(req) == 1 else f"({', '.join(f'_outs[{n!r}]' for n in req)})"
        ns_exec["_alloc"] = alloc_fn
        body = (
            f"def _impl({sig}) -> {ret_type}:\n"
            f"    _in = {arg_dict}\n"
            f"    _outs = _alloc(_in)\n"
            f"    _ck(**_in, **_outs)\n"
            f"    return {ret_expr}\n"
            f"def _fake({sig}) -> {ret_type}:\n"
            f"    _outs = _alloc({arg_dict})\n"
            f"    return {ret_expr}\n"
        )
    exec(body, ns_exec)  # noqa: S102 — outside _core/, pure torch.library signature synthesis
    op = torch.library.custom_op(op_name, ns_exec["_impl"], mutates_args=mutates_args)
    op.register_fake(ns_exec["_fake"])
    return op


def _make_setup_context(
    in_names: Sequence[str],
    in_tensor_names: Sequence[str],
    in_scalar_names: Sequence[str],
    req_outs: tuple[str, ...],
):
    def _setup(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
        in_map = dict(zip(in_names, inputs, strict=True))
        out_tuple = (output,) if len(req_outs) == 1 else tuple(output)
        out_map = dict(zip(req_outs, out_tuple, strict=True))
        saved_t = [in_map[n] for n in in_tensor_names] + [out_map[n] for n in req_outs]
        ctx.save_for_backward(*saved_t)
        ctx._scalars = {n: in_map[n] for n in in_scalar_names}

    return _setup


def wrap_kernel(
    prog_or_compiled: Any,
    *,
    target: str | None = None,
    op_name: str | None = None,
    allow_spill: bool = False,
    outputs: Sequence[str] | None = None,
    output_shapes: Callable[[dict[str, torch.Tensor]], dict[str, tuple[int, ...]]] | None = None,
    backward: Any = None,
):
    """Wrap any Sleek ``@kernel`` ``Program``, catalog name, or ``CompiledKernel`` for ``torch.compile``.

    Two modes:
      1. **In-place mutating mode (default, ``outputs=None``):** registers a void
         ``torch.library.custom_op`` mutating manifest outputs in-place: ``fn(a=a, b=b, c=c)``.
      2. **Returning & differentiable mode (``outputs=("y", ...)``):** allocates & returns the
         named output tensor(s) (with optional ``output_shapes(in_tensors) -> {out: shape}``), and
         when ``backward`` is provided (either a Sleek ``@kernel`` / ``CompiledKernel`` OR a Python
         callable ``(saved_tensors, grad_outputs) -> {in_name: grad}``), automatically registers
         ``torch.library.custom_op`` + ``register_fake`` + ``register_autograd`` for full
         ``loss.backward()`` and ``torch.compile(fullgraph=True)`` support.
    """
    ck = (
        prog_or_compiled
        if isinstance(prog_or_compiled, CompiledKernel)
        else _sleek_compile(prog_or_compiled, target=target, allow_spill=allow_spill)
    )
    if not isinstance(ck, CompiledKernel):
        raise TypeError(f"wrap_kernel expects a Program, catalog name, or CompiledKernel, got {type(ck).__name__}")

    man = ck.manifest
    arg_defs = list(man["arguments"])
    out_defs = [a for a in arg_defs if a.get("role") not in ("input", "scalar_in")]
    out_names = [a["name"] for a in out_defs]
    arg_names = [a["name"] for a in arg_defs]
    safe_name = (op_name or f"sleek::{ck.name}_{ck.artifact.cache_key[:10]}").replace("-", "_")
    if "::" not in safe_name:
        safe_name = f"sleek::{safe_name}"

    ns, name_only = safe_name.split("::", 1)
    if not (ns.isidentifier() and name_only.isidentifier()):
        raise ValueError(f"wrap_kernel: invalid custom_op name {safe_name!r} (expected '<ident>::<ident>')")
    for n in arg_names:
        if not n.isidentifier() or keyword.iskeyword(n):
            raise ValueError(f"wrap_kernel: unsafe or non-identifier argument name {n!r}")

    # Mode 1: In-place void wrapper
    if outputs is None:
        if backward is not None:
            raise ValueError("wrap_kernel: pass outputs=(...) alongside backward=... to register autograd")
        existing = getattr(getattr(torch.ops, ns, None), name_only, None)
        op = (
            existing
            if existing is not None
            else _synthesize_custom_op(safe_name, arg_defs, ck, mutates_args=tuple(out_names))
        )

        def _caller(**kwargs: Any) -> None:
            op(*[kwargs[n] for n in arg_names])

        _caller.compiled = ck  # type: ignore[attr-defined]
        _caller.op_name = safe_name  # type: ignore[attr-defined]
        return _caller

    # Mode 2: Returning & optionally differentiable custom_op wrapper
    req_outs = tuple(outputs)
    if not req_outs:
        raise ValueError("wrap_kernel: outputs must be a non-empty sequence of output argument names")
    out_by_name = {a["name"]: a for a in out_defs}
    for on in req_outs:
        if on not in out_by_name:
            raise ValueError(f"wrap_kernel: output {on!r} not in kernel outputs {out_names}")
    in_defs = [a for a in arg_defs if a["name"] not in set(req_outs)]
    in_names = [a["name"] for a in in_defs]
    in_tensor_names = [a["name"] for a in in_defs if a["kind"] != "number"]
    in_scalar_names = [a["name"] for a in in_defs if a["kind"] == "number"]
    if not in_tensor_names:
        raise ValueError("wrap_kernel: returning mode requires at least one tensor input")

    ret_op_name = safe_name if op_name else f"{safe_name}_ret"
    r_ns, r_name = ret_op_name.split("::", 1)
    out_torch_dtypes = {on: _SLEEK_TO_TORCH_DT[out_by_name[on]["dtype"]] for on in req_outs}

    def _infer_out_tensors(in_map: dict[str, Any]) -> dict[str, torch.Tensor]:
        t_inputs = {n: in_map[n] for n in in_tensor_names}
        ref_t = t_inputs[in_tensor_names[0]]
        sh_map = output_shapes(t_inputs) if output_shapes is not None else {}
        return {
            on: ref_t.new_empty(tuple(sh_map[on]) if on in sh_map else tuple(ref_t.shape), dtype=out_torch_dtypes[on])
            for on in req_outs
        }

    existing_ret = getattr(getattr(torch.ops, r_ns, None), r_name, None)
    if existing_ret is None:
        ret_op = _synthesize_custom_op(
            ret_op_name,
            in_defs,
            ck,
            out_names=req_outs,
            alloc_fn=_infer_out_tensors,
            mutates_args=(),
        )
        if backward is not None:
            setup_fn = _make_setup_context(in_names, in_tensor_names, in_scalar_names, req_outs)
            if isinstance(backward, CompiledKernel) or hasattr(backward, "graph"):
                bck = (
                    backward
                    if isinstance(backward, CompiledKernel)
                    else _sleek_compile(backward, target=target, allow_spill=allow_spill)
                )
                b_args = list(bck.manifest["arguments"])
                b_in_defs = [a for a in b_args if a.get("role") in ("input", "scalar_in")]
                b_out_defs = [a for a in b_args if a.get("role") not in ("input", "scalar_in")]
                b_out_to_fwd_in: dict[str, str] = {}
                for ba in b_out_defs:
                    m_in = _match_bwd_name(ba["name"], in_tensor_names, single_aliases=("dx", "din"))
                    if m_in is None:
                        raise ValueError(
                            f"wrap_kernel: cannot match backward output {ba['name']!r} to forward inputs {in_tensor_names}"
                        )
                    b_out_to_fwd_in[ba["name"]] = m_in
                b_out_names = [a["name"] for a in b_out_defs]
                b_out_dtypes = {a["name"]: _SLEEK_TO_TORCH_DT[a["dtype"]] for a in b_out_defs}

                def _alloc_bwd_outs(b_in_map: dict[str, Any]) -> dict[str, torch.Tensor]:
                    ref_any = next(v for v in b_in_map.values() if isinstance(v, torch.Tensor))
                    return {
                        bn: ref_any.new_empty(
                            b_in_map[b_out_to_fwd_in[bn]].shape if b_out_to_fwd_in[bn] in b_in_map else ref_any.shape,
                            dtype=b_out_dtypes[bn],
                        )
                        for bn in b_out_names
                    }

                bwd_op = _synthesize_custom_op(
                    f"{ret_op_name}_bwd",
                    b_in_defs,
                    bck,
                    out_names=b_out_names,
                    alloc_fn=_alloc_bwd_outs,
                    mutates_args=(),
                )

                def _bwd_k(ctx: Any, *grad_outs: torch.Tensor):
                    saved = ctx.saved_tensors
                    n_it = len(in_tensor_names)
                    s_in = dict(zip(in_tensor_names, saved[:n_it], strict=True))
                    s_out = dict(zip(req_outs, saved[n_it:], strict=True))
                    g_map = dict(zip(req_outs, grad_outs, strict=True))
                    call_vals: list[Any] = []
                    for ba in b_in_defs:
                        bn = ba["name"]
                        if ba["kind"] == "number":
                            call_vals.append(ctx._scalars[bn])
                        elif bn in s_in:
                            call_vals.append(s_in[bn].contiguous())
                        elif bn in s_out:
                            call_vals.append(s_out[bn].contiguous())
                        else:
                            m_out = _match_bwd_name(bn, req_outs, single_aliases=("dy", "dout"))
                            if m_out is None:
                                raise ValueError(f"wrap_kernel: cannot bind backward input {bn!r}")
                            call_vals.append(g_map[m_out].contiguous())
                    res = bwd_op(*call_vals)
                    res_t = (res,) if len(b_out_names) == 1 else tuple(res)
                    grad_by_in = {b_out_to_fwd_in[bn]: val for bn, val in zip(b_out_names, res_t, strict=True)}
                    return tuple(grad_by_in.get(n, None) for n in in_names)

                ret_op.register_autograd(_bwd_k, setup_context=setup_fn)
            elif callable(backward):

                def _bwd_fn(ctx: Any, *grad_outs: torch.Tensor):
                    saved = ctx.saved_tensors
                    n_it = len(in_tensor_names)
                    saved_dict: dict[str, Any] = dict(ctx._scalars)
                    saved_dict.update(zip(in_tensor_names, saved[:n_it], strict=True))
                    saved_dict.update(zip(req_outs, saved[n_it:], strict=True))
                    grad_dict = dict(zip(req_outs, grad_outs, strict=True))
                    g_in = backward(saved_dict, grad_dict)
                    return tuple(g_in.get(n, None) for n in in_names)

                ret_op.register_autograd(_bwd_fn, setup_context=setup_fn)
            else:
                raise TypeError(
                    f"wrap_kernel: backward must be a Program, CompiledKernel, or callable, got {type(backward).__name__}"
                )
    else:
        ret_op = existing_ret

    def _ret_caller(*args: Any, **kwargs: Any):
        if args and kwargs:
            raise TypeError(f"wrap_kernel({ck.name!r}): pass positional OR keyword args, not both")
        if args:
            if len(args) != len(in_names):
                raise TypeError(f"wrap_kernel({ck.name!r}): expected {len(in_names)} args ({in_names}), got {len(args)}")
            ordered = list(args)
        else:
            ordered = [kwargs[n] for n in in_names]
        return ret_op(*ordered)

    _ret_caller.compiled = ck  # type: ignore[attr-defined]
    _ret_caller.op_name = ret_op_name  # type: ignore[attr-defined]
    return _ret_caller


__all__ = ["wrap_kernel"]
