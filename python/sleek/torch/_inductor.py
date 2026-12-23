# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Official TorchInductor ``CustomGraphPass`` lowering eligible FX ops to ``sleek.torch`` custom ops.

Integrates cleanly via ``torch._inductor.config.post_grad_custom_post_pass`` (avoiding PyTorch's
unstable internal ``register_lowering`` API) and deterministically pattern-matches & lowers:
  - ``aten._scaled_mm`` -> ``torch.ops.sleek.fp8_blockwise_gemm``
  - ``aten._grouped_mm`` / ``aten._scaled_grouped_mm`` -> ``torch.ops.sleek.fp8_blockwise_grouped_gemm``
  - ``aten.rms_norm`` -> ``torch.ops.sleek.rms_norm_fwd``
  - ``silu(gate) * up`` (fused or decomposed ``gate * sigmoid(gate) * up``) -> ``torch.ops.sleek.swiglu_fwd``
  - SDPA (``aten.scaled_dot_product_attention`` & ``aten._scaled_dot_product_*_attention``) on
    Blackwell (``sm_120*`` / ``sm_121*`` / ``sm_100*`` / ``sm_103*``) -> ``torch.ops.sleek.inductor_sdpa_fwd``
"""
from __future__ import annotations

import contextlib
import hashlib
import math
import operator
from collections.abc import Iterable, Iterator
from typing import Any

from ._attention import attention as _sleek_attention
from ._batch_invariant import is_batch_invariant_enabled
from ._common import (
    _CACHE_LOCK,
    _assume_const,
    _check_cuda_same_device,
    torch,
)
from ._fused import _ensure_fused_custom_ops
from ._primitives import _ensure_primitive_custom_ops

try:
    from torch._inductor.custom_graph_pass import (
        CustomGraphPass as _CustomGraphPassBase,
        get_hash_for_files as _inductor_get_hash_for_files,
    )
except Exception:  # pragma: no cover

    class _CustomGraphPassBase:  # type: ignore[no-redef]
        def __call__(self, graph: torch.fx.Graph) -> None:
            raise NotImplementedError

        def uuid(self) -> Any:
            return None

    def _inductor_get_hash_for_files(paths: tuple[str, ...], extra: str = "") -> bytes:
        h = hashlib.sha256(extra.encode("utf-8"))
        for p in paths:
            with open(p, "rb") as fh:
                h.update(fh.read())
        return h.digest()


ALL_INDUCTOR_OPS: frozenset[str] = frozenset({"scaled_mm", "grouped_mm", "rms_norm", "swiglu", "sdpa"})
_BLACKWELL_SDPA_PREFIXES = ("sm_120", "sm_121", "sm_100", "sm_103")
_INDUCTOR_OPS_READY = False
_PASS_INSTALL_LOCK = _CACHE_LOCK
_PREVIOUS_POST_PASS: Any = None
_HAS_SAVED_POST_PASS = False


@_assume_const
def _ensure_inductor_custom_ops() -> None:
    """Register Inductor-facing ``sleek::inductor_sdpa_fwd`` custom op alongside fused & primitive ops."""
    global _INDUCTOR_OPS_READY
    _ensure_fused_custom_ops()
    _ensure_primitive_custom_ops()
    if _INDUCTOR_OPS_READY:
        return
    with _CACHE_LOCK:
        if _INDUCTOR_OPS_READY:
            return

        @torch.library.custom_op("sleek::inductor_sdpa_fwd", mutates_args=())
        def _inductor_sdpa_fwd(
            q: torch.Tensor,
            k: torch.Tensor,
            v: torch.Tensor,
            is_causal: bool,
            scale: float,
            has_scale: bool,
            target: str,
        ) -> torch.Tensor:
            return _sleek_attention(
                q,
                k,
                v,
                causal=bool(is_causal),
                scale=(float(scale) if has_scale else None),
                target=target or None,
            )

        @_inductor_sdpa_fwd.register_fake
        def _inductor_sdpa_fwd_fake(
            q: torch.Tensor,
            k: torch.Tensor,
            v: torch.Tensor,
            is_causal: bool,
            scale: float,
            has_scale: bool,
            target: str,
        ) -> torch.Tensor:
            del is_causal, scale, has_scale, target
            _check_cuda_same_device((("q", q), ("k", k), ("v", v)), "sleek.torch.inductor_sdpa_fwd", allow_meta=True)
            return q.new_empty(q.shape)

        def _inductor_sdpa_setup(ctx: Any, inputs: tuple[Any, ...], output: torch.Tensor) -> None:
            del output
            q, k, v, is_causal, scale, has_scale, target = inputs
            ctx.save_for_backward(q, k, v)
            ctx.is_causal = bool(is_causal)
            ctx.scale = float(scale)
            ctx.has_scale = bool(has_scale)
            ctx.target = str(target)

        def _inductor_sdpa_bwd(ctx: Any, grad_out: torch.Tensor):
            q, k, v = ctx.saved_tensors
            with torch.enable_grad():
                q_req = q.detach().requires_grad_(bool(ctx.needs_input_grad[0]))
                k_req = k.detach().requires_grad_(bool(ctx.needs_input_grad[1]))
                v_req = v.detach().requires_grad_(bool(ctx.needs_input_grad[2]))
                out = _sleek_attention(
                    q_req,
                    k_req,
                    v_req,
                    causal=ctx.is_causal,
                    scale=(ctx.scale if ctx.has_scale else None),
                    target=ctx.target or None,
                )
                req_tensors = [
                    t for t, need in ((q_req, ctx.needs_input_grad[0]), (k_req, ctx.needs_input_grad[1]), (v_req, ctx.needs_input_grad[2])) if need
                ]
                grads = torch.autograd.grad(out, req_tensors, grad_out) if req_tensors else ()
            it = iter(grads)
            dq = next(it) if ctx.needs_input_grad[0] else None
            dk = next(it) if ctx.needs_input_grad[1] else None
            dv = next(it) if ctx.needs_input_grad[2] else None
            return dq, dk, dv, None, None, None, None

        _inductor_sdpa_fwd.register_autograd(_inductor_sdpa_bwd, setup_context=_inductor_sdpa_setup)
        _INDUCTOR_OPS_READY = True


def _node_val(node: Any) -> torch.Tensor | None:
    if not isinstance(node, torch.fx.Node):
        return None
    val = node.meta.get("val")
    if isinstance(val, torch.Tensor):
        return val
    ex = node.meta.get("example_value")
    if isinstance(ex, torch.Tensor):
        return ex
    return None


def _is_eligible_device(tensor: torch.Tensor | None, *, allow_cpu: bool) -> bool:
    if tensor is None:
        return True
    dt = tensor.device.type
    if dt in ("cuda", "meta"):
        return True
    return allow_cpu and dt == "cpu"


def _is_blackwell_target(target: str | None) -> bool:
    if target:
        t = str(target).strip().lower()
        return any(t.startswith(p) for p in _BLACKWELL_SDPA_PREFIXES)
    if torch.cuda.is_available():
        try:
            maj, min_ = torch.cuda.get_device_capability()
            return (maj == 10 and min_ in (0, 3)) or (maj == 12 and min_ in (0, 1))
        except Exception:
            return False
    return False


def _is_target(node: torch.fx.Node, *targets: Any) -> bool:
    if node.op != "call_function":
        return False
    for tgt in targets:
        if tgt is not None and node.target == tgt:
            return True
    return False


def _safe_aten(name: str, overload: str = "default") -> Any:
    op = getattr(torch.ops.aten, name, None)
    if op is None:
        return None
    return getattr(op, overload, op)


def _ceil_128(n: int) -> int:
    return (int(n) + 127) // 128


def _int_shape(t: torch.Tensor | None) -> tuple[int, ...] | None:
    if t is None:
        return None
    try:
        return tuple(int(d) for d in t.shape)
    except Exception:
        return None


def _maybe_propagate_meta(src: torch.fx.Node, dst: torch.fx.Node) -> None:
    if "val" in src.meta:
        dst.meta["val"] = src.meta["val"]
    if "example_value" in src.meta:
        dst.meta["example_value"] = src.meta["example_value"]


class SleekInductorPass(_CustomGraphPassBase):
    """Official TorchInductor ``CustomGraphPass`` lowering eligible FX patterns to ``sleek.torch``.

    Compatible with ``torch._inductor.config.post_grad_custom_post_pass``.
    """

    def __init__(
        self,
        *,
        enabled_ops: Iterable[str] | None = None,
        target: str | None = None,
        grouped_mm_bf16_to_fp8: bool = True,
        allow_cpu_rewrite: bool = False,
    ) -> None:
        if enabled_ops is None:
            ops = frozenset(ALL_INDUCTOR_OPS)
        else:
            ops = frozenset(str(o) for o in enabled_ops)
            unknown = ops - ALL_INDUCTOR_OPS
            if unknown:
                raise ValueError(
                    f"SleekInductorPass: unknown enabled_ops {sorted(unknown)}; "
                    f"supported ops: {sorted(ALL_INDUCTOR_OPS)}"
                )
        self.enabled_ops: frozenset[str] = ops
        self.target: str = str(target or "")
        self.grouped_mm_bf16_to_fp8: bool = bool(grouped_mm_bf16_to_fp8)
        self.allow_cpu_rewrite: bool = bool(allow_cpu_rewrite)
        self.stats: dict[str, int] = {k: 0 for k in sorted(ALL_INDUCTOR_OPS)}
        self.stats["total_rewrites"] = 0

    def reset_stats(self) -> None:
        for k in self.stats:
            self.stats[k] = 0

    def uuid(self) -> bytes:
        """Return a deterministic, picklable cache key for TorchInductor's FX graph cache."""
        extra = (
            f"sleek_inductor_v1|ops={','.join(sorted(self.enabled_ops))}|"
            f"target={self.target}|gmm_fp8={int(self.grouped_mm_bf16_to_fp8)}|"
            f"cpu={int(self.allow_cpu_rewrite)}|bi={int(is_batch_invariant_enabled())}"
        )
        return _inductor_get_hash_for_files((__file__,), extra=extra)

    def _effective_blockwise_backend(self) -> str:
        return "warp_mma" if is_batch_invariant_enabled() else "auto"

    def _rewrite_rms_norm(self, graph: torch.fx.Graph) -> int:
        aten_rms = _safe_aten("rms_norm")
        aten_contig = _safe_aten("contiguous")
        aten_view = _safe_aten("reshape")
        f_rms = getattr(torch.nn.functional, "rms_norm", None)
        count = 0
        for node in list(graph.nodes):
            if not _is_target(node, aten_rms, f_rms):
                continue
            args = node.args
            kwargs = node.kwargs
            if len(args) < 2:
                continue
            x_node = args[0]
            norm_shape = args[1]
            w_node = args[2] if len(args) >= 3 else kwargs.get("weight")
            eps = args[3] if len(args) >= 4 else kwargs.get("eps")
            if w_node is None or not isinstance(x_node, torch.fx.Node) or not isinstance(w_node, torch.fx.Node):
                continue
            if not isinstance(norm_shape, (list, tuple)) or len(norm_shape) != 1:
                continue
            x_val = _node_val(x_node)
            w_val = _node_val(w_node)
            if not _is_eligible_device(x_val, allow_cpu=self.allow_cpu_rewrite):
                continue
            if x_val is not None:
                if x_val.ndim < 2 or x_val.dtype not in (torch.bfloat16, torch.float16, torch.float32):
                    continue
                x_sh = _int_shape(x_val)
                if x_sh is None or x_sh[-1] != int(norm_shape[0]):
                    continue
            if w_val is not None and (w_val.ndim != 1 or w_val.dtype not in (torch.bfloat16, torch.float16, torch.float32)):
                continue
            eff_eps = float(eps) if eps is not None else 1e-5
            with graph.inserting_before(node):
                x_c = graph.call_function(aten_contig, (x_node,))
                w_c = graph.call_function(aten_contig, (w_node,))
                need_reshape = x_val is not None and x_val.ndim != 2
                if need_reshape:
                    x_sh = _int_shape(x_val)
                    assert x_sh is not None
                    x_2d = graph.call_function(aten_view, (x_c, [-1, x_sh[-1]]))
                else:
                    x_2d = x_c
                rms_out = graph.call_function(
                    torch.ops.sleek.rms_norm_fwd.default,
                    (x_2d, w_c, eff_eps, self.target),
                )
                y_2d = graph.call_function(operator.getitem, (rms_out, 0))
                if need_reshape:
                    x_sh = _int_shape(x_val)
                    assert x_sh is not None
                    final_y = graph.call_function(aten_view, (y_2d, list(x_sh)))
                else:
                    final_y = y_2d
                _maybe_propagate_meta(node, final_y)
                node.replace_all_uses_with(final_y)
            graph.erase_node(node)
            count += 1
        return count

    def _match_silu_mul_pair(self, mul_node: torch.fx.Node) -> tuple[torch.fx.Node, torch.fx.Node, list[torch.fx.Node]] | None:
        aten_mul = _safe_aten("mul", "Tensor")
        aten_silu = _safe_aten("silu")
        aten_sigmoid = _safe_aten("sigmoid")
        f_silu = torch.nn.functional.silu
        if not _is_target(mul_node, aten_mul, operator.mul, torch.mul):
            return None
        if len(mul_node.args) != 2:
            return None
        lhs, rhs = mul_node.args
        if not isinstance(lhs, torch.fx.Node) or not isinstance(rhs, torch.fx.Node):
            return None

        # Pattern A: mul(silu(gate), up) or mul(up, silu(gate))
        for silu_cand, up_node in ((lhs, rhs), (rhs, lhs)):
            if _is_target(silu_cand, aten_silu, f_silu) and len(silu_cand.users) == 1:
                if len(silu_cand.args) >= 1 and isinstance(silu_cand.args[0], torch.fx.Node):
                    return silu_cand.args[0], up_node, [silu_cand]

        # Pattern B (post-grad decomposed silu): mul(mul(gate, sigmoid(gate)), up)
        for inner_cand, up_node in ((lhs, rhs), (rhs, lhs)):
            if _is_target(inner_cand, aten_mul, operator.mul, torch.mul) and len(inner_cand.users) == 1:
                if len(inner_cand.args) == 2:
                    a, b = inner_cand.args
                    if isinstance(a, torch.fx.Node) and isinstance(b, torch.fx.Node):
                        if _is_target(b, aten_sigmoid, torch.sigmoid) and len(b.users) == 1 and b.args == (a,):
                            return a, up_node, [inner_cand, b]
                        if _is_target(a, aten_sigmoid, torch.sigmoid) and len(a.users) == 1 and a.args == (b,):
                            return b, up_node, [inner_cand, a]
        return None

    def _rewrite_swiglu(self, graph: torch.fx.Graph) -> int:
        aten_contig = _safe_aten("contiguous")
        aten_view = _safe_aten("reshape")
        count = 0
        for node in list(graph.nodes):
            if node.graph is None:
                continue
            matched = self._match_silu_mul_pair(node)
            if matched is None:
                continue
            gate_node, up_node, dead_nodes = matched
            g_val = _node_val(gate_node)
            u_val = _node_val(up_node)
            if not _is_eligible_device(g_val, allow_cpu=self.allow_cpu_rewrite):
                continue
            if not _is_eligible_device(u_val, allow_cpu=self.allow_cpu_rewrite):
                continue
            if g_val is not None and u_val is not None:
                if g_val.dtype != u_val.dtype or g_val.dtype not in (torch.bfloat16, torch.float16, torch.float32):
                    continue
                if tuple(g_val.shape) != tuple(u_val.shape) or g_val.ndim < 1:
                    continue
            with graph.inserting_before(node):
                g_c = graph.call_function(aten_contig, (gate_node,))
                u_c = graph.call_function(aten_contig, (up_node,))
                g_sh = _int_shape(g_val)
                need_reshape = g_sh is not None and len(g_sh) != 2
                if need_reshape:
                    assert g_sh is not None
                    g_2d = graph.call_function(aten_view, (g_c, [-1, g_sh[-1]]))
                    u_2d = graph.call_function(aten_view, (u_c, [-1, g_sh[-1]]))
                else:
                    g_2d, u_2d = g_c, u_c
                sw_out = graph.call_function(
                    torch.ops.sleek.swiglu_fwd.default,
                    (g_2d, u_2d, self.target),
                )
                if need_reshape:
                    assert g_sh is not None
                    final_out = graph.call_function(aten_view, (sw_out, list(g_sh)))
                else:
                    final_out = sw_out
                _maybe_propagate_meta(node, final_out)
                node.replace_all_uses_with(final_out)
            graph.erase_node(node)
            for dn in dead_nodes:
                if len(dn.users) == 0:
                    graph.erase_node(dn)
            count += 1
        return count

    def _rewrite_scaled_mm(self, graph: torch.fx.Graph) -> int:
        aten_scaled_mm = _safe_aten("_scaled_mm")
        aten_transpose = _safe_aten("transpose", "int")
        aten_contig = _safe_aten("contiguous")
        aten_add = _safe_aten("add", "Tensor")
        fp8_dt = getattr(torch, "float8_e4m3fn", None)
        if aten_scaled_mm is None or fp8_dt is None:
            return 0
        count = 0
        for node in list(graph.nodes):
            if not _is_target(node, aten_scaled_mm):
                continue
            args = node.args
            kwargs = node.kwargs
            if len(args) < 4:
                continue
            a_node, b_node, sa_node, sb_node = args[0], args[1], args[2], args[3]
            bias_node = args[4] if len(args) >= 5 else kwargs.get("bias")
            scale_result = args[5] if len(args) >= 6 else kwargs.get("scale_result")
            out_dtype = args[6] if len(args) >= 7 else kwargs.get("out_dtype")
            if scale_result is not None:
                continue
            if not all(isinstance(n, torch.fx.Node) for n in (a_node, b_node, sa_node, sb_node)):
                continue
            a_val = _node_val(a_node)
            b_val = _node_val(b_node)
            sa_val = _node_val(sa_node)
            sb_val = _node_val(sb_node)
            if not _is_eligible_device(a_val, allow_cpu=self.allow_cpu_rewrite):
                continue
            if out_dtype is None:
                eff_out_str = "bfloat16"
            elif out_dtype == torch.bfloat16:
                eff_out_str = "bfloat16"
            elif out_dtype == torch.float32:
                eff_out_str = "float32"
            else:
                continue
            transpose_sb = False
            if a_val is not None and b_val is not None and sa_val is not None and sb_val is not None:
                if a_val.dtype != fp8_dt or b_val.dtype != fp8_dt:
                    continue
                if sa_val.dtype != torch.float32 or sb_val.dtype != torch.float32:
                    continue
                a_sh = _int_shape(a_val)
                b_sh = _int_shape(b_val)
                sa_sh = _int_shape(sa_val)
                sb_sh = _int_shape(sb_val)
                if a_sh is None or b_sh is None or sa_sh is None or sb_sh is None:
                    continue
                if len(a_sh) != 2 or len(b_sh) != 2 or a_sh[1] != b_sh[0]:
                    continue
                m, k = a_sh
                n = b_sh[1]
                kb, nb = _ceil_128(k), _ceil_128(n)
                if sa_sh != (m, kb):
                    continue
                if sb_sh == (nb, kb):
                    transpose_sb = False
                elif sb_sh == (kb, nb):
                    transpose_sb = True
                else:
                    continue
            with graph.inserting_before(node):
                a_c = graph.call_function(aten_contig, (a_node,))
                sa_c = graph.call_function(aten_contig, (sa_node,))
                b_t = graph.call_function(aten_transpose, (b_node, 0, 1))
                b_tc = graph.call_function(aten_contig, (b_t,))
                if transpose_sb:
                    sb_t = graph.call_function(aten_transpose, (sb_node, 0, 1))
                    sb_c = graph.call_function(aten_contig, (sb_t,))
                else:
                    sb_c = graph.call_function(aten_contig, (sb_node,))
                mm_out = graph.call_function(
                    torch.ops.sleek.fp8_blockwise_gemm.default,
                    (
                        a_c,
                        sa_c,
                        b_tc,
                        sb_c,
                        eff_out_str,
                        self._effective_blockwise_backend(),
                        -1,
                        -1,
                        self.target,
                    ),
                )
                if bias_node is not None:
                    final_out = graph.call_function(aten_add, (mm_out, bias_node))
                else:
                    final_out = mm_out
                _maybe_propagate_meta(node, final_out)
                node.replace_all_uses_with(final_out)
            graph.erase_node(node)
            count += 1
        return count

    def _rewrite_grouped_mm(self, graph: torch.fx.Graph) -> int:
        aten_grouped_mm = _safe_aten("_grouped_mm")
        aten_scaled_grouped_mm = _safe_aten("_scaled_grouped_mm")
        aten_transpose = _safe_aten("transpose", "int")
        aten_contig = _safe_aten("contiguous")
        aten_pad = _safe_aten("constant_pad_nd")
        aten_add = _safe_aten("add", "Tensor")
        fp8_dt = getattr(torch, "float8_e4m3fn", None)
        if aten_grouped_mm is None and aten_scaled_grouped_mm is None:
            return 0
        count = 0
        for node in list(graph.nodes):
            is_scaled = aten_scaled_grouped_mm is not None and _is_target(node, aten_scaled_grouped_mm)
            is_dense_gmm = aten_grouped_mm is not None and _is_target(node, aten_grouped_mm)
            if not (is_scaled or is_dense_gmm):
                continue
            args = node.args
            kwargs = node.kwargs
            if is_scaled:
                if len(args) < 5 or fp8_dt is None:
                    continue
                a_node, b_node, sa_node, sb_node, offs_node = args[0], args[1], args[2], args[3], args[4]
                bias_node = args[5] if len(args) >= 6 else kwargs.get("bias")
                out_dtype = args[7] if len(args) >= 8 else kwargs.get("out_dtype")
            else:
                if not self.grouped_mm_bf16_to_fp8 or len(args) < 2:
                    continue
                a_node, b_node = args[0], args[1]
                offs_node = args[2] if len(args) >= 3 else kwargs.get("offs")
                bias_node = args[3] if len(args) >= 4 else kwargs.get("bias")
                out_dtype = args[4] if len(args) >= 5 else kwargs.get("out_dtype")
                sa_node = None
                sb_node = None

            if offs_node is None or not isinstance(a_node, torch.fx.Node) or not isinstance(b_node, torch.fx.Node):
                continue
            if not isinstance(offs_node, torch.fx.Node):
                continue
            a_val = _node_val(a_node)
            b_val = _node_val(b_node)
            offs_val = _node_val(offs_node)
            if not _is_eligible_device(a_val, allow_cpu=self.allow_cpu_rewrite):
                continue
            if out_dtype is None:
                eff_out_str = "bfloat16"
            elif out_dtype == torch.bfloat16:
                eff_out_str = "bfloat16"
            elif out_dtype == torch.float32:
                eff_out_str = "float32"
            else:
                continue
            if a_val is not None and b_val is not None:
                a_sh = _int_shape(a_val)
                b_sh = _int_shape(b_val)
                if a_sh is None or b_sh is None or len(a_sh) != 2 or len(b_sh) != 3:
                    continue
                if a_sh[1] != b_sh[1]:
                    continue
                if is_scaled:
                    if a_val.dtype != fp8_dt or b_val.dtype != fp8_dt:
                        continue
                else:
                    if a_val.dtype not in (torch.bfloat16, torch.float32) or b_val.dtype not in (
                        torch.bfloat16,
                        torch.float32,
                    ):
                        continue
            if offs_val is not None and (offs_val.ndim != 1 or offs_val.dtype != torch.int32):
                continue

            with graph.inserting_before(node):
                # PyTorch _grouped_mm passes offs[E] (cumulative ends); Sleek expects CSR expert_offsets[E + 1] starting at 0.
                offs_c = graph.call_function(aten_contig, (offs_node,))
                csr_offs = graph.call_function(aten_pad, (offs_c, [1, 0], 0))
                b_t = graph.call_function(aten_transpose, (b_node, 1, 2))
                b_tc = graph.call_function(aten_contig, (b_t,))
                a_c = graph.call_function(aten_contig, (a_node,))
                if is_scaled:
                    assert sa_node is not None and sb_node is not None
                    sa_c = graph.call_function(aten_contig, (sa_node,))
                    sb_val = _node_val(sb_node)
                    b_sh = _int_shape(b_val)
                    sb_sh = _int_shape(sb_val)
                    if b_sh is not None and sb_sh is not None and sb_sh == (b_sh[0], _ceil_128(b_sh[1]), _ceil_128(b_sh[2])):
                        sb_t = graph.call_function(aten_transpose, (sb_node, 1, 2))
                        sb_c = graph.call_function(aten_contig, (sb_t,))
                    else:
                        sb_c = graph.call_function(aten_contig, (sb_node,))
                    aq_node, saq_node = a_c, sa_c
                    bq_node, sbq_node = b_tc, sb_c
                else:
                    q_a = graph.call_function(torch.ops.sleek.quantize_fp8_1x128.default, (a_c, 1e-12, self.target))
                    aq_node = graph.call_function(operator.getitem, (q_a, 0))
                    saq_node = graph.call_function(operator.getitem, (q_a, 1))
                    q_b = graph.call_function(torch.ops.sleek.quantize_fp8_128x128.default, (b_tc, 1e-12, self.target))
                    bq_node = graph.call_function(operator.getitem, (q_b, 0))
                    sbq_node = graph.call_function(operator.getitem, (q_b, 1))
                gmm_out = graph.call_function(
                    torch.ops.sleek.fp8_blockwise_grouped_gemm.default,
                    (
                        aq_node,
                        saq_node,
                        bq_node,
                        sbq_node,
                        csr_offs,
                        eff_out_str,
                        self._effective_blockwise_backend(),
                        -1,
                        -1,
                        self.target,
                    ),
                )
                if bias_node is not None:
                    final_out = graph.call_function(aten_add, (gmm_out, bias_node))
                else:
                    final_out = gmm_out
                _maybe_propagate_meta(node, final_out)
                node.replace_all_uses_with(final_out)
            graph.erase_node(node)
            count += 1
        return count

    def _rewrite_sdpa(self, graph: torch.fx.Graph) -> int:
        if not _is_blackwell_target(self.target or None):
            return 0
        aten_sdpa = _safe_aten("scaled_dot_product_attention")
        f_sdpa = torch.nn.functional.scaled_dot_product_attention
        aten_flash = _safe_aten("_scaled_dot_product_flash_attention")
        aten_eff = _safe_aten("_scaled_dot_product_efficient_attention")
        aten_cudnn = _safe_aten("_scaled_dot_product_cudnn_attention")
        aten_contig = _safe_aten("contiguous")
        count = 0
        for node in list(graph.nodes):
            is_high_sdpa = _is_target(node, aten_sdpa, f_sdpa)
            is_low_sdpa = _is_target(node, aten_flash, aten_eff, aten_cudnn)
            if not (is_high_sdpa or is_low_sdpa):
                continue
            args = node.args
            kwargs = node.kwargs
            if len(args) < 3:
                continue
            q_node, k_node, v_node = args[0], args[1], args[2]
            if not all(isinstance(n, torch.fx.Node) for n in (q_node, k_node, v_node)):
                continue

            if is_high_sdpa:
                attn_mask = args[3] if len(args) >= 4 else kwargs.get("attn_mask")
                dropout_p = args[4] if len(args) >= 5 else kwargs.get("dropout_p", 0.0)
                is_causal = args[5] if len(args) >= 6 else kwargs.get("is_causal", False)
                scale = kwargs.get("scale", args[6] if len(args) >= 7 else None)
                if attn_mask is not None or float(dropout_p) != 0.0:
                    continue
            else:
                # Low-level post-grad SDPA returns a tuple whose 0th item is output.
                # Only rewrite when all users solely read element 0 (output).
                if not node.users or any(
                    u.op != "call_function" or u.target != operator.getitem or len(u.args) != 2 or u.args[1] != 0
                    for u in node.users
                ):
                    continue
                dropout_p = kwargs.get("dropout_p", args[3] if len(args) >= 4 else 0.0)
                is_causal = kwargs.get("is_causal", args[4] if len(args) >= 5 else False)
                scale = kwargs.get("scale")
                attn_mask = kwargs.get("attn_bias")
                if attn_mask is not None or float(dropout_p) != 0.0:
                    continue

            q_val, k_val, v_val = _node_val(q_node), _node_val(k_node), _node_val(v_node)
            if not _is_eligible_device(q_val, allow_cpu=self.allow_cpu_rewrite):
                continue
            if q_val is not None and k_val is not None and v_val is not None:
                if q_val.ndim != 4 or k_val.ndim != 4 or v_val.ndim != 4:
                    continue
                if q_val.dtype != torch.bfloat16 or k_val.dtype != torch.bfloat16 or v_val.dtype != torch.bfloat16:
                    continue
                q_sh = _int_shape(q_val)
                if q_sh is None or q_sh[-1] not in (64, 128, 256):
                    continue

            has_scale = scale is not None
            scale_f = float(scale) if has_scale else (
                1.0 / math.sqrt(float(q_val.shape[-1])) if q_val is not None else 0.0
            )
            with graph.inserting_before(node):
                q_c = graph.call_function(aten_contig, (q_node,))
                k_c = graph.call_function(aten_contig, (k_node,))
                v_c = graph.call_function(aten_contig, (v_node,))
                sdpa_out = graph.call_function(
                    torch.ops.sleek.inductor_sdpa_fwd.default,
                    (q_c, k_c, v_c, bool(is_causal), scale_f, has_scale, self.target),
                )
            if is_high_sdpa:
                _maybe_propagate_meta(node, sdpa_out)
                node.replace_all_uses_with(sdpa_out)
                graph.erase_node(node)
            else:
                users = list(node.users)
                for u in users:
                    _maybe_propagate_meta(u, sdpa_out)
                    u.replace_all_uses_with(sdpa_out)
                    graph.erase_node(u)
                graph.erase_node(node)
            count += 1
        return count

    def __call__(self, graph: torch.fx.Graph) -> None:
        """Deterministically rewrite eligible FX nodes in ``graph`` to ``sleek.torch`` custom ops."""
        _ensure_inductor_custom_ops()
        self.reset_stats()
        total = 0
        if "rms_norm" in self.enabled_ops:
            n = self._rewrite_rms_norm(graph)
            self.stats["rms_norm"] = n
            total += n
        if "swiglu" in self.enabled_ops:
            n = self._rewrite_swiglu(graph)
            self.stats["swiglu"] = n
            total += n
        if "scaled_mm" in self.enabled_ops:
            n = self._rewrite_scaled_mm(graph)
            self.stats["scaled_mm"] = n
            total += n
        if "grouped_mm" in self.enabled_ops:
            n = self._rewrite_grouped_mm(graph)
            self.stats["grouped_mm"] = n
            total += n
        if "sdpa" in self.enabled_ops:
            n = self._rewrite_sdpa(graph)
            self.stats["sdpa"] = n
            total += n
        self.stats["total_rewrites"] = total
        if total > 0:
            graph.eliminate_dead_code()
            graph.lint()


def get_installed_inductor_pass() -> SleekInductorPass | None:
    """Return the currently installed ``SleekInductorPass`` on ``torch._inductor.config``, if any."""
    import torch._inductor.config as inductor_cfg

    cur = getattr(inductor_cfg, "post_grad_custom_post_pass", None)
    if isinstance(cur, SleekInductorPass):
        return cur
    if isinstance(cur, (list, tuple)):
        for p in cur:
            if isinstance(p, SleekInductorPass):
                return p
    return None


def install_inductor_pass(
    enabled_ops: Iterable[str] | None = None,
    *,
    target: str | None = None,
    grouped_mm_bf16_to_fp8: bool = True,
    allow_cpu_rewrite: bool = False,
) -> SleekInductorPass:
    """Install ``SleekInductorPass`` into ``torch._inductor.config.post_grad_custom_post_pass``.

    Preserves any pre-existing non-Sleek custom post-pass and replaces any prior ``SleekInductorPass``.
    """
    global _PREVIOUS_POST_PASS, _HAS_SAVED_POST_PASS
    import torch._inductor.config as inductor_cfg

    _ensure_inductor_custom_ops()
    pass_obj = SleekInductorPass(
        enabled_ops=enabled_ops,
        target=target,
        grouped_mm_bf16_to_fp8=grouped_mm_bf16_to_fp8,
        allow_cpu_rewrite=allow_cpu_rewrite,
    )
    with _PASS_INSTALL_LOCK:
        cur = getattr(inductor_cfg, "post_grad_custom_post_pass", None)
        if not _HAS_SAVED_POST_PASS:
            _PREVIOUS_POST_PASS = cur
            _HAS_SAVED_POST_PASS = True
        if cur is None or isinstance(cur, SleekInductorPass):
            inductor_cfg.post_grad_custom_post_pass = pass_obj
        elif isinstance(cur, (list, tuple)):
            others = [p for p in cur if not isinstance(p, SleekInductorPass)]
            inductor_cfg.post_grad_custom_post_pass = [*others, pass_obj]
        else:
            inductor_cfg.post_grad_custom_post_pass = [cur, pass_obj]
    return pass_obj


def uninstall_inductor_pass() -> bool:
    """Remove any installed ``SleekInductorPass`` from ``torch._inductor.config.post_grad_custom_post_pass``."""
    global _PREVIOUS_POST_PASS, _HAS_SAVED_POST_PASS
    import torch._inductor.config as inductor_cfg

    with _PASS_INSTALL_LOCK:
        cur = getattr(inductor_cfg, "post_grad_custom_post_pass", None)
        removed = False
        if isinstance(cur, SleekInductorPass):
            inductor_cfg.post_grad_custom_post_pass = _PREVIOUS_POST_PASS if _HAS_SAVED_POST_PASS else None
            removed = True
        elif isinstance(cur, (list, tuple)):
            others = [p for p in cur if not isinstance(p, SleekInductorPass)]
            if len(others) != len(cur):
                removed = True
                if not others:
                    inductor_cfg.post_grad_custom_post_pass = None
                elif len(others) == 1:
                    inductor_cfg.post_grad_custom_post_pass = others[0]
                else:
                    inductor_cfg.post_grad_custom_post_pass = others
        if _HAS_SAVED_POST_PASS:
            _PREVIOUS_POST_PASS = None
            _HAS_SAVED_POST_PASS = False
        return removed


@contextlib.contextmanager
def inductor_pass_context(
    enabled_ops: Iterable[str] | None = None,
    *,
    target: str | None = None,
    grouped_mm_bf16_to_fp8: bool = True,
    allow_cpu_rewrite: bool = False,
) -> Iterator[SleekInductorPass]:
    """Scoped context manager installing ``SleekInductorPass`` and restoring config on exit."""
    pass_obj = install_inductor_pass(
        enabled_ops=enabled_ops,
        target=target,
        grouped_mm_bf16_to_fp8=grouped_mm_bf16_to_fp8,
        allow_cpu_rewrite=allow_cpu_rewrite,
    )
    try:
        yield pass_obj
    finally:
        uninstall_inductor_pass()


__all__ = [
    "ALL_INDUCTOR_OPS",
    "SleekInductorPass",
    "get_installed_inductor_pass",
    "inductor_pass_context",
    "install_inductor_pass",
    "uninstall_inductor_pass",
]
