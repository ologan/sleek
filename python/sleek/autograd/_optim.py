# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Static-arena, 100% CUDA-Graph-capturable Blackwell ``AdamW`` optimizer with fused global grad-norm clipping."""
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from .._compile import compile as _sleek_compile
from ..arena import Arena, Layout


def _dsl_type(dt_name: str):
    from ..dsl import BF16, F16, F32

    if dt_name == "bfloat16":
        return BF16
    if dt_name == "float16":
        return F16
    if dt_name == "float32":
        return F32
    raise TypeError(f"sleek.autograd.AdamW: unsupported dtype {dt_name!r}")


def _to_2d(t):
    if t.dim() == 2:
        return t
    if t.dim() == 1:
        return t.view(1, int(t.shape[0]))
    return t.view(int(math.prod(t.shape[:-1])), int(t.shape[-1]))


def _make_row_sumsq_kernel(
    cache: dict[tuple[Any, ...], Any],
    *,
    dt_g: str,
    rows: int,
    cols: int,
    target: str | None,
    allow_spill: bool,
):
    """Per-row sum of squares ``row_sq[r] = sum_c g[r, c]^2`` (reduction family, dynamic shape)."""
    key = ("row_sumsq", dt_g)
    if key in cache:
        return cache[key]
    from ..dsl import F32, dims, ex, f32, kernel

    M, N = dims(M=rows, N=cols)
    TG = _dsl_type(dt_g)

    @kernel(name=f"ag_row_sumsq_{dt_g}")
    def fn(g: TG[M, N]):
        gv = f32(g)
        s = ex.sum(gv * gv)
        return {"row_sq": F32(s)}

    compiled = _sleek_compile(fn, target=target, allow_spill=allow_spill)
    cache[key] = compiled
    return compiled


def _make_sum_1d_kernel(
    cache: dict[tuple[Any, ...], Any],
    *,
    cols: int,
    target: str | None,
    allow_spill: bool,
):
    """Reduce a 1-row FP32 vector ``(1, cols)`` to scalar ``(1,)``."""
    key = ("sum_1d_f32",)
    if key in cache:
        return cache[key]
    from ..dsl import F32, dims, ex, f32, kernel

    R, C = dims(R=1, C=cols)

    @kernel(name="ag_opt_sum1d_f32")
    def fn(x: F32[R, C]):
        s = ex.sum(f32(x))
        return {"y": F32(s)}

    compiled = _sleek_compile(fn, target=target, allow_spill=allow_spill)
    cache[key] = compiled
    return compiled


def _make_accum_scalar_kernel(
    cache: dict[tuple[Any, ...], Any],
    *,
    target: str | None,
    allow_spill: bool,
):
    """1-element in-place scalar accumulation ``acc[0] += x[0]``."""
    key = ("accum_scalar",)
    if key in cache:
        return cache[key]
    from ..dsl import F32, dims, f32, kernel

    R, C = dims(R=1, C=1)

    @kernel(
        name="ag_opt_accum_scalar",
        inplace={"acc_out": "acc"},
        pins=[({"elems_per_thread": 1}, "1-elem scalar accum")],
    )
    def fn(acc: F32[R, C], x: F32[R, C]):
        s = f32(acc) + f32(x)
        return {"acc_out": F32(s)}

    compiled = _sleek_compile(fn, target=target, allow_spill=allow_spill)
    cache[key] = compiled
    return compiled


def _make_tick_kernel(
    cache: dict[tuple[Any, ...], Any],
    *,
    with_clip: bool,
    target: str | None,
    allow_spill: bool,
):
    """1-element GPU kernel advancing ``(b1^t, b2^t)``, ``(inv_bc1, inv_bc2)``, and optional global clip scale."""
    key = ("adamw_tick", with_clip)
    if key in cache:
        return cache[key]
    from ..dsl import F32, dims, ex, f32, kernel

    R, C = dims(R=1, C=1)

    if with_clip:

        @kernel(
            name="ag_adamw_tick_clip",
            inplace={"b1p_out": "b1p", "b2p_out": "b2p"},
            pins=[({"elems_per_thread": 1}, "1-elem scalar tick+clip")],
        )
        def fn(
            b1p: F32[R, C],
            b2p: F32[R, C],
            total_sq: F32[R, C],
            b1: F32.scalar,
            b2: F32.scalar,
            max_norm: F32.scalar,
        ):
            nb1 = f32(b1p) * b1
            nb2 = f32(b2p) * b2
            ib1 = 1.0 / (1.0 - nb1)
            ib2 = 1.0 / (1.0 - nb2)
            gn = ex.sqrt(f32(total_sq))
            cs = ex.where(gn > max_norm, max_norm / (gn + 1e-6), 1.0)
            return {
                "b1p_out": F32(nb1),
                "b2p_out": F32(nb2),
                "inv_bc1": F32(ib1),
                "inv_bc2": F32(ib2),
                "grad_norm": F32(gn),
                "clip_scale": F32(cs),
            }

    else:

        @kernel(
            name="ag_adamw_tick",
            inplace={"b1p_out": "b1p", "b2p_out": "b2p"},
            pins=[({"elems_per_thread": 1}, "1-elem scalar tick")],
        )
        def fn(b1p: F32[R, C], b2p: F32[R, C], b1: F32.scalar, b2: F32.scalar):
            nb1 = f32(b1p) * b1
            nb2 = f32(b2p) * b2
            ib1 = 1.0 / (1.0 - nb1)
            ib2 = 1.0 / (1.0 - nb2)
            return {"b1p_out": F32(nb1), "b2p_out": F32(nb2), "inv_bc1": F32(ib1), "inv_bc2": F32(ib2)}

    compiled = _sleek_compile(fn, target=target, allow_spill=allow_spill)
    cache[key] = compiled
    return compiled


def _make_adamw_kernel(
    cache: dict[tuple[Any, ...], Any],
    *,
    dt_p: str,
    dt_g: str,
    has_master: bool,
    narrow: bool,
    target: str | None,
    allow_spill: bool,
):
    key = ("adamw_dev_clip", dt_p, dt_g, has_master, narrow)
    if key in cache:
        return cache[key]

    from ..dsl import F32, dims, dt, ex, f32, kernel, round_to

    M, N = dims(M=1, N=4 if not narrow else 1)
    TP = _dsl_type(dt_p)
    TG = _dsl_type(dt_g)
    pins = [({"elems_per_thread": 1}, "narrow width")] if narrow else ()
    sfx = f"{dt_p}_{dt_g}{'_m' if has_master else ''}{'_s1' if narrow else ''}"

    if has_master:

        @kernel(
            name=f"ag_adamw_devc_{sfx}",
            inplace={"w_out": "w", "m_out": "m", "v_out": "v"},
            pins=pins,
        )
        def fn(
            w: F32[M, N],
            g: TG[M, N],
            m: F32[M, N],
            v: F32[M, N],
            lr: F32.device_scalar,
            inv_bc1: F32.device_scalar,
            inv_bc2: F32.device_scalar,
            clip_scale: F32.device_scalar,
            wd: F32.scalar,
            b1: F32.scalar,
            b2: F32.scalar,
            eps: F32.scalar,
        ):
            wv = f32(w)
            gv = f32(g) * clip_scale
            mv = b1 * f32(m) + (1.0 - b1) * gv
            vv = b2 * f32(v) + (1.0 - b2) * (gv * gv)
            m_hat = mv * inv_bc1
            v_hat = vv * inv_bc2
            w_new = wv * (1.0 - lr * wd) - lr * (m_hat / (ex.sqrt(v_hat) + eps))
            if dt_p == "bfloat16":
                p_new = TP(round_to(w_new, dt.bf16))
            elif dt_p == "float16":
                p_new = TP(round_to(w_new, dt.f16))
            else:
                p_new = TP(w_new)
            return {"p_out": p_new, "w_out": F32(w_new), "m_out": F32(mv), "v_out": F32(vv)}

    else:

        @kernel(
            name=f"ag_adamw_devc_{sfx}",
            inplace={"p_out": "p", "m_out": "m", "v_out": "v"},
            pins=pins,
        )
        def fn(
            p: TP[M, N],
            g: TG[M, N],
            m: F32[M, N],
            v: F32[M, N],
            lr: F32.device_scalar,
            inv_bc1: F32.device_scalar,
            inv_bc2: F32.device_scalar,
            clip_scale: F32.device_scalar,
            wd: F32.scalar,
            b1: F32.scalar,
            b2: F32.scalar,
            eps: F32.scalar,
        ):
            pv = f32(p)
            gv = f32(g) * clip_scale
            mv = b1 * f32(m) + (1.0 - b1) * gv
            vv = b2 * f32(v) + (1.0 - b2) * (gv * gv)
            m_hat = mv * inv_bc1
            v_hat = vv * inv_bc2
            p_new = pv * (1.0 - lr * wd) - lr * (m_hat / (ex.sqrt(v_hat) + eps))
            if dt_p == "bfloat16":
                p_out = TP(round_to(p_new, dt.bf16))
            elif dt_p == "float16":
                p_out = TP(round_to(p_new, dt.f16))
            else:
                p_out = TP(p_new)
            return {"p_out": p_out, "m_out": F32(mv), "v_out": F32(vv)}

    compiled = _sleek_compile(fn, target=target, allow_spill=allow_spill)
    cache[key] = compiled
    return compiled


def _make_cast_to_f32_kernel(
    cache: dict[tuple[Any, ...], Any],
    *,
    dt_in: str,
    narrow: bool,
    target: str | None,
    allow_spill: bool,
):
    key = ("cast_f32", dt_in, narrow)
    if key in cache:
        return cache[key]
    from ..dsl import F32, dims, f32, kernel

    M, N = dims(M=1, N=4 if not narrow else 1)
    TI = _dsl_type(dt_in)
    pins = [({"elems_per_thread": 1}, "narrow width")] if narrow else ()

    @kernel(name=f"ag_init_master_{dt_in}{'_s1' if narrow else ''}", pins=pins)
    def fn(x: TI[M, N]):
        return {"y": F32(f32(x))}

    compiled = _sleek_compile(fn, target=target, allow_spill=allow_spill)
    cache[key] = compiled
    return compiled


class AdamW:
    """Static-arena, 100% CUDA-Graph-capturable decoupled AdamW optimizer with optional fused global grad-norm clipping.

    Allocates first-moment ``m``, second-moment ``v``, optional FP32 ``master`` weights, and 16-byte-aligned
    device-side scalar state ``(lr, b1^t, b2^t, inv_bc1, inv_bc2, grad_norm, clip_scale)`` in static
    ``sleek.arena.Arena`` buffers. When ``max_grad_norm`` is set, computes the global L2 gradient norm
    completely on GPU and fuses ``g * clip_scale`` inside the AdamW update kernel with zero extra gradient
    passes, zero host syncs, and full ``CUDAGraph`` capture compatibility.
    """

    def __init__(
        self,
        params: dict[str, Any],
        *,
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        max_grad_norm: float | None = None,
        master_weights: bool = True,
        target: str | None = None,
        allow_spill: bool = False,
    ) -> None:
        import sleek

        if not params:
            raise ValueError("AdamW requires at least one parameter")
        if max_grad_norm is not None and float(max_grad_norm) <= 0.0:
            raise ValueError(f"max_grad_norm must be > 0, got {max_grad_norm}")
        self.params = dict(params)
        self.lr = float(lr)
        self.beta1 = float(betas[0])
        self.beta2 = float(betas[1])
        self.eps = float(eps)
        self.weight_decay = float(weight_decay)
        self.max_grad_norm = None if max_grad_norm is None else float(max_grad_norm)
        self.master_weights = bool(master_weights)
        self.target = target
        self.allow_spill = bool(allow_spill)
        self.step_count = 0
        self._last_np_grad_norm = 0.0
        self._kernels: dict[tuple[Any, ...], Any] = {}
        self._bound_key: tuple[int, ...] | None = None
        self._bound_clip_ops: list[Any] = []
        self._bound_tick: Any = None
        self._bound_updates: list[Any] = []

        first = next(iter(self.params.values()))
        self.is_numpy = isinstance(first, np.ndarray)
        self.param_names = tuple(self.params.keys())

        if self.is_numpy:
            self._np_m = {k: np.zeros(v.shape, dtype=np.float64) for k, v in self.params.items()}
            self._np_v = {k: np.zeros(v.shape, dtype=np.float64) for k, v in self.params.items()}
            self._np_master = {k: np.asarray(v, dtype=np.float64).copy() for k, v in self.params.items()}
            self.arena = None
            self._scalar_arena = None
            self._row_sq_buf = None
            self.state_bytes = sum(int(v.size) * 8 * 3 for v in self.params.values())
            return

        # Allocate m, v (and optional FP32 master weights) in one static contiguous Arena
        layout_items = [(k, tuple(int(d) for d in v.shape)) for k, v in self.params.items()]
        self.layout = Layout([("params", layout_items)], align=16)
        need_master = self.master_weights and any(str(v.dtype.name) != "float32" for v in self.params.values())
        roles = {"m": sleek.float32, "v": sleek.float32}
        if need_master:
            roles["master"] = sleek.float32
        self.arena = Arena(self.layout, roles, device="cuda")
        self.arena.storage("m").fill_(0.0)
        self.arena.storage("v").fill_(0.0)
        self._has_master = need_master

        # Allocate 16-byte-aligned device scalars in one contiguous Arena
        sc_items = [
            ("lr", (1,)),
            ("b1p", (1,)),
            ("b2p", (1,)),
            ("inv_bc1", (1,)),
            ("inv_bc2", (1,)),
            ("grad_norm", (1,)),
            ("clip_scale", (1,)),
            ("total_sq", (1,)),
            ("param_sq", (1,)),
        ]
        sc_layout = Layout([("scalars", sc_items)], align=16)
        self._scalar_arena = Arena(sc_layout, {"s": sleek.float32}, device="cuda")
        self._s_lr = self._scalar_arena.view("s", "lr")
        self._s_b1p = self._scalar_arena.view("s", "b1p")
        self._s_b2p = self._scalar_arena.view("s", "b2p")
        self._s_inv_bc1 = self._scalar_arena.view("s", "inv_bc1")
        self._s_inv_bc2 = self._scalar_arena.view("s", "inv_bc2")
        self._s_grad_norm = self._scalar_arena.view("s", "grad_norm")
        self._s_clip_scale = self._scalar_arena.view("s", "clip_scale")
        self._s_total_sq = self._scalar_arena.view("s", "total_sq")
        self._s_param_sq = self._scalar_arena.view("s", "param_sq")
        self._s_lr.fill_(self.lr)
        self._s_b1p.fill_(1.0)
        self._s_b2p.fill_(1.0)
        self._s_inv_bc1.fill_(1.0)
        self._s_inv_bc2.fill_(1.0)
        self._s_grad_norm.fill_(0.0)
        self._s_clip_scale.fill_(1.0)
        self._s_total_sq.fill_(0.0)
        self._s_param_sq.fill_(0.0)

        self._row_sq_buf = None
        if self.max_grad_norm is not None:
            max_rows = max(int(_to_2d(v).shape[0]) for v in self.params.values())
            if max_rows > 1:
                self._row_sq_buf = sleek.zeros(max_rows, dtype=sleek.float32, device="cuda")

        self.state_bytes = self.estimate_state_bytes(
            {k: (tuple(int(d) for d in v.shape), str(v.dtype.name)) for k, v in self.params.items()},
            master_weights=self.master_weights,
            max_grad_norm=self.max_grad_norm,
        )

        if need_master:
            for nm, p in self.params.items():
                p2 = _to_2d(p)
                m2 = _to_2d(self.arena.view("master", nm))
                dt_p = str(p.dtype.name)
                if dt_p == "float32":
                    m2.copy_(p2)
                else:
                    narrow = (int(p2.shape[1]) % 4) != 0
                    ck = _make_cast_to_f32_kernel(
                        self._kernels,
                        dt_in=dt_p,
                        narrow=narrow,
                        target=self.target,
                        allow_spill=self.allow_spill,
                    )
                    ck(x=p2, y=m2)

    def set_lr(self, lr: float) -> None:
        """Update the learning rate on device (graph-safe; no CUDA graph recapture required)."""
        self.lr = float(lr)
        if not self.is_numpy:
            self._s_lr.fill_(self.lr)

    def grad_norm(self) -> float:
        """Return the last computed global L2 gradient norm (requires ``max_grad_norm`` to be set)."""
        if self.is_numpy:
            return float(self._last_np_grad_norm)
        return float(self._s_grad_norm.cpu().numpy().reshape(-1)[0])

    def reset_step_state(self) -> None:
        """Reset bias-correction step counter and device powers ``(b1^t, b2^t)`` to ``t = 0``."""
        self.step_count = 0
        if not self.is_numpy:
            self._s_b1p.fill_(1.0)
            self._s_b2p.fill_(1.0)
            self._s_inv_bc1.fill_(1.0)
            self._s_inv_bc2.fill_(1.0)
            self._s_grad_norm.fill_(0.0)
            self._s_clip_scale.fill_(1.0)

    @staticmethod
    def estimate_state_bytes(
        param_specs: dict[str, tuple[tuple[int, ...], str]],
        *,
        master_weights: bool = True,
        max_grad_norm: float | None = None,
    ) -> int:
        """Compute exact GPU optimizer state bytes (``m``, ``v``, optional FP32 ``master``, scalars, clip scratch)."""
        layout_items = [(k, tuple(int(d) for d in sh)) for k, (sh, _dt) in param_specs.items()]
        layout = Layout([("params", layout_items)], align=16)
        need_master = bool(master_weights) and any(str(dt) != "float32" for _sh, dt in param_specs.values())
        n_roles = 3 if need_master else 2
        sc_items = [
            ("lr", (1,)),
            ("b1p", (1,)),
            ("b2p", (1,)),
            ("inv_bc1", (1,)),
            ("inv_bc2", (1,)),
            ("grad_norm", (1,)),
            ("clip_scale", (1,)),
            ("total_sq", (1,)),
            ("param_sq", (1,)),
        ]
        sc_layout = Layout([("scalars", sc_items)], align=16)
        extra_bytes = 0
        if max_grad_norm is not None:
            max_rows = 1
            for sh, _dt in param_specs.values():
                if len(sh) >= 2:
                    rows = int(math.prod(sh[:-1]))
                else:
                    rows = 1
                if rows > max_rows:
                    max_rows = rows
            if max_rows > 1:
                extra_bytes = max_rows * 4
        return int(layout.total) * 4 * n_roles + int(sc_layout.total) * 4 + extra_bytes

    def explain(self) -> str:
        """Pure-CPU summary of optimizer state memory, layout, and hyperparameters."""
        clip_s = f", max_grad_norm={self.max_grad_norm:g}" if self.max_grad_norm is not None else ""
        return (
            f"AdamW(params={len(self.param_names)}, lr={self.lr:g}, betas=({self.beta1:g}, {self.beta2:g}), "
            f"wd={self.weight_decay:g}, eps={self.eps:g}{clip_s}, master_weights={self.master_weights}, "
            f"state_bytes={self.state_bytes:,} B ({self.state_bytes / (1 << 20):.3f} MiB))"
        )

    def prepare(self, grads: dict[str, Any]) -> None:
        """Compile and pre-bind all GPU ``Launch`` handles for ``grads`` without mutating weights or step state."""
        if self.is_numpy:
            return
        gkey = tuple(int(grads[nm].data_ptr()) for nm in self.param_names)
        if gkey == self._bound_key and self._bound_tick is not None:
            return

        clip_ops: list[Any] = []
        if self.max_grad_norm is not None:
            k_acc = _make_accum_scalar_kernel(self._kernels, target=self.target, allow_spill=self.allow_spill)
            tot_2d = self._s_total_sq.view(1, 1)
            psq_2d = self._s_param_sq.view(1, 1)
            bound_acc = k_acc.prepare(acc=tot_2d, x=psq_2d, acc_out=tot_2d)
            for nm in self.param_names:
                g2 = _to_2d(grads[nm])
                rows, cols = int(g2.shape[0]), int(g2.shape[1])
                dt_g = str(grads[nm].dtype.name)
                k_ss = _make_row_sumsq_kernel(
                    self._kernels, dt_g=dt_g, rows=rows, cols=cols, target=self.target, allow_spill=self.allow_spill
                )
                if rows == 1:
                    clip_ops.append(k_ss.prepare(g=g2, row_sq=self._s_param_sq))
                else:
                    rsq_slice = self._row_sq_buf[:rows]
                    k_s1 = _make_sum_1d_kernel(self._kernels, cols=rows, target=self.target, allow_spill=self.allow_spill)
                    clip_ops.append(k_ss.prepare(g=g2, row_sq=rsq_slice))
                    clip_ops.append(k_s1.prepare(x=rsq_slice.view(1, rows), y=self._s_param_sq))
                clip_ops.append(bound_acc)

        with_clip = self.max_grad_norm is not None
        tk = _make_tick_kernel(self._kernels, with_clip=with_clip, target=self.target, allow_spill=self.allow_spill)
        b1p_2d = self._s_b1p.view(1, 1)
        b2p_2d = self._s_b2p.view(1, 1)
        if with_clip:
            self._bound_tick = tk.prepare(
                b1p=b1p_2d,
                b2p=b2p_2d,
                total_sq=self._s_total_sq.view(1, 1),
                b1=self.beta1,
                b2=self.beta2,
                max_norm=float(self.max_grad_norm),
                b1p_out=b1p_2d,
                b2p_out=b2p_2d,
                inv_bc1=self._s_inv_bc1.view(1, 1),
                inv_bc2=self._s_inv_bc2.view(1, 1),
                grad_norm=self._s_grad_norm.view(1, 1),
                clip_scale=self._s_clip_scale.view(1, 1),
            )
        else:
            self._bound_tick = tk.prepare(
                b1p=b1p_2d,
                b2p=b2p_2d,
                b1=self.beta1,
                b2=self.beta2,
                b1p_out=b1p_2d,
                b2p_out=b2p_2d,
                inv_bc1=self._s_inv_bc1.view(1, 1),
                inv_bc2=self._s_inv_bc2.view(1, 1),
            )

        updates = []
        for nm in self.param_names:
            p = self.params[nm]
            g = grads[nm]
            p2 = _to_2d(p)
            g2 = _to_2d(g)
            m2 = _to_2d(self.arena.view("m", nm))
            v2 = _to_2d(self.arena.view("v", nm))
            dt_p = str(p.dtype.name)
            dt_g = str(g.dtype.name)
            use_master = self._has_master and dt_p != "float32"
            narrow = (int(p2.shape[1]) % 4) != 0
            k = _make_adamw_kernel(
                self._kernels,
                dt_p=dt_p,
                dt_g=dt_g,
                has_master=use_master,
                narrow=narrow,
                target=self.target,
                allow_spill=self.allow_spill,
            )
            if use_master:
                w2 = _to_2d(self.arena.view("master", nm))
                updates.append(
                    k.prepare(
                        w=w2,
                        g=g2,
                        m=m2,
                        v=v2,
                        lr=self._s_lr,
                        inv_bc1=self._s_inv_bc1,
                        inv_bc2=self._s_inv_bc2,
                        clip_scale=self._s_clip_scale,
                        wd=self.weight_decay,
                        b1=self.beta1,
                        b2=self.beta2,
                        eps=self.eps,
                        p_out=p2,
                        w_out=w2,
                        m_out=m2,
                        v_out=v2,
                    )
                )
            else:
                updates.append(
                    k.prepare(
                        p=p2,
                        g=g2,
                        m=m2,
                        v=v2,
                        lr=self._s_lr,
                        inv_bc1=self._s_inv_bc1,
                        inv_bc2=self._s_inv_bc2,
                        clip_scale=self._s_clip_scale,
                        wd=self.weight_decay,
                        b1=self.beta1,
                        b2=self.beta2,
                        eps=self.eps,
                        p_out=p2,
                        m_out=m2,
                        v_out=v2,
                    )
                )
        self._bound_clip_ops = clip_ops
        self._bound_updates = updates
        self._bound_key = gkey

    @staticmethod
    def precompile_kernels(
        param_specs: dict[str, tuple[tuple[int, ...], str]],
        grad_specs: dict[str, tuple[tuple[int, ...], str]] | None = None,
        *,
        target: str,
        max_grad_norm: float | None = None,
        master_weights: bool = True,
        allow_spill: bool = False,
    ) -> dict[tuple[Any, ...], Any]:
        """Precompile all ``AdamW`` GPU ``.so`` kernels on CPU for ``target`` without touching any GPU."""
        cache: dict[tuple[Any, ...], Any] = {}
        g_specs = grad_specs or param_specs
        with_clip = max_grad_norm is not None
        need_master = bool(master_weights) and any(dt != "float32" for _, dt in param_specs.values())
        _make_tick_kernel(cache, with_clip=with_clip, target=target, allow_spill=allow_spill)
        if with_clip:
            _make_accum_scalar_kernel(cache, target=target, allow_spill=allow_spill)
        for nm, (psh, dt_p) in param_specs.items():
            gsh, dt_g = g_specs[nm]
            cols = int(psh[-1])
            narrow = (cols % 4) != 0
            if need_master and dt_p != "float32":
                _make_cast_to_f32_kernel(cache, dt_in=dt_p, narrow=narrow, target=target, allow_spill=allow_spill)
            if with_clip:
                g_rows = int(math.prod(gsh[:-1])) if len(gsh) > 1 else 1
                g_cols = int(gsh[-1])
                _make_row_sumsq_kernel(cache, dt_g=dt_g, rows=g_rows, cols=g_cols, target=target, allow_spill=allow_spill)
                if g_rows > 1:
                    _make_sum_1d_kernel(cache, cols=g_rows, target=target, allow_spill=allow_spill)
            _make_adamw_kernel(
                cache,
                dt_p=dt_p,
                dt_g=dt_g,
                has_master=(need_master and dt_p != "float32"),
                narrow=narrow,
                target=target,
                allow_spill=allow_spill,
            )
        return cache

    def state_dict(self) -> dict[str, np.ndarray]:
        """Serialize optimizer state into a flat dict of pure NumPy arrays (zero pickle, zero PyTorch)."""
        if self.is_numpy:
            b1p = float(self.beta1**self.step_count) if self.step_count > 0 else 1.0
            b2p = float(self.beta2**self.step_count) if self.step_count > 0 else 1.0
            inv_bc1 = 1.0 / (1.0 - b1p) if self.step_count > 0 else 1.0
            inv_bc2 = 1.0 / (1.0 - b2p) if self.step_count > 0 else 1.0
            out: dict[str, np.ndarray] = {
                "step_count": np.array([self.step_count], dtype=np.int64),
                "lr": np.array([self.lr], dtype=np.float64),
                "b1p": np.array([b1p], dtype=np.float64),
                "b2p": np.array([b2p], dtype=np.float64),
                "inv_bc1": np.array([inv_bc1], dtype=np.float64),
                "inv_bc2": np.array([inv_bc2], dtype=np.float64),
                "grad_norm": np.array([self._last_np_grad_norm], dtype=np.float64),
            }
            for nm in self.param_names:
                out[f"m.{nm}"] = np.ascontiguousarray(self._np_m[nm], dtype=np.float64).copy()
                out[f"v.{nm}"] = np.ascontiguousarray(self._np_v[nm], dtype=np.float64).copy()
                out[f"master.{nm}"] = np.ascontiguousarray(self._np_master[nm], dtype=np.float64).copy()
            return out

        import sleek

        sleek.cuda.synchronize()
        out = {
            "step_count": np.array([self.step_count], dtype=np.int64),
            "lr": np.array([float(self._s_lr.cpu().numpy().reshape(-1)[0])], dtype=np.float32),
            "b1p": np.array([float(self._s_b1p.cpu().numpy().reshape(-1)[0])], dtype=np.float32),
            "b2p": np.array([float(self._s_b2p.cpu().numpy().reshape(-1)[0])], dtype=np.float32),
            "inv_bc1": np.array([float(self._s_inv_bc1.cpu().numpy().reshape(-1)[0])], dtype=np.float32),
            "inv_bc2": np.array([float(self._s_inv_bc2.cpu().numpy().reshape(-1)[0])], dtype=np.float32),
            "grad_norm": np.array([float(self._s_grad_norm.cpu().numpy().reshape(-1)[0])], dtype=np.float32),
            "clip_scale": np.array([float(self._s_clip_scale.cpu().numpy().reshape(-1)[0])], dtype=np.float32),
        }
        for nm in self.param_names:
            out[f"m.{nm}"] = np.ascontiguousarray(self.arena.view("m", nm).cpu().numpy(), dtype=np.float32).copy()
            out[f"v.{nm}"] = np.ascontiguousarray(self.arena.view("v", nm).cpu().numpy(), dtype=np.float32).copy()
            if self._has_master:
                out[f"master.{nm}"] = np.ascontiguousarray(
                    self.arena.view("master", nm).cpu().numpy(), dtype=np.float32
                ).copy()
        return out

    def load_state_dict(self, state: dict[str, np.ndarray]) -> None:
        """Restore optimizer state in-place into existing static buffers (preserves CUDAGraph pointer bindings)."""
        if "step_count" not in state or "lr" not in state:
            raise ValueError("AdamW.load_state_dict: missing required 'step_count' or 'lr' entry")
        step_val = int(np.asarray(state["step_count"]).reshape(-1)[0])
        lr_val = float(np.asarray(state["lr"]).reshape(-1)[0])
        self.step_count = step_val
        self.lr = lr_val

        for nm in self.param_names:
            for prefix in ("m", "v"):
                key = f"{prefix}.{nm}"
                if key not in state:
                    raise ValueError(f"AdamW.load_state_dict: missing state entry {key!r}")
                arr = np.asarray(state[key])
                want_shape = tuple(int(d) for d in self.params[nm].shape)
                if tuple(arr.shape) != want_shape:
                    raise ValueError(f"AdamW.load_state_dict: {key!r} shape {arr.shape} != expected {want_shape}")

        if self.is_numpy:
            if "grad_norm" in state:
                self._last_np_grad_norm = float(np.asarray(state["grad_norm"]).reshape(-1)[0])
            for nm in self.param_names:
                self._np_m[nm][...] = np.asarray(state[f"m.{nm}"], dtype=np.float64)
                self._np_v[nm][...] = np.asarray(state[f"v.{nm}"], dtype=np.float64)
                mk = f"master.{nm}"
                if mk in state:
                    self._np_master[nm][...] = np.asarray(state[mk], dtype=np.float64)
                else:
                    self._np_master[nm][...] = np.asarray(self.params[nm], dtype=np.float64)
            return

        import sleek

        b1p = float(np.asarray(state["b1p"]).reshape(-1)[0]) if "b1p" in state else (self.beta1**step_val if step_val > 0 else 1.0)
        b2p = float(np.asarray(state["b2p"]).reshape(-1)[0]) if "b2p" in state else (self.beta2**step_val if step_val > 0 else 1.0)
        inv_bc1 = float(np.asarray(state["inv_bc1"]).reshape(-1)[0]) if "inv_bc1" in state else (1.0 / (1.0 - b1p) if step_val > 0 else 1.0)
        inv_bc2 = float(np.asarray(state["inv_bc2"]).reshape(-1)[0]) if "inv_bc2" in state else (1.0 / (1.0 - b2p) if step_val > 0 else 1.0)
        gn = float(np.asarray(state["grad_norm"]).reshape(-1)[0]) if "grad_norm" in state else 0.0
        cs = float(np.asarray(state["clip_scale"]).reshape(-1)[0]) if "clip_scale" in state else 1.0

        self._s_lr.fill_(lr_val)
        self._s_b1p.fill_(b1p)
        self._s_b2p.fill_(b2p)
        self._s_inv_bc1.fill_(inv_bc1)
        self._s_inv_bc2.fill_(inv_bc2)
        self._s_grad_norm.fill_(gn)
        self._s_clip_scale.fill_(cs)

        for nm in self.param_names:
            m_arr = np.ascontiguousarray(state[f"m.{nm}"], dtype=np.float32)
            v_arr = np.ascontiguousarray(state[f"v.{nm}"], dtype=np.float32)
            self.arena.view("m", nm).copy_(sleek.from_numpy(m_arr).to("cuda"))
            self.arena.view("v", nm).copy_(sleek.from_numpy(v_arr).to("cuda"))
            if self._has_master:
                mk = f"master.{nm}"
                if mk not in state:
                    raise ValueError(f"AdamW.load_state_dict: missing master weight entry {mk!r}")
                ms_arr = np.ascontiguousarray(state[mk], dtype=np.float32)
                if tuple(ms_arr.shape) != tuple(int(d) for d in self.params[nm].shape):
                    raise ValueError(f"AdamW.load_state_dict: {mk!r} shape mismatch")
                self.arena.view("master", nm).copy_(sleek.from_numpy(ms_arr).to("cuda"))
        sleek.cuda.synchronize()

    def step(self, grads: dict[str, Any], *, lr: float | None = None) -> None:
        """Apply one AdamW update in-place across all managed parameters (100% CUDA-Graph-capturable)."""
        if lr is not None and float(lr) != self.lr:
            self.set_lr(float(lr))

        if self.is_numpy:
            self.step_count += 1
            t = self.step_count
            inv_bc1 = 1.0 / (1.0 - (self.beta1**t))
            inv_bc2 = 1.0 / (1.0 - (self.beta2**t))
            clip_scale = 1.0
            if self.max_grad_norm is not None:
                total_sq = sum(float(np.sum(np.asarray(grads[nm], dtype=np.float64) ** 2)) for nm in self.param_names)
                gn = math.sqrt(total_sq)
                self._last_np_grad_norm = gn
                if gn > self.max_grad_norm:
                    clip_scale = self.max_grad_norm / (gn + 1e-6)
            for nm in self.param_names:
                g = np.asarray(grads[nm], dtype=np.float64) * clip_scale
                m = self.beta1 * self._np_m[nm] + (1.0 - self.beta1) * g
                v = self.beta2 * self._np_v[nm] + (1.0 - self.beta2) * (g * g)
                self._np_m[nm] = m
                self._np_v[nm] = v
                m_hat = m * inv_bc1
                v_hat = v * inv_bc2
                w = self._np_master[nm] * (1.0 - self.lr * self.weight_decay) - self.lr * (m_hat / (np.sqrt(v_hat) + self.eps))
                self._np_master[nm] = w
                self.params[nm][...] = w.astype(self.params[nm].dtype)
            return

        self.prepare(grads)
        self.step_count += 1
        if self.max_grad_norm is not None:
            self._s_total_sq.fill_(0.0)
            for op in self._bound_clip_ops:
                op()
        self._bound_tick()
        for upd in self._bound_updates:
            upd()


def _param_to_host_array(val: Any) -> tuple[np.ndarray, str]:
    """Convert a NumPy array or GPU ``sleek.Tensor`` to a contiguous bit-faithful host NumPy array + dtype name."""
    if isinstance(val, np.ndarray):
        return np.ascontiguousarray(val).copy(), str(val.dtype.name)
    dt_name = str(val.dtype.name)
    return np.ascontiguousarray(val.cpu().numpy()).copy(), dt_name


def _copy_host_array_into_param(target: Any, arr: np.ndarray, *, name: str) -> None:
    """Restore a host NumPy array in-place into a NumPy array or GPU ``sleek.Tensor`` (preserving GPU address)."""
    want_shape = tuple(int(d) for d in target.shape)
    if tuple(arr.shape) != want_shape:
        raise ValueError(f"load_checkpoint: parameter {name!r} shape {arr.shape} != expected {want_shape}")
    if isinstance(target, np.ndarray):
        target[...] = arr.astype(target.dtype, copy=False)
        return
    import sleek

    dt_name = str(target.dtype.name)
    if dt_name == "bfloat16":
        if arr.dtype != np.uint16:
            raise ValueError(f"load_checkpoint: bfloat16 parameter {name!r} expects uint16 bit array, got {arr.dtype}")
        src = sleek.from_numpy(np.ascontiguousarray(arr, dtype=np.uint16)).to("cuda").view(sleek.bfloat16).view(*want_shape)
    else:
        np_dt = {
            "float32": np.float32,
            "float16": np.float16,
            "float64": np.float64,
            "int32": np.int32,
            "int64": np.int64,
            "uint8": np.uint8,
            "uint16": np.uint16,
            "uint32": np.uint32,
        }.get(dt_name)
        if np_dt is None:
            raise TypeError(f"load_checkpoint: unsupported parameter dtype {dt_name!r} for {name!r}")
        src = sleek.from_numpy(np.ascontiguousarray(arr, dtype=np_dt)).to("cuda")
    target.copy_(src)


def save_checkpoint(
    path: str | Path,
    params: dict[str, Any],
    opt: AdamW | None = None,
    *,
    meta: dict[str, Any] | None = None,
) -> Path:
    """Save parameters and optional ``AdamW`` optimizer state to a safe, zero-pickle ``.npz`` checkpoint.

    All tensors are stored as raw NumPy arrays (bit-exact ``uint16`` for ``bfloat16``) and metadata is
    JSON-encoded as UTF-8 bytes so ``load_checkpoint`` always uses ``allow_pickle=False``.
    """
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    has_gpu = any(not isinstance(v, np.ndarray) for v in params.values())
    if has_gpu:
        import sleek

        sleek.cuda.synchronize()

    payload: dict[str, np.ndarray] = {}
    param_dtypes: dict[str, str] = {}
    for nm, val in params.items():
        arr, dt_name = _param_to_host_array(val)
        payload[f"param.{nm}"] = arr
        param_dtypes[nm] = dt_name

    if opt is not None:
        for k, v in opt.state_dict().items():
            payload[f"opt.{k}"] = np.ascontiguousarray(v)

    meta_doc = {
        "schema": 1,
        "param_dtypes": param_dtypes,
        "has_optimizer": opt is not None,
        "meta": dict(meta or {}),
    }
    meta_bytes = json.dumps(meta_doc, sort_keys=True).encode("utf-8")
    payload["__meta_json__"] = np.frombuffer(meta_bytes, dtype=np.uint8).copy()

    with open(out_path, "wb") as f:
        np.savez(f, **payload)
    return out_path


def load_checkpoint(
    path: str | Path,
    params: dict[str, Any],
    opt: AdamW | None = None,
) -> dict[str, Any]:
    """Load a zero-pickle ``.npz`` checkpoint in-place into ``params`` (and optional ``opt``).

    Restores GPU tensors directly into their existing device buffers (zero reallocations), so any
    previously captured ``CUDAGraph`` resumes bit-identically without recapture. Returns the saved ``meta`` dict.
    """
    in_path = Path(path)
    with np.load(in_path, allow_pickle=False) as npz:
        keys = set(npz.files)
        meta_out: dict[str, Any] = {}
        if "__meta_json__" in keys:
            raw = bytes(np.asarray(npz["__meta_json__"], dtype=np.uint8).tobytes())
            doc = json.loads(raw.decode("utf-8"))
            if int(doc.get("schema", 0)) != 1:
                raise ValueError(f"load_checkpoint: unsupported checkpoint schema {doc.get('schema')!r}")
            meta_out = dict(doc.get("meta") or {})

        for nm, target in params.items():
            pk = f"param.{nm}"
            if pk not in keys:
                raise ValueError(f"load_checkpoint: missing parameter {pk!r} in {in_path}")
            _copy_host_array_into_param(target, np.asarray(npz[pk]), name=nm)

        if opt is not None:
            opt_state = {k[4:]: np.asarray(npz[k]) for k in keys if k.startswith("opt.")}
            if not opt_state:
                raise ValueError(f"load_checkpoint: checkpoint {in_path} does not contain optimizer state")
            opt.load_state_dict(opt_state)

    if any(not isinstance(v, np.ndarray) for v in params.values()):
        import sleek

        sleek.cuda.synchronize()
    return meta_out
