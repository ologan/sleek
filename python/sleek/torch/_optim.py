# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Drop-in ``torch.optim.Optimizer`` classes backed by Sleek's CuTe DSL Layer-2 AOT Blackwell kernels.

Provides:
  - ``AdamW``: Masterless BF16-SR / FP32-master decoupled AdamW backed by Sleek's CuTe DSL Layer-2 AOT
    ``generate_adamw_bf16_sr_ptx`` + GPU ``tick_u32``, 100% ``torch.cuda.CUDAGraph``-capturable.

Automatically selects ``sm_100a``/``sm_103a`` on datacenter Blackwell (B200/B300) when
``target=None`` and ``use_hw_cvt_rs`` is not ``False``, activating native hardware
``cvt.rs.bf16x2.f32`` stochastic rounding out of the box while using exact IEEE-safe software
bit-add SR on portable ``sm_100f``/``sm_103f`` and workstation ``sm_120a``/``sm_121a``.
"""
from __future__ import annotations

from typing import Any, Callable

from ..autograd._kernels._common import load_named_cubin_kernel
from ..autograd._optim import _make_adamw_kernel
from ..autograd._sr_cute import (
    compile_adamw_bf16_sr_cubin,
    compile_tick_u32_cubin,
)
from ..ptx import resolve_target
from ._common import _resolve_torch_stream, torch

_OPT_DT_MAP: dict[torch.dtype, str] = {
    torch.bfloat16: "bfloat16",
    torch.float32: "float32",
    torch.float16: "float16",
}


def _to_2d_torch(t: torch.Tensor) -> torch.Tensor:
    if t.dim() == 2:
        return t
    if t.dim() == 1:
        return t.view(1, int(t.shape[0]))
    if t.dim() == 0:
        return t.view(1, 1)
    return t.view(-1, int(t.shape[-1]))


def _is_capturing() -> bool:
    fn = getattr(torch.cuda, "is_current_stream_capturing", None)
    return bool(fn()) if fn is not None else False


def _extract_named_params(params: Any) -> tuple[Any, dict[int, str]]:
    """Accept ``model.parameters()``, ``model.named_parameters()``, or param-group dicts."""
    param_names: dict[int, str] = {}
    if isinstance(params, torch.Tensor):
        return [params], param_names
    plist = list(params)
    if not plist:
        return plist, param_names
    first = plist[0]
    if isinstance(first, tuple) and len(first) == 2 and isinstance(first[0], str):
        tensors = []
        for nm, p in plist:
            param_names[id(p)] = str(nm)
            tensors.append(p)
        return tensors, param_names
    if isinstance(first, dict):
        out_groups: list[dict[str, Any]] = []
        for grp in plist:
            g = dict(grp)
            g_params = list(g["params"])
            if g_params and isinstance(g_params[0], tuple) and len(g_params[0]) == 2 and isinstance(g_params[0][0], str):
                tensors = []
                for nm, p in g_params:
                    param_names[id(p)] = str(nm)
                    tensors.append(p)
                g["params"] = tensors
            elif "names" in g:
                names_seq = list(g.pop("names"))
                for nm, p in zip(names_seq, g_params, strict=True):
                    param_names[id(p)] = str(nm)
                g["params"] = g_params
            else:
                g["params"] = g_params
            out_groups.append(g)
        return out_groups, param_names
    return plist, param_names


class _SleekTorchOptimizer(torch.optim.Optimizer):
    """Shared base for ``CUDAGraph``-capturable Sleek PyTorch optimizers with GPU ``tick_u32`` & L2 clipping."""

    def __init__(
        self,
        params: Any,
        defaults: dict[str, Any],
        *,
        max_grad_norm: float | None,
        seed: int,
        use_hw_cvt_rs: bool | None,
        target: str | None,
        allow_spill: bool,
    ) -> None:
        if max_grad_norm is not None and float(max_grad_norm) <= 0.0:
            raise ValueError(f"max_grad_norm must be > 0, got {max_grad_norm}")
        parsed_params, param_names = _extract_named_params(params)
        super().__init__(parsed_params, defaults)
        self._param_names: dict[int, str] = param_names
        self.max_grad_norm: float | None = None if max_grad_norm is None else float(max_grad_norm)
        self.seed: int = int(seed) & 0xFFFFFFFF
        self.use_hw_cvt_rs: bool | None = use_hw_cvt_rs
        self._explicit_target: str | None = target
        self.allow_spill: bool = bool(allow_spill)
        self._param_id_counter: int = 0
        self._group_state: dict[int, dict[str, Any]] = {}
        self._clip_bufs: dict[str, torch.Tensor] | None = None
        self._dsl_kernels: dict[tuple[Any, ...], Any] = {}

    def _resolve_eff_target(self) -> str:
        prefer_arch = (self._explicit_target is None) and (self.use_hw_cvt_rs is not False)
        return str(resolve_target(self._explicit_target, prefer_arch_specific=prefer_arch))

    def _ensure_clip_bufs(self, device: torch.device) -> dict[str, torch.Tensor]:
        if self._clip_bufs is None or self._clip_bufs["raw"].device != device:
            # 16-byte-aligned slots: [0]=total_sq, [1]=grad_norm, [2]=clip_scale
            raw = torch.zeros((3, 4), dtype=torch.float32, device=device)
            raw[2, 0] = 1.0
            self._clip_bufs = {
                "raw": raw,
                "total_sq": raw[0, :1],
                "grad_norm": raw[1, :1],
                "clip_scale": raw[2, :1],
            }
        return self._clip_bufs

    def _ensure_group_state(self, gi: int, group: dict[str, Any], device: torch.device) -> dict[str, Any]:
        gs = self._group_state.get(gi)
        if gs is None or gs["raw"].device != device:
            # 16-byte-aligned slots: [0]=lr, [1]=b1p, [2]=b2p, [3]=inv_bc1, [4]=inv_bc2, [5]=inv_bc2_next
            raw = torch.zeros((6, 4), dtype=torch.float32, device=device)
            lr_val = float(group["lr"])
            raw[0, 0] = lr_val
            raw[1, 0] = 1.0
            raw[2, 0] = 1.0
            raw[3, 0] = 1.0
            raw[4, 0] = 1.0
            raw[5, 0] = 1.0
            step_buf = torch.zeros((1,), dtype=torch.int32, device=device)
            gs = {
                "raw": raw,
                "lr": raw[0, :1],
                "b1p": raw[1, :1],
                "b2p": raw[2, :1],
                "inv_bc1": raw[3, :1],
                "inv_bc2": raw[4, :1],
                "inv_bc2_next": raw[5, :1],
                "step_buf": step_buf,
                "last_lr": lr_val,
            }
            self._group_state[gi] = gs
        elif (not _is_capturing()) and float(group["lr"]) != gs["last_lr"]:
            lr_val = float(group["lr"])
            gs["lr"].fill_(lr_val)
            gs["last_lr"] = lr_val
        return gs

    def _launch_tick_u32(
        self,
        *,
        target: str,
        gs: dict[str, Any],
        clip_bufs: dict[str, torch.Tensor],
        beta1: float,
        beta2: float,
        with_clip: bool,
        stream: Any,
    ) -> None:
        dev = gs["step_buf"].device
        dev_id = int(dev.index) if dev.index is not None else int(torch.cuda.current_device())
        tk_name, tk_cubin, _, _ = compile_tick_u32_cubin(target, with_clip, self.allow_spill)
        tk_nk = load_named_cubin_kernel(
            "optim",
            ("tick_u32", dev_id, target, with_clip, bool(self.allow_spill)),
            tk_name,
            tk_cubin,
        )
        if with_clip:
            assert self.max_grad_norm is not None
            args: list[Any] = [
                gs["step_buf"],
                gs["b1p"],
                gs["b2p"],
                gs["inv_bc1"],
                gs["inv_bc2"],
                gs["inv_bc2_next"],
                clip_bufs["total_sq"],
                clip_bufs["grad_norm"],
                clip_bufs["clip_scale"],
                ("f32", float(self.max_grad_norm)),
                ("f32", float(beta1)),
                ("f32", float(beta2)),
            ]
        else:
            args = [
                gs["step_buf"],
                gs["b1p"],
                gs["b2p"],
                gs["inv_bc1"],
                gs["inv_bc2"],
                gs["inv_bc2_next"],
                ("f32", float(beta1)),
                ("f32", float(beta2)),
            ]
        tk_nk.launch((1, 1, 1), (1, 1, 1), args, stream=stream)

    def _compute_global_grad_sq_gpu(self, active_grads: list[torch.Tensor], clip_bufs: dict[str, torch.Tensor]) -> None:
        total_sq = clip_bufs["total_sq"]
        total_sq.zero_()
        for g in active_grads:
            n_g = torch.linalg.vector_norm(g, dtype=torch.float32)
            total_sq.add_(n_g * n_g)

    def set_lr(self, lr: float) -> None:
        """Update learning rate in-place on device (safe between ``CUDAGraph.replay()`` calls)."""
        lr_val = float(lr)
        for gi, group in enumerate(self.param_groups):
            group["lr"] = lr_val
            gs = self._group_state.get(gi)
            if gs is not None:
                gs["lr"].fill_(lr_val)
                gs["last_lr"] = lr_val

    def grad_norm(self) -> float:
        """Return the last computed global L2 gradient norm (requires ``max_grad_norm`` to be set)."""
        if self._clip_bufs is None:
            return 0.0
        return float(self._clip_bufs["grad_norm"].item())

    @property
    def step_count(self) -> int:
        """Return the live GPU step counter for group 0 (0 before first step)."""
        gs = self._group_state.get(0)
        if gs is None:
            return 0
        return int(gs["step_buf"].item())

    @property
    def state_bytes(self) -> int:
        seen: set[int] = set()
        total = 0

        def _add_tensor(t: Any) -> None:
            nonlocal total
            if isinstance(t, torch.Tensor):
                ptr = int(t.data_ptr())
                if ptr not in seen:
                    seen.add(ptr)
                    total += int(t.numel()) * int(t.element_size())

        for st in self.state.values():
            for v in st.values():
                _add_tensor(v)
        for gs in self._group_state.values():
            _add_tensor(gs.get("raw"))
            _add_tensor(gs.get("step_buf"))
        if self._clip_bufs is not None:
            _add_tensor(self._clip_bufs.get("raw"))
        return total


class AdamW(_SleekTorchOptimizer):
    """Drop-in ``CUDAGraph``-capturable PyTorch ``AdamW`` supporting masterless BF16-SR and FP32-master modes.

    When ``master_weights=False`` and ``stochastic_rounding=True`` (default), updates BF16 weights
    in-place with Sleek's CuTe DSL Layer-2 AOT ``generate_adamw_bf16_sr_ptx`` kernel (8 B/param optimizer state vs
    12 B/param FP32-master, auto-activating native hardware ``cvt.rs.bf16x2.f32`` on B200/B300) and
    GPU ``tick_u32`` (zero host syncs, 100% ``torch.cuda.CUDAGraph``-capturable).
    """

    def __init__(
        self,
        params: Any,
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        *,
        max_grad_norm: float | None = None,
        master_weights: bool = False,
        stochastic_rounding: bool = True,
        seed: int = 0,
        use_hw_cvt_rs: bool | None = None,
        target: str | None = None,
        allow_spill: bool = False,
    ) -> None:
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if eps < 0.0:
            raise ValueError(f"Invalid epsilon value: {eps}")
        if not 0.0 <= betas[0] < 1.0 or not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid betas: {betas}")
        defaults = dict(
            lr=float(lr),
            betas=(float(betas[0]), float(betas[1])),
            eps=float(eps),
            weight_decay=float(weight_decay),
        )
        super().__init__(
            params,
            defaults,
            max_grad_norm=max_grad_norm,
            seed=seed,
            use_hw_cvt_rs=use_hw_cvt_rs,
            target=target,
            allow_spill=allow_spill,
        )
        self.master_weights = bool(master_weights)
        self.stochastic_rounding = bool(stochastic_rounding)

    def _ensure_param_state(self, p: torch.Tensor) -> dict[str, Any]:
        st = self.state[p]
        if not st:
            self._param_id_counter += 1
            st["param_id"] = self._param_id_counter
            st["m"] = torch.zeros(p.shape, dtype=torch.float32, device=p.device)
            st["v"] = torch.zeros(p.shape, dtype=torch.float32, device=p.device)
            if self.master_weights and p.dtype != torch.float32:
                st["master"] = p.detach().to(torch.float32).clone()
        return st

    def prepare(self) -> None:
        """Eagerly allocate state buffers and precompile kernels before ``torch.cuda.CUDAGraph`` capture."""
        eff_target = self._resolve_eff_target()
        compile_tick_u32_cubin(eff_target, self.max_grad_norm is not None, self.allow_spill)
        if self.max_grad_norm is not None and len(self.param_groups) > 1:
            compile_tick_u32_cubin(eff_target, False, self.allow_spill)
        for gi, group in enumerate(self.param_groups):
            for p in group["params"]:
                if not p.is_cuda:
                    raise RuntimeError("sleek.torch.AdamW requires CUDA tensors")
                if p.dtype not in _OPT_DT_MAP:
                    raise TypeError(f"sleek.torch.AdamW: unsupported param dtype {p.dtype}")
                self._ensure_clip_bufs(p.device)
                self._ensure_group_state(gi, group, p.device)
                self._ensure_param_state(p)
                dt_p = _OPT_DT_MAP[p.dtype]
                dt_g = _OPT_DT_MAP[p.grad.dtype] if (p.grad is not None and p.grad.dtype in _OPT_DT_MAP) else dt_p
                use_master = self.master_weights and dt_p != "float32"
                if (not use_master) and self.stochastic_rounding and dt_p == "bfloat16":
                    dev_id = int(p.device.index) if p.device.index is not None else int(torch.cuda.current_device())
                    kname, cubin, _, _ = compile_adamw_bf16_sr_cubin(
                        eff_target, dt_g, self.use_hw_cvt_rs, self.allow_spill
                    )
                    load_named_cubin_kernel(
                        "optim",
                        ("adamw_bf16_sr", dev_id, eff_target, dt_g, self.use_hw_cvt_rs, bool(self.allow_spill)),
                        kname,
                        cubin,
                    )
                else:
                    p2 = _to_2d_torch(p)
                    narrow = (int(p2.shape[1]) % 4) != 0
                    _make_adamw_kernel(
                        self._dsl_kernels,
                        dt_p=dt_p,
                        dt_g=dt_g,
                        has_master=use_master,
                        narrow=narrow,
                        target=self._explicit_target,
                        allow_spill=self.allow_spill,
                    )

    def explain(self) -> str:
        n_elems = sum(int(p.numel()) for g in self.param_groups for p in g["params"])
        est = sum(
            int(p.numel()) * (12 if (self.master_weights and p.dtype != torch.float32) else 8)
            for g in self.param_groups
            for p in g["params"]
        )
        used = self.state_bytes or est
        clip_s = f", max_grad_norm={self.max_grad_norm:g}" if self.max_grad_norm is not None else ""
        return (
            f"sleek.torch.AdamW(elems={n_elems:,}, master_weights={self.master_weights}, "
            f"stochastic_rounding={self.stochastic_rounding}{clip_s}, "
            f"state_bytes={used:,} B ({used / (1 << 20):.3f} MiB))"
        )

    @torch.no_grad()
    def step(self, closure: Callable[[], Any] | None = None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        eff_target = self._resolve_eff_target()
        active_by_group: list[tuple[int, dict[str, Any], list[tuple[torch.Tensor, torch.Tensor]]]] = []
        all_grads: list[torch.Tensor] = []
        first_ref: torch.Tensor | None = None

        for gi, group in enumerate(self.param_groups):
            pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
            for p in group["params"]:
                if p.grad is None:
                    continue
                if not p.is_cuda:
                    raise RuntimeError("sleek.torch.AdamW requires CUDA tensors")
                if p.dtype not in _OPT_DT_MAP:
                    raise TypeError(f"sleek.torch.AdamW: unsupported param dtype {p.dtype}")
                g = p.grad if p.grad.is_contiguous() else p.grad.contiguous()
                if g.dtype not in _OPT_DT_MAP:
                    raise TypeError(f"sleek.torch.AdamW: unsupported grad dtype {g.dtype}")
                if not p.is_contiguous():
                    raise ValueError("sleek.torch.AdamW requires contiguous parameters")
                if first_ref is None:
                    first_ref = p
                pairs.append((p, g))
                all_grads.append(g)
            if pairs:
                active_by_group.append((gi, group, pairs))

        if not active_by_group or first_ref is None:
            return loss

        clip_bufs = self._ensure_clip_bufs(first_ref.device)
        if self.max_grad_norm is not None:
            self._compute_global_grad_sq_gpu(all_grads, clip_bufs)

        raw_stream = _resolve_torch_stream(first_ref)

        for idx_g, (gi, group, pairs) in enumerate(active_by_group):
            beta1, beta2 = float(group["betas"][0]), float(group["betas"][1])
            eps = float(group["eps"])
            wd = float(group["weight_decay"])
            gs = self._ensure_group_state(gi, group, first_ref.device)
            do_clip_tick = (self.max_grad_norm is not None) and (idx_g == 0)
            self._launch_tick_u32(
                target=eff_target,
                gs=gs,
                clip_bufs=clip_bufs,
                beta1=beta1,
                beta2=beta2,
                with_clip=do_clip_tick,
                stream=raw_stream,
            )

            for p, g in pairs:
                st = self._ensure_param_state(p)
                dt_p = _OPT_DT_MAP[p.dtype]
                dt_g = _OPT_DT_MAP[g.dtype]
                use_master = self.master_weights and dt_p != "float32"
                if (not use_master) and self.stochastic_rounding and dt_p == "bfloat16":
                    dev_id = int(p.device.index) if p.device.index is not None else int(torch.cuda.current_device())
                    kname, cubin, _, _ = compile_adamw_bf16_sr_cubin(
                        eff_target, dt_g, self.use_hw_cvt_rs, self.allow_spill
                    )
                    nk = load_named_cubin_kernel(
                        "optim",
                        ("adamw_bf16_sr", dev_id, eff_target, dt_g, self.use_hw_cvt_rs, bool(self.allow_spill)),
                        kname,
                        cubin,
                    )
                    numel = int(p.numel())
                    grid_x = (numel + 255) // 256
                    nk.launch(
                        (grid_x, 1, 1),
                        (256, 1, 1),
                        [
                            p,
                            g,
                            st["m"],
                            st["v"],
                            gs["lr"],
                            gs["inv_bc1"],
                            gs["inv_bc2"],
                            clip_bufs["clip_scale"],
                            gs["step_buf"],
                            ("u32", numel),
                            ("u32", self.seed),
                            ("u32", int(st["param_id"])),
                            ("f32", wd),
                            ("f32", beta1),
                            ("f32", beta2),
                            ("f32", eps),
                        ],
                        stream=raw_stream,
                    )
                    continue

                p2 = _to_2d_torch(p)
                g2 = _to_2d_torch(g)
                m2 = _to_2d_torch(st["m"])
                v2 = _to_2d_torch(st["v"])
                narrow = (int(p2.shape[1]) % 4) != 0
                k = _make_adamw_kernel(
                    self._dsl_kernels,
                    dt_p=dt_p,
                    dt_g=dt_g,
                    has_master=use_master,
                    narrow=narrow,
                    target=self._explicit_target,
                    allow_spill=self.allow_spill,
                )
                if use_master:
                    w2 = _to_2d_torch(st["master"])
                    k(
                        w=w2,
                        g=g2,
                        m=m2,
                        v=v2,
                        lr=gs["lr"],
                        inv_bc1=gs["inv_bc1"],
                        inv_bc2=gs["inv_bc2"],
                        clip_scale=clip_bufs["clip_scale"],
                        wd=wd,
                        b1=beta1,
                        b2=beta2,
                        eps=eps,
                        p_out=p2,
                        w_out=w2,
                        m_out=m2,
                        v_out=v2,
                        stream=raw_stream,
                    )
                else:
                    k(
                        p=p2,
                        g=g2,
                        m=m2,
                        v=v2,
                        lr=gs["lr"],
                        inv_bc1=gs["inv_bc1"],
                        inv_bc2=gs["inv_bc2"],
                        clip_scale=clip_bufs["clip_scale"],
                        wd=wd,
                        b1=beta1,
                        b2=beta2,
                        eps=eps,
                        p_out=p2,
                        m_out=m2,
                        v_out=v2,
                        stream=raw_stream,
                    )
        return loss


__all__ = [
    "AdamW",
]
