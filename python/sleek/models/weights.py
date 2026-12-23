# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Arena-backed model weights loaded directly from Hugging Face ``safetensors`` (zero PyTorch, zero pickle)."""
from __future__ import annotations

import itertools
import os
from dataclasses import dataclass

import numpy as np

import sleek
from sleek import arena, io as sleek_io
from .config import TransformerConfig

_WEIGHTS_GEN = itertools.count(1)


def _validate_tp_rank_world(tp_rank: int, tp_world_size: int) -> tuple[int, int]:
    if isinstance(tp_world_size, bool) or not isinstance(tp_world_size, int) or tp_world_size < 1:
        raise ValueError(f"tp_world_size must be an int >= 1, got {tp_world_size!r}")
    if isinstance(tp_rank, bool) or not isinstance(tp_rank, int) or not (0 <= tp_rank < tp_world_size):
        raise ValueError(
            f"tp_rank must satisfy 0 <= tp_rank < tp_world_size ({tp_world_size}), got {tp_rank!r}"
        )
    return int(tp_rank), int(tp_world_size)


def _slice_tensor_for_tp(
    src: sleek.Tensor,
    *,
    axis: int | None,
    tp_rank: int,
    tp_world_size: int,
) -> sleek.Tensor:
    """Extract rank ``tp_rank``'s contiguous slice along ``axis`` (``None``=replicated, ``0``=col, ``1``=row)."""
    if axis is None or tp_world_size == 1:
        return src
    if axis == 0:
        if src.shape[0] % tp_world_size != 0:
            raise ValueError(f"tensor dim 0 ({src.shape[0]}) is not divisible by tp_world_size ({tp_world_size})")
        chunk = src.shape[0] // tp_world_size
        s0 = tp_rank * chunk
        return src[s0 : s0 + chunk]
    if axis == 1:
        if src.ndim != 2:
            raise ValueError(f"row-parallel dim-1 slicing requires a 2-D tensor, got shape {tuple(src.shape)}")
        if src.shape[1] % tp_world_size != 0:
            raise ValueError(f"tensor dim 1 ({src.shape[1]}) is not divisible by tp_world_size ({tp_world_size})")
        chunk = src.shape[1] // tp_world_size
        c0 = tp_rank * chunk
        # Sleek forbids implicit GPU copies on non-contiguous views: materialize a contiguous dim-1 slice on host.
        src_cpu = src.cpu() if src.is_cuda else src
        sliced_np = np.ascontiguousarray(src_cpu.numpy()[:, c0 : c0 + chunk])
        sliced_t = sleek.from_numpy(sliced_np)
        if sliced_t.dtype is not src.dtype:
            sliced_t = sliced_t.view(src.dtype)
        return sliced_t
    raise ValueError(f"unsupported TP slicing axis: {axis!r}")


def _copy_sharded_tensor(
    src: sleek.Tensor,
    dst: sleek.Tensor,
    *,
    axis: int | None,
    tp_rank: int,
    tp_world_size: int,
) -> None:
    if dst.device == "meta":
        return
    if src.device == "meta":
        raise ValueError("cannot shard weight tensor from meta device onto an allocated arena")
    sliced = _slice_tensor_for_tp(src, axis=axis, tp_rank=tp_rank, tp_world_size=tp_world_size)
    dst.copy_(sliced)


@dataclass(frozen=True)
class LayerWeights:
    input_layernorm: sleek.Tensor
    qkv_proj: sleek.Tensor
    q_proj: sleek.Tensor
    k_proj: sleek.Tensor
    v_proj: sleek.Tensor
    o_proj: sleek.Tensor
    post_attention_layernorm: sleek.Tensor
    gate_up_proj: sleek.Tensor
    gate_proj: sleek.Tensor
    up_proj: sleek.Tensor
    down_proj: sleek.Tensor
    qkv_bias: sleek.Tensor | None = None
    q_bias: sleek.Tensor | None = None
    k_bias: sleek.Tensor | None = None
    v_bias: sleek.Tensor | None = None
    q_norm: sleek.Tensor | None = None
    k_norm: sleek.Tensor | None = None


class Weights:
    """Immutable parameter container backed by a single contiguous ``sleek.arena.Arena``.

    ``qkv_proj`` (``[q_dim + 2*kv_dim, hidden]``) and ``gate_up_proj`` (``[2*inter, hidden]``) are
    packed contiguously inside the arena so fused decode GEMVs read them in one pass with zero extra
    memory, while ``q_proj``/``k_proj``/``v_proj`` and ``gate_proj``/``up_proj`` remain zero-copy
    contiguous slices for strict HF loading and unfused switch-back.

    Each instance gets a process-monotonic ``generation`` counter for safe graph caching (never ``id()``).
    """

    def __init__(
        self,
        cfg: TransformerConfig,
        ar: arena.Arena,
        *,
        tp_rank: int = 0,
        tp_world_size: int = 1,
    ):
        rk, ws = _validate_tp_rank_world(tp_rank, tp_world_size)
        self.cfg = cfg
        self.arena = ar
        self.tp_rank: int = rk
        self.tp_world_size: int = ws
        self.generation: int = next(_WEIGHTS_GEN)
        views = ar.views("w")
        self.embed_tokens: sleek.Tensor = views["model.embed_tokens.weight"]
        self.lm_head: sleek.Tensor = views["lm_head.weight"]
        self.norm: sleek.Tensor = views["model.norm.weight"]
        q_dim, kv_dim, inter = cfg.q_dim, cfg.kv_dim, cfg.intermediate_size
        layers = []
        for i in range(cfg.num_hidden_layers):
            p = f"model.layers.{i}"
            qkv = views[f"{p}.self_attn.qkv_proj.weight"]
            gu = views[f"{p}.mlp.gate_up_proj.weight"]
            qkv_b = views[f"{p}.self_attn.qkv_proj.bias"] if cfg.has_qkv_bias else None
            q_b = qkv_b[:q_dim] if qkv_b is not None else None
            k_b = qkv_b[q_dim:q_dim + kv_dim] if qkv_b is not None else None
            v_b = qkv_b[q_dim + kv_dim:] if qkv_b is not None else None
            q_n = views[f"{p}.self_attn.q_norm.weight"] if cfg.has_learned_qk_norm else None
            k_n = views[f"{p}.self_attn.k_norm.weight"] if cfg.has_learned_qk_norm else None
            layers.append(LayerWeights(
                input_layernorm=views[f"{p}.input_layernorm.weight"],
                qkv_proj=qkv,
                q_proj=qkv[:q_dim],
                k_proj=qkv[q_dim:q_dim + kv_dim],
                v_proj=qkv[q_dim + kv_dim:],
                o_proj=views[f"{p}.self_attn.o_proj.weight"],
                post_attention_layernorm=views[f"{p}.post_attention_layernorm.weight"],
                gate_up_proj=gu,
                gate_proj=gu[:inter],
                up_proj=gu[inter:],
                down_proj=views[f"{p}.mlp.down_proj.weight"],
                qkv_bias=qkv_b,
                q_bias=q_b,
                k_bias=k_b,
                v_bias=v_b,
                q_norm=q_n,
                k_norm=k_n,
            ))
        self.layers: tuple[LayerWeights, ...] = tuple(layers)

    @property
    def total_bytes(self) -> int:
        return int(self.arena.storage("w").numel() * self.arena.storage("w").element_size())

    @staticmethod
    def layout_for(cfg: TransformerConfig) -> arena.Layout:
        groups: list[tuple[str, list[tuple[str, tuple[int, ...]]]]] = [
            ("embed", [("model.embed_tokens.weight", (cfg.vocab_size, cfg.hidden_size))]),
        ]
        qkv_rows = cfg.q_dim + 2 * cfg.kv_dim
        gu_rows = 2 * cfg.intermediate_size
        for i in range(cfg.num_hidden_layers):
            p = f"model.layers.{i}"
            items: list[tuple[str, tuple[int, ...]]] = [
                (f"{p}.input_layernorm.weight", (cfg.hidden_size,)),
                (f"{p}.self_attn.qkv_proj.weight", (qkv_rows, cfg.hidden_size)),
            ]
            if cfg.has_qkv_bias:
                items.append((f"{p}.self_attn.qkv_proj.bias", (qkv_rows,)))
            if cfg.has_learned_qk_norm:
                items.append((f"{p}.self_attn.q_norm.weight", (cfg.head_dim,)))
                items.append((f"{p}.self_attn.k_norm.weight", (cfg.head_dim,)))
            items.extend([
                (f"{p}.self_attn.o_proj.weight", (cfg.hidden_size, cfg.q_dim)),
                (f"{p}.post_attention_layernorm.weight", (cfg.hidden_size,)),
                (f"{p}.mlp.gate_up_proj.weight", (gu_rows, cfg.hidden_size)),
                (f"{p}.mlp.down_proj.weight", (cfg.hidden_size, cfg.intermediate_size)),
            ])
            groups.append((f"layer_{i}", items))
        tail = [("model.norm.weight", (cfg.hidden_size,))]
        aliases = {}
        if cfg.tie_word_embeddings:
            aliases["lm_head.weight"] = "model.embed_tokens.weight"
        else:
            tail.append(("lm_head.weight", (cfg.vocab_size, cfg.hidden_size)))
        groups.append(("head", tail))
        return arena.Layout(groups, align=64, aliases=aliases)

    @classmethod
    def from_safetensors(
        cls,
        cfg: TransformerConfig,
        path: str | os.PathLike[str],
        *,
        device: str = "cuda",
        threads: int = 8,
        cast_dtypes: bool = True,
        tp_rank: int = 0,
        tp_world_size: int = 1,
    ) -> "Weights":
        shard_cfg = cfg.sharded_for_tp(tp_rank, tp_world_size)
        if tp_world_size == 1:
            lay = cls.layout_for(cfg)
            ar = arena.Arena(lay, {"w": sleek.bfloat16}, device=device)
            views = ar.views("w")
            q_dim, kv_dim, inter = cfg.q_dim, cfg.kv_dim, cfg.intermediate_size
            mlp_pfx = cfg.mlp_key_prefix
            dst: dict[str, sleek.Tensor] = {
                "model.embed_tokens.weight": views["model.embed_tokens.weight"],
                "model.norm.weight": views["model.norm.weight"],
            }
            if not cfg.tie_word_embeddings:
                dst["lm_head.weight"] = views["lm_head.weight"]
            for i in range(cfg.num_hidden_layers):
                p = f"model.layers.{i}"
                qkv = views[f"{p}.self_attn.qkv_proj.weight"]
                gu = views[f"{p}.mlp.gate_up_proj.weight"]
                dst[f"{p}.input_layernorm.weight"] = views[f"{p}.input_layernorm.weight"]
                dst[f"{p}.self_attn.q_proj.weight"] = qkv[:q_dim]
                dst[f"{p}.self_attn.k_proj.weight"] = qkv[q_dim : q_dim + kv_dim]
                dst[f"{p}.self_attn.v_proj.weight"] = qkv[q_dim + kv_dim :]
                if cfg.has_qkv_bias:
                    qkv_b = views[f"{p}.self_attn.qkv_proj.bias"]
                    dst[f"{p}.self_attn.q_proj.bias"] = qkv_b[:q_dim]
                    dst[f"{p}.self_attn.k_proj.bias"] = qkv_b[q_dim : q_dim + kv_dim]
                    dst[f"{p}.self_attn.v_proj.bias"] = qkv_b[q_dim + kv_dim :]
                if cfg.has_learned_qk_norm:
                    dst[f"{p}.self_attn.q_norm.weight"] = views[f"{p}.self_attn.q_norm.weight"]
                    dst[f"{p}.self_attn.k_norm.weight"] = views[f"{p}.self_attn.k_norm.weight"]
                dst[f"{p}.self_attn.o_proj.weight"] = views[f"{p}.self_attn.o_proj.weight"]
                dst[f"{p}.post_attention_layernorm.weight"] = views[f"{p}.post_attention_layernorm.weight"]
                dst[f"{p}.{mlp_pfx}.gate_proj.weight"] = gu[:inter]
                dst[f"{p}.{mlp_pfx}.up_proj.weight"] = gu[inter:]
                dst[f"{p}.{mlp_pfx}.down_proj.weight"] = views[f"{p}.mlp.down_proj.weight"]
            sleek_io.load_safetensors_dir(
                path,
                into=dst,
                threads=threads,
                strict_align=False,
                strict=True,
                allow_tied_aliases=dict(lay.aliases),
                cast_dtypes=cast_dtypes,
            )
            return cls(cfg, ar, tp_rank=0, tp_world_size=1)

        # TP > 1: read full tensors once on host and slice directly into the sharded device arena
        # so GPU VRAM never holds unsharded weights.
        full_lay = cls.layout_for(cfg)
        shard_lay = cls.layout_for(shard_cfg)
        ar = arena.Arena(shard_lay, {"w": sleek.bfloat16}, device=device)
        if str(device) == "meta":
            return cls(shard_cfg, ar, tp_rank=tp_rank, tp_world_size=tp_world_size)
        views = ar.views("w")
        raw_tensors = sleek_io.load_safetensors_dir(
            path,
            into=None,
            threads=threads,
            strict_align=False,
        )
        sq, skv, sinter = shard_cfg.q_dim, shard_cfg.kv_dim, shard_cfg.intermediate_size
        mlp_pfx = cfg.mlp_key_prefix
        plan: dict[str, tuple[sleek.Tensor, tuple[int, ...], int | None]] = {
            "model.embed_tokens.weight": (views["model.embed_tokens.weight"], (cfg.vocab_size, cfg.hidden_size), None),
            "model.norm.weight": (views["model.norm.weight"], (cfg.hidden_size,), None),
        }
        if not cfg.tie_word_embeddings:
            plan["lm_head.weight"] = (views["lm_head.weight"], (cfg.vocab_size, cfg.hidden_size), None)
        for i in range(cfg.num_hidden_layers):
            p = f"model.layers.{i}"
            qkv = views[f"{p}.self_attn.qkv_proj.weight"]
            gu = views[f"{p}.mlp.gate_up_proj.weight"]
            plan[f"{p}.input_layernorm.weight"] = (views[f"{p}.input_layernorm.weight"], (cfg.hidden_size,), None)
            plan[f"{p}.self_attn.q_proj.weight"] = (qkv[:sq], (cfg.q_dim, cfg.hidden_size), 0)
            plan[f"{p}.self_attn.k_proj.weight"] = (qkv[sq : sq + skv], (cfg.kv_dim, cfg.hidden_size), 0)
            plan[f"{p}.self_attn.v_proj.weight"] = (qkv[sq + skv :], (cfg.kv_dim, cfg.hidden_size), 0)
            if cfg.has_qkv_bias:
                qkv_b = views[f"{p}.self_attn.qkv_proj.bias"]
                plan[f"{p}.self_attn.q_proj.bias"] = (qkv_b[:sq], (cfg.q_dim,), 0)
                plan[f"{p}.self_attn.k_proj.bias"] = (qkv_b[sq : sq + skv], (cfg.kv_dim,), 0)
                plan[f"{p}.self_attn.v_proj.bias"] = (qkv_b[sq + skv :], (cfg.kv_dim,), 0)
            if cfg.has_learned_qk_norm:
                plan[f"{p}.self_attn.q_norm.weight"] = (views[f"{p}.self_attn.q_norm.weight"], (cfg.head_dim,), None)
                plan[f"{p}.self_attn.k_norm.weight"] = (views[f"{p}.self_attn.k_norm.weight"], (cfg.head_dim,), None)
            plan[f"{p}.self_attn.o_proj.weight"] = (
                views[f"{p}.self_attn.o_proj.weight"], (cfg.hidden_size, cfg.q_dim), 1,
            )
            plan[f"{p}.post_attention_layernorm.weight"] = (
                views[f"{p}.post_attention_layernorm.weight"], (cfg.hidden_size,), None,
            )
            plan[f"{p}.{mlp_pfx}.gate_proj.weight"] = (gu[:sinter], (cfg.intermediate_size, cfg.hidden_size), 0)
            plan[f"{p}.{mlp_pfx}.up_proj.weight"] = (gu[sinter:], (cfg.intermediate_size, cfg.hidden_size), 0)
            plan[f"{p}.{mlp_pfx}.down_proj.weight"] = (
                views[f"{p}.mlp.down_proj.weight"], (cfg.hidden_size, cfg.intermediate_size), 1,
            )

        missing = sorted(set(plan) - set(raw_tensors))
        if missing:
            raise sleek_io.FlatFileError(path, "names", f"missing expected tensor(s): {missing}")
        aliases = dict(full_lay.aliases)
        unexpected = []
        for extra in sorted(set(raw_tensors) - set(plan)):
            canon = aliases.get(extra)
            if canon is not None and canon in raw_tensors:
                t_ext, t_can = raw_tensors[extra], raw_tensors[canon]
                if (
                    t_ext.dtype is not t_can.dtype
                    or t_ext.shape != t_can.shape
                    or not np.array_equal(
                        np.ascontiguousarray(t_ext.numpy()).view(np.uint8),
                        np.ascontiguousarray(t_can.numpy()).view(np.uint8),
                    )
                ):
                    raise sleek_io.FlatFileError(
                        path,
                        extra,
                        f"tied alias {extra!r} is present in checkpoint but not bit-equal to {canon!r}",
                    )
                continue
            unexpected.append(extra)
        if unexpected:
            raise sleek_io.FlatFileError(path, "names", f"unexpected tensor(s) in checkpoint: {unexpected}")

        for name, (dst_t, full_shape, axis) in plan.items():
            src_t = raw_tensors[name]
            if tuple(src_t.shape) != full_shape:
                raise sleek_io.FlatFileError(
                    path,
                    name,
                    f"got {src_t.dtype.name}{list(src_t.shape)}, expected {dst_t.dtype.name}{list(full_shape)}",
                )
            sliced = _slice_tensor_for_tp(src_t, axis=axis, tp_rank=tp_rank, tp_world_size=tp_world_size)
            if sliced.dtype is not dst_t.dtype:
                if not cast_dtypes:
                    raise sleek_io.FlatFileError(
                        path,
                        name,
                        f"got {sliced.dtype.name}{list(src_t.shape)}, expected {dst_t.dtype.name}{list(full_shape)}",
                    )
                converted = sleek_io._cast_host_for_copy(sliced, dst_t.dtype)
                if converted is None:
                    raise sleek_io.FlatFileError(path, name, f"cannot cast {sliced.dtype.name} to {dst_t.dtype.name}")
                sliced = converted
            dst_t.copy_(sliced)
        return cls(shard_cfg, ar, tp_rank=tp_rank, tp_world_size=tp_world_size)

    @classmethod
    def shard_from(
        cls,
        full_weights: "Weights",
        tp_rank: int,
        tp_world_size: int,
        *,
        device: str | None = None,
    ) -> "Weights":
        """Shard an unsharded ``Weights`` instance into a new Megatron-LM tensor-parallel ``Arena``.

        Replicated: ``embed_tokens``, ``lm_head``, ``norm``, layer norms, ``q_norm``, ``k_norm``.
        Column-parallel (dim 0): ``q_proj``, ``k_proj``, ``v_proj`` (+ QKV biases), ``gate_proj``, ``up_proj``.
        Row-parallel (dim 1): ``o_proj``, ``down_proj``.
        """
        if not isinstance(full_weights, Weights):
            raise TypeError(f"Weights.shard_from expects a Weights instance, got {type(full_weights).__name__}")
        if full_weights.tp_world_size != 1:
            raise ValueError(
                f"Weights.shard_from requires unsharded source weights (tp_world_size == 1), "
                f"got tp_world_size={full_weights.tp_world_size}"
            )
        shard_cfg = full_weights.cfg.sharded_for_tp(tp_rank, tp_world_size)
        target_dev = full_weights.embed_tokens.device if device is None else device
        lay = cls.layout_for(shard_cfg)
        ar = arena.Arena(lay, {"w": sleek.bfloat16}, device=target_dev)
        sharded = cls(shard_cfg, ar, tp_rank=tp_rank, tp_world_size=tp_world_size)

        _copy_sharded_tensor(full_weights.embed_tokens, sharded.embed_tokens, axis=None, tp_rank=tp_rank, tp_world_size=tp_world_size)
        _copy_sharded_tensor(full_weights.norm, sharded.norm, axis=None, tp_rank=tp_rank, tp_world_size=tp_world_size)
        if not shard_cfg.tie_word_embeddings:
            _copy_sharded_tensor(full_weights.lm_head, sharded.lm_head, axis=None, tp_rank=tp_rank, tp_world_size=tp_world_size)

        for src_l, dst_l in zip(full_weights.layers, sharded.layers, strict=True):
            _copy_sharded_tensor(src_l.input_layernorm, dst_l.input_layernorm, axis=None, tp_rank=tp_rank, tp_world_size=tp_world_size)
            _copy_sharded_tensor(src_l.q_proj, dst_l.q_proj, axis=0, tp_rank=tp_rank, tp_world_size=tp_world_size)
            _copy_sharded_tensor(src_l.k_proj, dst_l.k_proj, axis=0, tp_rank=tp_rank, tp_world_size=tp_world_size)
            _copy_sharded_tensor(src_l.v_proj, dst_l.v_proj, axis=0, tp_rank=tp_rank, tp_world_size=tp_world_size)
            if shard_cfg.has_qkv_bias:
                assert src_l.q_bias is not None and dst_l.q_bias is not None
                assert src_l.k_bias is not None and dst_l.k_bias is not None
                assert src_l.v_bias is not None and dst_l.v_bias is not None
                _copy_sharded_tensor(src_l.q_bias, dst_l.q_bias, axis=0, tp_rank=tp_rank, tp_world_size=tp_world_size)
                _copy_sharded_tensor(src_l.k_bias, dst_l.k_bias, axis=0, tp_rank=tp_rank, tp_world_size=tp_world_size)
                _copy_sharded_tensor(src_l.v_bias, dst_l.v_bias, axis=0, tp_rank=tp_rank, tp_world_size=tp_world_size)
            if shard_cfg.has_learned_qk_norm:
                assert src_l.q_norm is not None and dst_l.q_norm is not None
                assert src_l.k_norm is not None and dst_l.k_norm is not None
                _copy_sharded_tensor(src_l.q_norm, dst_l.q_norm, axis=None, tp_rank=tp_rank, tp_world_size=tp_world_size)
                _copy_sharded_tensor(src_l.k_norm, dst_l.k_norm, axis=None, tp_rank=tp_rank, tp_world_size=tp_world_size)
            _copy_sharded_tensor(src_l.o_proj, dst_l.o_proj, axis=1, tp_rank=tp_rank, tp_world_size=tp_world_size)
            _copy_sharded_tensor(
                src_l.post_attention_layernorm, dst_l.post_attention_layernorm, axis=None, tp_rank=tp_rank, tp_world_size=tp_world_size,
            )
            _copy_sharded_tensor(src_l.gate_proj, dst_l.gate_proj, axis=0, tp_rank=tp_rank, tp_world_size=tp_world_size)
            _copy_sharded_tensor(src_l.up_proj, dst_l.up_proj, axis=0, tp_rank=tp_rank, tp_world_size=tp_world_size)
            _copy_sharded_tensor(src_l.down_proj, dst_l.down_proj, axis=1, tp_rank=tp_rank, tp_world_size=tp_world_size)

        return sharded
