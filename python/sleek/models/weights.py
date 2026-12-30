# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Arena-backed model weights loaded directly from Hugging Face ``safetensors`` (zero PyTorch, zero pickle)."""
from __future__ import annotations

import itertools
import os
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

import sleek
from sleek import arena, io as sleek_io
from .config import TransformerConfig

_WEIGHTS_GEN = itertools.count(1)


def _resolve_include_lm_head(include_lm_head: bool | None, skip_lm_head: bool | None) -> bool:
    if include_lm_head is not None and not isinstance(include_lm_head, bool):
        raise TypeError(f"include_lm_head must be a bool or None, got {type(include_lm_head).__name__}")
    if skip_lm_head is not None and not isinstance(skip_lm_head, bool):
        raise TypeError(f"skip_lm_head must be a bool or None, got {type(skip_lm_head).__name__}")
    if include_lm_head is None and skip_lm_head is None:
        return True
    if include_lm_head is None:
        return not skip_lm_head
    if skip_lm_head is None:
        return include_lm_head
    if include_lm_head == skip_lm_head:
        raise ValueError(
            f"conflicting arguments: include_lm_head={include_lm_head!r} and skip_lm_head={skip_lm_head!r}"
        )
    return include_lm_head


def _inspect_safetensors_headers(
    path: str | os.PathLike[str],
) -> tuple[list[tuple[str, dict[str, dict], int]], set[str]]:
    """Read and validate safetensors headers only (zero tensor data read)."""
    shard_files = sleek_io._safetensors_shard_files(path)
    shards: list[tuple[str, dict[str, dict], int]] = []
    all_keys: set[str] = set()
    for sf in shard_files:
        entries, _, start = sleek_io.read_header(sf, strict_align=False)
        for k in entries:
            if k in all_keys:
                raise sleek_io.FlatFileError(sf, k, "duplicate tensor across shards")
            all_keys.add(k)
        shards.append((sf, entries, start))
    return shards, all_keys


def _detect_key_prefix(path: str | os.PathLike[str], ckpt_keys: set[str]) -> str:
    """Auto-detect ``'model.'`` vs bare ``''`` backbone key prefix; fail loud if neither or both exist."""
    has_model = (
        "model.embed_tokens.weight" in ckpt_keys
        or "model.norm.weight" in ckpt_keys
        or any(k.startswith("model.layers.") for k in ckpt_keys)
    )
    has_bare = (
        "embed_tokens.weight" in ckpt_keys
        or "norm.weight" in ckpt_keys
        or any(k.startswith("layers.") for k in ckpt_keys)
    )
    if has_model and has_bare:
        raise ValueError(
            f"{os.fspath(path)}: ambiguous safetensors key prefix: checkpoint contains both "
            "'model.*' and bare ('embed_tokens'/'layers'/'norm') keys"
        )
    if not has_model and not has_bare:
        raise ValueError(
            f"{os.fspath(path)}: cannot detect safetensors key prefix: neither 'model.*' nor "
            "bare ('embed_tokens'/'layers'/'norm') backbone keys found"
        )
    return "model." if has_model else ""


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
        self.lm_head: sleek.Tensor | None = views.get("lm_head.weight")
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
    def layout_for(
        cfg: TransformerConfig,
        *,
        include_lm_head: bool | None = None,
        skip_lm_head: bool | None = None,
    ) -> arena.Layout:
        inc_head = _resolve_include_lm_head(include_lm_head, skip_lm_head)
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
        aliases: dict[str, str] = {}
        if inc_head:
            if cfg.tie_word_embeddings:
                aliases["lm_head.weight"] = "model.embed_tokens.weight"
            else:
                tail.append(("lm_head.weight", (cfg.vocab_size, cfg.hidden_size)))
        groups.append(("head", tail))
        return arena.Layout(groups, align=64, aliases=aliases)

    @classmethod
    def allocate_empty(
        cls,
        cfg: TransformerConfig,
        *,
        device: str = "cuda",
        include_lm_head: bool | None = None,
        skip_lm_head: bool | None = None,
        tp_rank: int = 0,
        tp_world_size: int = 1,
    ) -> "Weights":
        """Allocate a zero-filled ``Weights`` arena with zero disk I/O (supports ``sleek.memory.planning(...)``)."""
        inc_head = _resolve_include_lm_head(include_lm_head, skip_lm_head)
        shard_cfg = cfg.sharded_for_tp(tp_rank, tp_world_size)
        lay = cls.layout_for(shard_cfg, include_lm_head=inc_head)
        ar = arena.Arena(lay, {"w": sleek.bfloat16}, device=device)
        return cls(shard_cfg, ar, tp_rank=tp_rank, tp_world_size=tp_world_size)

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
        include_lm_head: bool | None = None,
        skip_lm_head: bool | None = None,
    ) -> "Weights":
        inc_head = _resolve_include_lm_head(include_lm_head, skip_lm_head)
        shard_cfg = cfg.sharded_for_tp(tp_rank, tp_world_size)
        ignore_keys = ("lm_head.weight",) if not inc_head else None
        if tp_world_size == 1:
            _, ckpt_keys = _inspect_safetensors_headers(path)
            key_prefix = _detect_key_prefix(path, ckpt_keys)
            lay = cls.layout_for(cfg, include_lm_head=inc_head)
            ar = arena.Arena(lay, {"w": sleek.bfloat16}, device=device)
            views = ar.views("w")
            q_dim, kv_dim, inter = cfg.q_dim, cfg.kv_dim, cfg.intermediate_size
            mlp_pfx = cfg.mlp_key_prefix
            dst: dict[str, sleek.Tensor] = {
                f"{key_prefix}embed_tokens.weight": views["model.embed_tokens.weight"],
                f"{key_prefix}norm.weight": views["model.norm.weight"],
            }
            if inc_head and not cfg.tie_word_embeddings:
                dst["lm_head.weight"] = views["lm_head.weight"]
            for i in range(cfg.num_hidden_layers):
                vp = f"model.layers.{i}"
                kp = f"{key_prefix}layers.{i}"
                qkv = views[f"{vp}.self_attn.qkv_proj.weight"]
                gu = views[f"{vp}.mlp.gate_up_proj.weight"]
                dst[f"{kp}.input_layernorm.weight"] = views[f"{vp}.input_layernorm.weight"]
                dst[f"{kp}.self_attn.q_proj.weight"] = qkv[:q_dim]
                dst[f"{kp}.self_attn.k_proj.weight"] = qkv[q_dim : q_dim + kv_dim]
                dst[f"{kp}.self_attn.v_proj.weight"] = qkv[q_dim + kv_dim :]
                if cfg.has_qkv_bias:
                    qkv_b = views[f"{vp}.self_attn.qkv_proj.bias"]
                    dst[f"{kp}.self_attn.q_proj.bias"] = qkv_b[:q_dim]
                    dst[f"{kp}.self_attn.k_proj.bias"] = qkv_b[q_dim : q_dim + kv_dim]
                    dst[f"{kp}.self_attn.v_proj.bias"] = qkv_b[q_dim + kv_dim :]
                if cfg.has_learned_qk_norm:
                    dst[f"{kp}.self_attn.q_norm.weight"] = views[f"{vp}.self_attn.q_norm.weight"]
                    dst[f"{kp}.self_attn.k_norm.weight"] = views[f"{vp}.self_attn.k_norm.weight"]
                dst[f"{kp}.self_attn.o_proj.weight"] = views[f"{vp}.self_attn.o_proj.weight"]
                dst[f"{kp}.post_attention_layernorm.weight"] = views[f"{vp}.post_attention_layernorm.weight"]
                dst[f"{kp}.{mlp_pfx}.gate_proj.weight"] = gu[:inter]
                dst[f"{kp}.{mlp_pfx}.up_proj.weight"] = gu[inter:]
                dst[f"{kp}.{mlp_pfx}.down_proj.weight"] = views[f"{vp}.mlp.down_proj.weight"]
            tied_aliases = (
                {"lm_head.weight": f"{key_prefix}embed_tokens.weight"}
                if (inc_head and cfg.tie_word_embeddings)
                else None
            )
            sleek_io.load_safetensors_dir(
                path,
                into=dst,
                threads=threads,
                strict_align=False,
                strict=True,
                allow_tied_aliases=tied_aliases,
                ignore_keys=ignore_keys,
                cast_dtypes=cast_dtypes,
            )
            return cls(cfg, ar, tp_rank=0, tp_world_size=1)

        # TP > 1: read full tensors once on host and slice directly into the sharded device arena
        # so GPU VRAM never holds unsharded weights.
        shard_lay = cls.layout_for(shard_cfg, include_lm_head=inc_head)
        ar = arena.Arena(shard_lay, {"w": sleek.bfloat16}, device=device)
        if str(device) == "meta":
            return cls(shard_cfg, ar, tp_rank=tp_rank, tp_world_size=tp_world_size)
        _, ckpt_keys = _inspect_safetensors_headers(path)
        key_prefix = _detect_key_prefix(path, ckpt_keys)
        views = ar.views("w")
        raw_tensors = sleek_io.load_safetensors_dir(
            path,
            into=None,
            threads=threads,
            strict_align=False,
            ignore_keys=ignore_keys,
        )
        sq, skv, sinter = shard_cfg.q_dim, shard_cfg.kv_dim, shard_cfg.intermediate_size
        mlp_pfx = cfg.mlp_key_prefix
        plan: dict[str, tuple[sleek.Tensor, tuple[int, ...], int | None]] = {
            f"{key_prefix}embed_tokens.weight": (
                views["model.embed_tokens.weight"], (cfg.vocab_size, cfg.hidden_size), None,
            ),
            f"{key_prefix}norm.weight": (views["model.norm.weight"], (cfg.hidden_size,), None),
        }
        if inc_head and not cfg.tie_word_embeddings:
            plan["lm_head.weight"] = (views["lm_head.weight"], (cfg.vocab_size, cfg.hidden_size), None)
        for i in range(cfg.num_hidden_layers):
            vp = f"model.layers.{i}"
            kp = f"{key_prefix}layers.{i}"
            qkv = views[f"{vp}.self_attn.qkv_proj.weight"]
            gu = views[f"{vp}.mlp.gate_up_proj.weight"]
            plan[f"{kp}.input_layernorm.weight"] = (views[f"{vp}.input_layernorm.weight"], (cfg.hidden_size,), None)
            plan[f"{kp}.self_attn.q_proj.weight"] = (qkv[:sq], (cfg.q_dim, cfg.hidden_size), 0)
            plan[f"{kp}.self_attn.k_proj.weight"] = (qkv[sq : sq + skv], (cfg.kv_dim, cfg.hidden_size), 0)
            plan[f"{kp}.self_attn.v_proj.weight"] = (qkv[sq + skv :], (cfg.kv_dim, cfg.hidden_size), 0)
            if cfg.has_qkv_bias:
                qkv_b = views[f"{vp}.self_attn.qkv_proj.bias"]
                plan[f"{kp}.self_attn.q_proj.bias"] = (qkv_b[:sq], (cfg.q_dim,), 0)
                plan[f"{kp}.self_attn.k_proj.bias"] = (qkv_b[sq : sq + skv], (cfg.kv_dim,), 0)
                plan[f"{kp}.self_attn.v_proj.bias"] = (qkv_b[sq + skv :], (cfg.kv_dim,), 0)
            if cfg.has_learned_qk_norm:
                plan[f"{kp}.self_attn.q_norm.weight"] = (views[f"{vp}.self_attn.q_norm.weight"], (cfg.head_dim,), None)
                plan[f"{kp}.self_attn.k_norm.weight"] = (views[f"{vp}.self_attn.k_norm.weight"], (cfg.head_dim,), None)
            plan[f"{kp}.self_attn.o_proj.weight"] = (
                views[f"{vp}.self_attn.o_proj.weight"], (cfg.hidden_size, cfg.q_dim), 1,
            )
            plan[f"{kp}.post_attention_layernorm.weight"] = (
                views[f"{vp}.post_attention_layernorm.weight"], (cfg.hidden_size,), None,
            )
            plan[f"{kp}.{mlp_pfx}.gate_proj.weight"] = (gu[:sinter], (cfg.intermediate_size, cfg.hidden_size), 0)
            plan[f"{kp}.{mlp_pfx}.up_proj.weight"] = (gu[sinter:], (cfg.intermediate_size, cfg.hidden_size), 0)
            plan[f"{kp}.{mlp_pfx}.down_proj.weight"] = (
                views[f"{vp}.mlp.down_proj.weight"], (cfg.hidden_size, cfg.intermediate_size), 1,
            )

        missing = sorted(set(plan) - set(raw_tensors))
        if missing:
            raise sleek_io.FlatFileError(path, "names", f"missing expected tensor(s): {missing}")
        aliases = (
            {"lm_head.weight": f"{key_prefix}embed_tokens.weight"}
            if (inc_head and cfg.tie_word_embeddings)
            else {}
        )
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

    from_safetensors_dir = from_safetensors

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
        inc_head = full_weights.lm_head is not None
        lay = cls.layout_for(shard_cfg, include_lm_head=inc_head)
        ar = arena.Arena(lay, {"w": sleek.bfloat16}, device=target_dev)
        sharded = cls(shard_cfg, ar, tp_rank=tp_rank, tp_world_size=tp_world_size)

        _copy_sharded_tensor(full_weights.embed_tokens, sharded.embed_tokens, axis=None, tp_rank=tp_rank, tp_world_size=tp_world_size)
        _copy_sharded_tensor(full_weights.norm, sharded.norm, axis=None, tp_rank=tp_rank, tp_world_size=tp_world_size)
        if inc_head and not shard_cfg.tie_word_embeddings:
            assert full_weights.lm_head is not None and sharded.lm_head is not None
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


def _validate_lm_head_entry(
    shard_path: str,
    entry: dict,
    cfg: TransformerConfig,
    tensor_name: str,
):
    """Validate shape and dtype of a safetensors LM-head / embed_tokens header entry."""
    shape = tuple(entry["shape"])
    expected_shape = (cfg.vocab_size, cfg.hidden_size)
    if shape != expected_shape:
        raise sleek_io.FlatFileError(
            shard_path,
            tensor_name,
            f"got {entry['dtype']}{list(shape)}, expected BF16{list(expected_shape)}",
        )
    st_dtype = entry["dtype"]
    dtype_name = sleek_io._FROM_ST.get(st_dtype)
    if dtype_name not in ("bfloat16", "float16", "float32"):
        raise sleek_io.FlatFileError(
            shard_path,
            tensor_name,
            f"unsupported dtype {st_dtype!r} for LM head rows (expected BF16, F16, or F32)",
        )
    return sleek_io._BY_NAME[dtype_name]


def _read_safetensors_rows_bf16(
    shard_path: str,
    entry: dict,
    data_start: int,
    ids: list[int],
    cfg: TransformerConfig,
    tensor_name: str,
) -> sleek.Tensor:
    """Read only the requested row slices from a 2-D safetensors matrix on CPU as a contiguous BF16 Tensor."""
    src_dt = _validate_lm_head_entry(shard_path, entry, cfg, tensor_name)
    row_bytes = cfg.hidden_size * src_dt.itemsize
    base_off = data_start + int(entry["data_offsets"][0])
    arr = np.empty((len(ids), cfg.hidden_size), dtype=src_dt.np)
    if ids and row_bytes > 0:
        with memoryview(arr).cast("B") as mv, open(shard_path, "rb") as fh:
            for i, tid in enumerate(ids):
                fh.seek(base_off + tid * row_bytes)
                chunk = fh.read(row_bytes)
                if len(chunk) != row_bytes:
                    raise sleek_io.FlatFileError(
                        shard_path,
                        tensor_name,
                        f"short read at row {tid}: got {len(chunk)} of {row_bytes} bytes",
                    )
                mv[i * row_bytes : (i + 1) * row_bytes] = chunk
    src_t = sleek.from_numpy(arr)
    if src_t.dtype is not src_dt:
        src_t = src_t.view(src_dt)
    if src_dt is sleek.bfloat16:
        return src_t
    converted = sleek_io._cast_host_for_copy(src_t, sleek.bfloat16)
    if converted is None:
        raise sleek_io.FlatFileError(shard_path, tensor_name, f"cannot cast {src_dt.name} to bfloat16")
    return converted


def _gather_rows_from_embed_tokens(
    embed_tokens: sleek.Tensor,
    ids: list[int],
    cfg: TransformerConfig,
    device: str,
) -> sleek.Tensor:
    if not isinstance(embed_tokens, sleek.Tensor):
        raise TypeError(f"embed_tokens must be a sleek.Tensor, got {type(embed_tokens).__name__}")
    if tuple(embed_tokens.shape) != (cfg.vocab_size, cfg.hidden_size):
        raise ValueError(
            f"embed_tokens shape {tuple(embed_tokens.shape)} != expected {(cfg.vocab_size, cfg.hidden_size)}"
        )
    if embed_tokens.dtype is not sleek.bfloat16 and embed_tokens.is_cuda:
        raise ValueError(f"embed_tokens on CUDA must be bfloat16, got {sleek.ptx.dtype_name(embed_tokens)}")
    dst = sleek.empty((len(ids), cfg.hidden_size), dtype=sleek.bfloat16, device=device)
    if str(device) == "meta":
        return dst
    if embed_tokens.device == "meta":
        raise ValueError("cannot gather rows from a meta embed_tokens tensor onto an allocated device")
    if not ids:
        return dst
    if embed_tokens.dtype is sleek.bfloat16:
        for i, tid in enumerate(ids):
            dst[i].copy_(embed_tokens[tid])
        return dst
    for i, tid in enumerate(ids):
        converted = sleek_io._cast_host_for_copy(embed_tokens[tid], sleek.bfloat16)
        if converted is None:
            raise ValueError(f"cannot cast embed_tokens dtype {sleek.ptx.dtype_name(embed_tokens)} to bfloat16")
        dst[i].copy_(converted)
    return dst


def load_lm_head_rows(
    path: str | os.PathLike[str] | None,
    cfg: TransformerConfig,
    token_ids: Sequence[int],
    *,
    device: str = "cuda",
    embed_tokens: sleek.Tensor | None = None,
) -> sleek.Tensor:
    """Read ONLY the requested ``[len(token_ids), hidden_size]`` BF16 rows of ``lm_head.weight``.

    For untied checkpoints containing ``lm_head.weight``, reads only the requested row byte slices
    directly from the safetensors file on CPU (never loading or allocating ``[vocab_size, H]`` on
    CPU or GPU). When ``cfg.tie_word_embeddings=True`` or ``lm_head.weight`` is absent from the
    checkpoint, gathers the rows from ``embed_tokens`` (or slices ``embed_tokens.weight`` from disk
    when ``embed_tokens`` is not supplied).
    """
    ids: list[int] = []
    for tid in token_ids:
        if isinstance(tid, bool) or not isinstance(tid, (int, np.integer)):
            raise TypeError(f"token_ids must contain integers, got {type(tid).__name__}")
        tid_i = int(tid)
        if not (0 <= tid_i < cfg.vocab_size):
            raise ValueError(f"token_id {tid_i} out of range [0, {cfg.vocab_size})")
        ids.append(tid_i)

    if cfg.tie_word_embeddings and embed_tokens is not None:
        return _gather_rows_from_embed_tokens(embed_tokens, ids, cfg, device)

    if path is None:
        if embed_tokens is not None:
            return _gather_rows_from_embed_tokens(embed_tokens, ids, cfg, device)
        raise ValueError("load_lm_head_rows requires 'path' or 'embed_tokens'")

    shards, ckpt_keys = _inspect_safetensors_headers(path)

    def _find_entry(name: str) -> tuple[str, dict, int] | None:
        for sf, entries, start in shards:
            if name in entries:
                return sf, entries[name], start
        return None

    if not cfg.tie_word_embeddings:
        lm_loc = _find_entry("lm_head.weight")
        if lm_loc is not None:
            sf, entry, start = lm_loc
            if str(device) == "meta":
                _validate_lm_head_entry(sf, entry, cfg, "lm_head.weight")
                return sleek.empty((len(ids), cfg.hidden_size), dtype=sleek.bfloat16, device="meta")
            rows_host = _read_safetensors_rows_bf16(sf, entry, start, ids, cfg, "lm_head.weight")
            dst = sleek.empty((len(ids), cfg.hidden_size), dtype=sleek.bfloat16, device=device)
            if ids:
                dst.copy_(rows_host)
            return dst
        if embed_tokens is not None:
            return _gather_rows_from_embed_tokens(embed_tokens, ids, cfg, device)

    key_prefix = _detect_key_prefix(path, ckpt_keys)
    emb_name = f"{key_prefix}embed_tokens.weight"
    emb_loc = _find_entry(emb_name)
    if emb_loc is None:
        raise sleek_io.FlatFileError(path, "names", f"missing expected tensor {emb_name!r} for LM head rows")
    sf, entry, start = emb_loc
    if str(device) == "meta":
        _validate_lm_head_entry(sf, entry, cfg, emb_name)
        return sleek.empty((len(ids), cfg.hidden_size), dtype=sleek.bfloat16, device="meta")
    rows_host = _read_safetensors_rows_bf16(sf, entry, start, ids, cfg, emb_name)
    dst = sleek.empty((len(ids), cfg.hidden_size), dtype=sleek.bfloat16, device=device)
    if ids:
        dst.copy_(rows_host)
    return dst
