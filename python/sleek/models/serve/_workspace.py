# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Static paged workspace, W4A16 weight containers, request state, and serving introspection helpers."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
import itertools
import math
from typing import Any

import numpy as np

import sleek
from sleek.quant import pack_w4_groupwise

from ..config import TransformerConfig
from ..tp import format_tp_explain
from ..transformer import build_nope_cos_sin, build_rope_cos_sin, compute_rope_inv_freq
from ._sampler import GpuSampler

_PWS_GEN = itertools.count(1)


@dataclass
class PagedWorkspace:
    """Explicit static VRAM workspace for continuous-batching paged-KV prefill and CUDAGraph decode."""

    cfg: TransformerConfig
    kv_caches: tuple[Any, ...]
    allocator: Any
    sampler: GpuSampler
    cos_sin: sleek.Tensor
    max_batch: int
    num_blocks: int
    block_size: int
    max_prefill_chunk: int
    max_blocks_per_seq: int
    max_seq: int
    locality_domain: int | None
    # Static scratch activations sized for max_tokens = max(max_batch, max_prefill_chunk)
    h0: sleek.Tensor
    h1: sleek.Tensor
    normed: sleek.Tensor
    q_proj: sleek.Tensor
    q_rot: sleek.Tensor
    k_proj: sleek.Tensor
    v_proj: sleek.Tensor
    attn_out: sleek.Tensor
    o_proj: sleek.Tensor
    gate: sleek.Tensor
    up: sleek.Tensor
    swiglu: sleek.Tensor
    down: sleek.Tensor
    logits: sleek.Tensor
    # Device-resident metadata buffers (CUDAGraph-safe static addresses)
    token_ids_dev: sleek.Tensor
    positions_dev: sleek.Tensor
    slot_mapping_dev: sleek.Tensor
    page_table_dev: sleek.Tensor
    kv_lens_dev: sleek.Tensor
    q_lens_dev: sleek.Tensor
    # Pinned host staging buffers for zero-alloc H2D metadata upload
    token_ids_host: sleek.Tensor
    positions_host: sleek.Tensor
    slot_mapping_host: sleek.Tensor
    page_table_host: sleek.Tensor
    kv_lens_host: sleek.Tensor
    q_lens_host: sleek.Tensor
    nope_cos_sin: sleek.Tensor | None = None
    ones_hd: sleek.Tensor | None = None
    rope_attention_factor: float = 1.0
    generation: int = field(default_factory=lambda: next(_PWS_GEN))

    @classmethod
    def allocate(
        cls,
        cfg: TransformerConfig,
        *,
        max_batch: int = 8,
        num_blocks: int = 256,
        block_size: int = 16,
        max_prefill_chunk: int = 256,
        max_seq: int | None = None,
        device: str = "cuda",
        locality_domain: int | None = None,
        target: str | None = None,
    ) -> "PagedWorkspace":
        if cfg.head_dim not in (64, 128):
            raise ValueError(f"PagedWorkspace requires head_dim in (64, 128), got {cfg.head_dim}")
        if max_batch < 1 or num_blocks < 1 or max_prefill_chunk < 1:
            raise ValueError("PagedWorkspace: max_batch, num_blocks, and max_prefill_chunk must be >= 1")
        cap_tokens = int(num_blocks) * int(block_size)
        eff_max_seq = int(max_seq) if max_seq is not None else min(cfg.max_position_embeddings, cap_tokens)
        eff_max_seq = max(eff_max_seq, int(block_size))
        max_blocks_per_seq = (eff_max_seq + int(block_size) - 1) // int(block_size)
        max_tokens = max(int(max_batch), int(max_prefill_chunk))
        loc = int(locality_domain) if locality_domain is not None else None

        bf16 = sleek.bfloat16
        i32 = sleek.int32
        _, attn_factor = compute_rope_inv_freq(
            cfg.head_dim,
            cfg.rope_theta,
            rope_scaling=cfg.rope_scaling,
            max_position_embeddings=cfg.max_position_embeddings,
        )

        def _alloc(shape: tuple[int, ...], dt: Any, *, zero: bool = False) -> sleek.Tensor:
            t = sleek.empty(shape, dtype=dt, device=device, locality_domain=loc)
            if zero:
                t.zero_()
            return t

        cos_sin_tmp = build_rope_cos_sin(
            eff_max_seq,
            cfg.head_dim,
            cfg.rope_theta,
            rope_scaling=cfg.rope_scaling,
            max_position_embeddings=cfg.max_position_embeddings,
            device="cpu",
        )
        cos_sin = _alloc(tuple(cos_sin_tmp.shape), sleek.float32)
        cos_sin.copy_(cos_sin_tmp)

        has_nope = cfg.use_rope_layers is not None and not all(cfg.use_rope_layers)
        if has_nope:
            nope_tmp = build_nope_cos_sin(eff_max_seq, cfg.head_dim, device="cpu")
            nope_cos_sin: sleek.Tensor | None = _alloc(tuple(nope_tmp.shape), sleek.float32)
            nope_cos_sin.copy_(nope_tmp)
        else:
            nope_cos_sin = None

        if cfg.qk_norm == "l2_post_rope":
            ones_tmp = sleek.from_numpy(np.ones((cfg.head_dim,), dtype=np.float32)).to(bf16)
            ones_hd: sleek.Tensor | None = _alloc((cfg.head_dim,), bf16)
            ones_hd.copy_(ones_tmp)
        else:
            ones_hd = None

        from sleek.paged_kv import PagedKVCache

        kv_cls = PagedKVCache
        kv_caches = tuple(
            kv_cls.allocate(
                num_blocks=int(num_blocks),
                block_size=int(block_size),
                num_kv_heads=cfg.num_key_value_heads,
                head_dim=cfg.head_dim,
                device=device,
                target=target,
                locality_domain=loc,
            )
            for _ in range(cfg.num_hidden_layers)
        )
        allocator = kv_cls.BlockAllocator(int(num_blocks), int(block_size))
        sampler = GpuSampler(int(max_batch), device=device, target=target, locality_domain=loc)

        return cls(
            cfg=cfg,
            kv_caches=kv_caches,
            allocator=allocator,
            sampler=sampler,
            cos_sin=cos_sin,
            max_batch=int(max_batch),
            num_blocks=int(num_blocks),
            block_size=int(block_size),
            max_prefill_chunk=int(max_prefill_chunk),
            max_blocks_per_seq=int(max_blocks_per_seq),
            max_seq=eff_max_seq,
            locality_domain=loc,
            h0=_alloc((max_tokens, cfg.hidden_size), bf16),
            h1=_alloc((max_tokens, cfg.hidden_size), bf16),
            normed=_alloc((max_tokens, cfg.hidden_size), bf16),
            q_proj=_alloc((max_tokens, cfg.q_dim), bf16),
            q_rot=_alloc((max_tokens, cfg.q_dim), bf16),
            k_proj=_alloc((max_tokens, cfg.kv_dim), bf16),
            v_proj=_alloc((max_tokens, cfg.kv_dim), bf16),
            attn_out=_alloc((max_tokens, cfg.q_dim), bf16),
            o_proj=_alloc((max_tokens, cfg.hidden_size), bf16),
            gate=_alloc((max_tokens, cfg.intermediate_size), bf16),
            up=_alloc((max_tokens, cfg.intermediate_size), bf16),
            swiglu=_alloc((max_tokens, cfg.intermediate_size), bf16),
            down=_alloc((max_tokens, cfg.hidden_size), bf16),
            logits=_alloc((int(max_batch), cfg.vocab_size), bf16),
            token_ids_dev=_alloc((max_tokens,), i32, zero=True),
            positions_dev=_alloc((max_tokens,), i32, zero=True),
            slot_mapping_dev=_alloc((max_tokens,), i32, zero=True),
            page_table_dev=_alloc((int(max_batch), int(max_blocks_per_seq)), i32, zero=True),
            kv_lens_dev=_alloc((int(max_batch),), i32, zero=True),
            q_lens_dev=_alloc((int(max_batch),), i32, zero=True),
            token_ids_host=sleek.empty((max_tokens,), dtype=i32, device="cpu", pin_memory=True),
            positions_host=sleek.empty((max_tokens,), dtype=i32, device="cpu", pin_memory=True),
            slot_mapping_host=sleek.empty((max_tokens,), dtype=i32, device="cpu", pin_memory=True),
            page_table_host=sleek.empty((int(max_batch), int(max_blocks_per_seq)), dtype=i32, device="cpu", pin_memory=True),
            kv_lens_host=sleek.empty((int(max_batch),), dtype=i32, device="cpu", pin_memory=True),
            q_lens_host=sleek.empty((int(max_batch),), dtype=i32, device="cpu", pin_memory=True),
            nope_cos_sin=nope_cos_sin,
            ones_hd=ones_hd,
            rope_attention_factor=float(attn_factor),
        )

    @property
    def kv_bytes(self) -> int:
        return sum(int(c.nbytes) for c in self.kv_caches)

    @property
    def scratch_bytes(self) -> int:
        tensors = (
            self.cos_sin,
            self.h0,
            self.h1,
            self.normed,
            self.q_proj,
            self.q_rot,
            self.k_proj,
            self.v_proj,
            self.attn_out,
            self.o_proj,
            self.gate,
            self.up,
            self.swiglu,
            self.down,
            self.logits,
            self.token_ids_dev,
            self.positions_dev,
            self.slot_mapping_dev,
            self.page_table_dev,
            self.kv_lens_dev,
            self.q_lens_dev,
            self.sampler.out_tokens_dev,
        )
        total = sum(int(t.numel()) * int(t.element_size()) for t in tensors)
        if self.nope_cos_sin is not None:
            total += int(self.nope_cos_sin.numel()) * int(self.nope_cos_sin.element_size())
        if self.ones_hd is not None:
            total += int(self.ones_hd.numel()) * int(self.ones_hd.element_size())
        return total

    @property
    def vram_bytes(self) -> int:
        return self.kv_bytes + self.scratch_bytes

    def explain(self) -> str:
        kv_mib = self.kv_bytes / float(1 << 20)
        sc_mib = self.scratch_bytes / float(1 << 20)
        tot_mib = self.vram_bytes / float(1 << 20)
        cap = self.num_blocks * self.block_size
        dom_s = f", locality_domain={self.locality_domain}" if self.locality_domain is not None else ""
        return (
            f"PagedWorkspace(layers={len(self.kv_caches)}, max_batch={self.max_batch}, "
            f"blocks={self.num_blocks}x{self.block_size} [{cap:,} tok], "
            f"max_prefill_chunk={self.max_prefill_chunk}, "
            f"kv={kv_mib:.2f} MiB, scratch={sc_mib:.2f} MiB, total={tot_mib:.2f} MiB{dom_s})"
        )

    def __repr__(self) -> str:
        return self.explain()


# ------------------------------------------------------------------------------ W4A16 Weight Container


@dataclass(frozen=True)
class _QuantLinear:
    packed: sleek.Tensor
    scales: sleek.Tensor
    bf16_bytes: int

    @property
    def quant_bytes(self) -> int:
        return (
            int(self.packed.numel()) * int(self.packed.element_size())
            + int(self.scales.numel()) * int(self.scales.element_size())
        )


@dataclass(frozen=True)
class _QuantLayer:
    q_proj: _QuantLinear
    k_proj: _QuantLinear
    v_proj: _QuantLinear
    o_proj: _QuantLinear
    gate_proj: _QuantLinear
    up_proj: _QuantLinear
    down_proj: _QuantLinear


def _pack_quant_weights(
    cfg: TransformerConfig,
    weights: Any,
    fmt: str,
    *,
    group_size: int,
    quantize_lm_head: bool,
) -> tuple[str, tuple[_QuantLayer, ...], _QuantLinear | None, int, int]:
    norm_fmt = str(fmt).strip().lower()
    if norm_fmt not in ("nf4", "nvfp4", "e2m1"):
        raise ValueError(f"ContinuousBatchEngine: weights_quant must be None, 'nf4', or 'nvfp4', got {fmt!r}")
    eff_fmt = "nvfp4" if norm_fmt in ("nvfp4", "e2m1") else "nf4"
    linear_bf16_bytes = 0
    linear_quant_bytes = 0

    def _pack_one(w: sleek.Tensor) -> _QuantLinear:
        nonlocal linear_bf16_bytes, linear_quant_bytes
        p, s = pack_w4_groupwise(w, group_size=group_size, fmt=eff_fmt, scale_dtype="bfloat16")
        bf16_b = int(w.numel()) * int(w.element_size())
        ql = _QuantLinear(packed=p, scales=s, bf16_bytes=bf16_b)
        linear_bf16_bytes += bf16_b
        linear_quant_bytes += ql.quant_bytes
        return ql

    q_layers = []
    for lw in weights.layers:
        q_layers.append(
            _QuantLayer(
                q_proj=_pack_one(lw.q_proj),
                k_proj=_pack_one(lw.k_proj),
                v_proj=_pack_one(lw.v_proj),
                o_proj=_pack_one(lw.o_proj),
                gate_proj=_pack_one(lw.gate_proj),
                up_proj=_pack_one(lw.up_proj),
                down_proj=_pack_one(lw.down_proj),
            )
        )
    q_lm_head: _QuantLinear | None = None
    if quantize_lm_head and (cfg.hidden_size % group_size) == 0:
        q_lm_head = _pack_one(weights.lm_head)
    return eff_fmt, tuple(q_layers), q_lm_head, linear_bf16_bytes, linear_quant_bytes


# ------------------------------------------------------------------------------ Request State & Introspection


@dataclass
class RequestState:
    """State of a single generation request tracked by ``ContinuousBatchEngine``."""

    request_id: int
    prompt_ids: list[int]
    max_new_tokens: int
    temperature: float = 0.0
    top_k: int = 0
    top_p: float = 1.0
    stop_on_eos: bool = True
    seed: int | None = None
    status: str = "waiting"  # waiting | prefilling | decoding | finished
    blocks: list[int] = field(default_factory=list)
    cached_prefix_tokens: int = 0
    prefilled_tokens: int = 0
    kv_len: int = 0
    generated_ids: list[int] = field(default_factory=list)
    _decode_step: int = 0


def _validate_new_request(
    cfg: TransformerConfig,
    ws: PagedWorkspace,
    prompt_ids: Sequence[int],
    max_new_tokens: int,
    *,
    temperature: float,
    top_k: int,
    top_p: float,
) -> tuple[list[int], float, int, float]:
    prompt = [int(t) for t in prompt_ids]
    if not prompt:
        raise ValueError("ContinuousBatchEngine.add_request: prompt_ids must be non-empty")
    vocab_size = int(cfg.vocab_size)
    for tok in prompt:
        if tok < 0 or tok >= vocab_size:
            raise ValueError(
                f"ContinuousBatchEngine.add_request: token id {tok} out of range [0, {vocab_size})"
            )
    if int(max_new_tokens) < 1:
        raise ValueError(f"ContinuousBatchEngine.add_request: max_new_tokens must be >= 1, got {max_new_tokens}")
    if len(prompt) + int(max_new_tokens) > ws.max_seq:
        raise ValueError(
            f"Request length {len(prompt)} + max_new_tokens {max_new_tokens} exceeds workspace max_seq={ws.max_seq}"
        )
    bs = ws.block_size
    prompt_blocks = (len(prompt) + bs - 1) // bs
    if prompt_blocks > ws.num_blocks:
        raise ValueError(
            f"ContinuousBatchEngine.add_request: prompt of {len(prompt)} tokens needs {prompt_blocks} blocks, "
            f"exceeding workspace num_blocks={ws.num_blocks}"
        )
    temp = float(temperature)
    tk = int(top_k)
    tp = float(top_p)
    if not math.isfinite(temp) or temp < 0.0:
        raise ValueError(
            f"ContinuousBatchEngine.add_request: temperature must be finite and >= 0.0, got {temperature!r}"
        )
    if tk < 0:
        raise ValueError(f"ContinuousBatchEngine.add_request: top_k must be >= 0, got {top_k!r}")
    if not math.isfinite(tp) or tp < 0.0:
        raise ValueError(
            f"ContinuousBatchEngine.add_request: top_p must be finite and >= 0.0, got {top_p!r}"
        )
    return prompt, temp, tk, tp


def _build_engine_stats(engine: Any) -> dict[str, Any]:
    alloc_st = engine.ws.allocator.stats()
    bf16_total = int(engine.weights.total_bytes)
    if engine.weights_quant is not None and engine.linear_bf16_bytes > 0:
        non_lin = max(0, bf16_total - engine.linear_bf16_bytes)
        eff_weight_bytes = non_lin + engine.linear_quant_bytes
        quant_ratio = float(engine.linear_bf16_bytes) / float(max(1, engine.linear_quant_bytes))
    else:
        eff_weight_bytes = bf16_total
        quant_ratio = 1.0
    return {
        "weights_quant": engine.weights_quant or "bf16",
        "quant_group_size": engine.quant_group_size if engine.weights_quant else None,
        "weights_bf16_bytes": bf16_total,
        "weights_effective_bytes": eff_weight_bytes,
        "linear_bf16_bytes": engine.linear_bf16_bytes,
        "linear_quant_bytes": engine.linear_quant_bytes,
        "linear_compression_ratio": round(quant_ratio, 3),
        "kv_bytes": engine.ws.kv_bytes,
        "scratch_bytes": engine.ws.scratch_bytes,
        "workspace_vram_bytes": engine.ws.vram_bytes,
        "kv_capacity_tokens": engine.ws.num_blocks * engine.ws.block_size,
        "max_batch": engine.ws.max_batch,
        "block_size": engine.ws.block_size,
        "allocator": alloc_st,
        "decode_graph_captures": engine._decode_graph_captures,
        "decode_graph_replays": engine._decode_graph_replays,
        "prefill_steps": engine._prefill_steps,
        "decode_steps": engine._decode_steps,
        "total_tokens_prefilled": engine._total_tokens_prefilled,
        "total_tokens_decoded": engine._total_tokens_decoded,
        "locality": {
            "workspace_domain": engine.ws.locality_domain,
            "prefill_green_ctx": engine.prefill_green_ctx.to_dict() if engine.prefill_green_ctx is not None else None,
            "decode_green_ctx": engine.decode_green_ctx.to_dict() if engine.decode_green_ctx is not None else None,
        },
        "tp": engine.tp_group.to_dict() if engine.tp_group is not None else None,
    }


def _format_engine_explain(engine: Any) -> str:
    st = _build_engine_stats(engine)
    alloc = st["allocator"]
    w_mib = st["weights_effective_bytes"] / float(1 << 20)
    kv_mib = st["kv_bytes"] / float(1 << 20)
    sc_mib = st["scratch_bytes"] / float(1 << 20)
    tot_mib = (st["weights_effective_bytes"] + st["workspace_vram_bytes"]) / float(1 << 20)
    pf_s = (
        f"GreenCtx(sm={engine.prefill_green_ctx.sm_count}, dom={engine.prefill_green_ctx.locality_domain})"
        if engine.prefill_green_ctx is not None
        else "primary"
    )
    dec_s = (
        f"GreenCtx(sm={engine.decode_green_ctx.sm_count}, dom={engine.decode_green_ctx.locality_domain})"
        if engine.decode_green_ctx is not None
        else "primary"
    )
    q_s = (
        f"{st['weights_quant']}(g={engine.quant_group_size}, {st['linear_compression_ratio']:.2f}x linear)"
        if engine.weights_quant
        else "bf16"
    )
    return (
        f"ContinuousBatchEngine(weights={q_s} [{w_mib:.2f} MiB], "
        f"kv={kv_mib:.2f} MiB [{st['kv_capacity_tokens']:,} tok, bs={st['block_size']}], "
        f"scratch={sc_mib:.2f} MiB, total_static={tot_mib:.2f} MiB, "
        f"max_batch={st['max_batch']}, "
        f"prefix_hit_ratio={alloc['prefix_hit_ratio']:.1%} [{alloc['prefix_token_hits']} tok], "
        f"decode_graph={st['decode_graph_captures']}cap/{st['decode_graph_replays']}rep, "
        f"tp={format_tp_explain(engine.tp_group)}, "
        f"locality=[kv_dom={engine.ws.locality_domain}, prefill={pf_s}, decode={dec_s}])"
    )
