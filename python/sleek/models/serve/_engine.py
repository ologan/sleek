# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Continuous-batching Paged-KV, W4A16, and dual-die serving engine (``ContinuousBatchEngine``)."""
from __future__ import annotations

from collections.abc import Sequence
import itertools
import math
from types import SimpleNamespace
from typing import Any

import sleek
from sleek import cuda as sleek_cuda
import sleek.hosted as hosted
from sleek.quant import w4a16_linear

from .. import layers as layers_mod
from ..tp import TPGroup, validate_engine_tp_weights, validate_engine_tp_workspace
from ..transformer import CausalLM
from ._sampler import sample_active_requests
from ._workspace import (
    PagedWorkspace,
    RequestState,
    _QuantLayer,
    _QuantLinear,
    _build_engine_stats,
    _format_engine_explain,
    _pack_quant_weights,
    _validate_new_request,
)


class ContinuousBatchEngine:
    """Zero-PyTorch Continuous-Batching Paged-KV & Dual-Die Serving Engine wrapping ``CausalLM``.

    Features:
      - Chunked paged prefill + batched paged decode with ``PagedKVCache`` and ``BlockAllocator``.
      - Automatic content-hashed copy-on-write prefix-block sharing across requests with shared prompts.
      - Optional W4A16 weight-only quantisation (``weights_quant='nf4'|'nvfp4'``) for ``~3.8x`` linear
        weight VRAM reduction and memory-bandwidth-bound decode acceleration.
      - Single ``CUDAGraph`` batched decode capture with zero per-step allocations (``kv_lens`` &
        ``page_table`` mutated in-place on GPU across growing sequences and varying active batch size).
      - Optional dual-die ``GreenContext`` prefill/decode isolation (``prefill_green_ctx``,
        ``decode_green_ctx``) for tail-latency protection.
    """

    def __init__(
        self,
        model: CausalLM,
        *,
        workspace: PagedWorkspace | None = None,
        max_batch: int = 8,
        num_blocks: int = 256,
        block_size: int = 16,
        max_prefill_chunk: int = 256,
        max_seq: int | None = None,
        weights_quant: str | None = None,
        quant_group_size: int = 64,
        quantize_lm_head: bool | None = None,
        prefill_green_ctx: sleek_cuda.GreenContext | None = None,
        decode_green_ctx: sleek_cuda.GreenContext | None = None,
        locality_domain: int | None = None,
        tp_group: TPGroup | None = None,
        use_graph: bool = True,
        target: str | None = None,
    ) -> None:
        self.model = model
        self.cfg = model.cfg
        self.weights = model.weights
        self.tp_group: TPGroup | None = tp_group
        validate_engine_tp_weights(self.cfg, self.weights, self.tp_group)
        self.use_graph = bool(use_graph)
        self.target = target
        self.prefill_green_ctx = prefill_green_ctx
        self.decode_green_ctx = decode_green_ctx

        # Resolve effective locality domain for KV workspace allocation
        eff_loc = locality_domain
        if eff_loc is None and decode_green_ctx is not None and decode_green_ctx.locality_domain is not None:
            eff_loc = int(decode_green_ctx.locality_domain)

        if workspace is None:
            self.ws = PagedWorkspace.allocate(
                self.cfg,
                max_batch=max_batch,
                num_blocks=num_blocks,
                block_size=block_size,
                max_prefill_chunk=max_prefill_chunk,
                max_seq=max_seq,
                locality_domain=eff_loc,
                target=target,
            )
        else:
            self.ws = workspace

        validate_engine_tp_workspace(self.cfg, self.ws, self.tp_group)
        self._check_model_support()

        # Execution streams: isolate prefill and decode on their Green Contexts when provided
        if prefill_green_ctx is not None:
            self.prefill_stream = prefill_green_ctx.stream()
        else:
            self.prefill_stream = sleek_cuda.Stream()

        if decode_green_ctx is not None:
            self.decode_stream = decode_green_ctx.stream()
        elif prefill_green_ctx is not None:
            self.decode_stream = sleek_cuda.Stream()
        else:
            self.decode_stream = self.prefill_stream

        self._ev_pf_done = sleek_cuda.Event(enable_timing=False)
        self._ev_dec_done = sleek_cuda.Event(enable_timing=False)

        # Optional W4A16 weight quantisation
        self.weights_quant: str | None = None
        self.quant_group_size = int(quant_group_size)
        self._q_layers: tuple[_QuantLayer, ...] | None = None
        self._q_lm_head: _QuantLinear | None = None
        self.linear_bf16_bytes = 0
        self.linear_quant_bytes = 0
        if weights_quant is not None:
            self._init_quant_weights(
                weights_quant,
                group_size=self.quant_group_size,
                quantize_lm_head=(not self.cfg.tie_word_embeddings if quantize_lm_head is None else bool(quantize_lm_head)),
            )

        # Order all init-stream allocations/zeros/quant-packs before non-blocking prefill/decode streams
        ev_init = sleek_cuda.Event(enable_timing=False)
        ev_init.record(sleek_cuda.current_stream())
        self.prefill_stream.wait_event(ev_init)
        if self.decode_stream is not self.prefill_stream:
            self.decode_stream.wait_event(ev_init)

        self._lcache = hosted.LaunchCache(limit=4096)
        self._decode_graph: sleek_cuda.CUDAGraph | None = None
        self._decode_graph_captures = 0
        self._decode_graph_replays = 0
        self._prefill_steps = 0
        self._decode_steps = 0
        self._total_tokens_prefilled = 0
        self._total_tokens_decoded = 0
        self._eos_ids = set(
            (getattr(self.model, "generation_config", None) and self.model.generation_config.eos_token_ids)
            or self.cfg.eos_token_ids
        )

        self._next_req_id = itertools.count(0)
        self._requests: dict[int, RequestState] = {}
        self._waiting: list[int] = []
        self._prefilling: list[int] = []
        self._decoding: list[int] = []

    @classmethod
    def from_weights(
        cls,
        cfg: Any,
        weights: Any,
        *,
        generation_config: Any = None,
        **kwargs: Any,
    ) -> "ContinuousBatchEngine":
        """Construct ``ContinuousBatchEngine`` directly from ``(cfg, weights)`` without loading ``CausalLM``'s B=1 kernels."""
        carrier = SimpleNamespace(cfg=cfg, weights=weights, generation_config=generation_config)
        return cls(carrier, **kwargs)  # type: ignore[arg-type]

    def _check_model_support(self) -> None:
        """Mirror ``CausalLM.decode_step`` capability guards so unsupported configs fail loudly."""
        cfg = self.cfg
        ws = self.ws
        if cfg.qk_norm == "l2_post_rope" and abs(ws.rope_attention_factor - 1.0) > 1e-6:
            raise NotImplementedError(
                "ContinuousBatchEngine with qk_norm='l2_post_rope' and rope attention_factor != 1.0 "
                "is not yet supported"
            )
        for i in range(cfg.num_hidden_layers):
            lw_win = cfg.layer_sliding_window(i)
            if lw_win > 0 and ws.max_seq > lw_win:
                raise NotImplementedError(
                    f"ContinuousBatchEngine does not yet support sliding_window={lw_win} < max_seq={ws.max_seq}; "
                    f"allocate workspace with max_seq <= {lw_win}"
                )

    def _init_quant_weights(self, fmt: str, *, group_size: int, quantize_lm_head: bool) -> None:
        (
            self.weights_quant,
            self._q_layers,
            self._q_lm_head,
            bf16_b,
            quant_b,
        ) = _pack_quant_weights(
            self.cfg,
            self.weights,
            fmt,
            group_size=group_size,
            quantize_lm_head=quantize_lm_head,
        )
        self.linear_bf16_bytes += bf16_b
        self.linear_quant_bytes += quant_b

    def _linear(
        self,
        tag_prefix: tuple,
        x: sleek.Tensor,
        w_bf16: sleek.Tensor,
        w_quant: _QuantLinear | None,
        y: sleek.Tensor,
    ) -> None:
        if w_quant is not None and self.weights_quant is not None:
            w4a16_linear(
                x,
                w_quant.packed,
                w_quant.scales,
                group_size=self.quant_group_size,
                fmt=self.weights_quant,
                out=y,
                target=self.target,
            )
        else:
            layers_mod.linear_gemm_bf16(x, w_bf16, y, cache=self._lcache, tag=("srv_gemm",) + tag_prefix)

    # -------------------------------------------------------------------------- Request Management

    def add_request(
        self,
        prompt_ids: Sequence[int],
        max_new_tokens: int = 32,
        *,
        temperature: float = 0.0,
        top_k: int = 0,
        top_p: float = 1.0,
        stop_on_eos: bool = True,
        seed: int | None = None,
    ) -> int:
        """Enqueue a new generation request; returns its integer ``request_id``."""
        prompt, temp, tk, tp = _validate_new_request(
            self.cfg,
            self.ws,
            prompt_ids,
            max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
        )
        req_id = next(self._next_req_id)
        st = RequestState(
            request_id=req_id,
            prompt_ids=prompt,
            max_new_tokens=int(max_new_tokens),
            temperature=temp,
            top_k=tk,
            top_p=tp,
            stop_on_eos=bool(stop_on_eos),
            seed=None if seed is None else int(seed),
        )
        self._requests[req_id] = st
        self._waiting.append(req_id)
        return req_id

    def get_request(self, request_id: int) -> RequestState:
        return self._requests[int(request_id)]

    def has_pending_work(self) -> bool:
        return bool(self._waiting or self._prefilling or self._decoding)

    def reset(self) -> None:
        """Release all active request blocks and clear request queues (keeps cached prefix blocks in LRU)."""
        for req in self._requests.values():
            if req.blocks:
                self.ws.allocator.release(req.blocks)
                req.blocks.clear()
        self._requests.clear()
        self._waiting.clear()
        self._prefilling.clear()
        self._decoding.clear()

    def _finish_request(self, req: RequestState) -> None:
        req.status = "finished"
        if req.blocks:
            # Register full prompt/generated blocks before release for future prefix-cache hits
            full_toks = req.prompt_ids + req.generated_ids
            self.ws.allocator.cache_prefix_blocks(full_toks[: req.kv_len], req.blocks)
            self.ws.allocator.release(req.blocks)
            req.blocks.clear()

    def _ensure_blocks_for_len(self, req: RequestState, target_len: int) -> bool:
        bs = self.ws.block_size
        need_blocks = (target_len + bs - 1) // bs
        extra = need_blocks - len(req.blocks)
        if extra <= 0:
            return True
        if not self.ws.allocator.can_allocate(extra):
            return False
        req.blocks.extend(self.ws.allocator.allocate(extra))
        return True

    def _admit_waiting(self) -> None:
        """Admit waiting requests into prefill, exploiting content-hashed prefix sharing."""
        bs = self.ws.block_size
        active_slots = len(self._prefilling) + len(self._decoding)
        inflight_uncached_first_hashes: set[bytes] = set()
        for rid in self._prefilling:
            r = self._requests[rid]
            if r.cached_prefix_tokens == 0:
                fh = self.ws.allocator.first_block_hash(r.prompt_ids[:-1])
                if fh is not None:
                    inflight_uncached_first_hashes.add(fh)

        still_waiting: list[int] = []
        for rid in self._waiting:
            if active_slots >= self.ws.max_batch:
                still_waiting.append(rid)
                continue
            req = self._requests[rid]
            # Keep at least the final prompt token uncached so prefill produces final logits
            prefix_candidates = req.prompt_ids[:-1]
            fh = self.ws.allocator.first_block_hash(prefix_candidates)
            # If an earlier request in this tick is populating the exact same uncached prefix block,
            # wait one tick so this request gets a zero-copy prefix cache hit!
            if fh is not None and fh in inflight_uncached_first_hashes:
                still_waiting.append(rid)
                continue

            shared_blocks, matched_tokens = self.ws.allocator.acquire_prefix(prefix_candidates)
            rem_tokens = len(req.prompt_ids) - matched_tokens
            new_blocks_needed = (rem_tokens + bs - 1) // bs
            if not self.ws.allocator.can_allocate(new_blocks_needed):
                if shared_blocks:
                    self.ws.allocator.release(shared_blocks)
                still_waiting.append(rid)
                continue

            priv_blocks = self.ws.allocator.allocate(new_blocks_needed)
            req.blocks = shared_blocks + priv_blocks
            req.cached_prefix_tokens = matched_tokens
            req.prefilled_tokens = matched_tokens
            req.kv_len = matched_tokens
            req.status = "prefilling"
            self._prefilling.append(rid)
            active_slots += 1
            if matched_tokens == 0 and fh is not None:
                inflight_uncached_first_hashes.add(fh)

        self._waiting = still_waiting

    def _final_norm_fused(self) -> bool:
        return (
            self.tp_group is not None
            and self.tp_group.world_size > 1
            and self.tp_group.supports_fused_rms_norm
            and len(self.weights.layers) > 0
        )

    # -------------------------------------------------------------------------- Transformer Forward Bodies

    def _run_layers_forward(
        self,
        *,
        n_tok: int,
        b_seqs: int,
        is_prefill: bool,
        tag_mode: str,
        page_table: sleek.Tensor,
        kv_lens: sleek.Tensor,
        q_lens: sleek.Tensor | None = None,
    ) -> sleek.Tensor:
        """Run embedding + all transformer blocks for ``n_tok`` tokens (prefill packed or decode batched)."""
        self._check_model_support()
        cfg = self.cfg
        ws = self.ws
        tp_group = self.tp_group
        use_tp = tp_group is not None and tp_group.world_size > 1
        use_fused_tp = use_tp and tp_group.supports_fused_rms_norm
        mc_buf = tp_group.comm_buffer(n_tok) if use_fused_tp else None
        n_layers = len(self.weights.layers)
        wg, wsg = self.weights.generation, ws.generation
        h0 = ws.h0[:n_tok]
        h1 = ws.h1[:n_tok]
        normed = ws.normed[:n_tok]
        qp = ws.q_proj[:n_tok]
        qr = ws.q_rot[:n_tok]
        kp = ws.k_proj[:n_tok]
        vp = ws.v_proj[:n_tok]
        ao = ws.attn_out[:n_tok]
        op = ws.o_proj[:n_tok]
        gt = ws.gate[:n_tok]
        up = ws.up[:n_tok]
        sw = ws.swiglu[:n_tok]
        dn = ws.down[:n_tok]

        tok_in = ws.token_ids_dev[:n_tok]
        pos_in = ws.positions_dev[:n_tok]
        slot_in = ws.slot_mapping_dev[:n_tok]
        inter = cfg.rope_interleaved
        sc = 1.0 / math.sqrt(float(cfg.head_dim))

        layers_mod.embed_gather_bf16(
            tok_in,
            self.weights.embed_tokens,
            h0,
            t_len=n_tok,
            cols=cfg.hidden_size,
            cache=self._lcache,
            tag=(tag_mode, "emb", wg, wsg, n_tok),
        )

        for i, lw in enumerate(self.weights.layers):
            ql = self._q_layers[i] if self._q_layers is not None else None
            if not use_fused_tp or i == 0:
                layers_mod.rms_norm_infer(
                    h0,
                    lw.input_layernorm,
                    normed,
                    eps=cfg.rms_norm_eps,
                    t_len=n_tok,
                    cols=cfg.hidden_size,
                    cache=self._lcache,
                    tag=(tag_mode, "rms0", wg, wsg, n_tok, i),
                )
            self._linear((tag_mode, "q", wg, wsg, n_tok, i), normed, lw.q_proj, ql.q_proj if ql else None, qp)
            self._linear((tag_mode, "k", wg, wsg, n_tok, i), normed, lw.k_proj, ql.k_proj if ql else None, kp)
            self._linear((tag_mode, "v", wg, wsg, n_tok, i), normed, lw.v_proj, ql.v_proj if ql else None, vp)

            if cfg.has_qkv_bias:
                assert lw.q_bias is not None and lw.k_bias is not None and lw.v_bias is not None
                layers_mod.row_bias_add_bf16(qp, lw.q_bias, qp, cache=self._lcache, tag=(tag_mode, "qb", wg, wsg, n_tok, i))
                layers_mod.row_bias_add_bf16(kp, lw.k_bias, kp, cache=self._lcache, tag=(tag_mode, "kb", wg, wsg, n_tok, i))
                layers_mod.row_bias_add_bf16(vp, lw.v_bias, vp, cache=self._lcache, tag=(tag_mode, "vb", wg, wsg, n_tok, i))

            if cfg.qk_norm == "rmsnorm_learned":
                assert lw.q_norm is not None and lw.k_norm is not None
                qp_h = qp.view(n_tok * cfg.num_attention_heads, cfg.head_dim)
                kp_h = kp.view(n_tok * cfg.num_key_value_heads, cfg.head_dim)
                layers_mod.rms_norm_infer(
                    qp_h,
                    lw.q_norm,
                    qp_h,
                    eps=cfg.rms_norm_eps,
                    t_len=n_tok * cfg.num_attention_heads,
                    cols=cfg.head_dim,
                    cache=self._lcache,
                    tag=(tag_mode, "qnorm", wg, wsg, n_tok, i),
                )
                layers_mod.rms_norm_infer(
                    kp_h,
                    lw.k_norm,
                    kp_h,
                    eps=cfg.rms_norm_eps,
                    t_len=n_tok * cfg.num_key_value_heads,
                    cols=cfg.head_dim,
                    cache=self._lcache,
                    tag=(tag_mode, "knorm", wg, wsg, n_tok, i),
                )
            elif cfg.qk_norm == "l2_post_rope":
                if ws.ones_hd is None:
                    raise RuntimeError("l2_post_rope requires workspace allocated with ones_hd")
                qp_h = qp.view(n_tok * cfg.num_attention_heads, cfg.head_dim)
                kp_h = kp.view(n_tok * cfg.num_key_value_heads, cfg.head_dim)
                layers_mod.rms_norm_infer(
                    qp_h,
                    ws.ones_hd,
                    qp_h,
                    eps=cfg.rms_norm_eps,
                    t_len=n_tok * cfg.num_attention_heads,
                    cols=cfg.head_dim,
                    cache=self._lcache,
                    tag=(tag_mode, "ql2", wg, wsg, n_tok, i),
                )
                layers_mod.rms_norm_infer(
                    kp_h,
                    ws.ones_hd,
                    kp_h,
                    eps=cfg.rms_norm_eps,
                    t_len=n_tok * cfg.num_key_value_heads,
                    cols=cfg.head_dim,
                    cache=self._lcache,
                    tag=(tag_mode, "kl2", wg, wsg, n_tok, i),
                )

            cos_sin_l = ws.cos_sin if cfg.layer_uses_rope(i) else ws.nope_cos_sin
            if cos_sin_l is None:
                raise RuntimeError("NoPE layer requires workspace allocated with nope_cos_sin")

            kv_l = ws.kv_caches[i]
            kv_l.rope_and_write(
                qp,
                kp,
                vp,
                cos_sin_l,
                pos_in,
                slot_in,
                interleaved=inter,
                q_out=qr,
            )

            qr_3d = qr.view(n_tok, cfg.num_attention_heads, cfg.head_dim)
            ao_3d = ao.view(n_tok, cfg.num_attention_heads, cfg.head_dim)
            if is_prefill:
                assert q_lens is not None
                kv_l.prefill_attention(
                    qr_3d,
                    page_table,
                    q_lens,
                    kv_lens,
                    scale=sc,
                    causal=True,
                    out=ao_3d,
                )
            else:
                # For batched decode, n_tok == b_seqs and layout [B, Hq, D] is identical to [B, Hq*D]
                assert n_tok == b_seqs
                kv_l.decode_attention(
                    qr_3d,
                    page_table,
                    kv_lens,
                    causal=True,
                    scale=sc,
                    out=ao_3d,
                )

            if use_fused_tp:
                assert mc_buf is not None and tp_group is not None
                self._linear((tag_mode, "o_mc", wg, wsg, n_tok, i), ao, lw.o_proj, ql.o_proj if ql else None, mc_buf)
                tp_group.all_reduce_rms_norm(
                    mc_buf,
                    residual=h0,
                    weight=lw.post_attention_layernorm,
                    out=normed,
                    residual_out=h1,
                    eps=cfg.rms_norm_eps,
                )
            else:
                self._linear((tag_mode, "o", wg, wsg, n_tok, i), ao, lw.o_proj, ql.o_proj if ql else None, op)
                if use_tp:
                    assert tp_group is not None
                    tp_group.all_reduce(op)
                layers_mod.residual_add_bf16(
                    h0,
                    op,
                    h1,
                    t_len=n_tok,
                    cols=cfg.hidden_size,
                    cache=self._lcache,
                    tag=(tag_mode, "add0", wg, wsg, n_tok, i),
                )
                layers_mod.rms_norm_infer(
                    h1,
                    lw.post_attention_layernorm,
                    normed,
                    eps=cfg.rms_norm_eps,
                    t_len=n_tok,
                    cols=cfg.hidden_size,
                    cache=self._lcache,
                    tag=(tag_mode, "rms1", wg, wsg, n_tok, i),
                )
            self._linear((tag_mode, "gate", wg, wsg, n_tok, i), normed, lw.gate_proj, ql.gate_proj if ql else None, gt)
            self._linear((tag_mode, "up", wg, wsg, n_tok, i), normed, lw.up_proj, ql.up_proj if ql else None, up)
            layers_mod.swiglu_bf16(
                gt,
                up,
                sw,
                t_len=n_tok,
                cols=cfg.intermediate_size,
                cache=self._lcache,
                tag=(tag_mode, "swiglu", wg, wsg, n_tok, i),
            )
            if use_fused_tp:
                assert mc_buf is not None and tp_group is not None
                self._linear((tag_mode, "down_mc", wg, wsg, n_tok, i), sw, lw.down_proj, ql.down_proj if ql else None, mc_buf)
                next_w = self.weights.layers[i + 1].input_layernorm if (i + 1 < n_layers) else self.weights.norm
                tp_group.all_reduce_rms_norm(
                    mc_buf,
                    residual=h1,
                    weight=next_w,
                    out=normed,
                    residual_out=h0,
                    eps=cfg.rms_norm_eps,
                )
            else:
                self._linear((tag_mode, "down", wg, wsg, n_tok, i), sw, lw.down_proj, ql.down_proj if ql else None, dn)
                if use_tp:
                    assert tp_group is not None
                    tp_group.all_reduce(dn)
                layers_mod.residual_add_bf16(
                    h1,
                    dn,
                    h0,
                    t_len=n_tok,
                    cols=cfg.hidden_size,
                    cache=self._lcache,
                    tag=(tag_mode, "add1", wg, wsg, n_tok, i),
                )
        return h0

    def _decode_graph_body(self) -> None:
        """Static-shape ``max_batch`` batched paged decode + GPU greedy sample (100% CUDAGraph-capturable)."""
        ws = self.ws
        b_cap = ws.max_batch
        cfg = self.cfg
        wg, wsg = self.weights.generation, ws.generation
        h0 = self._run_layers_forward(
            n_tok=b_cap,
            b_seqs=b_cap,
            is_prefill=False,
            tag_mode="dec_g",
            page_table=ws.page_table_dev,
            kv_lens=ws.kv_lens_dev,
        )
        normed = ws.normed[:b_cap]
        if not self._final_norm_fused():
            layers_mod.rms_norm_infer(
                h0,
                self.weights.norm,
                normed,
                eps=cfg.rms_norm_eps,
                t_len=b_cap,
                cols=cfg.hidden_size,
                cache=self._lcache,
                tag=("dec_g", "rms_f", wg, wsg, b_cap),
            )
        self._linear(("dec_g", "lm", wg, wsg, b_cap), normed, self.weights.lm_head, self._q_lm_head, ws.logits)
        ws.sampler.sample_greedy(ws.logits, out_tokens=ws.sampler.out_tokens_dev)

    def _ensure_decode_graph(self) -> sleek_cuda.CUDAGraph:
        """Capture ONE static ``CUDAGraph`` on ``decode_stream`` using safe padding slots (zero KV mutation)."""
        if self._decode_graph is not None:
            return self._decode_graph
        ws = self.ws
        b_cap = ws.max_batch
        # Wait for any in-flight prefill work before touching shared host/device workspace scratch
        if self.decode_stream is not self.prefill_stream:
            self._ev_pf_done.record(self.prefill_stream)
            self._ev_pf_done.synchronize()
            self.decode_stream.wait_event(self._ev_pf_done)
        # Populate safe no-op metadata (slot=-1 skips KV write, kv_len=0 outputs 0.0) so warmup/capture is side-effect-free!
        ws.token_ids_host.numpy()[:b_cap] = 0
        ws.positions_host.numpy()[:b_cap] = 0
        ws.slot_mapping_host.numpy()[:b_cap] = -1
        ws.kv_lens_host.numpy()[:b_cap] = 0
        ws.page_table_host.numpy()[:b_cap, :] = 0

        g = sleek_cuda.CUDAGraph()
        with sleek_cuda.stream(self.decode_stream):
            ws.token_ids_dev[:b_cap].copy_(ws.token_ids_host[:b_cap], non_blocking=True)
            ws.positions_dev[:b_cap].copy_(ws.positions_host[:b_cap], non_blocking=True)
            ws.slot_mapping_dev[:b_cap].copy_(ws.slot_mapping_host[:b_cap], non_blocking=True)
            ws.kv_lens_dev[:b_cap].copy_(ws.kv_lens_host[:b_cap], non_blocking=True)
            ws.page_table_dev[:b_cap].copy_(ws.page_table_host[:b_cap], non_blocking=True)
            # Warmup once eagerly before graph capture
            self._decode_graph_body()
            self.decode_stream.synchronize()
            with sleek_cuda.graph(g, stream=self.decode_stream, capture_error_mode="thread_local"):
                self._decode_graph_body()
            g.upload(self.decode_stream)
            self.decode_stream.synchronize()
        self._ev_dec_done.record(self.decode_stream)
        self._decode_graph = g
        self._decode_graph_captures += 1
        return g

    def close(self) -> None:
        """Destroy captured decode ``CUDAGraph`` and release all active KV blocks (idempotent)."""
        g = getattr(self, "_decode_graph", None)
        self._decode_graph = None
        try:
            if g is not None:
                g.reset()
        finally:
            if getattr(self, "ws", None) is not None and getattr(self, "_requests", None) is not None:
                self.reset()

    def __enter__(self) -> "ContinuousBatchEngine":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def _sample_active_requests(
        self,
        reqs: list[RequestState],
        logits_buf: sleek.Tensor,
        stream: sleek_cuda.Stream,
        *,
        greedy_already_done: bool,
    ) -> list[int]:
        """Sample next token per request on GPU (zero ``[B, V]`` CPU transfers)."""
        sampled = sample_active_requests(
            self.ws.sampler,
            reqs,
            logits_buf,
            stream,
            greedy_already_done=greedy_already_done,
        )
        # Keep NCCL TP ranks in strict lockstep even on argmax ties or stochastic top-k/top-p sampling.
        tp_pg = getattr(self.tp_group, "_pg", None) if (self.tp_group is not None and self.tp_group.world_size > 1) else None
        if tp_pg is not None and reqs:
            n_act = len(reqs)
            tok_dev = self.ws.sampler.out_tokens_dev[:n_act]
            if not greedy_already_done:
                tok_h = self.ws.sampler.out_tokens_host.numpy()
                tok_h[:n_act] = sampled
                with sleek_cuda.stream(stream):
                    tok_dev.copy_(self.ws.sampler.out_tokens_host[:n_act], non_blocking=True)
            tp_pg.broadcast(tok_dev, root=0, stream=stream)
            with sleek_cuda.stream(stream):
                self.ws.sampler.out_tokens_host[:n_act].copy_(tok_dev, non_blocking=True)
            stream.synchronize()
            sampled = [int(x) for x in self.ws.sampler.out_tokens_host.numpy()[:n_act]]
        return sampled

    # -------------------------------------------------------------------------- Prefill & Decode Execution Steps

    def _run_prefill_step(self) -> dict[int, int]:
        """Run one chunked paged prefill tick on ``prefill_stream`` for currently prefilling requests."""
        ws = self.ws
        bs = ws.block_size
        budget = ws.max_prefill_chunk
        batch_reqs: list[RequestState] = []
        chunk_lens: list[int] = []
        total_q = 0

        for rid in self._prefilling:
            if budget <= 0 or len(batch_reqs) >= ws.max_batch:
                break
            req = self._requests[rid]
            rem = len(req.prompt_ids) - req.prefilled_tokens
            if rem <= 0:
                continue
            take = min(rem, budget)
            batch_reqs.append(req)
            chunk_lens.append(take)
            total_q += take
            budget -= take

        if total_q == 0:
            return {}

        b_pf = len(batch_reqs)
        toks_h = ws.token_ids_host.numpy()
        pos_h = ws.positions_host.numpy()
        slots_h = ws.slot_mapping_host.numpy()
        pt_h = ws.page_table_host.numpy()
        kvl_h = ws.kv_lens_host.numpy()
        ql_h = ws.q_lens_host.numpy()

        cursor = 0
        done_indices: list[int] = []
        done_reqs: list[RequestState] = []

        for bi, (req, take) in enumerate(zip(batch_reqs, chunk_lens, strict=True)):
            start_pos = req.prefilled_tokens
            end_pos = start_pos + take
            for off_i in range(take):
                p = start_pos + off_i
                toks_h[cursor] = req.prompt_ids[p]
                pos_h[cursor] = p
                blk = req.blocks[p // bs]
                slots_h[cursor] = blk * bs + (p % bs)
                cursor += 1
            n_blks = len(req.blocks)
            pt_h[bi, :n_blks] = req.blocks
            ql_h[bi] = take
            kvl_h[bi] = end_pos
            if end_pos == len(req.prompt_ids):
                done_indices.append(cursor - 1)
                done_reqs.append(req)

        # Ensure any previous decode step on decode_stream finished using shared scratch before prefill writes it
        if self.prefill_stream is not self.decode_stream and self._decode_steps > 0:
            self.prefill_stream.wait_event(self._ev_dec_done)

        with sleek_cuda.stream(self.prefill_stream):
            ws.token_ids_dev[:total_q].copy_(ws.token_ids_host[:total_q], non_blocking=True)
            ws.positions_dev[:total_q].copy_(ws.positions_host[:total_q], non_blocking=True)
            ws.slot_mapping_dev[:total_q].copy_(ws.slot_mapping_host[:total_q], non_blocking=True)
            ws.page_table_dev[:b_pf].copy_(ws.page_table_host[:b_pf], non_blocking=True)
            ws.q_lens_dev[:b_pf].copy_(ws.q_lens_host[:b_pf], non_blocking=True)
            ws.kv_lens_dev[:b_pf].copy_(ws.kv_lens_host[:b_pf], non_blocking=True)

            h0 = self._run_layers_forward(
                n_tok=total_q,
                b_seqs=b_pf,
                is_prefill=True,
                tag_mode="pf",
                page_table=ws.page_table_dev[:b_pf],
                kv_lens=ws.kv_lens_dev[:b_pf],
                q_lens=ws.q_lens_dev[:b_pf],
            )

            n_done = len(done_reqs)
            if n_done > 0:
                wg, wsg = self.weights.generation, ws.generation
                if self._final_norm_fused():
                    # Final layer already fused RMSNorm into ws.normed[:total_q]; gather finishing rows directly.
                    normed_last = ws.h1[:n_done]
                    for k_i, row_idx in enumerate(done_indices):
                        normed_last[k_i : k_i + 1].copy_(ws.normed[row_idx : row_idx + 1], non_blocking=True)
                    lm_in, lm_tag = normed_last, ("pf", "lm_fused", wg, wsg, n_done)
                else:
                    # Gather only final prompt hidden rows for sequences completing prefill (saves vocab VRAM!)
                    last_h = ws.h1[:n_done]
                    for k_i, row_idx in enumerate(done_indices):
                        last_h[k_i : k_i + 1].copy_(h0[row_idx : row_idx + 1], non_blocking=True)
                    normed = ws.normed[:n_done]
                    layers_mod.rms_norm_infer(
                        last_h,
                        self.weights.norm,
                        normed,
                        eps=self.cfg.rms_norm_eps,
                        t_len=n_done,
                        cols=self.cfg.hidden_size,
                        cache=self._lcache,
                        tag=("pf", "rms_f", wg, wsg, n_done),
                    )
                    lm_in, lm_tag = normed, ("pf", "lm", wg, wsg, n_done)
                self._linear(lm_tag, lm_in, self.weights.lm_head, self._q_lm_head, ws.logits[:n_done])

        if n_done > 0:
            sampled = self._sample_active_requests(
                done_reqs, ws.logits[:n_done], self.prefill_stream, greedy_already_done=False
            )
        else:
            self.prefill_stream.synchronize()
            sampled = []

        self._ev_pf_done.record(self.prefill_stream)
        self._prefill_steps += 1
        self._total_tokens_prefilled += total_q

        # Update request states & publish full prefix blocks into the content-hashed BlockAllocator!
        emitted: dict[int, int] = {}
        done_map = {r.request_id: tok for r, tok in zip(done_reqs, sampled, strict=True)}
        still_prefilling: list[int] = []
        for req, take in zip(batch_reqs, chunk_lens, strict=True):
            req.prefilled_tokens += take
            req.kv_len = req.prefilled_tokens
            # Publish newly completed full prompt blocks immediately so waiting requests share them!
            ws.allocator.cache_prefix_blocks(req.prompt_ids[: req.prefilled_tokens], req.blocks)
            if req.request_id in done_map:
                tok = done_map[req.request_id]
                req.generated_ids.append(tok)
                req._decode_step += 1
                emitted[req.request_id] = tok
                hit_eos = req.stop_on_eos and tok in self._eos_ids
                if len(req.generated_ids) >= req.max_new_tokens or hit_eos:
                    self._finish_request(req)
                else:
                    req.status = "decoding"
                    self._decoding.append(req.request_id)
            else:
                still_prefilling.append(req.request_id)

        # Keep any prefilling requests that weren't scheduled due to chunk budget
        processed_ids = {r.request_id for r in batch_reqs}
        for rid in self._prefilling:
            if rid not in processed_ids:
                still_prefilling.append(rid)
        self._prefilling = still_prefilling
        return emitted

    def _run_decode_step(self) -> dict[int, int]:
        """Run one batched paged decode step on ``decode_stream`` (single CUDAGraph, 0 dynamic allocs)."""
        ws = self.ws
        bs = ws.block_size
        b_cap = ws.max_batch
        active_reqs: list[RequestState] = []
        for rid in self._decoding:
            req = self._requests[rid]
            next_kv_len = req.kv_len + 1
            if not self._ensure_blocks_for_len(req, next_kv_len):
                continue
            active_reqs.append(req)
            if len(active_reqs) >= b_cap:
                break

        if not active_reqs:
            return {}

        # Capture the single CUDAGraph BEFORE populating live metadata (if not already captured)
        g = self._ensure_decode_graph() if self.use_graph else None

        n_act = len(active_reqs)
        run_b = b_cap if g is not None else n_act
        toks_h = ws.token_ids_host.numpy()
        pos_h = ws.positions_host.numpy()
        slots_h = ws.slot_mapping_host.numpy()
        pt_h = ws.page_table_host.numpy()
        kvl_h = ws.kv_lens_host.numpy()

        for bi, req in enumerate(active_reqs):
            pos = req.kv_len
            toks_h[bi] = req.generated_ids[-1]
            pos_h[bi] = pos
            blk = req.blocks[pos // bs]
            slots_h[bi] = blk * bs + (pos % bs)
            n_blks = len(req.blocks)
            pt_h[bi, :n_blks] = req.blocks
            kvl_h[bi] = pos + 1

        # Pad inactive slots safely (slot=-1 skips KV write, kv_len=0 outputs 0.0)
        for bi in range(n_act, run_b):
            toks_h[bi] = 0
            pos_h[bi] = 0
            slots_h[bi] = -1
            kvl_h[bi] = 0

        if self.decode_stream is not self.prefill_stream and self._prefill_steps > 0:
            self.decode_stream.wait_event(self._ev_pf_done)

        with sleek_cuda.stream(self.decode_stream):
            ws.token_ids_dev[:run_b].copy_(ws.token_ids_host[:run_b], non_blocking=True)
            ws.positions_dev[:run_b].copy_(ws.positions_host[:run_b], non_blocking=True)
            ws.slot_mapping_dev[:run_b].copy_(ws.slot_mapping_host[:run_b], non_blocking=True)
            ws.page_table_dev[:run_b].copy_(ws.page_table_host[:run_b], non_blocking=True)
            ws.kv_lens_dev[:run_b].copy_(ws.kv_lens_host[:run_b], non_blocking=True)

            if g is not None:
                g.replay()
                self._decode_graph_replays += 1
            else:
                h0 = self._run_layers_forward(
                    n_tok=run_b,
                    b_seqs=run_b,
                    is_prefill=False,
                    tag_mode="dec_e",
                    page_table=ws.page_table_dev[:run_b],
                    kv_lens=ws.kv_lens_dev[:run_b],
                )
                normed = ws.normed[:run_b]
                wg, wsg = self.weights.generation, ws.generation
                if not self._final_norm_fused():
                    layers_mod.rms_norm_infer(
                        h0,
                        self.weights.norm,
                        normed,
                        eps=self.cfg.rms_norm_eps,
                        t_len=run_b,
                        cols=self.cfg.hidden_size,
                        cache=self._lcache,
                        tag=("dec_e", "rms_f", wg, wsg, run_b),
                    )
                self._linear(
                    ("dec_e", "lm", wg, wsg, run_b),
                    normed,
                    self.weights.lm_head,
                    self._q_lm_head,
                    ws.logits[:run_b],
                )

        sampled = self._sample_active_requests(
            active_reqs,
            ws.logits[:n_act],
            self.decode_stream,
            greedy_already_done=(g is not None),
        )
        self._ev_dec_done.record(self.decode_stream)
        self._decode_steps += 1
        self._total_tokens_decoded += n_act

        emitted: dict[int, int] = {}
        still_decoding: list[int] = []
        act_ids = {r.request_id for r in active_reqs}
        for req, tok in zip(active_reqs, sampled, strict=True):
            req.kv_len += 1
            req.generated_ids.append(tok)
            req._decode_step += 1
            emitted[req.request_id] = tok
            hit_eos = req.stop_on_eos and tok in self._eos_ids
            if len(req.generated_ids) >= req.max_new_tokens or hit_eos:
                self._finish_request(req)
            else:
                still_decoding.append(req.request_id)

        for rid in self._decoding:
            if rid not in act_ids:
                still_decoding.append(rid)
        self._decoding = still_decoding
        return emitted

    def step(self) -> dict[int, int]:
        """Execute one continuous-batching serving tick (admit -> chunked prefill or batched decode).

        Returns ``{request_id: newly_generated_token_id}`` for all requests emitting a token this step.
        Raises ``MemoryError`` if pending work exists but KV block exhaustion prevents any progress.
        """
        if not self.has_pending_work():
            return {}
        prev_pf = self._prefill_steps
        prev_dec = self._decode_steps
        self._admit_waiting()
        emitted: dict[int, int] = {}
        if self._prefilling:
            emitted = self._run_prefill_step()
        elif self._decoding:
            emitted = self._run_decode_step()
        if self._prefill_steps == prev_pf and self._decode_steps == prev_dec and self.has_pending_work():
            st = self.ws.allocator.stats()
            raise MemoryError(
                f"ContinuousBatchEngine KV exhaustion deadlock: no prefill or decode progress possible "
                f"(waiting={len(self._waiting)}, prefilling={len(self._prefilling)}, "
                f"decoding={len(self._decoding)}, available_blocks={st['available_blocks']}/{st['num_blocks']})"
            )
        return emitted

    def run_to_completion(self, *, max_steps: int | None = None) -> dict[int, list[int]]:
        """Drive ``step()`` until all queued requests finish; return ``{request_id: generated_token_ids}``."""
        steps = 0
        while self.has_pending_work():
            if max_steps is not None and steps >= int(max_steps):
                break
            self.step()
            steps += 1
        return {rid: list(req.generated_ids) for rid, req in self._requests.items()}

    # -------------------------------------------------------------------------- Introspection

    def stats(self) -> dict[str, Any]:
        return _build_engine_stats(self)

    def explain(self) -> str:
        return _format_engine_explain(self)

    def __repr__(self) -> str:
        return self.explain()
