# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Dedicated GPU scheduler thread server and pretrained model/engine factory."""
from __future__ import annotations

import collections
import os
import queue
import sys
import threading
import time
from dataclasses import replace
from typing import Any

from sleek import cuda as sleek_cuda

from ._engine import ContinuousBatchEngine
from ..hf import _compile_rust_tokenizer, resolve_hf_model
from ..transformer import CausalLM
from .http import (
    ServerConfig,
    _EmbeddingSubmission,
    _PendingSubmission,
    _SleekHTTPServer,
    _StatsRequest,
    _TokenEvent,
    _is_strict_int,
)
from .tokenizer import load_serving_tokenizer


def _compile_tokenizer_once(tokenizer: Any) -> Any:
    if not callable(getattr(tokenizer, "encode", None)) and callable(getattr(tokenizer, "compile", None)):
        return _compile_rust_tokenizer(tokenizer)
    return tokenizer


def _encode_text_with_specials(enc_tok: Any, text: str) -> list[int]:
    try:
        enc = enc_tok.encode(text, add_special_tokens=True)
    except TypeError:
        enc = enc_tok.encode(text)
    ids = enc.ids if hasattr(enc, "ids") else enc
    return [int(x) for x in ids]


def _resolve_embedding_max_len(model: Any, *, is_token_ids: bool) -> int:
    ws = getattr(model, "workspace", None)
    ws_max_seq = getattr(ws, "max_seq", None) if ws is not None else None
    ws_max_tokens = getattr(ws, "max_tokens", None) if ws is not None else None
    if is_token_ids:
        return max(8192, int(ws_max_seq)) if (_is_strict_int(ws_max_seq) and ws_max_seq > 0) else 8192
    caps = [8192]
    if _is_strict_int(ws_max_seq) and ws_max_seq > 0:
        caps.append(int(ws_max_seq))
    if _is_strict_int(ws_max_tokens) and ws_max_tokens > 0:
        caps.append(int(ws_max_tokens))
    return min(caps)


def _tokenize_for_embedding_model(
    tokenizer: Any,
    inputs: list[str],
    *,
    is_encoder: bool,
    cfg: Any,
    max_len: int | None,
    pooling: str | None = None,
) -> list[list[int]]:
    enc_tok = _compile_tokenizer_once(tokenizer)
    sep_raw = getattr(cfg, "sep_token_id", None) if cfg is not None else None
    sep_id = int(sep_raw) if _is_strict_int(sep_raw) else None
    eos_raw = getattr(cfg, "eos_token_id", None) if cfg is not None else None
    eos_id = int(eos_raw) if _is_strict_int(eos_raw) else None
    want_eos = (not is_encoder) and (pooling == "last_token") and (eos_id is not None)

    out_seqs: list[list[int]] = []
    for text in inputs:
        ids = _encode_text_with_specials(enc_tok, text)
        if is_encoder:
            if max_len is not None and len(ids) > max_len:
                if sep_id is not None and ids[-1] == sep_id and max_len >= 2:
                    ids = ids[: max_len - 1] + [sep_id]
                else:
                    ids = ids[:max_len]
        elif max_len is not None and len(ids) > max_len:
            if want_eos:
                assert eos_id is not None
                ids = ids[: max_len - 1] + [eos_id]
            else:
                ids = ids[:max_len]
        elif want_eos and (not ids or ids[-1] != eos_id):
            assert eos_id is not None
            if max_len is not None and len(ids) >= max_len:
                ids = ids[: max_len - 1] + [eos_id]
            else:
                ids = ids + [eos_id]
        out_seqs.append(ids)
    return out_seqs


def _server_facade_attr(name: str, default: Any) -> Any:
    """Resolve patchable collaborators through ``sleek.models.serve`` when loaded."""
    mod = sys.modules.get("sleek.models.serve")
    return getattr(mod, name, default) if mod is not None else default


class SleekServingServer:
    """OpenAI-compatible stdlib HTTP/SSE serving server with a single dedicated GPU scheduler thread.

    All calls into ``engine`` (``add_request``, ``step``, ``stats``, cancellation, and optional
    ``close``) and ``embedding_model`` (``embed`` / ``embed_ids`` / ``encode`` and optional
    ``close``) execute exclusively on the single background scheduler thread, eliminating
    cross-thread CUDA / engine races while ``ThreadingHTTPServer`` handles concurrent HTTP/SSE
    connections.
    """

    def __init__(
        self,
        engine: Any | None = None,
        tokenizer: Any = None,
        config: ServerConfig | None = None,
        *,
        close_engine: bool | None = None,
        model_id: str | None = None,
        embedding_model: Any | None = None,
        embedding_model_id: str | None = None,
    ) -> None:
        if engine is None and embedding_model is None:
            raise ValueError("SleekServingServer requires at least one of 'engine' or 'embedding_model'.")
        if engine is not None and tokenizer is None:
            raise ValueError("SleekServingServer requires 'tokenizer' when 'engine' is provided.")
        cfg = config if config is not None else ServerConfig()
        if close_engine is not None or model_id is not None:
            cfg = replace(
                cfg,
                model_id=cfg.model_id if model_id is None else str(model_id),
                close_engine=cfg.close_engine if close_engine is None else bool(close_engine),
            )
        if embedding_model_id is not None:
            norm_emb_id = str(embedding_model_id).strip()
            if not norm_emb_id:
                raise ValueError("embedding_model_id must be a non-empty string when provided.")
            self.embedding_model_id: str | None = norm_emb_id
        elif embedding_model is not None:
            self.embedding_model_id = cfg.model_id
        else:
            self.embedding_model_id = None

        self.config: ServerConfig = cfg
        self._engine = engine
        self._embedding_model = embedding_model
        self.tokenizer = tokenizer

        ws = getattr(engine, "ws", None) if engine is not None else None
        self.engine_max_seq: int | None = int(ws.max_seq) if ws is not None and hasattr(ws, "max_seq") else None
        raw_eos = getattr(engine, "_eos_ids", None) if engine is not None else None
        if raw_eos is None and engine is not None:
            e_cfg = getattr(engine, "cfg", None)
            raw_eos = getattr(e_cfg, "eos_token_ids", ()) if e_cfg is not None else ()
        self._eos_ids: frozenset[int] = frozenset(int(x) for x in (raw_eos or ()))

        self._created_ts: int = int(time.time())
        self._started_mono: float = time.monotonic()

        self._sched_lock = threading.Lock()
        self._sched_cond = threading.Condition(self._sched_lock)
        self._pending_submissions: collections.deque[_PendingSubmission] = collections.deque()
        self._pending_embeddings: collections.deque[_EmbeddingSubmission] = collections.deque()
        self._stats_requests: collections.deque[_StatsRequest] = collections.deque()
        self._active_handles: dict[int, _PendingSubmission] = {}

        self._metrics_lock = threading.Lock()
        self._cached_engine_stats: dict[str, Any] = {}
        self._requests_total: int = 0
        self._requests_active: int = 0
        self._requests_completed: int = 0
        self._requests_cancelled: int = 0
        self._ttft_seconds_sum: float = 0.0
        self._tpot_seconds_sum: float = 0.0
        self._ttft_count: int = 0
        self._tpot_count: int = 0

        self._lifecycle_lock = threading.Lock()
        self._close_lock = threading.Lock()
        self._started: bool = False
        self._stopping: bool = False
        self._engine_closed: bool = False
        self._scheduler_error: BaseException | None = None
        self._ready_event = threading.Event()
        self._stop_event = threading.Event()
        self._sched_thread: threading.Thread | None = None
        self._http_thread: threading.Thread | None = None
        self._httpd: _SleekHTTPServer | None = None
        self._bound_host: str = cfg.host
        self._bound_port: int = cfg.port

    @classmethod
    def from_embedding_model(
        cls,
        embedding_model: Any,
        config: ServerConfig | None = None,
        *,
        tokenizer: Any = None,
        model_id: str | None = None,
        embedding_model_id: str | None = None,
        close_engine: bool | None = None,
    ) -> "SleekServingServer":
        """Construct an embeddings-only ``SleekServingServer`` (``engine=None``)."""
        if embedding_model is None:
            raise ValueError("embedding_model must not be None.")
        return cls(
            engine=None,
            tokenizer=tokenizer,
            config=config,
            close_engine=close_engine,
            model_id=model_id,
            embedding_model=embedding_model,
            embedding_model_id=embedding_model_id,
        )

    # ------------------------------------------------------------------ Properties

    @property
    def host(self) -> str:
        return self._bound_host

    @property
    def port(self) -> int:
        return self._bound_port

    @property
    def base_url(self) -> str:
        return f"http://{self._bound_host}:{self._bound_port}"

    @property
    def ready(self) -> bool:
        return self._ready_event.is_set() and not self._stopping

    @property
    def uptime_s(self) -> float:
        return max(0.0, time.monotonic() - self._started_mono)

    # ------------------------------------------------------------------ Lifecycle

    def start(self) -> "SleekServingServer":
        """Start the dedicated scheduler thread and background HTTP server (idempotent)."""
        with self._lifecycle_lock:
            if self._started and not self._stopping:
                return self
            if self._engine_closed:
                raise RuntimeError("Cannot restart SleekServingServer after its engine has been closed.")
            self._stopping = False
            self._scheduler_error = None
            self._stop_event.clear()
            self._ready_event.clear()
            self._started_mono = time.monotonic()

            sched_thread = threading.Thread(
                target=self._scheduler_loop,
                name="sleek-gpu-scheduler",
                daemon=True,
            )
            self._sched_thread = sched_thread
            sched_thread.start()
            if not self._ready_event.wait(timeout=30.0) or self._stopping:
                self._sched_thread = None
                with self._sched_cond:
                    self._stopping = True
                    self._sched_cond.notify_all()
                self._stop_event.set()
                if sched_thread.is_alive():
                    sched_thread.join(timeout=10.0)
                raise RuntimeError("SleekServingServer scheduler thread failed to initialize within 30s")

            try:
                httpd = _SleekHTTPServer((self.config.host, self.config.port), self)
            except BaseException:
                self._sched_thread = None
                with self._sched_cond:
                    self._stopping = True
                    self._sched_cond.notify_all()
                self._stop_event.set()
                if sched_thread.is_alive():
                    sched_thread.join(timeout=10.0)
                raise

            addr = httpd.server_address
            self._bound_host = str(addr[0])
            self._bound_port = int(addr[1])
            self._httpd = httpd

            self._http_thread = threading.Thread(
                target=httpd.serve_forever,
                kwargs={"poll_interval": 0.1},
                name="sleek-http-server",
                daemon=True,
            )
            self._http_thread.start()
            self._started = True
        return self

    def serve_forever(self) -> None:
        """Start the server if needed and block until ``stop()`` or ``KeyboardInterrupt``."""
        self.start()
        try:
            while not self._stop_event.wait(timeout=0.5):
                pass
        finally:
            self.stop()

    def stop(self) -> None:
        """Stop HTTP server, drain/cancel pending requests, join scheduler thread, and close owned engine."""
        with self._lifecycle_lock:
            httpd = self._httpd
            http_thread = self._http_thread
            sched_thread = self._sched_thread
            self._httpd = None
            self._http_thread = None
            self._sched_thread = None
            self._started = False

            with self._sched_cond:
                self._stopping = True
                self._sched_cond.notify_all()
            self._stop_event.set()

        if httpd is not None:
            try:
                httpd.shutdown()
            except Exception:
                pass
            try:
                httpd.server_close()
            except Exception:
                pass
        if http_thread is not None and http_thread.is_alive():
            http_thread.join(timeout=5.0)
        if sched_thread is not None and sched_thread.is_alive():
            sched_thread.join(timeout=10.0)

        if self.config.close_engine and (sched_thread is None or not sched_thread.is_alive()):
            self._close_engine_once()

    def _close_engine_once(self) -> None:
        with self._close_lock:
            if self._engine_closed:
                return
            self._engine_closed = True
            for obj in (self._engine, self._embedding_model):
                if obj is None:
                    continue
                if obj is self._embedding_model and self._embedding_model is self._engine:
                    continue
                close_fn = getattr(obj, "close", None)
                if callable(close_fn):
                    try:
                        close_fn()
                    except Exception:
                        pass

    def __enter__(self) -> "SleekServingServer":
        return self.start()

    def __exit__(self, *_exc: object) -> None:
        self.stop()

    # ------------------------------------------------------------------ Thread-Safe Request Queueing

    def submit_request(
        self,
        *,
        prompt_ids: list[int],
        max_tokens: int,
        temperature: float,
        top_k: int,
        top_p: float,
        seed: int | None,
    ) -> _PendingSubmission:
        if self._engine is None:
            raise ValueError("No generation engine is configured on this server.")
        handle = _PendingSubmission(
            prompt_ids=list(prompt_ids),
            max_tokens=int(max_tokens),
            temperature=float(temperature),
            top_k=int(top_k),
            top_p=float(top_p),
            seed=seed,
        )
        with self._sched_cond:
            if self._stopping:
                raise RuntimeError("Server is shutting down and not accepting new requests.")
            self._pending_submissions.append(handle)
            self._sched_cond.notify()
        return handle

    def submit_embedding(
        self,
        *,
        inputs: list[str] | list[list[int]],
        is_token_ids: bool,
        dimensions: int | None,
    ) -> _EmbeddingSubmission:
        if self._embedding_model is None:
            raise ValueError("No embedding_model is configured on this server.")
        handle = _EmbeddingSubmission(
            inputs=inputs,
            is_token_ids=bool(is_token_ids),
            dimensions=dimensions,
        )
        with self._sched_cond:
            if self._stopping:
                raise RuntimeError("Server is shutting down and not accepting new requests.")
            self._pending_embeddings.append(handle)
            self._sched_cond.notify()
        return handle

    def cancel_embedding(self, handle: _EmbeddingSubmission) -> None:
        handle.cancel_event.set()
        with self._sched_cond:
            self._sched_cond.notify()

    def cancel_request(self, handle: _PendingSubmission, *, reason: str = "cancelled") -> None:
        if reason == "stop":
            handle.completed_by_stop = True
        handle.cancel_event.set()
        with self._sched_cond:
            self._sched_cond.notify()

    def _get_engine_stats(self, *, refresh: bool = True) -> dict[str, Any]:
        if self._engine is None:
            return {}
        sched_thread = self._sched_thread
        if refresh and sched_thread is not None and sched_thread.is_alive() and not self._stopping:
            req = _StatsRequest()
            enqueued = False
            with self._sched_cond:
                if not self._stopping:
                    self._stats_requests.append(req)
                    self._sched_cond.notify()
                    enqueued = True
            if enqueued and req.event.wait(timeout=2.0) and req.result is not None:
                return req.result
        with self._metrics_lock:
            return dict(self._cached_engine_stats)

    # ------------------------------------------------------------------ Health / Models / Metrics Payloads

    def _collect_metrics_snapshot(self) -> dict[str, Any]:
        est = self._get_engine_stats(refresh=True)
        alloc = est.get("allocator") or {}
        kv_used = int(alloc.get("active_blocks", 0))
        kv_total = int(alloc.get("num_blocks", 0))
        kv_free = int(alloc.get("available_blocks", max(0, kv_total - kv_used)))
        prefix_hits = int(alloc.get("prefix_block_hits", 0))
        weights_dtype = str(est.get("weights_quant") or "bf16")
        decode_replays = int(est.get("decode_graph_replays", 0))
        decode_captures = int(est.get("decode_graph_captures", 0))
        tok_prefilled = int(est.get("total_tokens_prefilled", 0))
        tok_decoded = int(est.get("total_tokens_decoded", 0))

        with self._sched_lock:
            pending_subs = len(self._pending_submissions) + len(self._pending_embeddings)
        with self._metrics_lock:
            req_total = self._requests_total
            req_active = self._requests_active
            ttft_sum = self._ttft_seconds_sum
            tpot_sum = self._tpot_seconds_sum
            ttft_cnt = self._ttft_count
            tpot_cnt = self._tpot_count

        display_model = (
            self.config.model_id
            if self._engine is not None
            else (self.embedding_model_id or self.config.model_id)
        )
        return {
            "model": display_model,
            "weights_dtype": weights_dtype,
            "active_requests": req_active,
            "pending_submissions": pending_subs,
            "kv_blocks_used": kv_used,
            "kv_blocks_free": kv_free,
            "kv_blocks_total": kv_total,
            "prefix_cache_hits": prefix_hits,
            "decode_graph_captures": decode_captures,
            "decode_graph_replays": decode_replays,
            "tokens_prefilled": tok_prefilled,
            "tokens_decoded": tok_decoded,
            "requests_total": req_total,
            "ttft_seconds_sum": ttft_sum,
            "tpot_seconds_sum": tpot_sum,
            "ttft_count": ttft_cnt,
            "tpot_count": tpot_cnt,
            "uptime_s": round(self.uptime_s, 6),
        }

    def health_payload(self) -> dict[str, Any]:
        m = self._collect_metrics_snapshot()
        return {
            "status": "ok" if self.ready else "starting",
            "ready": self.ready,
            "model": m["model"],
            "weights_dtype": m["weights_dtype"],
            "active_requests": m["active_requests"],
            "pending_submissions": m["pending_submissions"],
            "kv_blocks_used": m["kv_blocks_used"],
            "kv_blocks_total": m["kv_blocks_total"],
            "decode_graph_replays": m["decode_graph_replays"],
            "uptime_s": m["uptime_s"],
        }

    def models_payload(self) -> dict[str, Any]:
        ids: list[str] = []
        if self._engine is not None:
            ids.append(self.config.model_id)
        if self._embedding_model is not None and self.embedding_model_id is not None:
            if self.embedding_model_id not in ids:
                ids.append(self.embedding_model_id)
        return {
            "object": "list",
            "data": [
                {
                    "id": mid,
                    "object": "model",
                    "created": self._created_ts,
                    "owned_by": "sleek",
                }
                for mid in ids
            ],
        }

    def metrics_json_payload(self) -> dict[str, Any]:
        m = self._collect_metrics_snapshot()
        return {
            "model": m["model"],
            "weights_dtype": m["weights_dtype"],
            "kv_blocks_total": m["kv_blocks_total"],
            "decode_graph_captures": m["decode_graph_captures"],
            "ttft_count": m["ttft_count"],
            "tpot_count": m["tpot_count"],
            "sleek_requests_total": m["requests_total"],
            "sleek_requests_active": m["active_requests"],
            "sleek_tokens_prefilled_total": m["tokens_prefilled"],
            "sleek_tokens_decoded_total": m["tokens_decoded"],
            "sleek_kv_blocks_used": m["kv_blocks_used"],
            "sleek_kv_blocks_free": m["kv_blocks_free"],
            "sleek_prefix_cache_hits_total": m["prefix_cache_hits"],
            "sleek_decode_graph_replays_total": m["decode_graph_replays"],
            "sleek_ttft_seconds_sum": round(m["ttft_seconds_sum"], 6),
            "sleek_tpot_seconds_sum": round(m["tpot_seconds_sum"], 6),
            "sleek_uptime_seconds": round(m["uptime_s"], 6),
        }

    def metrics_prometheus_text(self) -> str:
        m = self._collect_metrics_snapshot()
        lines = [
            "# HELP sleek_requests_total Total generation requests accepted by the serving engine.",
            "# TYPE sleek_requests_total counter",
            f"sleek_requests_total {m['requests_total']}",
            "# HELP sleek_requests_active Currently active generation requests.",
            "# TYPE sleek_requests_active gauge",
            f"sleek_requests_active {m['active_requests']}",
            "# HELP sleek_tokens_prefilled_total Total prompt tokens prefilled.",
            "# TYPE sleek_tokens_prefilled_total counter",
            f"sleek_tokens_prefilled_total {m['tokens_prefilled']}",
            "# HELP sleek_tokens_decoded_total Total output tokens decoded.",
            "# TYPE sleek_tokens_decoded_total counter",
            f"sleek_tokens_decoded_total {m['tokens_decoded']}",
            "# HELP sleek_kv_blocks_used Currently active physical KV cache blocks.",
            "# TYPE sleek_kv_blocks_used gauge",
            f"sleek_kv_blocks_used {m['kv_blocks_used']}",
            "# HELP sleek_kv_blocks_free Available physical KV cache blocks (free + evictable).",
            "# TYPE sleek_kv_blocks_free gauge",
            f"sleek_kv_blocks_free {m['kv_blocks_free']}",
            "# HELP sleek_prefix_cache_hits_total Total KV prefix-cache block hits.",
            "# TYPE sleek_prefix_cache_hits_total counter",
            f"sleek_prefix_cache_hits_total {m['prefix_cache_hits']}",
            "# HELP sleek_decode_graph_replays_total Total batched decode CUDAGraph replays.",
            "# TYPE sleek_decode_graph_replays_total counter",
            f"sleek_decode_graph_replays_total {m['decode_graph_replays']}",
            "# HELP sleek_ttft_seconds_sum Cumulative time-to-first-token across requests in seconds.",
            "# TYPE sleek_ttft_seconds_sum counter",
            f"sleek_ttft_seconds_sum {m['ttft_seconds_sum']:.6f}",
            "# HELP sleek_tpot_seconds_sum Cumulative time-per-output-token across decode steps in seconds.",
            "# TYPE sleek_tpot_seconds_sum counter",
            f"sleek_tpot_seconds_sum {m['tpot_seconds_sum']:.6f}",
            "# HELP sleek_uptime_seconds Server uptime in seconds.",
            "# TYPE sleek_uptime_seconds gauge",
            f"sleek_uptime_seconds {m['uptime_s']:.6f}",
        ]
        return "\n".join(lines) + "\n"

    # ------------------------------------------------------------------ Scheduler Thread (Owns ALL Engine Calls)

    def _safe_engine_stats(self) -> dict[str, Any]:
        if self._engine is None:
            return {}
        stats_fn = getattr(self._engine, "stats", None)
        if not callable(stats_fn):
            return {}
        try:
            res = stats_fn()
            return dict(res) if isinstance(res, dict) else {}
        except Exception:
            return {}

    def _get_engine_request(self, rid: int) -> Any:
        getter = getattr(self._engine, "get_request", None)
        if callable(getter):
            try:
                return getter(rid)
            except KeyError:
                return None
        reqs = getattr(self._engine, "_requests", None)
        if isinstance(reqs, dict):
            return reqs.get(rid)
        return None

    def _cancel_engine_request(self, rid: int) -> None:
        cancel_fn = getattr(self._engine, "cancel_request", None)
        if callable(cancel_fn):
            try:
                cancel_fn(rid)
                return
            except Exception:
                pass
        eng = self._engine
        for q_name in ("_waiting", "_prefilling", "_decoding"):
            q_list = getattr(eng, q_name, None)
            if isinstance(q_list, list):
                try:
                    q_list.remove(rid)
                except ValueError:
                    pass
        reqs = getattr(eng, "_requests", None)
        if isinstance(reqs, dict):
            req_st = reqs.get(rid)
            if req_st is not None and getattr(req_st, "status", None) != "finished":
                finish_fn = getattr(eng, "_finish_request", None)
                if callable(finish_fn):
                    try:
                        finish_fn(req_st)
                    except Exception:
                        req_st.status = "finished"
                else:
                    req_st.status = "finished"
            reqs.pop(rid, None)

    def _prune_finished_engine_request(self, rid: int) -> None:
        reqs = getattr(self._engine, "_requests", None)
        if isinstance(reqs, dict):
            reqs.pop(rid, None)

    def _engine_has_pending(self) -> bool:
        if self._engine is None:
            return False
        fn = getattr(self._engine, "has_pending_work", None)
        if callable(fn):
            return bool(fn())
        fn_alt = getattr(self._engine, "has_pending", None)
        if callable(fn_alt):
            return bool(fn_alt())
        return bool(self._active_handles)

    def _publish_stats_snapshot(self, stats_waiters: list[_StatsRequest]) -> None:
        snap = self._safe_engine_stats()
        with self._metrics_lock:
            self._cached_engine_stats = snap
            self._requests_active = len(self._active_handles)
        for sr in stats_waiters:
            sr.result = dict(snap)
            sr.event.set()

    def _invoke_embedding_model(
        self,
        inputs: list[str] | list[list[int]],
        *,
        is_token_ids: bool,
        dimensions: int | None,
    ) -> tuple[Any, int | None]:
        model = self._embedding_model
        if model is None:
            raise ValueError("No embedding_model is configured on this server.")
        prep_fn = getattr(model, "_prepare_token_sequences", None)
        encode_fn = getattr(model, "encode", None)

        if is_token_ids:
            embed_ids_fn = getattr(model, "embed_ids", None)
            if callable(embed_ids_fn):
                return embed_ids_fn(inputs, dimensions=dimensions), None
            if callable(prep_fn) and callable(encode_fn):
                eff_max_len = _resolve_embedding_max_len(model, is_token_ids=True)
                pooling = str(
                    getattr(model, "default_pooling", None)
                    or ("cls" if bool(getattr(model, "is_encoder", False)) else "last_token")
                )
                seqs = prep_fn(
                    inputs,
                    pooling=pooling,
                    max_length=eff_max_len,
                    instruction=None,
                    add_eos=None,
                )
                prompt_tokens = sum(len(s) for s in seqs)
                out = encode_fn(
                    seqs,
                    dim=dimensions,
                    normalize=True,
                    return_device=False,
                    dtype="float32",
                    add_eos=False,
                    max_length=eff_max_len,
                )
                return out, prompt_tokens
            if callable(encode_fn):
                return encode_fn(inputs, dim=dimensions, normalize=True, return_device=False, dtype="float32"), None
            encode_ids_fn = getattr(model, "encode_token_ids", None)
            if callable(encode_ids_fn):
                prompt_tokens = sum(len(s) for s in inputs)
                out = encode_ids_fn(inputs, dim=dimensions, normalize=True, return_device=False, dtype="float32")
                return out, prompt_tokens
            raise ValueError("Configured embedding_model does not support token ID inputs.")

        embed_fn = getattr(model, "embed", None)
        if callable(embed_fn):
            return embed_fn(inputs, dimensions=dimensions), None
        if callable(prep_fn) and callable(encode_fn):
            eff_max_len = _resolve_embedding_max_len(model, is_token_ids=False)
            is_encoder = bool(getattr(model, "is_encoder", False))
            pooling = str(getattr(model, "default_pooling", None) or ("cls" if is_encoder else "last_token"))
            model_tok = getattr(model, "tokenizer", None)
            if model_tok is None:
                if self.tokenizer is None:
                    raise ValueError(
                        "Configured embedding_model has no tokenizer configured "
                        "(pass token IDs or configure a server tokenizer)."
                    )
                model_cfg = getattr(model, "config", None)
                if model_cfg is None:
                    model_cfg = getattr(model, "cfg", None)
                seqs = _tokenize_for_embedding_model(
                    self.tokenizer,
                    inputs,  # type: ignore[arg-type]
                    is_encoder=is_encoder,
                    cfg=model_cfg,
                    max_len=eff_max_len,
                    pooling=pooling,
                )
            else:
                seqs = prep_fn(
                    inputs,
                    pooling=pooling,
                    max_length=eff_max_len,
                    instruction=None,
                    add_eos=None,
                )
            prompt_tokens = sum(len(s) for s in seqs)
            out = encode_fn(
                seqs,
                dim=dimensions,
                normalize=True,
                return_device=False,
                dtype="float32",
                add_eos=False,
                max_length=eff_max_len,
            )
            return out, prompt_tokens
        if callable(encode_fn):
            return encode_fn(inputs, dim=dimensions, normalize=True, return_device=False, dtype="float32"), None
        encode_ids_fn = getattr(model, "encode_token_ids", None)
        if callable(encode_ids_fn):
            tok = getattr(model, "tokenizer", None)
            if tok is None:
                tok = self.tokenizer
            if tok is None:
                raise ValueError("Configured embedding_model only accepts token ID inputs (no tokenizer configured).")
            ws = getattr(model, "workspace", None)
            caps: list[int] = []
            if ws is not None:
                for attr in ("max_seq", "max_tokens"):
                    val = getattr(ws, attr, None)
                    if _is_strict_int(val) and val > 0:
                        caps.append(int(val))
            eff_max_len_enc: int | None = min(caps) if caps else None
            model_cfg = getattr(model, "config", None)
            if model_cfg is None:
                model_cfg = getattr(model, "cfg", None)
            seqs = _tokenize_for_embedding_model(
                tok,
                inputs,  # type: ignore[arg-type]
                is_encoder=True,
                cfg=model_cfg,
                max_len=eff_max_len_enc,
            )
            prompt_tokens = sum(len(s) for s in seqs)
            out = encode_ids_fn(seqs, dim=dimensions, normalize=True, return_device=False, dtype="float32")
            return out, prompt_tokens
        raise TypeError("Configured embedding_model must implement embed()/embed_ids() or encode().")

    def _run_embedding_on_scheduler(self, handle: _EmbeddingSubmission) -> None:
        if handle.cancel_event.is_set():
            handle.cancelled = True
            handle.done_event.set()
            return
        try:
            handle.embeddings, handle.prompt_tokens = self._invoke_embedding_model(
                handle.inputs,
                is_token_ids=handle.is_token_ids,
                dimensions=handle.dimensions,
            )
        except Exception as exc:
            handle.error = exc
        finally:
            handle.done_event.set()

    def _scheduler_loop(self) -> None:
        pending_batch: collections.deque[_PendingSubmission] = collections.deque()
        stats_waiters: list[_StatsRequest] = []
        graceful_stop = False
        try:
            self._publish_stats_snapshot([])
            self._ready_event.set()

            while True:
                # 1. Drain pending generation submissions and stats waiters; pop at most 1 embedding
                #    submission per tick so len(self._pending_embeddings) stays exact for /health.
                had_new_subs = False
                emb_handle: _EmbeddingSubmission | None = None
                with self._sched_cond:
                    while self._pending_submissions:
                        pending_batch.append(self._pending_submissions.popleft())
                        had_new_subs = True
                    if self._pending_embeddings and not self._stopping:
                        emb_handle = self._pending_embeddings.popleft()
                        had_new_subs = True
                    while self._stats_requests:
                        stats_waiters.append(self._stats_requests.popleft())
                    stopping = self._stopping

                # 2. Admit newly submitted generation requests into engine
                while pending_batch:
                    handle = pending_batch.popleft()
                    if stopping or handle.cancel_event.is_set():
                        handle.out_queue.put(
                            _TokenEvent(
                                kind="cancelled" if handle.cancel_event.is_set() else "error",
                                error=None if handle.cancel_event.is_set() else RuntimeError("Server shutting down."),
                            )
                        )
                        continue
                    if self._engine is None:
                        handle.out_queue.put(
                            _TokenEvent(
                                kind="error",
                                error=ValueError("No generation engine is configured on this server."),
                            )
                        )
                        continue
                    try:
                        rid = int(
                            self._engine.add_request(
                                handle.prompt_ids,
                                max_new_tokens=handle.max_tokens,
                                temperature=handle.temperature,
                                top_k=handle.top_k,
                                top_p=handle.top_p,
                                stop_on_eos=True,
                                seed=handle.seed,
                            )
                        )
                    except Exception as exc:
                        handle.out_queue.put(_TokenEvent(kind="error", error=exc))
                        continue
                    handle.engine_req_id = rid
                    self._active_handles[rid] = handle
                    with self._metrics_lock:
                        self._requests_total += 1
                        self._requests_active = len(self._active_handles)
                    handle.out_queue.put(_TokenEvent(kind="accepted"))

                # 3. Process cancelled generation handles before running a GPU step
                cancelled_rids = [rid for rid, h in self._active_handles.items() if h.cancel_event.is_set()]
                for rid in cancelled_rids:
                    h = self._active_handles.pop(rid)
                    self._cancel_engine_request(rid)
                    h.out_queue.put(_TokenEvent(kind="cancelled"))
                    with self._metrics_lock:
                        if h.completed_by_stop:
                            self._requests_completed += 1
                        else:
                            self._requests_cancelled += 1
                        self._requests_active = len(self._active_handles)

                # 4. Handle shutdown
                if stopping:
                    graceful_stop = True
                    for rid, h in list(self._active_handles.items()):
                        self._cancel_engine_request(rid)
                        h.out_queue.put(_TokenEvent(kind="error", error=RuntimeError("Server shutting down.")))
                    self._active_handles.clear()
                    draining_emb: list[_EmbeddingSubmission] = []
                    with self._sched_lock:
                        while self._pending_embeddings:
                            draining_emb.append(self._pending_embeddings.popleft())
                    for emb_h in draining_emb:
                        emb_h.shutting_down = True
                        emb_h.error = RuntimeError("Server shutting down.")
                        emb_h.done_event.set()
                    self._publish_stats_snapshot(stats_waiters)
                    stats_waiters = []
                    break

                # 4b. Run at most one embedding request per iteration to interleave fairly with generation
                did_embedding = False
                if emb_handle is not None:
                    self._run_embedding_on_scheduler(emb_handle)
                    did_embedding = True

                # 5. Execute one continuous-batching GPU step if work exists
                if self._engine is not None and (self._active_handles or self._engine_has_pending()):
                    try:
                        emitted = self._engine.step()
                    except Exception as exc:
                        for rid, h in list(self._active_handles.items()):
                            self._cancel_engine_request(rid)
                            h.out_queue.put(_TokenEvent(kind="error", error=exc))
                        self._active_handles.clear()
                        reset_fn = getattr(self._engine, "reset", None)
                        if callable(reset_fn):
                            try:
                                reset_fn()
                            except Exception:
                                pass
                        self._publish_stats_snapshot(stats_waiters)
                        stats_waiters = []
                        continue

                    t_now = time.monotonic()
                    ttft_delta = 0.0
                    ttft_inc = 0
                    tpot_delta = 0.0
                    tpot_inc = 0

                    for rid, tok_id in (emitted or {}).items():
                        rid_i = int(rid)
                        tok_i = int(tok_id)
                        handle = self._active_handles.get(rid_i)
                        if handle is None:
                            continue
                        if handle.cancel_event.is_set():
                            self._active_handles.pop(rid_i, None)
                            self._cancel_engine_request(rid_i)
                            handle.out_queue.put(_TokenEvent(kind="cancelled"))
                            with self._metrics_lock:
                                if handle.completed_by_stop:
                                    self._requests_completed += 1
                                else:
                                    self._requests_cancelled += 1
                                self._requests_active = len(self._active_handles)
                            continue

                        if handle.first_token_at is None:
                            handle.first_token_at = t_now
                            ttft_delta += max(0.0, t_now - handle.submitted_at)
                            ttft_inc += 1
                        else:
                            tpot_delta += max(0.0, t_now - (handle.last_token_at or t_now))
                            tpot_inc += 1
                        handle.last_token_at = t_now
                        handle.generated_count += 1

                        req_st = self._get_engine_request(rid_i)
                        hit_eos = tok_i in self._eos_ids
                        engine_finished = bool(req_st is not None and getattr(req_st, "status", None) == "finished")
                        engine_done = engine_finished or hit_eos or (handle.generated_count >= handle.max_tokens)

                        finish_reason: str | None = None
                        if engine_done:
                            finish_reason = "stop" if hit_eos else "length"

                        handle.out_queue.put(
                            _TokenEvent(
                                kind="token",
                                token_id=tok_i,
                                finished=engine_done,
                                finish_reason=finish_reason,
                            )
                        )
                        if engine_done:
                            self._active_handles.pop(rid_i, None)
                            if engine_finished:
                                self._prune_finished_engine_request(rid_i)
                            else:
                                self._cancel_engine_request(rid_i)
                            with self._metrics_lock:
                                self._requests_completed += 1
                                self._requests_active = len(self._active_handles)

                    if ttft_inc or tpot_inc:
                        with self._metrics_lock:
                            self._ttft_seconds_sum += ttft_delta
                            self._ttft_count += ttft_inc
                            self._tpot_seconds_sum += tpot_delta
                            self._tpot_count += tpot_inc

                    # Defensive sweep for any request marked finished without emitting a token
                    for rid in list(self._active_handles.keys()):
                        req_st = self._get_engine_request(rid)
                        if req_st is not None and getattr(req_st, "status", None) == "finished":
                            h = self._active_handles.pop(rid)
                            self._prune_finished_engine_request(rid)
                            h.out_queue.put(_TokenEvent(kind="cancelled"))
                            with self._metrics_lock:
                                if h.completed_by_stop:
                                    self._requests_completed += 1
                                else:
                                    self._requests_cancelled += 1
                                self._requests_active = len(self._active_handles)

                    self._publish_stats_snapshot(stats_waiters)
                    stats_waiters = []
                    continue

                if did_embedding:
                    with self._sched_lock:
                        has_more_emb = bool(self._pending_embeddings)
                    if has_more_emb:
                        if stats_waiters:
                            self._publish_stats_snapshot(stats_waiters)
                            stats_waiters = []
                        continue

                # 6. Idle: fulfill any stats waiters, then block until woken by submission/cancel/stats/stop
                if stats_waiters or cancelled_rids or had_new_subs:
                    self._publish_stats_snapshot(stats_waiters)
                    stats_waiters = []

                with self._sched_cond:
                    if (
                        not self._stopping
                        and not self._pending_submissions
                        and not self._pending_embeddings
                        and not self._stats_requests
                        and not self._active_handles
                    ):
                        self._sched_cond.wait(timeout=0.5)
        except Exception as exc:
            self._scheduler_error = exc
        finally:
            draining_emb_final: list[_EmbeddingSubmission] = []
            with self._sched_cond:
                graceful_stop = graceful_stop or self._stopping
                self._stopping = True
                while self._pending_submissions:
                    sub = self._pending_submissions.popleft()
                    pending_batch.append(sub)
                while self._pending_embeddings:
                    draining_emb_final.append(self._pending_embeddings.popleft())
                while self._stats_requests:
                    stats_waiters.append(self._stats_requests.popleft())
                self._sched_cond.notify_all()

            stop_err = RuntimeError("Server shutting down." if graceful_stop else "server scheduler stopped")
            active_items = list(self._active_handles.items())
            self._active_handles.clear()
            for rid, h in active_items:
                try:
                    self._cancel_engine_request(rid)
                except Exception:
                    pass
                h.out_queue.put(_TokenEvent(kind="error", error=stop_err))

            while pending_batch:
                pending_h = pending_batch.popleft()
                pending_h.out_queue.put(_TokenEvent(kind="error", error=stop_err))

            for emb_h in draining_emb_final:
                emb_h.shutting_down = graceful_stop
                emb_h.error = stop_err
                emb_h.done_event.set()

            with self._metrics_lock:
                self._requests_active = 0
                cached_snap = dict(self._cached_engine_stats)

            for sr in stats_waiters:
                sr.result = dict(cached_snap)
                sr.event.set()

            self._ready_event.set()
            if self.config.close_engine:
                self._close_engine_once()


# ------------------------------------------------------------------------------ Factory Helper


def _configure_dual_die_contexts() -> tuple[Any, Any, str, str]:
    """Partition GPU SMs into prefill & decode Green Contexts with graceful single-die fallback."""
    try:
        topo = sleek_cuda.locality_info()
    except Exception as exc:
        return (
            None,
            None,
            "fallback_primary",
            f"dual-die requested, but locality_info() failed ({exc}); falling back to primary CUDA context.",
        )

    align = max(1, int(topo.coscheduled_alignment or 8))
    min_part = max(1, int(topo.min_sm_partition_size or align))

    if topo.locality_domain_count >= 2:
        try:
            gc_pf, gc_dc = sleek_cuda.partition_by_locality(mode="uniform", domains=[0, 1])
            return (
                gc_pf,
                gc_dc,
                "cross_die",
                f"dual-die active on {topo.device_name}: prefill=domain 0 ({gc_pf.sm_count} SMs), "
                f"decode=domain 1 ({gc_dc.sm_count} SMs).",
            )
        except Exception as exc:
            return (
                None,
                None,
                "fallback_primary",
                f"dual-die partition_by_locality failed on {topo.device_name} ({exc}); "
                "falling back to primary CUDA context.",
            )

    # Single-die GPU: attempt intra-die GreenContext SM split for prefill/decode isolation, else fall back cleanly.
    dom_budget = int(topo.per_domain_uniform_sms[0]) if topo.per_domain_uniform_sms else int(topo.total_sms)
    sm_pf = max(min_part, (int(dom_budget * 0.5) // align) * align)
    sm_dc = max(min_part, ((dom_budget - sm_pf) // align) * align)
    if sm_pf + sm_dc <= dom_budget and sm_pf >= min_part and sm_dc >= min_part:
        try:
            gc_pf, gc_dc = sleek_cuda.split_sms(
                [sm_pf, sm_dc],
                locality_domain=0,
                coscheduled_sm_count=0,
                backfill=True,
            )
            return (
                gc_pf,
                gc_dc,
                "single_die_sm_split",
                f"single-die GPU detected ({topo.device_name}, 1 locality domain); "
                f"using intra-die GreenContext SM split (prefill={gc_pf.sm_count} SMs, decode={gc_dc.sm_count} SMs).",
            )
        except Exception as exc:
            return (
                None,
                None,
                "fallback_primary",
                f"single-die GPU detected ({topo.device_name}, 1 locality domain); "
                f"GreenContext SM split unavailable ({exc}), falling back to primary CUDA context.",
            )

    return (
        None,
        None,
        "fallback_primary",
        f"single-die GPU detected ({topo.device_name}, {dom_budget} SMs < 2x{min_part} min partition); "
        "falling back to primary CUDA context.",
    )


def create_server_from_pretrained(
    model_or_dir: str | os.PathLike[str],
    *,
    host: str = "127.0.0.1",
    port: int = 8000,
    weights_dtype: str = "bf16",
    max_batch: int = 8,
    num_blocks: int = 256,
    block_size: int = 16,
    max_prefill_chunk: int = 256,
    dual_die: bool = False,
    use_graph: bool = True,
    local_files_only: bool = False,
    api_key: str | None = None,
    target: str | None = None,
    socket_timeout_s: float = 30.0,
) -> tuple[SleekServingServer, dict[str, Any]]:
    """Load a Hugging Face model, tokenizer, and ``ContinuousBatchEngine``, returning ``(server, startup_info)``."""
    t0 = time.perf_counter()
    norm_dtype = str(weights_dtype).strip().lower()
    if norm_dtype == "bf16":
        weights_quant: str | None = None
    elif norm_dtype in ("nvfp4", "nf4"):
        weights_quant = norm_dtype
    else:
        raise ValueError(f"weights_dtype must be 'bf16', 'nvfp4', or 'nf4', got {weights_dtype!r}")

    # Validate ServerConfig BEFORE touching disk or allocating GPU memory.
    model_id = os.fspath(model_or_dir)
    cfg = ServerConfig(
        host=str(host),
        port=int(port),
        model_id=model_id,
        api_key=api_key,
        socket_timeout_s=socket_timeout_s,
        close_engine=True,
    )

    _resolve_hf = _server_facade_attr("resolve_hf_model", resolve_hf_model)
    _load_tok = _server_facade_attr("load_serving_tokenizer", load_serving_tokenizer)
    _causal_lm_cls = _server_facade_attr("CausalLM", CausalLM)
    _engine_cls = _server_facade_attr("ContinuousBatchEngine", ContinuousBatchEngine)
    _cfg_dual_die = _server_facade_attr("_configure_dual_die_contexts", _configure_dual_die_contexts)

    resolved = _resolve_hf(model_or_dir, local_files_only=local_files_only)
    tokenizer = _load_tok(resolved, local_files_only=True)
    model = _causal_lm_cls.from_pretrained(resolved, device="cuda", local_files_only=True)

    gc_pf: Any = None
    gc_dc: Any = None
    dual_die_mode = "disabled"
    dual_die_notice: str | None = None
    if dual_die:
        gc_pf, gc_dc, dual_die_mode, dual_die_notice = _cfg_dual_die()

    engine = _engine_cls(
        model,
        max_batch=int(max_batch),
        num_blocks=int(num_blocks),
        block_size=int(block_size),
        max_prefill_chunk=int(max_prefill_chunk),
        weights_quant=weights_quant,
        prefill_green_ctx=gc_pf,
        decode_green_ctx=gc_dc,
        use_graph=bool(use_graph),
        target=target,
    )

    try:
        server = SleekServingServer(engine, tokenizer, cfg)
        warm_start_s = round(time.perf_counter() - t0, 4)

        est = engine.stats()
        startup_info: dict[str, Any] = {
            "model": model_id,
            "resolved_path": str(resolved),
            "weights_dtype": str(est.get("weights_quant") or "bf16"),
            "linear_compression_ratio": est.get("linear_compression_ratio", 1.0),
            "tokenizer": type(tokenizer).__name__,
            "vocab_size": int(model.cfg.vocab_size),
            "max_batch": int(max_batch),
            "num_blocks": int(num_blocks),
            "block_size": int(block_size),
            "kv_capacity_tokens": int(num_blocks) * int(block_size),
            "max_prefill_chunk": int(max_prefill_chunk),
            "use_graph": bool(use_graph),
            "dual_die_requested": bool(dual_die),
            "dual_die_mode": dual_die_mode,
            "dual_die_notice": dual_die_notice,
            "warm_start_s": warm_start_s,
            "engine_stats": est,
        }
    except Exception:
        try:
            engine.close()
        except Exception:
            pass
        raise
    return server, startup_info
