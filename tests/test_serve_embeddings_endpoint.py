# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""CPU unit tests for OpenAI-compatible ``POST /v1/embeddings`` on ``SleekServingServer``."""
from __future__ import annotations

import base64
import json
import socket
import struct
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
import pytest

from sleek._errors import OutOfMemoryError
from sleek.models import ServerConfig, SleekServingServer
from sleek.models.serve import _EmbeddingSubmission


def _http_request(
    base_url: str,
    method: str,
    path: str,
    *,
    body: dict[str, Any] | bytes | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 10.0,
) -> tuple[int, dict[str, str], bytes]:
    hdrs = dict(headers or {})
    if isinstance(body, dict):
        raw: bytes | None = json.dumps(body).encode("utf-8")
        hdrs.setdefault("Content-Type", "application/json")
    elif isinstance(body, bytes):
        raw = body
        hdrs.setdefault("Content-Type", "application/json")
    else:
        raw = None
    req = Request(f"{base_url}{path}", data=raw, headers=hdrs, method=method)
    try:
        with urlopen(req, timeout=timeout) as resp:
            return int(resp.status), {k.lower(): v for k, v in resp.headers.items()}, resp.read()
    except HTTPError as err:
        return int(err.code), {k.lower(): v for k, v in err.headers.items()}, err.read()


class _FakeTokenizer:
    def __init__(self, *, vocab_size: int = 256, factor: int = 1) -> None:
        self._vocab_size = vocab_size
        self._factor = factor

    @property
    def vocab_size(self) -> int:
        return self._vocab_size

    def encode(self, text: str) -> list[int]:
        parts = text.split()
        base = [10 + (i % 200) for i in range(max(1, len(parts)))]
        return base * self._factor

    def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str:
        del skip_special_tokens
        return " ".join(str(t) for t in token_ids)


class _FakeEmbeddingModel:
    """Duck-typed embedding model exposing ``embed`` and ``embed_ids`` with thread recording."""

    def __init__(
        self,
        *,
        hidden_size: int | None = 8,
        vocab_size: int = 128,
        tokenizer: Any = None,
        delay_s: float = 0.0,
        expose_hidden_size: bool = True,
        raise_on_call: Exception | None = None,
        override_output: Any = None,
    ) -> None:
        if expose_hidden_size and hidden_size is not None:
            self.hidden_size = hidden_size
        self._hidden_size = hidden_size or 8
        self.config = type("_Cfg", (), {"vocab_size": vocab_size})()
        self.tokenizer = tokenizer
        self.delay_s = delay_s
        self.raise_on_call = raise_on_call
        self.override_output = override_output
        self.thread_ids: list[int] = []
        self.thread_names: list[str] = []
        self.calls: list[tuple[str, Any, int | None]] = []
        self.closed = 0
        self.started_event = threading.Event()
        self.release_event: threading.Event | None = None

    def _record(self, kind: str, payload: Any, dimensions: int | None) -> None:
        self.thread_ids.append(threading.get_ident())
        self.thread_names.append(threading.current_thread().name)
        self.calls.append((kind, payload, dimensions))
        self.started_event.set()
        if self.release_event is not None:
            self.release_event.wait(timeout=5.0)
        if self.delay_s > 0.0:
            time.sleep(self.delay_s)
        if self.raise_on_call is not None:
            raise self.raise_on_call

    def _make_vectors(self, count: int, seed_vals: list[float], dimensions: int | None) -> np.ndarray:
        if self.override_output is not None:
            return self.override_output
        if dimensions is not None and dimensions > self._hidden_size:
            raise ValueError(f"dimensions={dimensions} exceeds hidden_size={self._hidden_size}")
        out_dim = self._hidden_size if dimensions is None else int(dimensions)
        rows = np.zeros((count, out_dim), dtype=np.float32)
        for i in range(count):
            base = np.arange(1, self._hidden_size + 1, dtype=np.float32) + float(seed_vals[i])
            sliced = base[:out_dim]
            norm = float(np.linalg.norm(sliced))
            rows[i] = sliced / (norm if norm > 0.0 else 1.0)
        return rows

    def embed(self, texts: list[str], *, dimensions: int | None = None) -> np.ndarray:
        self._record("embed", list(texts), dimensions)
        seeds = [float(len(t)) for t in texts]
        return self._make_vectors(len(texts), seeds, dimensions)

    def embed_ids(self, token_id_seqs: list[list[int]], *, dimensions: int | None = None) -> np.ndarray:
        self._record("embed_ids", [list(s) for s in token_id_seqs], dimensions)
        seeds = [float(sum(s)) for s in token_id_seqs]
        return self._make_vectors(len(token_id_seqs), seeds, dimensions)

    def close(self) -> None:
        self.thread_names.append(threading.current_thread().name)
        self.closed += 1


class _EncodeOnlyEmbeddingModel:
    """Matches ``TextEmbeddingModel.encode(...)`` signature (no ``embed`` / ``embed_ids``)."""

    def __init__(self, hidden_size: int = 6, vocab_size: int = 64) -> None:
        self.hidden_size = hidden_size
        self.config = type("_Cfg", (), {"vocab_size": vocab_size, "hidden_size": hidden_size})()
        self.tokenizer = _FakeTokenizer(vocab_size=vocab_size, factor=2)
        self.thread_names: list[str] = []
        self.calls: list[dict[str, Any]] = []

    def encode(
        self,
        texts_or_token_ids: Any,
        *,
        dim: int | None = None,
        normalize: bool = True,
        return_device: bool = False,
        dtype: str = "float32",
    ) -> np.ndarray:
        assert normalize is True
        assert return_device is False
        assert dtype == "float32"
        self.thread_names.append(threading.current_thread().name)
        self.calls.append({"inputs": texts_or_token_ids, "dim": dim})
        out_dim = self.hidden_size if dim is None else int(dim)
        batch = len(texts_or_token_ids)
        arr = np.arange(1, batch * out_dim + 1, dtype=np.float32).reshape(batch, out_dim)
        arr /= np.linalg.norm(arr, axis=1, keepdims=True)
        return arr


class _FakeGenEngine:
    def __init__(self, *, step_delay_s: float = 0.0) -> None:
        self.ws = type("_WS", (), {"max_seq": 64, "block_size": 16, "num_blocks": 16})()
        self._eos_ids = {0}
        self._step_delay_s = step_delay_s
        self._next_id = 0
        self._requests: dict[int, Any] = {}
        self._active: list[int] = []
        self.thread_ids: set[int] = set()
        self.thread_names: set[str] = set()
        self.closed = 0

    def _rec(self) -> None:
        self.thread_ids.add(threading.get_ident())
        self.thread_names.add(threading.current_thread().name)

    def add_request(self, prompt_ids: list[int], max_new_tokens: int = 8, **_kw: Any) -> int:
        self._rec()
        del prompt_ids, max_new_tokens
        rid = self._next_id
        self._next_id += 1
        self._requests[rid] = type("_Req", (), {"status": "prefilling", "step": 0})()
        self._active.append(rid)
        return rid

    def has_pending_work(self) -> bool:
        self._rec()
        return bool(self._active)

    def get_request(self, rid: int) -> Any:
        self._rec()
        return self._requests[int(rid)]

    def cancel_request(self, rid: int) -> None:
        self._rec()
        if rid in self._active:
            self._active.remove(rid)
        req = self._requests.get(rid)
        if req is not None:
            req.status = "finished"

    def step(self) -> dict[int, int]:
        self._rec()
        if self._step_delay_s > 0.0:
            time.sleep(self._step_delay_s)
        emitted: dict[int, int] = {}
        for rid in list(self._active):
            req = self._requests[rid]
            req.step += 1
            emitted[rid] = 10 if req.step == 1 else 0
            if req.step >= 2:
                req.status = "finished"
                self._active.remove(rid)
        return emitted

    def stats(self) -> dict[str, Any]:
        self._rec()
        return {"weights_quant": "bf16", "allocator": {"num_blocks": 16, "active_blocks": len(self._active)}}

    def close(self) -> None:
        self._rec()
        self.closed += 1


def _decode_b64_f32(encoded: str) -> np.ndarray:
    raw = base64.b64decode(encoded.encode("ascii"), validate=True)
    assert len(raw) % 4 == 0
    arr = np.frombuffer(raw, dtype="<f4")
    unpacked = struct.unpack(f"<{len(arr)}f", raw)
    assert np.allclose(arr, np.asarray(unpacked, dtype=np.float32), atol=0.0, rtol=0.0)
    return arr


# ---------------------------------------------------------------------------
# Functional Tests
# ---------------------------------------------------------------------------


def test_embeddings_all_input_forms_dimensions_and_encoding_formats():
    emb = _FakeEmbeddingModel(hidden_size=8, vocab_size=128, tokenizer=_FakeTokenizer(vocab_size=128))
    cfg = ServerConfig(port=0, model_id="emb-v1", close_engine=True)

    with SleekServingServer.from_embedding_model(emb, cfg) as srv:
        # 1. Single string (default encoding_format="float")
        st, hdrs, raw = _http_request(srv.base_url, "POST", "/v1/embeddings", body={"input": "hello world"})
        assert st == 200
        assert "application/json" in hdrs["content-type"]
        res = json.loads(raw)
        assert res["object"] == "list"
        assert res["model"] == "emb-v1"
        assert res["usage"] == {"prompt_tokens": 2, "total_tokens": 2}
        assert len(res["data"]) == 1
        assert res["data"][0]["object"] == "embedding"
        assert res["data"][0]["index"] == 0
        assert len(res["data"][0]["embedding"]) == 8
        assert np.isclose(np.linalg.norm(res["data"][0]["embedding"]), 1.0, atol=1e-5)

        # 2. Batch list[str] + explicit dimensions (Matryoshka truncation before L2 norm) + float format
        st, _, raw = _http_request(
            srv.base_url,
            "POST",
            "/v1/embeddings",
            body={
                "input": ["one", "two three four"],
                "model": "client-label",
                "dimensions": 4,
                "encoding_format": "float",
            },
        )
        assert st == 200
        res = json.loads(raw)
        assert res["model"] == "emb-v1"
        assert res["usage"] == {"prompt_tokens": 4, "total_tokens": 4}
        assert [row["index"] for row in res["data"]] == [0, 1]
        for row in res["data"]:
            vec = np.asarray(row["embedding"], dtype=np.float32)
            assert vec.shape == (4,)
            assert np.isclose(np.linalg.norm(vec), 1.0, atol=1e-5)

        # 3. Single token ID sequence list[int] + base64 encoding_format
        st, _, raw = _http_request(
            srv.base_url,
            "POST",
            "/v1/embeddings",
            body={"input": [1, 2, 3, 4], "dimensions": 5, "encoding_format": "base64"},
        )
        assert st == 200
        res = json.loads(raw)
        assert res["usage"] == {"prompt_tokens": 4, "total_tokens": 4}
        assert len(res["data"]) == 1
        b64_str = res["data"][0]["embedding"]
        assert isinstance(b64_str, str)
        decoded = _decode_b64_f32(b64_str)
        expected_raw = np.arange(1, 9, dtype=np.float32) + 10.0
        expected = expected_raw[:5] / np.linalg.norm(expected_raw[:5])
        assert np.allclose(decoded, expected, atol=1e-6)

        # 4. Batch list[list[int]] + null optional fields
        st, _, raw = _http_request(
            srv.base_url,
            "POST",
            "/v1/embeddings",
            body={"input": [[1, 2], [3, 4, 5]], "dimensions": None, "encoding_format": None, "model": None},
        )
        assert st == 200
        res = json.loads(raw)
        assert res["usage"] == {"prompt_tokens": 5, "total_tokens": 5}
        assert len(res["data"]) == 2
        assert [len(row["embedding"]) for row in res["data"]] == [8, 8]

        # All embedding calls ran exclusively on sleek-gpu-scheduler
        assert len(set(emb.thread_ids)) == 1
        assert set(emb.thread_names) == {"sleek-gpu-scheduler"}

    assert emb.closed == 1
    assert set(emb.thread_names) == {"sleek-gpu-scheduler"}


def test_embeddings_text_embedding_model_encode_interface():
    emb = _EncodeOnlyEmbeddingModel(hidden_size=6, vocab_size=64)
    with SleekServingServer.from_embedding_model(emb, ServerConfig(port=0, model_id="tx-emb")) as srv:
        st, _, raw = _http_request(
            srv.base_url,
            "POST",
            "/v1/embeddings",
            body={"input": ["a b", "c"], "dimensions": 3},
        )
        assert st == 200
        res = json.loads(raw)
        # _EncodeOnlyEmbeddingModel.tokenizer uses factor=2 -> (2 + 1) * 2 = 6 tokens
        assert res["usage"] == {"prompt_tokens": 6, "total_tokens": 6}
        assert [len(r["embedding"]) for r in res["data"]] == [3, 3]

        st, _, raw = _http_request(
            srv.base_url,
            "POST",
            "/v1/embeddings",
            body={"input": [[1, 2, 3], [4, 5]], "dimensions": 4, "encoding_format": "base64"},
        )
        assert st == 200
        res = json.loads(raw)
        assert res["usage"] == {"prompt_tokens": 5, "total_tokens": 5}
        assert _decode_b64_f32(res["data"][0]["embedding"]).shape == (4,)
        assert _decode_b64_f32(res["data"][1]["embedding"]).shape == (4,)

    assert emb.calls[0]["dim"] == 3
    assert emb.calls[1]["dim"] == 4
    assert set(emb.thread_names) == {"sleek-gpu-scheduler"}


def test_embeddings_only_server_and_generation_only_server_501():
    # Missing both engine and embedding_model fails loud
    with pytest.raises(ValueError, match="engine"):
        SleekServingServer(None, None)
    with pytest.raises(ValueError, match="embedding_model"):
        SleekServingServer.from_embedding_model(None)
    with pytest.raises(ValueError, match="embedding_model_id"):
        SleekServingServer.from_embedding_model(_FakeEmbeddingModel(), embedding_model_id="   ")

    # Embeddings-only server (engine=None)
    emb = _FakeEmbeddingModel(hidden_size=4, tokenizer=None)
    with SleekServingServer(
        engine=None,
        tokenizer=None,
        config=ServerConfig(port=0, model_id="unused-default"),
        embedding_model=emb,
        embedding_model_id="only-emb",
    ) as srv:
        # /health returns 200 with embedding model ID
        st, _, raw = _http_request(srv.base_url, "GET", "/health")
        assert st == 200
        assert json.loads(raw)["model"] == "only-emb"

        # /v1/models lists ONLY embedding model ID (no phantom generation model)
        st, _, raw = _http_request(srv.base_url, "GET", "/v1/models")
        assert st == 200
        assert [m["id"] for m in json.loads(raw)["data"]] == ["only-emb"]

        # /v1/embeddings works with no tokenizer (prompt_tokens == 0, never crashes)
        st, _, raw = _http_request(srv.base_url, "POST", "/v1/embeddings", body={"input": "no tok"})
        assert st == 200
        assert json.loads(raw)["usage"] == {"prompt_tokens": 0, "total_tokens": 0}

        # /v1/completions and /v1/chat/completions return 501 clearly
        st, _, raw = _http_request(srv.base_url, "POST", "/v1/completions", body={"prompt": "hi"})
        assert st == 501
        assert json.loads(raw)["error"]["code"] == "not_implemented"

        st, _, raw = _http_request(
            srv.base_url,
            "POST",
            "/v1/chat/completions",
            body={"messages": [{"role": "user", "content": "hi"}]},
        )
        assert st == 501
        assert json.loads(raw)["error"]["code"] == "not_implemented"

    # Generation-only server (embedding_model=None)
    gen = _FakeGenEngine()
    tok = _FakeTokenizer()
    with SleekServingServer(gen, tok, ServerConfig(port=0, model_id="only-gen")) as srv:
        st, _, raw = _http_request(srv.base_url, "GET", "/v1/models")
        assert st == 200
        assert [m["id"] for m in json.loads(raw)["data"]] == ["only-gen"]

        st, _, raw = _http_request(srv.base_url, "POST", "/v1/embeddings", body={"input": "hi"})
        assert st == 501
        assert json.loads(raw)["error"]["code"] == "not_implemented"


def test_coserved_llm_and_embeddings_share_scheduler_thread_and_models_list():
    gen = _FakeGenEngine(step_delay_s=0.01)
    emb = _FakeEmbeddingModel(hidden_size=4, tokenizer=None, delay_s=0.01)
    tok = _FakeTokenizer(vocab_size=256, factor=3)

    # Distinct model IDs
    with SleekServingServer(
        gen,
        tok,
        ServerConfig(port=0, model_id="llm-m", close_engine=True),
        embedding_model=emb,
        embedding_model_id="emb-m",
    ) as srv:
        st, _, raw = _http_request(srv.base_url, "GET", "/v1/models")
        assert st == 200
        assert [m["id"] for m in json.loads(raw)["data"]] == ["llm-m", "emb-m"]

        def _gen_call() -> int:
            s, _, _ = _http_request(srv.base_url, "POST", "/v1/completions", body={"prompt": "go", "max_tokens": 4})
            return s

        def _emb_call() -> tuple[int, dict[str, Any]]:
            s, _, r = _http_request(srv.base_url, "POST", "/v1/embeddings", body={"input": "one two"})
            return s, json.loads(r)

        with ThreadPoolExecutor(max_workers=4) as pool:
            futs = [pool.submit(_gen_call), pool.submit(_emb_call), pool.submit(_gen_call), pool.submit(_emb_call)]
            statuses = [f.result(timeout=10.0) for f in futs]

        assert statuses[0] == 200 and statuses[2] == 200
        for st_e, body_e in (statuses[1], statuses[3]):
            assert st_e == 200
            assert body_e["model"] == "emb-m"
            # Falls back to srv.tokenizer (factor=3) for "one two" -> 2 * 3 = 6 tokens
            assert body_e["usage"] == {"prompt_tokens": 6, "total_tokens": 6}

        # Both gen engine and embedding model ran on the exact same scheduler thread!
        assert len(gen.thread_ids) == 1
        assert gen.thread_names == {"sleek-gpu-scheduler"}
        assert set(emb.thread_ids) == gen.thread_ids
        assert set(emb.thread_names) == {"sleek-gpu-scheduler"}

    assert gen.closed == 1
    assert emb.closed == 1

    # Identical model IDs are deduplicated in /v1/models
    with SleekServingServer(
        _FakeGenEngine(),
        tok,
        ServerConfig(port=0, model_id="shared-id"),
        embedding_model=_FakeEmbeddingModel(hidden_size=4),
        embedding_model_id="shared-id",
    ) as srv_dedup:
        st, _, raw = _http_request(srv_dedup.base_url, "GET", "/v1/models")
        assert st == 200
        assert [m["id"] for m in json.loads(raw)["data"]] == ["shared-id"]


def test_embeddings_auth_methods_and_validation_errors():
    emb = _FakeEmbeddingModel(hidden_size=8, vocab_size=32, tokenizer=_FakeTokenizer(vocab_size=32))
    cfg = ServerConfig(port=0, model_id="val-emb", api_key="secret-emb-key")
    auth = {"Authorization": "Bearer secret-emb-key"}

    with SleekServingServer.from_embedding_model(emb, cfg) as srv:
        # 401 auth enforcement + smuggling close
        st, _, raw = _http_request(srv.base_url, "POST", "/v1/embeddings", body={"input": "hi"})
        assert st == 401
        assert json.loads(raw)["error"]["type"] == "authentication_error"

        smuggled = b"GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n"
        req = (
            f"POST /v1/embeddings HTTP/1.1\r\nHost: localhost\r\nContent-Length: {len(smuggled)}\r\n\r\n"
        ).encode("ascii") + smuggled
        with socket.create_connection((srv.host, srv.port), timeout=5.0) as sock:
            sock.sendall(req)
            resp = b"".join(iter(lambda: sock.recv(4096), b""))
        assert resp.startswith(b"HTTP/1.1 401 ")
        assert resp.count(b"HTTP/1.1 ") == 1
        assert b"connection: close" in resp.lower()

        # 405 unsupported methods
        for method in ("GET", "PUT"):
            st, _, _ = _http_request(srv.base_url, method, "/v1/embeddings", headers=auth)
            assert st == 405

        # 400 validation errors
        bad_payloads: list[dict[str, Any] | bytes] = [
            {},
            {"input": None},
            {"input": ""},
            {"input": []},
            {"input": [[]]},
            {"input": ["ok", ""]},
            {"input": [[1, 2], []]},
            {"input": 123},
            {"input": True},
            {"input": {"text": "hi"}},
            {"input": [True, 1]},
            {"input": [1.5]},
            {"input": [{}]},
            {"input": ["a", 1]},
            {"input": [1, "a"]},
            {"input": [1, [2]]},
            {"input": [[1], 2]},
            {"input": [[1], "a"]},
            {"input": [[1], [True]]},
            {"input": [-1]},
            {"input": [32]},
            {"input": [0x100000000]},
            {"input": [[1, -2]]},
            {"input": [[1, 32]]},
            {"input": "hi", "dimensions": 0},
            {"input": "hi", "dimensions": -4},
            {"input": "hi", "dimensions": 2.5},
            {"input": "hi", "dimensions": True},
            {"input": "hi", "dimensions": False},
            {"input": "hi", "dimensions": "4"},
            {"input": "hi", "dimensions": 9},  # > hidden_size=8
            {"input": "hi", "encoding_format": "int8"},
            {"input": "hi", "encoding_format": ""},
            {"input": "hi", "encoding_format": 123},
            {"input": "hi", "encoding_format": True},
            {"input": "hi", "model": 123},
            b'{"input":"bad\\ud800surrogate"}',
            b'{"input":["ok","bad\\ud800"]}',
            b'{"input":"ok","model":"bad\\ud800"}',
        ]
        for payload in bad_payloads:
            st, _, raw = _http_request(srv.base_url, "POST", "/v1/embeddings", body=payload, headers=auth)
            assert st == 400, (payload, st, raw)
            assert json.loads(raw)["error"]["type"] == "invalid_request_error"

        assert emb.calls == [], "validation failures must never reach embedding_model"


def test_embeddings_scheduler_errors_500_503_504_and_model_value_error_400():
    # 1. Model raises ValueError when hidden_size isn't exposed -> HTTP 400
    emb_ve = _FakeEmbeddingModel(hidden_size=4, expose_hidden_size=False)
    with SleekServingServer.from_embedding_model(emb_ve, ServerConfig(port=0)) as srv:
        st, _, raw = _http_request(srv.base_url, "POST", "/v1/embeddings", body={"input": "hi", "dimensions": 8})
        assert st == 400
        assert json.loads(raw)["error"]["type"] == "invalid_request_error"

    # 2. Model raises MemoryError -> HTTP 503; RuntimeError -> HTTP 500; NaN / wrong shape / wrong dim -> HTTP 500
    for exc, expected_status in (
        (MemoryError("OOM"), 503),
        (RuntimeError("kernel failed"), 500),
    ):
        emb_err = _FakeEmbeddingModel(raise_on_call=exc)
        with SleekServingServer.from_embedding_model(emb_err, ServerConfig(port=0)) as srv:
            st, _, raw = _http_request(srv.base_url, "POST", "/v1/embeddings", body={"input": "hi"})
            assert st == expected_status, (exc, st, raw)

    for bad_out in (
        np.array([[float("nan"), 0.0]], dtype=np.float32),
        np.array([[float("inf"), 0.0]], dtype=np.float32),
        np.array([1.0, 2.0], dtype=np.float32),  # 1-D instead of 2-D
        np.ones((2, 4), dtype=np.float32),  # wrong batch size for B=1
        np.ones((1, 8), dtype=np.float32),  # ignores requested dimensions=4
    ):
        emb_bad = _FakeEmbeddingModel(hidden_size=8, override_output=bad_out)
        with SleekServingServer.from_embedding_model(emb_bad, ServerConfig(port=0)) as srv:
            st, _, raw = _http_request(
                srv.base_url,
                "POST",
                "/v1/embeddings",
                body={"input": "hi", "dimensions": 4},
            )
            assert st == 500, (bad_out, st, raw)

    # 3. Timeout -> HTTP 504
    emb_slow = _FakeEmbeddingModel(hidden_size=4)
    emb_slow.release_event = threading.Event()
    with SleekServingServer.from_embedding_model(emb_slow, ServerConfig(port=0, request_timeout_s=0.15)) as srv:
        try:
            st, _, raw = _http_request(srv.base_url, "POST", "/v1/embeddings", body={"input": "slow"})
            assert st == 504
            assert json.loads(raw)["error"]["type"] == "timeout_error"
        finally:
            emb_slow.release_event.set()

    # 4. Graceful shutdown drain -> HTTP 503 (never hangs)
    emb_drain = _FakeEmbeddingModel(hidden_size=4)
    emb_drain.release_event = threading.Event()
    srv_drain = SleekServingServer.from_embedding_model(emb_drain, ServerConfig(port=0, request_timeout_s=10.0))
    srv_drain.start()
    try:
        # Occupy the scheduler thread with a first request
        h1 = srv_drain.submit_embedding(inputs=["first"], is_token_ids=False, dimensions=None)
        assert emb_drain.started_event.wait(timeout=2.0)

        # Queue a second HTTP request behind h1, then stop() while h1 finishes
        http_res: list[tuple[int, bytes]] = []

        def _send_second() -> None:
            s, _, r = _http_request(srv_drain.base_url, "POST", "/v1/embeddings", body={"input": "second"})
            http_res.append((s, r))

        t2 = threading.Thread(target=_send_second)
        t2.start()
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            with srv_drain._sched_lock:
                if len(srv_drain._pending_embeddings) >= 1:
                    break
            time.sleep(0.01)

        def _release_soon() -> None:
            time.sleep(0.05)
            assert emb_drain.release_event is not None
            emb_drain.release_event.set()

        t_rel = threading.Thread(target=_release_soon)
        t_rel.start()
        srv_drain.stop()
        t_rel.join(timeout=2.0)
        t2.join(timeout=5.0)
        assert h1.done_event.is_set()
        assert http_res and http_res[0][0] == 503, http_res
    finally:
        emb_drain.release_event.set()
        srv_drain.stop()

    # Submitting after stop raises RuntimeError (mapped to 503 by handler)
    with pytest.raises(RuntimeError, match="shutting down"):
        srv_drain.submit_embedding(inputs=["after"], is_token_ids=False, dimensions=None)
    assert isinstance(h1, _EmbeddingSubmission)


# ---------------------------------------------------------------------------
# Regression Tests (AdvW1-ServeEmb-v1)
# ---------------------------------------------------------------------------


class _RawV1CompiledTokenizer:
    def __init__(self, ids_by_text: dict[str, list[int]] | None = None, *, vocab_size: int = 256) -> None:
        self._ids_by_text = ids_by_text or {}
        self._vocab_size = vocab_size
        self.encode_calls: list[tuple[str, bool | None]] = []

    @property
    def vocab_size(self) -> int:
        return self._vocab_size

    def encode(self, text: str, *, add_special_tokens: bool = True) -> Any:
        self.encode_calls.append((text, add_special_tokens))
        if text in self._ids_by_text:
            ids = list(self._ids_by_text[text])
        else:
            ids = [10 + (i % 50) for i in range(max(1, len(text.split())))]
        return type("_Enc", (), {"ids": ids})()


class _RawV1UncompiledTokenizer:
    def __init__(self, ids_by_text: dict[str, list[int]] | None = None, *, vocab_size: int = 256) -> None:
        self._ids_by_text = ids_by_text or {}
        self._vocab_size = vocab_size
        self.compile_calls = 0
        self.compiled = _RawV1CompiledTokenizer(ids_by_text=self._ids_by_text, vocab_size=vocab_size)

    @property
    def vocab_size(self) -> int:
        return self._vocab_size

    def compile(self) -> _RawV1CompiledTokenizer:
        self.compile_calls += 1
        return self.compiled


class _MockTextEmbeddingModel:
    """Closely mirrors ``TextEmbeddingModel._prepare_token_sequences`` + ``encode`` semantics."""

    def __init__(
        self,
        *,
        is_encoder: bool = False,
        hidden_size: int = 4,
        vocab_size: int = 256,
        max_seq: int = 8,
        max_tokens: int = 8,
        tokenizer: Any = None,
        default_pooling: str | None = None,
        eos_token_id: int = 2,
        sep_token_id: int = 102,
    ) -> None:
        self.is_encoder = is_encoder
        self.hidden_size = hidden_size
        self.tokenizer = tokenizer
        self.default_pooling = default_pooling or ("cls" if is_encoder else "last_token")
        self.workspace = type("_WS", (), {"max_seq": max_seq, "max_tokens": max_tokens})()
        if is_encoder:
            self.config = type("_EncCfg", (), {"vocab_size": vocab_size, "hidden_size": hidden_size, "sep_token_id": sep_token_id})()
        else:
            self.config = type("_TxCfg", (), {"vocab_size": vocab_size, "hidden_size": hidden_size, "eos_token_id": eos_token_id})()
        self.prepare_calls: list[dict[str, Any]] = []
        self.encode_calls: list[dict[str, Any]] = []

    def _prepare_token_sequences(
        self,
        texts_or_token_ids: Any,
        *,
        pooling: str,
        max_length: int,
        instruction: str | None,
        add_eos: bool | None,
    ) -> list[list[int]]:
        self.prepare_calls.append(
            {
                "inputs": texts_or_token_ids,
                "pooling": pooling,
                "max_length": max_length,
                "instruction": instruction,
                "add_eos": add_eos,
            }
        )
        eff_max = min(int(max_length), int(self.workspace.max_seq), int(self.workspace.max_tokens))
        if isinstance(texts_or_token_ids[0], str):
            if self.tokenizer is None:
                raise RuntimeError("tokenizer is not loaded")
            tok = self.tokenizer.compile() if (not callable(getattr(self.tokenizer, "encode", None)) and callable(getattr(self.tokenizer, "compile", None))) else self.tokenizer
            seqs: list[list[int]] = []
            for text in texts_or_token_ids:
                enc = tok.encode(text, add_special_tokens=True)
                ids = list(enc.ids if hasattr(enc, "ids") else enc)
                if self.is_encoder:
                    sep_id = int(self.config.sep_token_id)
                    if len(ids) > eff_max:
                        ids = ids[: eff_max - 1] + [sep_id] if (ids[-1] == sep_id and eff_max >= 2) else ids[:eff_max]
                else:
                    eos_id = int(self.config.eos_token_id)
                    want_eos = (pooling == "last_token") if add_eos is None else bool(add_eos)
                    if len(ids) > eff_max:
                        ids = ids[: eff_max - 1] + [eos_id] if want_eos else ids[:eff_max]
                    elif want_eos and (not ids or ids[-1] != eos_id):
                        ids = ids[: eff_max - 1] + [eos_id] if len(ids) >= eff_max else ids + [eos_id]
                seqs.append(ids)
            return seqs
        out_ids: list[list[int]] = []
        for s in texts_or_token_ids:
            clamped = s[: int(max_length)] if len(s) > int(max_length) else list(s)
            if len(clamped) > int(self.workspace.max_tokens):
                raise ValueError(f"sequence length {len(clamped)} exceeds max_tokens={self.workspace.max_tokens}")
            if len(clamped) > int(self.workspace.max_seq):
                raise ValueError(f"sequence length {len(clamped)} exceeds max_seq={self.workspace.max_seq}")
            out_ids.append(clamped)
        return out_ids

    def encode(
        self,
        texts_or_token_ids: Any,
        *,
        dim: int | None = None,
        normalize: bool = True,
        return_device: bool = False,
        dtype: str = "float32",
        add_eos: bool | None = None,
        max_length: int = 8192,
    ) -> np.ndarray:
        assert normalize is True
        assert return_device is False
        assert dtype == "float32"
        self.encode_calls.append({"inputs": texts_or_token_ids, "dim": dim, "add_eos": add_eos, "max_length": max_length})
        seqs = self._prepare_token_sequences(
            texts_or_token_ids,
            pooling=self.default_pooling,
            max_length=max_length,
            instruction=None,
            add_eos=add_eos,
        )
        out_dim = self.hidden_size if dim is None else int(dim)
        arr = np.ones((len(seqs), out_dim), dtype=np.float32)
        arr /= np.linalg.norm(arr, axis=1, keepdims=True)
        return arr


class _MockBidirectionalEncoder:
    """Exposes only ``encode_token_ids`` like ``BidirectionalEncoder``."""

    def __init__(self, *, hidden_size: int = 4, vocab_size: int = 256, max_seq: int = 5, max_tokens: int = 16, sep_token_id: int = 102) -> None:
        self.hidden_size = hidden_size
        self.config = type("_Cfg", (), {"vocab_size": vocab_size, "hidden_size": hidden_size, "sep_token_id": sep_token_id})()
        self.workspace = type("_WS", (), {"max_seq": max_seq, "max_tokens": max_tokens})()
        self.calls: list[dict[str, Any]] = []

    def encode_token_ids(
        self,
        seqs: list[list[int]],
        *,
        dim: int | None = None,
        normalize: bool = True,
        return_device: bool = False,
        dtype: str = "float32",
    ) -> np.ndarray:
        assert normalize is True
        assert return_device is False
        assert dtype == "float32"
        self.calls.append({"seqs": [list(s) for s in seqs], "dim": dim})
        out_dim = self.hidden_size if dim is None else int(dim)
        arr = np.ones((len(seqs), out_dim), dtype=np.float32)
        arr /= np.linalg.norm(arr, axis=1, keepdims=True)
        return arr


def test_text_embedding_model_single_tokenization_eos_truncation_and_long_token_ids():
    # 1. Causal last_token appends EOS and truncates to min(8192, ws.max_seq, ws.max_tokens) while preserving EOS;
    #    tokenizes each string EXACTLY ONCE.
    tok = _RawV1CompiledTokenizer(
        ids_by_text={
            "short": [10, 11],  # + EOS(2) -> len 3
            "already_eos": [10, 2],  # stays len 2
            "too_long": [10, 11, 12, 13, 14, 15, 16, 17],  # max_seq=5 -> [10, 11, 12, 13, 2] len 5
        }
    )
    emb = _MockTextEmbeddingModel(is_encoder=False, max_seq=5, max_tokens=16, tokenizer=tok, eos_token_id=2)
    with SleekServingServer.from_embedding_model(emb, ServerConfig(port=0)) as srv:
        st, _, raw = _http_request(
            srv.base_url,
            "POST",
            "/v1/embeddings",
            body={"input": ["short", "already_eos", "too_long"]},
        )
        assert st == 200
        res = json.loads(raw)
        assert res["usage"] == {"prompt_tokens": 10, "total_tokens": 10}
        assert len(tok.encode_calls) == 3  # zero double-tokenization
        assert emb.encode_calls[0]["add_eos"] is False
        assert emb.encode_calls[0]["max_length"] == 5
        assert emb.encode_calls[0]["inputs"] == [[10, 11, 2], [10, 2], [10, 11, 12, 13, 2]]

    # 2. Encoder TextEmbeddingModel preserves sep_token_id on truncation
    tok_enc = _RawV1CompiledTokenizer(ids_by_text={"long_enc": [101, 10, 11, 12, 13, 102]})
    emb_enc = _MockTextEmbeddingModel(is_encoder=True, max_seq=4, max_tokens=16, tokenizer=tok_enc, sep_token_id=102)
    with SleekServingServer.from_embedding_model(emb_enc, ServerConfig(port=0)) as srv:
        st, _, raw = _http_request(srv.base_url, "POST", "/v1/embeddings", body={"input": "long_enc"})
        assert st == 200
        assert json.loads(raw)["usage"] == {"prompt_tokens": 4, "total_tokens": 4}
        assert emb_enc.encode_calls[0]["inputs"] == [[101, 10, 11, 102]]
        assert len(tok_enc.encode_calls) == 1

    # 3. is_token_ids=True with ws.max_seq > 8192 is NOT silently truncated at 8192
    emb_long = _MockTextEmbeddingModel(is_encoder=False, max_seq=10000, max_tokens=10000, tokenizer=None)
    long_seq = [1] * 9000
    with SleekServingServer.from_embedding_model(emb_long, ServerConfig(port=0)) as srv:
        st, _, raw = _http_request(srv.base_url, "POST", "/v1/embeddings", body={"input": long_seq})
        assert st == 200
        assert json.loads(raw)["usage"] == {"prompt_tokens": 9000, "total_tokens": 9000}
        assert emb_long.prepare_calls[0]["max_length"] == 10000
        assert len(emb_long.encode_calls[0]["inputs"][0]) == 9000


def test_bidirectional_encoder_and_text_model_without_model_tokenizer():
    # 1. BidirectionalEncoder with no tokenizer anywhere -> 400 on text, 200 + exact prompt_tokens on IDs
    enc_only = _MockBidirectionalEncoder(max_seq=5, max_tokens=16, sep_token_id=102)
    with SleekServingServer.from_embedding_model(enc_only, ServerConfig(port=0)) as srv:
        st, _, raw = _http_request(srv.base_url, "POST", "/v1/embeddings", body={"input": "hello"})
        assert st == 400
        assert json.loads(raw)["error"]["type"] == "invalid_request_error"

        st, _, raw = _http_request(srv.base_url, "POST", "/v1/embeddings", body={"input": [[1, 2, 3], [4, 5]]})
        assert st == 200
        assert json.loads(raw)["usage"] == {"prompt_tokens": 5, "total_tokens": 5}

    # 2. BidirectionalEncoder with server-side raw uncompiled v1 Rust tokenizer: compiled ONCE, SEP preserved
    raw_tok = _RawV1UncompiledTokenizer(
        ids_by_text={
            "a": [101, 10, 20, 30, 40, 102],  # truncated to 5 preserving SEP(102)
            "b": [101, 50, 102],  # len 3
        }
    )
    with SleekServingServer.from_embedding_model(enc_only, ServerConfig(port=0), tokenizer=raw_tok) as srv:
        st, _, raw = _http_request(srv.base_url, "POST", "/v1/embeddings", body={"input": ["a", "b"]})
        assert st == 200
        assert json.loads(raw)["usage"] == {"prompt_tokens": 8, "total_tokens": 8}
        assert raw_tok.compile_calls == 1
        assert enc_only.calls[-1]["seqs"] == [[101, 10, 20, 30, 102], [101, 50, 102]]

    # 3. TextEmbeddingModel(tokenizer=None) with server tokenizer= vs tokenizer=None (400 not 500)
    emb_no_tok = _MockTextEmbeddingModel(is_encoder=False, max_seq=5, max_tokens=16, tokenizer=None, eos_token_id=2)
    with SleekServingServer.from_embedding_model(emb_no_tok, ServerConfig(port=0)) as srv:
        st, _, raw = _http_request(srv.base_url, "POST", "/v1/embeddings", body={"input": "needs tok"})
        assert st == 400
        assert json.loads(raw)["error"]["type"] == "invalid_request_error"

    srv_tok = _RawV1UncompiledTokenizer(
        ids_by_text={"x": [10, 11], "y": [10, 11, 12, 13, 14, 15]}
    )
    with SleekServingServer.from_embedding_model(emb_no_tok, ServerConfig(port=0), tokenizer=srv_tok) as srv:
        st, _, raw = _http_request(srv.base_url, "POST", "/v1/embeddings", body={"input": ["x", "y"]})
        assert st == 200
        assert json.loads(raw)["usage"] == {"prompt_tokens": 8, "total_tokens": 8}
        assert srv_tok.compile_calls == 1
        assert emb_no_tok.encode_calls[0]["add_eos"] is False
        assert emb_no_tok.encode_calls[0]["inputs"] == [[10, 11, 2], [10, 11, 12, 13, 2]]


def test_engine_requires_tokenizer_and_max_embedding_batch_bound():
    with pytest.raises(ValueError, match="tokenizer"):
        SleekServingServer(_FakeGenEngine(), None)

    for bad_batch in (0, -1, True, False, 1.5, "10"):
        with pytest.raises(ValueError, match="max_embedding_batch"):
            ServerConfig(max_embedding_batch=bad_batch)  # type: ignore[arg-type]

    emb = _FakeEmbeddingModel(hidden_size=4, vocab_size=64)
    cfg = ServerConfig(port=0, max_embedding_batch=3)
    with SleekServingServer.from_embedding_model(emb, cfg) as srv:
        # Batch of 4 strings overflows max_embedding_batch=3 before inspecting invalid later elements
        st, _, raw = _http_request(
            srv.base_url,
            "POST",
            "/v1/embeddings",
            body={"input": ["ok", "ok", 999, "ok"]},
        )
        assert st == 400
        assert "max_embedding_batch" in json.loads(raw)["error"]["message"]

        # Batch of 4 token-ID sequences overflows max_embedding_batch=3 before inspecting later elements
        st, _, raw = _http_request(
            srv.base_url,
            "POST",
            "/v1/embeddings",
            body={"input": [[1], [2], "bad", [4]]},
        )
        assert st == 400
        assert "max_embedding_batch" in json.loads(raw)["error"]["message"]

        # Single flat token-ID sequence longer than max_embedding_batch has batch size 1 -> allowed
        st, _, raw = _http_request(srv.base_url, "POST", "/v1/embeddings", body={"input": [1, 2, 3, 4, 5]})
        assert st == 200
        assert json.loads(raw)["usage"] == {"prompt_tokens": 5, "total_tokens": 5}
        assert len(emb.calls) == 1


def test_health_fast_and_pending_submissions_accurate_during_slow_embedding():
    emb = _FakeEmbeddingModel(hidden_size=4)
    emb.release_event = threading.Event()
    with SleekServingServer.from_embedding_model(emb, ServerConfig(port=0, request_timeout_s=10.0)) as srv:
        h1 = srv.submit_embedding(inputs=["first"], is_token_ids=False, dimensions=None)
        assert emb.started_event.wait(timeout=2.0)

        h2 = srv.submit_embedding(inputs=["second"], is_token_ids=False, dimensions=None)
        h3 = srv.submit_embedding(inputs=["third"], is_token_ids=False, dimensions=None)
        time.sleep(0.05)

        t0 = time.monotonic()
        st, _, raw = _http_request(srv.base_url, "GET", "/health", timeout=2.0)
        elapsed_health = time.monotonic() - t0
        assert st == 200
        assert elapsed_health < 0.2, f"/health stalled for {elapsed_health:.3f}s with engine=None"
        payload = json.loads(raw)
        assert payload["pending_submissions"] == 2

        t1 = time.monotonic()
        st_m, _, _ = _http_request(srv.base_url, "GET", "/metrics?format=json", timeout=2.0)
        elapsed_metrics = time.monotonic() - t1
        assert st_m == 200
        assert elapsed_metrics < 0.2, f"/metrics stalled for {elapsed_metrics:.3f}s with engine=None"

        emb.release_event.set()
        for h in (h1, h2, h3):
            assert h.done_event.wait(timeout=5.0)
        st, _, raw = _http_request(srv.base_url, "GET", "/health", timeout=2.0)
        assert st == 200
        assert json.loads(raw)["pending_submissions"] == 0


def test_oom_error_503_zero_width_array_runtime_error_cfg_attr_and_compile_once():
    # 1. OutOfMemoryError -> 503 on embeddings
    emb_oom = _FakeEmbeddingModel(raise_on_call=OutOfMemoryError("cudaMalloc failed"))
    with SleekServingServer.from_embedding_model(emb_oom, ServerConfig(port=0)) as srv:
        st, _, raw = _http_request(srv.base_url, "POST", "/v1/embeddings", body={"input": "hi"})
        assert st == 503
        assert json.loads(raw)["error"]["code"] == "out_of_memory"

    # 2. OutOfMemoryError -> 503 on completions (both initial add_request and mid-generation step)
    class _OomAddEngine(_FakeGenEngine):
        def add_request(self, prompt_ids: list[int], max_new_tokens: int = 8, **_kw: Any) -> int:
            del prompt_ids, max_new_tokens
            raise OutOfMemoryError("KV alloc OOM")

    with SleekServingServer(_OomAddEngine(), _FakeTokenizer(), ServerConfig(port=0)) as srv:
        st, _, raw = _http_request(srv.base_url, "POST", "/v1/completions", body={"prompt": "hi"})
        assert st == 503
        assert json.loads(raw)["error"]["code"] == "kv_cache_exhausted"

    class _OomStepEngine(_FakeGenEngine):
        def step(self) -> dict[int, int]:
            raise OutOfMemoryError("step OOM")

    with SleekServingServer(_OomStepEngine(), _FakeTokenizer(), ServerConfig(port=0)) as srv:
        st, _, _ = _http_request(srv.base_url, "POST", "/v1/completions", body={"prompt": "hi"})
        assert st == 503

    # 3. Zero-width (B, 0) output -> 500; __array__ raising RuntimeError -> 500
    emb_zero_w = _FakeEmbeddingModel(hidden_size=4, override_output=np.empty((1, 0), dtype=np.float32))
    with SleekServingServer.from_embedding_model(emb_zero_w, ServerConfig(port=0)) as srv:
        st, _, _ = _http_request(srv.base_url, "POST", "/v1/embeddings", body={"input": "hi"})
        assert st == 500

    class _BadArrayObj:
        def __array__(self, dtype: Any = None) -> np.ndarray:
            del dtype
            raise RuntimeError("device copy failed")

    emb_bad_arr = _FakeEmbeddingModel(hidden_size=4, override_output=_BadArrayObj())
    with SleekServingServer.from_embedding_model(emb_bad_arr, ServerConfig(port=0)) as srv:
        st, _, _ = _http_request(srv.base_url, "POST", "/v1/embeddings", body={"input": "hi"})
        assert st == 500

    # 4. .cfg attribute (without .config or top-level hidden_size) inspected for vocab/hidden limits
    class _CfgOnlyEmb(_FakeEmbeddingModel):
        def __init__(self) -> None:
            super().__init__(hidden_size=4, vocab_size=16, expose_hidden_size=False)
            del self.config
            self.cfg = type("_Cfg", (), {"vocab_size": 16, "hidden_size": 4})()

    emb_cfg = _CfgOnlyEmb()
    with SleekServingServer.from_embedding_model(emb_cfg, ServerConfig(port=0)) as srv:
        st, _, _ = _http_request(srv.base_url, "POST", "/v1/embeddings", body={"input": [16]})
        assert st == 400
        st, _, _ = _http_request(srv.base_url, "POST", "/v1/embeddings", body={"input": "hi", "dimensions": 5})
        assert st == 400
        assert emb_cfg.calls == []

    # 5. _count_embedding_prompt_tokens compiles raw v1 Rust tokenizer ONCE across batch
    raw_tok = _RawV1UncompiledTokenizer(ids_by_text={"one": [1, 2], "two": [3, 4, 5]})
    emb_duck = _FakeEmbeddingModel(hidden_size=4, tokenizer=raw_tok)
    with SleekServingServer.from_embedding_model(emb_duck, ServerConfig(port=0)) as srv:
        st, _, raw = _http_request(srv.base_url, "POST", "/v1/embeddings", body={"input": ["one", "two"]})
        assert st == 200
        assert json.loads(raw)["usage"] == {"prompt_tokens": 5, "total_tokens": 5}
        assert raw_tok.compile_calls == 1

    # 6. start() resets stale _scheduler_error on restart
    srv_restart = SleekServingServer.from_embedding_model(_FakeEmbeddingModel(hidden_size=4), ServerConfig(port=0))
    srv_restart._scheduler_error = RuntimeError("stale")
    srv_restart.start()
    try:
        assert srv_restart._scheduler_error is None
    finally:
        srv_restart.stop()
