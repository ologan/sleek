# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""OpenAI-compatible stdlib ``ThreadingHTTPServer`` frontend, request validation, and SSE framing."""
from __future__ import annotations

import base64
import hmac
import json
import math
import queue
import socket
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import TYPE_CHECKING, Any
from urllib.parse import parse_qs, urlsplit

import numpy as np

from sleek._errors import OutOfMemoryError

from ..hf import _compile_rust_tokenizer
from .tokenizer import (
    _IncrementalTextDecoder,
    _tok_apply_chat_template,
    _tok_decode,
    _tok_encode,
)

if TYPE_CHECKING:
    from .engine import SleekServingServer


@dataclass(frozen=True)
class ServerConfig:
    """Configuration for ``SleekServingServer``."""

    host: str = "127.0.0.1"
    port: int = 8000
    model_id: str = "sleek-model"
    api_key: str | None = None
    max_request_bytes: int = 4 * 1024 * 1024  # 4 MiB
    default_max_tokens: int = 64
    max_tokens_limit: int = 4096
    max_embedding_batch: int = 2048
    request_timeout_s: float = 300.0
    socket_timeout_s: float = 30.0
    close_engine: bool = False

    def __post_init__(self) -> None:
        if isinstance(self.port, bool) or not isinstance(self.port, int) or self.port < 0 or self.port > 65535:
            raise ValueError(f"ServerConfig.port must be in 0..65535, got {self.port!r}")
        if isinstance(self.max_request_bytes, bool) or self.max_request_bytes < 1024:
            raise ValueError(f"ServerConfig.max_request_bytes must be >= 1024, got {self.max_request_bytes!r}")
        if isinstance(self.default_max_tokens, bool) or self.default_max_tokens < 1:
            raise ValueError(f"ServerConfig.default_max_tokens must be >= 1, got {self.default_max_tokens!r}")
        if isinstance(self.max_tokens_limit, bool) or self.max_tokens_limit < 1:
            raise ValueError(f"ServerConfig.max_tokens_limit must be >= 1, got {self.max_tokens_limit!r}")
        if (
            isinstance(self.max_embedding_batch, bool)
            or not isinstance(self.max_embedding_batch, int)
            or self.max_embedding_batch < 1
        ):
            raise ValueError(f"ServerConfig.max_embedding_batch must be >= 1, got {self.max_embedding_batch!r}")
        if (
            isinstance(self.request_timeout_s, bool)
            or not isinstance(self.request_timeout_s, (int, float))
            or not math.isfinite(self.request_timeout_s)
            or self.request_timeout_s <= 0.0
        ):
            raise ValueError(f"ServerConfig.request_timeout_s must be finite and > 0, got {self.request_timeout_s!r}")
        if (
            isinstance(self.socket_timeout_s, bool)
            or not isinstance(self.socket_timeout_s, (int, float))
            or not math.isfinite(self.socket_timeout_s)
            or self.socket_timeout_s <= 0.0
        ):
            raise ValueError(f"ServerConfig.socket_timeout_s must be finite and > 0, got {self.socket_timeout_s!r}")


@dataclass
class _TokenEvent:
    kind: str  # "accepted" | "token" | "cancelled" | "error"
    token_id: int | None = None
    finished: bool = False
    finish_reason: str | None = None
    error: BaseException | str | None = None


@dataclass
class _PendingSubmission:
    prompt_ids: list[int]
    max_tokens: int
    temperature: float
    top_k: int
    top_p: float
    seed: int | None
    submitted_at: float = field(default_factory=time.monotonic)
    out_queue: queue.Queue[_TokenEvent] = field(default_factory=queue.Queue)
    cancel_event: threading.Event = field(default_factory=threading.Event)
    completed_by_stop: bool = False
    engine_req_id: int | None = None
    first_token_at: float | None = None
    last_token_at: float | None = None
    generated_count: int = 0


@dataclass
class _StatsRequest:
    event: threading.Event = field(default_factory=threading.Event)
    result: dict[str, Any] | None = None


@dataclass
class _EmbeddingSubmission:
    inputs: list[str] | list[list[int]]
    is_token_ids: bool
    dimensions: int | None
    submitted_at: float = field(default_factory=time.monotonic)
    done_event: threading.Event = field(default_factory=threading.Event)
    cancel_event: threading.Event = field(default_factory=threading.Event)
    embeddings: Any = None
    prompt_tokens: int | None = None
    error: BaseException | None = None
    cancelled: bool = False
    shutting_down: bool = False


# ------------------------------------------------------------------------------ Request Validation Helpers


class _HttpRequestError(Exception):
    def __init__(
        self,
        status: int,
        message: str,
        *,
        err_type: str = "invalid_request_error",
        code: str | None = None,
        close_connection: bool = False,
    ):
        super().__init__(message)
        self.status = int(status)
        self.message = str(message)
        self.err_type = str(err_type)
        self.code = code
        self.close_connection = bool(close_connection)


def _is_strict_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_strict_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _safe_finite_float(v: Any, field_name: str) -> float:
    if not _is_strict_number(v):
        raise _HttpRequestError(400, f"'{field_name}' must be a finite number.")
    try:
        val = float(v)
    except (OverflowError, ValueError, TypeError) as exc:
        raise _HttpRequestError(400, f"'{field_name}' is out of float range.") from exc
    if not math.isfinite(val):
        raise _HttpRequestError(400, f"'{field_name}' must be a finite number.")
    return val


def _validate_utf8_text(text: str, field_name: str) -> str:
    try:
        text.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise _HttpRequestError(
            400,
            f"{field_name} contains invalid Unicode surrogate code points.",
        ) from exc
    return text


_MAX_U32 = 0xFFFFFFFF
_MAX_STOP_SEQUENCES = 4


def _validate_generation_params(
    body: dict[str, Any],
    *,
    default_max_tokens: int,
    max_tokens_limit: int,
    prompt_len: int,
    engine_max_seq: int | None,
) -> dict[str, Any]:
    if engine_max_seq is not None and prompt_len >= engine_max_seq:
        raise _HttpRequestError(
            400,
            f"Prompt length ({prompt_len} tokens) meets or exceeds workspace max_seq ({engine_max_seq}).",
        )

    raw_max_tokens = body.get("max_tokens")
    if raw_max_tokens is None:
        max_tokens = int(default_max_tokens)
    else:
        if not _is_strict_int(raw_max_tokens) or raw_max_tokens < 1:
            raise _HttpRequestError(400, "'max_tokens' must be a positive integer.")
        max_tokens = int(raw_max_tokens)
    max_tokens = min(max_tokens, int(max_tokens_limit))
    if engine_max_seq is not None:
        max_tokens = min(max_tokens, max(1, int(engine_max_seq) - prompt_len))

    raw_temp = body.get("temperature", 0.0)
    if raw_temp is None:
        raw_temp = 0.0
    temperature = _safe_finite_float(raw_temp, "temperature")
    if temperature < 0.0:
        raise _HttpRequestError(400, "'temperature' must be a finite number >= 0.")

    raw_top_k = body.get("top_k", 0)
    if raw_top_k is None:
        raw_top_k = 0
    if not _is_strict_int(raw_top_k) or raw_top_k < 0 or raw_top_k > _MAX_U32:
        raise _HttpRequestError(400, f"'top_k' must be an integer in [0, {_MAX_U32}].")
    top_k = int(raw_top_k)

    raw_top_p = body.get("top_p", 1.0)
    if raw_top_p is None:
        raw_top_p = 1.0
    top_p = _safe_finite_float(raw_top_p, "top_p")
    if not (0.0 < top_p <= 1.0):
        raise _HttpRequestError(400, "'top_p' must be a finite number in (0, 1].")

    raw_stop = body.get("stop")
    stop_seqs: list[str] = []
    if raw_stop is None:
        pass
    elif isinstance(raw_stop, str):
        _validate_utf8_text(raw_stop, "'stop'")
        if raw_stop:
            stop_seqs = [raw_stop]
    elif isinstance(raw_stop, list):
        if len(raw_stop) > _MAX_STOP_SEQUENCES:
            raise _HttpRequestError(400, f"'stop' supports at most {_MAX_STOP_SEQUENCES} sequences.")
        for idx, item in enumerate(raw_stop):
            if not isinstance(item, str):
                raise _HttpRequestError(400, "'stop' list entries must all be strings.")
            _validate_utf8_text(item, f"stop[{idx}]")
            if item:
                stop_seqs.append(item)
    else:
        raise _HttpRequestError(400, "'stop' must be a string, list of strings, or null.")

    raw_stream = body.get("stream", False)
    if not isinstance(raw_stream, bool):
        raise _HttpRequestError(400, "'stream' must be a boolean.")

    raw_seed = body.get("seed")
    if raw_seed is not None and not _is_strict_int(raw_seed):
        raise _HttpRequestError(400, "'seed' must be an integer or null.")
    seed = None if raw_seed is None else (int(raw_seed) & _MAX_U32)

    raw_echo = body.get("echo", False)
    if not isinstance(raw_echo, bool):
        raise _HttpRequestError(400, "'echo' must be a boolean.")

    raw_model = body.get("model")
    if raw_model is not None:
        if not isinstance(raw_model, str):
            raise _HttpRequestError(400, "'model' must be a string or null.")
        _validate_utf8_text(raw_model, "'model'")

    return {
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_k": top_k,
        "top_p": top_p,
        "stop": tuple(stop_seqs),
        "stream": raw_stream,
        "seed": seed,
        "echo": raw_echo,
    }


def _normalize_chat_messages(raw_messages: Any) -> list[dict[str, str]]:
    if not isinstance(raw_messages, list) or not raw_messages:
        raise _HttpRequestError(400, "'messages' must be a non-empty list of {role, content} objects.")
    out: list[dict[str, str]] = []
    for idx, item in enumerate(raw_messages):
        if not isinstance(item, dict):
            raise _HttpRequestError(400, f"messages[{idx}] must be an object with 'role' and 'content'.")
        role = item.get("role")
        content = item.get("content")
        if not isinstance(role, str) or not role.strip():
            raise _HttpRequestError(400, f"messages[{idx}].role must be a non-empty string.")
        _validate_utf8_text(role, f"messages[{idx}].role")
        if isinstance(content, str):
            _validate_utf8_text(content, f"messages[{idx}].content")
            text_content = content
        elif isinstance(content, list):
            parts: list[str] = []
            for p_idx, part in enumerate(content):
                if isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str):
                    _validate_utf8_text(part["text"], f"messages[{idx}].content[{p_idx}].text")
                    parts.append(part["text"])
                else:
                    raise _HttpRequestError(400, f"messages[{idx}].content parts must be text objects.")
            text_content = "".join(parts)
        else:
            raise _HttpRequestError(400, f"messages[{idx}].content must be a string.")
        out.append({"role": role.strip(), "content": text_content})
    return out


# ------------------------------------------------------------------------------ HTTP Server & Handler


_HEX_BYTES = frozenset(b"0123456789abcdefABCDEF")


class _SleekHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, server_address: tuple[str, int], serving_server: "SleekServingServer") -> None:
        self.sleek_server = serving_server
        super().__init__(server_address, _SleekRequestHandler)

    def handle_error(self, request: Any, client_address: Any) -> None:
        _exc_type, exc, _tb = sys.exc_info()
        if isinstance(exc, (BrokenPipeError, ConnectionResetError, TimeoutError, socket.timeout)):
            return
        super().handle_error(request, client_address)


class _SleekRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: _SleekHTTPServer

    def setup(self) -> None:
        self.timeout = float(self.server.sleek_server.config.socket_timeout_s)
        super().setup()

    def handle(self) -> None:
        try:
            super().handle()
        except (BrokenPipeError, ConnectionResetError, TimeoutError, socket.timeout):
            self.close_connection = True

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    # ------------------------------------------------------------------ Response Helpers

    def _has_request_body_headers(self) -> bool:
        return bool(self.headers.get_all("Content-Length") or self.headers.get_all("Transfer-Encoding"))

    def _send_bytes(
        self,
        status: int,
        payload: bytes,
        *,
        content_type: str,
        close_connection: bool = False,
    ) -> None:
        try:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(payload)))
            if close_connection:
                self.send_header("Connection", "close")
                self.close_connection = True
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(payload)
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, TimeoutError, socket.timeout):
            self.close_connection = True

    def _send_json(self, status: int, data: dict[str, Any], *, close_connection: bool = False) -> None:
        raw = json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode("utf-8", errors="replace")
        self._send_bytes(status, raw, content_type="application/json; charset=utf-8", close_connection=close_connection)

    def _send_error_json(
        self,
        status: int,
        message: str,
        *,
        err_type: str = "invalid_request_error",
        code: str | None = None,
        close_connection: bool = False,
    ) -> None:
        err_obj: dict[str, Any] = {"message": message, "type": err_type}
        if code is not None:
            err_obj["code"] = code
        self._send_json(status, {"error": err_obj}, close_connection=close_connection)

    def _check_auth(self, path: str) -> bool:
        expected = self.server.sleek_server.config.api_key
        if not expected or not path.startswith("/v1/"):
            return True
        auth_headers = self.headers.get_all("Authorization") or []
        if len(auth_headers) != 1:
            self._send_error_json(
                401,
                "Missing or malformed Authorization header (expected 'Bearer <api_key>').",
                err_type="authentication_error",
                code="invalid_api_key",
                close_connection=True,
            )
            return False
        parts = auth_headers[0].strip().split(None, 1)
        if len(parts) != 2 or parts[0].lower() != "bearer":
            self._send_error_json(
                401,
                "Missing or malformed Authorization header (expected 'Bearer <api_key>').",
                err_type="authentication_error",
                code="invalid_api_key",
                close_connection=True,
            )
            return False
        provided = parts[1].strip()
        if not provided or not hmac.compare_digest(provided.encode("utf-8"), expected.encode("utf-8")):
            self._send_error_json(
                401,
                "Invalid API key.",
                err_type="authentication_error",
                code="invalid_api_key",
                close_connection=True,
            )
            return False
        return True

    def _read_chunked_body(self, max_bytes: int) -> bytes:
        buf = bytearray()
        total = 0
        while True:
            line = self.rfile.readline(4096)
            if not line or not line.endswith(b"\r\n"):
                raise _HttpRequestError(400, "Malformed chunked transfer encoding.", close_connection=True)
            size_part = line[:-2].split(b";", 1)[0].strip()
            if not size_part or len(size_part) > 16 or any(b not in _HEX_BYTES for b in size_part):
                raise _HttpRequestError(400, "Invalid chunk size in Transfer-Encoding: chunked.", close_connection=True)
            chunk_size = int(size_part, 16)
            if chunk_size == 0:
                # Drain optional trailers up to terminating empty CRLF line.
                for _ in range(64):
                    tline = self.rfile.readline(4096)
                    if tline == b"\r\n":
                        return bytes(buf)
                    if not tline or not tline.endswith(b"\r\n"):
                        raise _HttpRequestError(400, "Malformed chunked trailers.", close_connection=True)
                raise _HttpRequestError(400, "Too many chunked trailer headers.", close_connection=True)
            if total + chunk_size > max_bytes:
                raise _HttpRequestError(
                    413,
                    f"Request body exceeds limit of {max_bytes} bytes.",
                    code="payload_too_large",
                    close_connection=True,
                )
            chunk_data = self.rfile.read(chunk_size)
            crlf = self.rfile.read(2)
            if len(chunk_data) != chunk_size or crlf != b"\r\n":
                raise _HttpRequestError(400, "Incomplete or malformed chunked request body.", close_connection=True)
            buf.extend(chunk_data)
            total += chunk_size

    def _read_json_body(self) -> dict[str, Any]:
        max_bytes = self.server.sleek_server.config.max_request_bytes
        te_values = self.headers.get_all("Transfer-Encoding") or []
        cl_values = self.headers.get_all("Content-Length") or []

        if te_values and cl_values:
            raise _HttpRequestError(
                400,
                "Request must not include both Transfer-Encoding and Content-Length headers.",
                close_connection=True,
            )

        if te_values:
            te_tokens = [tok.strip().lower() for hdr in te_values for tok in hdr.split(",") if tok.strip()]
            if te_tokens != ["chunked"]:
                raise _HttpRequestError(
                    501,
                    f"Unsupported Transfer-Encoding: {', '.join(te_values)!r}.",
                    code="not_implemented",
                    close_connection=True,
                )
            raw_bytes = self._read_chunked_body(max_bytes)
            if not raw_bytes:
                raise _HttpRequestError(400, "Request body must be a JSON object.")
        else:
            if not cl_values:
                raise _HttpRequestError(
                    411,
                    "Missing Content-Length header.",
                    code="length_required",
                    close_connection=True,
                )
            if len(cl_values) > 1:
                raise _HttpRequestError(
                    400,
                    "Duplicate Content-Length headers are not allowed.",
                    close_connection=True,
                )
            cl_str = cl_values[0].strip(" \t")
            if not cl_str or not cl_str.isascii() or not cl_str.isdigit():
                raise _HttpRequestError(
                    400,
                    f"Invalid Content-Length header: {cl_values[0]!r}.",
                    close_connection=True,
                )
            if len(cl_str) > 20:
                raise _HttpRequestError(
                    413,
                    f"Request body exceeds limit of {max_bytes} bytes.",
                    code="payload_too_large",
                    close_connection=True,
                )
            content_length = int(cl_str)
            if content_length > max_bytes:
                raise _HttpRequestError(
                    413,
                    f"Request body ({content_length} bytes) exceeds limit of {max_bytes} bytes.",
                    code="payload_too_large",
                    close_connection=True,
                )
            if content_length == 0:
                raise _HttpRequestError(400, "Request body must be a JSON object.")

            raw_bytes = self.rfile.read(content_length)
            if len(raw_bytes) != content_length:
                raise _HttpRequestError(400, "Incomplete request body.", close_connection=True)

        try:
            text = raw_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise _HttpRequestError(400, f"Request body is not valid UTF-8: {exc}.") from exc
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as exc:
            raise _HttpRequestError(400, f"Malformed JSON body: {exc.msg}.") from exc
        except (ValueError, RecursionError) as exc:
            raise _HttpRequestError(400, f"Invalid JSON body: {exc}.") from exc
        if not isinstance(parsed, dict):
            raise _HttpRequestError(400, "JSON request body must be an object.")
        return parsed

    # ------------------------------------------------------------------ Method Routing

    _KNOWN_ROUTES = frozenset(
        {"/health", "/metrics", "/v1/models", "/v1/completions", "/v1/chat/completions", "/v1/embeddings"}
    )

    def _handle_unsupported_method(self) -> None:
        path = urlsplit(self.path).path
        if path not in self._KNOWN_ROUTES:
            self._send_error_json(404, f"Unknown endpoint: {path}", code="not_found", close_connection=True)
            return
        self._send_error_json(
            405,
            f"Method {self.command} not allowed for {path}.",
            code="method_not_allowed",
            close_connection=True,
        )

    def do_PUT(self) -> None:
        self._handle_unsupported_method()

    def do_DELETE(self) -> None:
        self._handle_unsupported_method()

    def do_PATCH(self) -> None:
        self._handle_unsupported_method()

    def do_OPTIONS(self) -> None:
        self._handle_unsupported_method()

    def do_HEAD(self) -> None:
        self._handle_unsupported_method()

    def do_GET(self) -> None:
        parts = urlsplit(self.path)
        path = parts.path
        close_conn = self._has_request_body_headers()
        if path in ("/v1/completions", "/v1/chat/completions", "/v1/embeddings"):
            self._send_error_json(
                405,
                f"Method GET not allowed for {path}.",
                code="method_not_allowed",
                close_connection=close_conn,
            )
            return
        if not self._check_auth(path):
            return

        srv = self.server.sleek_server
        if path == "/health":
            self._send_json(200, srv.health_payload(), close_connection=close_conn)
            return
        if path == "/v1/models":
            self._send_json(200, srv.models_payload(), close_connection=close_conn)
            return
        if path == "/metrics":
            qs = parse_qs(parts.query)
            fmt = (qs.get("format") or [""])[0].strip().lower()
            if fmt == "json":
                self._send_json(200, srv.metrics_json_payload(), close_connection=close_conn)
            else:
                text = srv.metrics_prometheus_text()
                self._send_bytes(
                    200,
                    text.encode("utf-8"),
                    content_type="text/plain; version=0.0.4; charset=utf-8",
                    close_connection=close_conn,
                )
            return

        self._send_error_json(404, f"Unknown endpoint: {path}", code="not_found", close_connection=close_conn)

    def do_POST(self) -> None:
        path = urlsplit(self.path).path
        if path in ("/health", "/metrics", "/v1/models"):
            self._send_error_json(
                405,
                f"Method POST not allowed for {path}.",
                code="method_not_allowed",
                close_connection=True,
            )
            return
        if path not in ("/v1/completions", "/v1/chat/completions", "/v1/embeddings"):
            self._send_error_json(404, f"Unknown endpoint: {path}", code="not_found", close_connection=True)
            return
        if not self._check_auth(path):
            return

        try:
            body = self._read_json_body()
        except _HttpRequestError as exc:
            self._send_error_json(
                exc.status,
                exc.message,
                err_type=exc.err_type,
                code=exc.code,
                close_connection=exc.close_connection,
            )
            return

        if path == "/v1/completions":
            self._handle_completions(body)
        elif path == "/v1/chat/completions":
            self._handle_chat_completions(body)
        else:
            self._handle_embeddings(body)

    # ------------------------------------------------------------------ Generation Handlers

    def _vocab_limit(self, srv: "SleekServingServer") -> int | None:
        limits: list[int] = []
        tok_v = getattr(srv.tokenizer, "vocab_size", None)
        if _is_strict_int(tok_v) and tok_v > 0:
            limits.append(int(tok_v))
        eng_cfg = getattr(srv._engine, "cfg", None)
        eng_v = getattr(eng_cfg, "vocab_size", None) if eng_cfg is not None else None
        if _is_strict_int(eng_v) and eng_v > 0:
            limits.append(int(eng_v))
        return min(limits) if limits else None

    def _handle_completions(self, body: dict[str, Any]) -> None:
        srv = self.server.sleek_server
        if srv._engine is None:
            self._send_error_json(
                501,
                "Text generation engine is not configured on this server.",
                err_type="invalid_request_error",
                code="not_implemented",
            )
            return
        try:
            if "prompt" not in body or body["prompt"] is None:
                raise _HttpRequestError(400, "Missing required field 'prompt'.")
            raw_prompt = body["prompt"]
            echo_prefix = ""
            if isinstance(raw_prompt, str):
                _validate_utf8_text(raw_prompt, "'prompt'")
                try:
                    prompt_ids = _tok_encode(srv.tokenizer, raw_prompt)
                except (UnicodeEncodeError, ValueError, TypeError, OverflowError) as exc:
                    raise _HttpRequestError(400, f"Failed to encode 'prompt': {exc}") from exc
                if not prompt_ids:
                    raise _HttpRequestError(400, "'prompt' must encode to at least one token.")
                echo_prefix = raw_prompt
            elif isinstance(raw_prompt, list):
                if not raw_prompt:
                    raise _HttpRequestError(400, "'prompt' token ID list must be non-empty.")
                vocab_limit = self._vocab_limit(srv)
                prompt_ids = []
                for idx, tok in enumerate(raw_prompt):
                    if not _is_strict_int(tok):
                        raise _HttpRequestError(400, f"prompt[{idx}] must be an integer token ID.")
                    tok_i = int(tok)
                    if tok_i < 0 or tok_i > _MAX_U32 or (vocab_limit is not None and tok_i >= vocab_limit):
                        upper = vocab_limit if vocab_limit is not None else (_MAX_U32 + 1)
                        raise _HttpRequestError(
                            400,
                            f"prompt[{idx}] token ID {tok_i} out of range [0, {upper}).",
                        )
                    prompt_ids.append(tok_i)
            else:
                raise _HttpRequestError(400, "'prompt' must be a string or a list of integer token IDs.")

            params = _validate_generation_params(
                body,
                default_max_tokens=srv.config.default_max_tokens,
                max_tokens_limit=srv.config.max_tokens_limit,
                prompt_len=len(prompt_ids),
                engine_max_seq=srv.engine_max_seq,
            )
            if isinstance(raw_prompt, list) and params["echo"]:
                try:
                    echo_prefix = _tok_decode(srv.tokenizer, prompt_ids, skip_special_tokens=False)
                except (UnicodeEncodeError, ValueError, TypeError, OverflowError) as exc:
                    raise _HttpRequestError(400, f"Failed to decode prompt token IDs: {exc}") from exc
        except _HttpRequestError as exc:
            self._send_error_json(exc.status, exc.message, err_type=exc.err_type, code=exc.code)
            return

        self._run_generation(
            mode="completion",
            prompt_ids=prompt_ids,
            params=params,
            echo_prefix=echo_prefix if params["echo"] else "",
        )

    def _handle_chat_completions(self, body: dict[str, Any]) -> None:
        srv = self.server.sleek_server
        if srv._engine is None:
            self._send_error_json(
                501,
                "Text generation engine is not configured on this server.",
                err_type="invalid_request_error",
                code="not_implemented",
            )
            return
        try:
            messages = _normalize_chat_messages(body.get("messages"))
            try:
                rendered = _tok_apply_chat_template(srv.tokenizer, messages)
                _validate_utf8_text(rendered, "rendered chat prompt")
                prompt_ids = _tok_encode(srv.tokenizer, rendered)
            except _HttpRequestError:
                raise
            except (UnicodeEncodeError, ValueError, TypeError, OverflowError) as exc:
                raise _HttpRequestError(400, f"Failed to tokenize chat messages: {exc}") from exc
            if not prompt_ids:
                raise _HttpRequestError(400, "Rendered chat prompt encoded to zero tokens.")
            params = _validate_generation_params(
                body,
                default_max_tokens=srv.config.default_max_tokens,
                max_tokens_limit=srv.config.max_tokens_limit,
                prompt_len=len(prompt_ids),
                engine_max_seq=srv.engine_max_seq,
            )
        except _HttpRequestError as exc:
            self._send_error_json(exc.status, exc.message, err_type=exc.err_type, code=exc.code)
            return

        self._run_generation(
            mode="chat",
            prompt_ids=prompt_ids,
            params=params,
            echo_prefix="",
        )

    def _write_sse_frame(self, payload: dict[str, Any] | str) -> None:
        if isinstance(payload, str):
            line = f"data: {payload}\n\n".encode("utf-8")
        else:
            line = b"data: " + json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8") + b"\n\n"
        self.wfile.write(line)
        self.wfile.flush()

    def _run_generation(
        self,
        *,
        mode: str,
        prompt_ids: list[int],
        params: dict[str, Any],
        echo_prefix: str,
    ) -> None:
        srv = self.server.sleek_server
        is_chat = mode == "chat"
        req_uuid = f"{'chatcmpl' if is_chat else 'cmpl'}-{uuid.uuid4().hex[:24]}"
        created_ts = int(time.time())
        model_id = srv.config.model_id
        stream = bool(params["stream"])

        try:
            handle = srv.submit_request(
                prompt_ids=prompt_ids,
                max_tokens=params["max_tokens"],
                temperature=params["temperature"],
                top_k=params["top_k"],
                top_p=params["top_p"],
                seed=params["seed"],
            )
        except RuntimeError as exc:
            self._send_error_json(503, str(exc), err_type="server_error", code="service_unavailable")
            return

        # Wait for the scheduler thread to accept (or reject with ValueError/MemoryError) before
        # committing HTTP 200 headers so invalid token IDs / KV overflows return proper HTTP errors!
        deadline = time.monotonic() + srv.config.request_timeout_s
        try:
            first_ev = handle.out_queue.get(timeout=max(0.1, deadline - time.monotonic()))
        except queue.Empty:
            srv.cancel_request(handle)
            self._send_error_json(504, "Request timed out waiting for scheduler.", err_type="timeout_error")
            return

        if first_ev.kind == "error":
            err = first_ev.error
            if isinstance(err, ValueError):
                self._send_error_json(400, str(err))
            elif isinstance(err, (MemoryError, OutOfMemoryError)):
                self._send_error_json(503, str(err), err_type="server_error", code="kv_cache_exhausted")
            else:
                self._send_error_json(500, str(err), err_type="server_error")
            return
        if first_ev.kind == "cancelled":
            self._send_error_json(503, "Request cancelled before execution.", err_type="server_error")
            return

        decoder = _IncrementalTextDecoder(srv.tokenizer, params["stop"])
        completion_tokens = 0
        finish_reason = "length"

        if not stream:
            chunks: list[str] = [echo_prefix] if echo_prefix else []
            try:
                while True:
                    rem = deadline - time.monotonic()
                    if rem <= 0.0:
                        srv.cancel_request(handle)
                        self._send_error_json(504, "Generation timed out.", err_type="timeout_error")
                        return
                    try:
                        ev = handle.out_queue.get(timeout=min(0.25, rem))
                    except queue.Empty:
                        continue
                    if ev.kind == "error":
                        status = 503 if isinstance(ev.error, (MemoryError, OutOfMemoryError)) else 500
                        self._send_error_json(status, str(ev.error), err_type="server_error")
                        return
                    if ev.kind == "cancelled":
                        self._send_error_json(503, "Request cancelled.", err_type="server_error")
                        return
                    if ev.kind == "token" and ev.token_id is not None:
                        completion_tokens += 1
                        delta, hit_stop = decoder.push(ev.token_id)
                        if delta:
                            chunks.append(delta)
                        if hit_stop:
                            finish_reason = "stop"
                            srv.cancel_request(handle, reason="stop")
                            break
                        if ev.finished:
                            tail = decoder.flush()
                            if tail:
                                chunks.append(tail)
                            finish_reason = "stop" if decoder.stopped_by_sequence else (ev.finish_reason or "stop")
                            break
            except Exception as exc:
                srv.cancel_request(handle)
                self._send_error_json(500, str(exc), err_type="server_error")
                return

            full_text = "".join(chunks)
            usage = {
                "prompt_tokens": len(prompt_ids),
                "completion_tokens": completion_tokens,
                "total_tokens": len(prompt_ids) + completion_tokens,
            }
            if is_chat:
                payload: dict[str, Any] = {
                    "id": req_uuid,
                    "object": "chat.completion",
                    "created": created_ts,
                    "model": model_id,
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": full_text},
                            "finish_reason": finish_reason,
                        }
                    ],
                    "usage": usage,
                }
            else:
                payload = {
                    "id": req_uuid,
                    "object": "text_completion",
                    "created": created_ts,
                    "model": model_id,
                    "choices": [
                        {
                            "text": full_text,
                            "index": 0,
                            "logprobs": None,
                            "finish_reason": finish_reason,
                        }
                    ],
                    "usage": usage,
                }
            self._send_json(200, payload)
            return

        # Streaming SSE path (stream=True)
        def _emit_delta(delta_text: str) -> None:
            if not delta_text:
                return
            if is_chat:
                self._write_sse_frame(
                    {
                        "id": req_uuid,
                        "object": "chat.completion.chunk",
                        "created": created_ts,
                        "model": model_id,
                        "choices": [{"index": 0, "delta": {"content": delta_text}, "finish_reason": None}],
                    }
                )
            else:
                self._write_sse_frame(
                    {
                        "id": req_uuid,
                        "object": "text_completion",
                        "created": created_ts,
                        "model": model_id,
                        "choices": [{"text": delta_text, "index": 0, "logprobs": None, "finish_reason": None}],
                    }
                )

        try:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.send_header("X-Accel-Buffering", "no")
            self.close_connection = True
            self.end_headers()

            if is_chat:
                self._write_sse_frame(
                    {
                        "id": req_uuid,
                        "object": "chat.completion.chunk",
                        "created": created_ts,
                        "model": model_id,
                        "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}],
                    }
                )
            elif echo_prefix:
                _emit_delta(echo_prefix)

            while True:
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    srv.cancel_request(handle)
                    finish_reason = "length"
                    break
                try:
                    ev = handle.out_queue.get(timeout=min(0.25, rem))
                except queue.Empty:
                    continue
                if ev.kind == "error":
                    self._write_sse_frame({"error": {"message": str(ev.error), "type": "server_error"}})
                    self._write_sse_frame("[DONE]")
                    return
                if ev.kind == "cancelled":
                    self._write_sse_frame("[DONE]")
                    return
                if ev.kind == "token" and ev.token_id is not None:
                    completion_tokens += 1
                    delta, hit_stop = decoder.push(ev.token_id)
                    _emit_delta(delta)
                    if hit_stop:
                        finish_reason = "stop"
                        srv.cancel_request(handle, reason="stop")
                        break
                    if ev.finished:
                        _emit_delta(decoder.flush())
                        finish_reason = "stop" if decoder.stopped_by_sequence else (ev.finish_reason or "stop")
                        break

            usage = {
                "prompt_tokens": len(prompt_ids),
                "completion_tokens": completion_tokens,
                "total_tokens": len(prompt_ids) + completion_tokens,
            }
            if is_chat:
                self._write_sse_frame(
                    {
                        "id": req_uuid,
                        "object": "chat.completion.chunk",
                        "created": created_ts,
                        "model": model_id,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                        "usage": usage,
                    }
                )
            else:
                self._write_sse_frame(
                    {
                        "id": req_uuid,
                        "object": "text_completion",
                        "created": created_ts,
                        "model": model_id,
                        "choices": [{"text": "", "index": 0, "logprobs": None, "finish_reason": finish_reason}],
                        "usage": usage,
                    }
                )
            self._write_sse_frame("[DONE]")
        except (BrokenPipeError, ConnectionResetError, TimeoutError, OSError):
            srv.cancel_request(handle)

    # ------------------------------------------------------------------ Embeddings Handler

    def _embedding_vocab_limit(self, srv: "SleekServingServer") -> int | None:
        emb = srv._embedding_model
        if emb is None:
            return None
        limits: list[int] = []
        emb_config = getattr(emb, "config", None)
        emb_cfg = getattr(emb, "cfg", None)
        for cand in (
            getattr(emb_config, "vocab_size", None) if emb_config is not None else None,
            getattr(emb_cfg, "vocab_size", None) if emb_cfg is not None else None,
            getattr(emb, "vocab_size", None),
            getattr(getattr(emb, "tokenizer", None), "vocab_size", None),
        ):
            if _is_strict_int(cand) and cand > 0:
                limits.append(int(cand))
        return min(limits) if limits else None

    def _embedding_hidden_size(self, srv: "SleekServingServer") -> int | None:
        emb = srv._embedding_model
        if emb is None:
            return None
        emb_config = getattr(emb, "config", None)
        emb_cfg = getattr(emb, "cfg", None)
        for cand in (
            getattr(emb, "hidden_size", None),
            getattr(emb_config, "hidden_size", None) if emb_config is not None else None,
            getattr(emb_cfg, "hidden_size", None) if emb_cfg is not None else None,
        ):
            if _is_strict_int(cand) and cand > 0:
                return int(cand)
        return None

    def _validate_embedding_token_id(self, tok: Any, label: str, vocab_limit: int | None) -> int:
        if not _is_strict_int(tok):
            raise _HttpRequestError(400, f"{label} must be an integer token ID.")
        tok_i = int(tok)
        if tok_i < 0 or tok_i > _MAX_U32 or (vocab_limit is not None and tok_i >= vocab_limit):
            upper = vocab_limit if vocab_limit is not None else (_MAX_U32 + 1)
            raise _HttpRequestError(400, f"{label} token ID {tok_i} out of range [0, {upper}).")
        return tok_i

    def _validate_embedding_request(
        self,
        srv: "SleekServingServer",
        body: dict[str, Any],
    ) -> tuple[list[str] | list[list[int]], bool, int | None, str]:
        if "input" not in body or body["input"] is None:
            raise _HttpRequestError(400, "Missing required field 'input'.")
        raw_input = body["input"]
        vocab_limit = self._embedding_vocab_limit(srv)

        inputs: list[str] | list[list[int]]
        is_token_ids: bool
        if isinstance(raw_input, str):
            _validate_utf8_text(raw_input, "'input'")
            if not raw_input:
                raise _HttpRequestError(400, "'input' must be a non-empty string.")
            inputs = [raw_input]
            is_token_ids = False
        elif isinstance(raw_input, list):
            if not raw_input:
                raise _HttpRequestError(
                    400,
                    "'input' must be a non-empty string, list of strings, or token ID sequence(s).",
                )
            first = raw_input[0]
            if isinstance(first, str):
                if len(raw_input) > srv.config.max_embedding_batch:
                    raise _HttpRequestError(
                        400,
                        f"'input' batch size ({len(raw_input)}) exceeds max_embedding_batch "
                        f"({srv.config.max_embedding_batch}).",
                    )
                str_items: list[str] = []
                for idx, item in enumerate(raw_input):
                    if not isinstance(item, str):
                        raise _HttpRequestError(
                            400,
                            f"input[{idx}] must be a string (mixed input types are not allowed).",
                        )
                    _validate_utf8_text(item, f"input[{idx}]")
                    if not item:
                        raise _HttpRequestError(400, f"input[{idx}] must be a non-empty string.")
                    str_items.append(item)
                inputs = str_items
                is_token_ids = False
            elif _is_strict_int(first):
                inputs = [
                    [self._validate_embedding_token_id(tok, f"input[{idx}]", vocab_limit) for idx, tok in enumerate(raw_input)]
                ]
                is_token_ids = True
            elif isinstance(first, list):
                if len(raw_input) > srv.config.max_embedding_batch:
                    raise _HttpRequestError(
                        400,
                        f"'input' batch size ({len(raw_input)}) exceeds max_embedding_batch "
                        f"({srv.config.max_embedding_batch}).",
                    )
                seq_items: list[list[int]] = []
                for idx, seq in enumerate(raw_input):
                    if not isinstance(seq, list):
                        raise _HttpRequestError(
                            400,
                            f"input[{idx}] must be a list of integer token IDs (mixed input types are not allowed).",
                        )
                    if not seq:
                        raise _HttpRequestError(400, f"input[{idx}] token ID list must be non-empty.")
                    seq_items.append(
                        [
                            self._validate_embedding_token_id(tok, f"input[{idx}][{j}]", vocab_limit)
                            for j, tok in enumerate(seq)
                        ]
                    )
                inputs = seq_items
                is_token_ids = True
            else:
                raise _HttpRequestError(
                    400,
                    "'input' must be a non-empty string, list of strings, list of ints, or list of lists of ints.",
                )
        else:
            raise _HttpRequestError(
                400,
                "'input' must be a non-empty string, list of strings, list of ints, or list of lists of ints.",
            )

        raw_model = body.get("model")
        if raw_model is not None:
            if not isinstance(raw_model, str):
                raise _HttpRequestError(400, "'model' must be a string or null.")
            _validate_utf8_text(raw_model, "'model'")

        raw_dims = body.get("dimensions")
        if raw_dims is None:
            dimensions: int | None = None
        elif not _is_strict_int(raw_dims) or raw_dims < 1:
            raise _HttpRequestError(400, "'dimensions' must be a positive integer or null.")
        else:
            dimensions = int(raw_dims)
            emb_hidden = self._embedding_hidden_size(srv)
            if emb_hidden is not None and dimensions > emb_hidden:
                raise _HttpRequestError(
                    400,
                    f"'dimensions' ({dimensions}) exceeds model hidden_size ({emb_hidden}).",
                )

        raw_fmt = body.get("encoding_format", "float")
        if raw_fmt is None:
            encoding_format = "float"
        elif isinstance(raw_fmt, str) and raw_fmt in ("float", "base64"):
            encoding_format = raw_fmt
        else:
            raise _HttpRequestError(400, "'encoding_format' must be 'float' or 'base64'.")

        return inputs, is_token_ids, dimensions, encoding_format

    def _count_embedding_prompt_tokens(
        self,
        srv: "SleekServingServer",
        inputs: list[str] | list[list[int]],
        *,
        is_token_ids: bool,
    ) -> int:
        if is_token_ids:
            return sum(len(seq) for seq in inputs)
        emb_tok = getattr(srv._embedding_model, "tokenizer", None)
        tok = emb_tok if emb_tok is not None else srv.tokenizer
        if tok is None:
            return 0
        if not callable(getattr(tok, "encode", None)):
            if not callable(getattr(tok, "compile", None)):
                return 0
            tok = _compile_rust_tokenizer(tok)
        total = 0
        for text in inputs:
            assert isinstance(text, str)
            total += len(_tok_encode(tok, text))
        return total

    def _handle_embeddings(self, body: dict[str, Any]) -> None:
        srv = self.server.sleek_server
        if srv._embedding_model is None:
            self._send_error_json(
                501,
                "Embedding model is not configured on this server.",
                err_type="invalid_request_error",
                code="not_implemented",
            )
            return

        try:
            inputs, is_token_ids, dimensions, encoding_format = self._validate_embedding_request(srv, body)
        except _HttpRequestError as exc:
            self._send_error_json(exc.status, exc.message, err_type=exc.err_type, code=exc.code)
            return

        deadline = time.monotonic() + srv.config.request_timeout_s
        try:
            handle = srv.submit_embedding(
                inputs=inputs,
                is_token_ids=is_token_ids,
                dimensions=dimensions,
            )
        except RuntimeError as exc:
            self._send_error_json(503, str(exc), err_type="server_error", code="service_unavailable")
            return

        rem = deadline - time.monotonic()
        if rem <= 0.0 or not handle.done_event.wait(timeout=rem):
            srv.cancel_embedding(handle)
            self._send_error_json(504, "Embedding request timed out waiting for scheduler.", err_type="timeout_error")
            return

        if handle.cancelled:
            self._send_error_json(503, "Embedding request cancelled before execution.", err_type="server_error")
            return
        if handle.error is not None:
            err = handle.error
            if handle.shutting_down:
                self._send_error_json(503, str(err), err_type="server_error", code="service_unavailable")
            elif isinstance(err, ValueError):
                self._send_error_json(400, str(err))
            elif isinstance(err, (MemoryError, OutOfMemoryError)):
                self._send_error_json(503, str(err), err_type="server_error", code="out_of_memory")
            else:
                self._send_error_json(500, str(err), err_type="server_error")
            return

        try:
            arr = np.asarray(handle.embeddings, dtype=np.float32)
        except (TypeError, ValueError, RuntimeError) as exc:
            self._send_error_json(500, f"Embedding model returned invalid output: {exc}", err_type="server_error")
            return
        if arr.ndim != 2 or arr.shape[0] != len(inputs) or arr.shape[1] < 1:
            self._send_error_json(
                500,
                f"Embedding model returned shape {arr.shape}, expected ({len(inputs)}, D>=1).",
                err_type="server_error",
            )
            return
        if dimensions is not None and arr.shape[1] != dimensions:
            self._send_error_json(
                500,
                f"Embedding model returned dimension {arr.shape[1]}, expected {dimensions}.",
                err_type="server_error",
            )
            return
        if not np.all(np.isfinite(arr)):
            self._send_error_json(
                500,
                "Embedding model returned non-finite (NaN/Inf) embedding values.",
                err_type="server_error",
            )
            return

        if handle.prompt_tokens is not None:
            prompt_tokens = int(handle.prompt_tokens)
        else:
            try:
                prompt_tokens = self._count_embedding_prompt_tokens(srv, inputs, is_token_ids=is_token_ids)
            except (UnicodeEncodeError, ValueError, TypeError, OverflowError) as exc:
                self._send_error_json(400, f"Failed to count prompt tokens: {exc}")
                return

        data: list[dict[str, Any]] = []
        for idx in range(arr.shape[0]):
            vec = arr[idx]
            if encoding_format == "base64":
                encoded: Any = base64.b64encode(np.asarray(vec, dtype="<f4").tobytes()).decode("ascii")
            else:
                encoded = vec.tolist()
            data.append({"object": "embedding", "index": idx, "embedding": encoded})

        eff_model_id = srv.embedding_model_id or srv.config.model_id
        self._send_json(
            200,
            {
                "object": "list",
                "data": data,
                "model": eff_model_id,
                "usage": {"prompt_tokens": prompt_tokens, "total_tokens": prompt_tokens},
            },
        )
