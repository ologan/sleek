# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Zero-PyTorch, stdlib-only OpenAI-compatible HTTP/SSE serving server for ``ContinuousBatchEngine``.

Provides:
  - ``SimpleJsonTokenizer`` & ``load_serving_tokenizer``: pure-stdlib Hugging Face ``tokenizer.json``
    ByteLevel/Metaspace BPE fallback when the Rust ``tokenizers`` extra is not installed.
  - ``ServerConfig`` & ``SleekServingServer``: ``ThreadingHTTPServer`` frontend backed by a single
    dedicated background GPU scheduler thread that exclusively owns ``engine.add_request(...)``,
    ``engine.step()``, ``engine.stats()``, and optional ``engine.close()``.
  - OpenAI-compatible endpoints: ``GET /health``, ``GET /v1/models``, ``GET /metrics`` (Prometheus
    text or ``?format=json``), ``POST /v1/completions``, and ``POST /v1/chat/completions`` with
    UTF-8-safe incremental SSE streaming, exact stop-sequence holdback, client-disconnect
    cancellation, and optional constant-time Bearer API-key authentication.
  - ``create_server_from_pretrained``: one-call loader wiring ``CausalLM``, tokenizer, optional
    W4A16 quantisation (``bf16`` / ``nvfp4`` / ``nf4``), and optional ``--dual-die`` Green Context
    partitioning into a ready ``SleekServingServer``.
"""
from __future__ import annotations

import collections
import hmac
import json
import math
import os
import queue
import re
import socket
import sys
import threading
import time
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Protocol, runtime_checkable
from urllib.parse import parse_qs, urlsplit

from sleek import cuda as sleek_cuda

from ._serving import ContinuousBatchEngine
from .hf import Tokenizer, resolve_hf_model
from .transformer import CausalLM

__all__ = [
    "ServerConfig",
    "SimpleJsonTokenizer",
    "SleekServingServer",
    "TokenizerProtocol",
    "create_server_from_pretrained",
    "load_serving_tokenizer",
]


# ------------------------------------------------------------------------------ Tokenizer Protocol & Stdlib BPE


@runtime_checkable
class TokenizerProtocol(Protocol):
    """Minimal tokenizer protocol accepted by ``SleekServingServer``."""

    @property
    def vocab_size(self) -> int: ...

    def encode(self, text: str) -> list[int]: ...

    def decode(self, token_ids: Sequence[int], skip_special_tokens: bool = True) -> str: ...

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        add_generation_prompt: bool = True,
    ) -> str: ...


def _build_gpt2_byte_tables() -> tuple[dict[int, str], dict[str, int]]:
    """Standard GPT-2 / Hugging Face ByteLevel bijective byte <-> Unicode tables."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    b2u = {b: chr(c) for b, c in zip(bs, cs, strict=True)}
    u2b = {chr(c): b for b, c in zip(bs, cs, strict=True)}
    return b2u, u2b


_BYTE_TO_UNI, _UNI_TO_BYTE = _build_gpt2_byte_tables()

# Stdlib-compatible equivalent of GPT-2's ByteLevel pre-tokenization regex.
_GPT2_PRETOK_RE = re.compile(
    r"""'s|'t|'re|'ve|'m|'ll|'d| ?[^\W\d_]+| ?\d+| ?(?:[^\s\w]|_)+|\s+(?!\S)|\s+"""
)
_DIGIT_SPLIT_RE = re.compile(r"(\d)")


def _extract_special_str(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, str):
        return val
    if isinstance(val, dict) and isinstance(val.get("content"), str):
        return val["content"]
    return str(val)


def _flatten_pretokenizers(node: Any) -> list[dict[str, Any]]:
    if not isinstance(node, dict):
        return []
    if node.get("type") == "Sequence":
        out: list[dict[str, Any]] = []
        for sub in node.get("pretokenizers") or ():
            out.extend(_flatten_pretokenizers(sub))
        return out
    return [node]


def _flatten_decoders(node: Any) -> list[dict[str, Any]]:
    if not isinstance(node, dict):
        return []
    if node.get("type") == "Sequence":
        out: list[dict[str, Any]] = []
        for sub in node.get("decoders") or ():
            out.extend(_flatten_decoders(sub))
        return out
    return [node]


def _flatten_post_processors(node: Any) -> list[dict[str, Any]]:
    if not isinstance(node, dict):
        return []
    if node.get("type") == "Sequence":
        out: list[dict[str, Any]] = []
        for sub in node.get("processors") or ():
            out.extend(_flatten_post_processors(sub))
        return out
    return [node]


def _extract_post_processor_specials(
    post_processor: Any,
    vocab: dict[str, int],
    config: dict[str, Any],
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Extract prefix/suffix special token IDs from HF ``post_processor`` or ``tokenizer_config.json``."""
    prefix_ids: list[int] = []
    suffix_ids: list[int] = []
    found_template = False

    for proc in _flatten_post_processors(post_processor):
        if proc.get("type") != "TemplateProcessing":
            continue
        single = proc.get("single")
        if not isinstance(single, list):
            continue
        found_template = True
        special_map = proc.get("special_tokens") or {}
        seen_seq = False
        for item in single:
            if not isinstance(item, dict):
                continue
            if "Sequence" in item:
                seen_seq = True
                continue
            spec = item.get("SpecialToken")
            if not isinstance(spec, dict):
                continue
            key = spec.get("id")
            if not isinstance(key, str):
                continue
            resolved: list[int] = []
            entry = special_map.get(key) if isinstance(special_map, dict) else None
            if isinstance(entry, dict) and isinstance(entry.get("ids"), list):
                resolved = [int(x) for x in entry["ids"] if isinstance(x, int) and not isinstance(x, bool)]
            elif key in vocab:
                resolved = [int(vocab[key])]
            if resolved:
                if not seen_seq:
                    prefix_ids.extend(resolved)
                else:
                    suffix_ids.extend(resolved)

    if not found_template and isinstance(config, dict):
        if config.get("add_bos_token") is True:
            bos = _extract_special_str(config.get("bos_token"))
            if bos and bos in vocab:
                prefix_ids.append(int(vocab[bos]))
        if config.get("add_eos_token") is True:
            eos = _extract_special_str(config.get("eos_token"))
            if eos and eos in vocab:
                suffix_ids.append(int(vocab[eos]))

    return tuple(prefix_ids), tuple(suffix_ids)


def _normalize_chat_template_value(raw_ct: Any) -> str | None:
    if isinstance(raw_ct, str):
        return raw_ct
    if isinstance(raw_ct, list):
        fallback: str | None = None
        for entry in raw_ct:
            if isinstance(entry, dict) and isinstance(entry.get("template"), str):
                if entry.get("name") == "default":
                    return entry["template"]
                if fallback is None:
                    fallback = entry["template"]
        return fallback
    return None


class SimpleJsonTokenizer:
    """Pure-stdlib Hugging Face ``tokenizer.json`` fallback (ByteLevel / Metaspace BPE & Unigram).

    Used automatically when the optional Rust ``tokenizers`` package is not installed, or directly in
    zero-dependency deployments and unit tests.
    """

    def __init__(
        self,
        vocab: dict[str, int],
        merges: Sequence[str | Sequence[str]] = (),
        *,
        added_tokens: Sequence[dict[str, Any]] = (),
        byte_level: bool = True,
        add_prefix_space: bool = False,
        use_regex: bool = True,
        individual_digits: bool = False,
        metaspace_char: str | None = None,
        unk_token: str | None = None,
        prefix_special_ids: Sequence[int] = (),
        suffix_special_ids: Sequence[int] = (),
        config: dict[str, Any] | None = None,
        model_dir: Path | None = None,
    ) -> None:
        if not isinstance(vocab, dict) or not vocab:
            raise ValueError("SimpleJsonTokenizer requires a non-empty 'vocab' mapping.")
        self._vocab: dict[str, int] = {str(k): int(v) for k, v in vocab.items()}
        self._id_to_token: dict[int, str] = {v: k for k, v in self._vocab.items()}
        self._special_ids: set[int] = set()
        self._added_map: dict[str, int] = {}

        for entry in added_tokens:
            if not isinstance(entry, dict):
                continue
            content = entry.get("content")
            tid = entry.get("id")
            if not isinstance(content, str) or not content or tid is None:
                continue
            tid_i = int(tid)
            self._added_map[content] = tid_i
            self._vocab.setdefault(content, tid_i)
            self._id_to_token[tid_i] = content
            if entry.get("special", False):
                self._special_ids.add(tid_i)

        if self._added_map:
            ordered = sorted(self._added_map.keys(), key=len, reverse=True)
            self._added_re: re.Pattern[str] | None = re.compile("(" + "|".join(re.escape(s) for s in ordered) + ")")
        else:
            self._added_re = None

        self._bpe_ranks: dict[tuple[str, str], int] = {}
        for rank, item in enumerate(merges):
            if isinstance(item, str):
                parts = item.split(" ", 1)
                if len(parts) == 2:
                    self._bpe_ranks[(parts[0], parts[1])] = rank
            elif isinstance(item, (list, tuple)) and len(item) == 2:
                self._bpe_ranks[(str(item[0]), str(item[1]))] = rank

        self._max_vocab_len: int = max((len(k) for k in self._vocab), default=1)
        self._byte_level = bool(byte_level)
        self._add_prefix_space = bool(add_prefix_space)
        self._use_regex = bool(use_regex)
        self._individual_digits = bool(individual_digits)
        self._metaspace_char = metaspace_char

        self.config: dict[str, Any] = dict(config or {})
        self.model_dir = model_dir
        self.chat_template: str | None = _normalize_chat_template_value(self.config.get("chat_template"))
        self.bos_token: str = _extract_special_str(self.config.get("bos_token"))
        self.eos_token: str = _extract_special_str(self.config.get("eos_token"))
        self.pad_token: str = _extract_special_str(self.config.get("pad_token"))

        if prefix_special_ids or suffix_special_ids:
            self._prefix_special_ids: tuple[int, ...] = tuple(int(x) for x in prefix_special_ids)
            self._suffix_special_ids: tuple[int, ...] = tuple(int(x) for x in suffix_special_ids)
        else:
            self._prefix_special_ids, self._suffix_special_ids = _extract_post_processor_specials(
                None, self._vocab, self.config
            )

        unk_str = unk_token if unk_token is not None else _extract_special_str(self.config.get("unk_token"))
        self._unk_id: int = self._vocab.get(unk_str, 0) if unk_str else 0

        self._bpe_cache: dict[str, tuple[str, ...]] = {}
        self._cache_lock = threading.Lock()
        self._vocab_size = max(
            len(self._vocab),
            (max(self._id_to_token.keys()) + 1) if self._id_to_token else 0,
        )

    @classmethod
    def from_file(
        cls,
        tokenizer_json: str | os.PathLike[str],
        *,
        config_json: str | os.PathLike[str] | None = None,
    ) -> "SimpleJsonTokenizer":
        tok_path = Path(tokenizer_json)
        data = json.loads(tok_path.read_text(encoding="utf-8"))
        cfg: dict[str, Any] = {}
        cfg_path = Path(config_json) if config_json is not None else (tok_path.parent / "tokenizer_config.json")
        if cfg_path.is_file():
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

        model_sec = data.get("model") or {}
        raw_vocab = model_sec.get("vocab")
        if isinstance(raw_vocab, list):
            # Unigram-style [[piece, score], ...] fallback
            vocab = {str(item[0]): idx for idx, item in enumerate(raw_vocab) if isinstance(item, list) and item}
        elif isinstance(raw_vocab, dict):
            vocab = dict(raw_vocab)
        else:
            vocab = {}
        if not vocab:
            raise ValueError(f"SimpleJsonTokenizer.from_file: empty or missing model.vocab in {tok_path}")
        merges = model_sec.get("merges") or ()
        added_tokens = data.get("added_tokens") or ()

        pretoks = _flatten_pretokenizers(data.get("pre_tokenizer"))
        decs = _flatten_decoders(data.get("decoder"))

        byte_level = False
        add_prefix_space = False
        use_regex = True
        individual_digits = False
        metaspace_char: str | None = None

        for pt in pretoks:
            ptype = pt.get("type")
            if ptype == "ByteLevel":
                byte_level = True
                add_prefix_space = bool(pt.get("add_prefix_space", False))
                use_regex = bool(pt.get("use_regex", True))
            elif ptype == "Digits":
                individual_digits = bool(pt.get("individual_digits", False))
            elif ptype == "Metaspace":
                metaspace_char = str(pt.get("replacement", "▁"))
                if "prepend_scheme" in pt and pt["prepend_scheme"] is not None:
                    add_prefix_space = str(pt["prepend_scheme"]) != "never"
                elif "add_prefix_space" in pt:
                    add_prefix_space = bool(pt["add_prefix_space"])
                else:
                    add_prefix_space = True

        for dec in decs:
            dtype = dec.get("type")
            if dtype == "ByteLevel":
                byte_level = True
            elif dtype == "Metaspace" and metaspace_char is None:
                metaspace_char = str(dec.get("replacement", "▁"))
                if "prepend_scheme" in dec and dec["prepend_scheme"] is not None:
                    add_prefix_space = str(dec["prepend_scheme"]) != "never"
                elif "add_prefix_space" in dec:
                    add_prefix_space = bool(dec["add_prefix_space"])

        combined_vocab: dict[str, int] = {str(k): int(v) for k, v in vocab.items()}
        for entry in added_tokens:
            if isinstance(entry, dict) and isinstance(entry.get("content"), str) and entry.get("id") is not None:
                combined_vocab.setdefault(entry["content"], int(entry["id"]))
        prefix_special_ids, suffix_special_ids = _extract_post_processor_specials(
            data.get("post_processor"),
            combined_vocab,
            cfg,
        )

        return cls(
            vocab=vocab,
            merges=merges,
            added_tokens=added_tokens,
            byte_level=byte_level,
            add_prefix_space=add_prefix_space,
            use_regex=use_regex,
            individual_digits=individual_digits,
            metaspace_char=metaspace_char,
            unk_token=model_sec.get("unk_token"),
            prefix_special_ids=prefix_special_ids,
            suffix_special_ids=suffix_special_ids,
            config=cfg,
            model_dir=tok_path.parent,
        )

    @classmethod
    def from_pretrained(
        cls,
        repo_or_dir: str | os.PathLike[str],
        *,
        revision: str | None = None,
        local_files_only: bool = False,
        cache_dir: str | os.PathLike[str] | None = None,
    ) -> "SimpleJsonTokenizer":
        root = resolve_hf_model(
            repo_or_dir, revision=revision, local_files_only=local_files_only, cache_dir=cache_dir
        )
        tok_file = root if root.is_file() else (root / "tokenizer.json")
        if not tok_file.is_file():
            raise FileNotFoundError(f"tokenizer.json not found in {tok_file.parent}")
        return cls.from_file(tok_file)

    @property
    def vocab_size(self) -> int:
        return self._vocab_size

    def _bpe(self, piece: str) -> tuple[str, ...]:
        if not piece:
            return ()
        with self._cache_lock:
            cached = self._bpe_cache.get(piece)
        if cached is not None:
            return cached

        if not self._bpe_ranks:
            # Merge-less (e.g. Unigram) vocabulary: greedy longest-piece match against vocab.
            vocab = self._vocab
            if piece in vocab or len(piece) == 1:
                res: tuple[str, ...] = (piece,)
            else:
                out: list[str] = []
                i = 0
                n = len(piece)
                max_len = self._max_vocab_len
                while i < n:
                    end = min(n, i + max_len)
                    matched: str | None = None
                    while end > i:
                        cand = piece[i:end]
                        if cand in vocab:
                            matched = cand
                            break
                        end -= 1
                    if matched is not None:
                        out.append(matched)
                        i = end
                    else:
                        out.append(piece[i])
                        i += 1
                res = tuple(out)
        else:
            word = list(piece)
            if len(word) == 1:
                res = tuple(word)
            else:
                ranks = self._bpe_ranks
                while len(word) > 1:
                    best_rank: int | None = None
                    best_pair: tuple[str, str] | None = None
                    for i in range(len(word) - 1):
                        pair = (word[i], word[i + 1])
                        r = ranks.get(pair)
                        if r is not None and (best_rank is None or r < best_rank):
                            best_rank = r
                            best_pair = pair
                    if best_pair is None:
                        break
                    a, b = best_pair
                    merged: list[str] = []
                    i = 0
                    n = len(word)
                    while i < n:
                        if i < n - 1 and word[i] == a and word[i + 1] == b:
                            merged.append(a + b)
                            i += 2
                        else:
                            merged.append(word[i])
                            i += 1
                    word = merged
                res = tuple(word)

        with self._cache_lock:
            if len(self._bpe_cache) >= 16384:
                self._bpe_cache.clear()
            self._bpe_cache[piece] = res
        return res

    def _encode_segment(self, text: str, *, is_start: bool = True) -> list[int]:
        if not text:
            return []
        pieces: list[str] = [text]
        if self._individual_digits:
            split_digits: list[str] = []
            for p in pieces:
                for sub in _DIGIT_SPLIT_RE.split(p):
                    if sub:
                        split_digits.append(sub)
            pieces = split_digits

        ids: list[int] = []
        if self._byte_level:
            sub_pieces: list[str] = []
            for idx, p in enumerate(pieces):
                if self._add_prefix_space and is_start and idx == 0 and not p.startswith(" "):
                    p = " " + p
                if self._use_regex:
                    found = _GPT2_PRETOK_RE.findall(p)
                    sub_pieces.extend(found if found else [p])
                else:
                    sub_pieces.append(p)
            for sp in sub_pieces:
                mapped = "".join(_BYTE_TO_UNI[b] for b in sp.encode("utf-8"))
                for tok in self._bpe(mapped):
                    tid = self._vocab.get(tok)
                    if tid is not None:
                        ids.append(tid)
                    else:
                        for ch in tok:
                            ids.append(self._vocab.get(ch, self._unk_id))
            return ids

        if self._metaspace_char:
            ms = self._metaspace_char
            for idx, p in enumerate(pieces):
                norm = p.replace(" ", ms)
                if self._add_prefix_space and is_start and idx == 0 and not norm.startswith(ms):
                    norm = ms + norm
                for tok in self._bpe(norm):
                    ids.append(self._vocab.get(tok, self._unk_id))
            return ids

        for p in pieces:
            for tok in self._bpe(p):
                ids.append(self._vocab.get(tok, self._unk_id))
        return ids

    def encode(self, text: str, *, add_special_tokens: bool = True) -> list[int]:
        if not text:
            return []
        if self._added_re is None:
            ids = self._encode_segment(text, is_start=True)
        else:
            ids = []
            at_start = True
            for chunk in self._added_re.split(text):
                if not chunk:
                    continue
                added_id = self._added_map.get(chunk)
                if added_id is not None:
                    ids.append(added_id)
                else:
                    ids.extend(self._encode_segment(chunk, is_start=at_start))
                at_start = False

        if add_special_tokens:
            if self._prefix_special_ids:
                pref = list(self._prefix_special_ids)
                if ids[: len(pref)] != pref:
                    ids = pref + ids
            if self._suffix_special_ids:
                suff = list(self._suffix_special_ids)
                if ids[-len(suff) :] != suff:
                    ids = ids + suff
        return ids

    def decode(self, token_ids: Sequence[int], *, skip_special_tokens: bool = True) -> str:
        toks: list[str] = []
        for raw_id in token_ids:
            tid = int(raw_id)
            if skip_special_tokens and tid in self._special_ids:
                continue
            piece = self._id_to_token.get(tid)
            if piece is not None:
                toks.append(piece)

        if not toks:
            return ""

        if self._byte_level:
            out_parts: list[str] = []
            buf = bytearray()
            for piece in toks:
                if piece in self._added_map:
                    if buf:
                        out_parts.append(buf.decode("utf-8", errors="replace"))
                        buf.clear()
                    out_parts.append(piece)
                    continue
                for ch in piece:
                    b = _UNI_TO_BYTE.get(ch)
                    if b is not None:
                        buf.append(b)
                    else:
                        if buf:
                            out_parts.append(buf.decode("utf-8", errors="replace"))
                            buf.clear()
                        out_parts.append(ch)
            if buf:
                out_parts.append(buf.decode("utf-8", errors="replace"))
            return "".join(out_parts)

        joined = "".join(toks)
        if self._metaspace_char:
            joined = joined.replace(self._metaspace_char, " ")
            if self._add_prefix_space and joined.startswith(" "):
                joined = joined[1:]
        return joined

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        *,
        add_generation_prompt: bool = True,
        tokenize: bool = False,
    ) -> str | list[int]:
        rendered: str | None = None
        ct = self.chat_template if isinstance(self.chat_template, str) else None
        if ct:
            try:
                from jinja2.sandbox import ImmutableSandboxedEnvironment  # type: ignore[import-not-found]

                env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)

                def _raise_exception(msg: str) -> None:
                    raise ValueError(msg)

                env.globals["raise_exception"] = _raise_exception
                tmpl = env.from_string(ct)
                rendered = tmpl.render(
                    messages=messages,
                    bos_token=self.bos_token,
                    eos_token=self.eos_token,
                    pad_token=self.pad_token,
                    add_generation_prompt=add_generation_prompt,
                )
            except Exception:
                rendered = None

        if rendered is None:
            if ct and "<|start_header_id|>" in ct:
                parts: list[str] = [self.bos_token] if self.bos_token else []
                for m in messages:
                    parts.append(f"<|start_header_id|>{m['role']}<|end_header_id|>\n\n{m['content']}<|eot_id|>")
                if add_generation_prompt:
                    parts.append("<|start_header_id|>assistant<|end_header_id|>\n\n")
                rendered = "".join(parts)
            else:
                parts = []
                for m in messages:
                    parts.append(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n")
                if add_generation_prompt:
                    parts.append("<|im_start|>assistant\n")
                rendered = "".join(parts)

        if tokenize:
            return self.encode(rendered, add_special_tokens=False)
        return rendered


def load_serving_tokenizer(
    repo_or_dir: str | os.PathLike[str],
    *,
    revision: str | None = None,
    local_files_only: bool = False,
    cache_dir: str | os.PathLike[str] | None = None,
) -> Tokenizer | SimpleJsonTokenizer:
    """Load Rust ``Tokenizer`` when installed, falling back transparently to stdlib ``SimpleJsonTokenizer``."""
    try:
        return Tokenizer.from_pretrained(
            repo_or_dir,
            revision=revision,
            local_files_only=local_files_only,
            cache_dir=cache_dir,
        )
    except ImportError:
        return SimpleJsonTokenizer.from_pretrained(
            repo_or_dir,
            revision=revision,
            local_files_only=local_files_only,
            cache_dir=cache_dir,
        )


def _tok_encode(tokenizer: Any, text: str) -> list[int]:
    return [int(x) for x in tokenizer.encode(text)]


def _tok_decode(tokenizer: Any, token_ids: Sequence[int], *, skip_special_tokens: bool = True) -> str:
    try:
        return str(tokenizer.decode(list(token_ids), skip_special_tokens=skip_special_tokens))
    except TypeError:
        return str(tokenizer.decode(list(token_ids)))


def _tok_apply_chat_template(tokenizer: Any, messages: list[dict[str, str]]) -> str:
    fn = getattr(tokenizer, "apply_chat_template", None)
    if callable(fn):
        res = fn(messages, add_generation_prompt=True)
        if isinstance(res, str):
            return res
    parts = [f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages]
    parts.append("<|im_start|>assistant\n")
    return "".join(parts)


# ------------------------------------------------------------------------------ Incremental UTF-8 + Stop-Seq Decoder


class _IncrementalTextDecoder:
    """UTF-8-safe incremental token decoder with exact stop-sequence holdback.

    Guarantees:
      1. Partial multi-byte UTF-8 sequences (trailing ``\\ufffd``) are held back until subsequent
         tokens complete the code point (or until final flush at EOS / max_tokens).
      2. Suffixes matching any proper prefix of any stop sequence are held back so stop strings are
         NEVER emitted into streamed SSE chunks.
    """

    def __init__(self, tokenizer: Any, stop_sequences: Sequence[str] = ()) -> None:
        self._tokenizer = tokenizer
        self._stops: tuple[str, ...] = tuple(dict.fromkeys(s for s in stop_sequences if s))
        self.token_ids: list[int] = []
        self.emitted_len: int = 0
        self.stopped_by_sequence: bool = False

    def _find_earliest_stop(self, text: str) -> int | None:
        earliest: int | None = None
        for s in self._stops:
            idx = text.find(s)
            if idx != -1 and (earliest is None or idx < earliest):
                earliest = idx
        return earliest

    def push(self, token_id: int) -> tuple[str, bool]:
        """Consume one generated token ID; return ``(safe_delta_text, matched_stop_sequence)``."""
        self.token_ids.append(int(token_id))
        full = _tok_decode(self._tokenizer, self.token_ids, skip_special_tokens=True)

        hit_idx = self._find_earliest_stop(full)
        if hit_idx is not None:
            self.stopped_by_sequence = True
            safe_end = max(self.emitted_len, hit_idx)
            delta = full[self.emitted_len : safe_end] if hit_idx > self.emitted_len else ""
            self.emitted_len = safe_end
            return delta, True

        limit = len(full)
        while limit > self.emitted_len and full[limit - 1] == "\ufffd":
            limit -= 1

        holdback = 0
        if self._stops and limit > 0:
            view = full[:limit]
            for s in self._stops:
                max_k = min(len(s) - 1, limit)
                for k in range(max_k, holdback, -1):
                    if view.endswith(s[:k]):
                        holdback = k
                        break

        safe_end = max(self.emitted_len, limit - holdback)
        if safe_end > self.emitted_len:
            delta = full[self.emitted_len : safe_end]
            self.emitted_len = safe_end
            return delta, False
        return "", False

    def flush(self) -> str:
        """Flush any remaining held-back text once generation finishes without a stop-sequence hit."""
        if self.stopped_by_sequence or not self.token_ids:
            return ""
        full = _tok_decode(self._tokenizer, self.token_ids, skip_special_tokens=True)
        hit_idx = self._find_earliest_stop(full)
        if hit_idx is not None:
            self.stopped_by_sequence = True
            end = hit_idx
        else:
            end = len(full)
        if end > self.emitted_len:
            delta = full[self.emitted_len : end]
            self.emitted_len = end
            return delta
        return ""


# ------------------------------------------------------------------------------ Server Config & Internal Messages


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

    _KNOWN_ROUTES = frozenset({"/health", "/metrics", "/v1/models", "/v1/completions", "/v1/chat/completions"})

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
        if path in ("/v1/completions", "/v1/chat/completions"):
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
        if path not in ("/v1/completions", "/v1/chat/completions"):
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
        else:
            self._handle_chat_completions(body)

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
            elif isinstance(err, MemoryError):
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
                        status = 503 if isinstance(ev.error, MemoryError) else 500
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


# ------------------------------------------------------------------------------ SleekServingServer


class SleekServingServer:
    """OpenAI-compatible stdlib HTTP/SSE serving server with a single dedicated GPU scheduler thread.

    All calls into ``engine`` (``add_request``, ``step``, ``stats``, cancellation, and optional
    ``close``) execute exclusively on the single background scheduler thread, eliminating cross-thread
    CUDA / engine races while ``ThreadingHTTPServer`` handles concurrent HTTP/SSE connections.
    """

    def __init__(
        self,
        engine: Any,
        tokenizer: Any,
        config: ServerConfig | None = None,
        *,
        close_engine: bool | None = None,
        model_id: str | None = None,
    ) -> None:
        cfg = config if config is not None else ServerConfig()
        if close_engine is not None or model_id is not None:
            cfg = replace(
                cfg,
                model_id=cfg.model_id if model_id is None else str(model_id),
                close_engine=cfg.close_engine if close_engine is None else bool(close_engine),
            )
        self.config: ServerConfig = cfg
        self._engine = engine
        self.tokenizer = tokenizer

        ws = getattr(engine, "ws", None)
        self.engine_max_seq: int | None = int(ws.max_seq) if ws is not None and hasattr(ws, "max_seq") else None
        raw_eos = getattr(engine, "_eos_ids", None)
        if raw_eos is None:
            e_cfg = getattr(engine, "cfg", None)
            raw_eos = getattr(e_cfg, "eos_token_ids", ()) if e_cfg is not None else ()
        self._eos_ids: frozenset[int] = frozenset(int(x) for x in (raw_eos or ()))

        self._created_ts: int = int(time.time())
        self._started_mono: float = time.monotonic()

        self._sched_lock = threading.Lock()
        self._sched_cond = threading.Condition(self._sched_lock)
        self._pending_submissions: collections.deque[_PendingSubmission] = collections.deque()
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
            close_fn = getattr(self._engine, "close", None)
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

    def cancel_request(self, handle: _PendingSubmission, *, reason: str = "cancelled") -> None:
        if reason == "stop":
            handle.completed_by_stop = True
        handle.cancel_event.set()
        with self._sched_cond:
            self._sched_cond.notify()

    def _get_engine_stats(self, *, refresh: bool = True) -> dict[str, Any]:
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
            pending_subs = len(self._pending_submissions)
        with self._metrics_lock:
            req_total = self._requests_total
            req_active = self._requests_active
            ttft_sum = self._ttft_seconds_sum
            tpot_sum = self._tpot_seconds_sum
            ttft_cnt = self._ttft_count
            tpot_cnt = self._tpot_count

        return {
            "model": self.config.model_id,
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
        return {
            "object": "list",
            "data": [
                {
                    "id": self.config.model_id,
                    "object": "model",
                    "created": self._created_ts,
                    "owned_by": "sleek",
                }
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

    def _scheduler_loop(self) -> None:
        pending_batch: collections.deque[_PendingSubmission] = collections.deque()
        stats_waiters: list[_StatsRequest] = []
        try:
            self._publish_stats_snapshot([])
            self._ready_event.set()

            while True:
                # 1. Drain pending submissions and stats waiters
                had_new_subs = False
                with self._sched_cond:
                    while self._pending_submissions:
                        pending_batch.append(self._pending_submissions.popleft())
                        had_new_subs = True
                    while self._stats_requests:
                        stats_waiters.append(self._stats_requests.popleft())
                    stopping = self._stopping

                # 2. Admit newly submitted requests into engine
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

                # 3. Process cancelled handles before running a GPU step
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
                    for rid, h in list(self._active_handles.items()):
                        self._cancel_engine_request(rid)
                        h.out_queue.put(_TokenEvent(kind="error", error=RuntimeError("Server shutting down.")))
                    self._active_handles.clear()
                    self._publish_stats_snapshot(stats_waiters)
                    stats_waiters = []
                    break

                # 5. Execute one continuous-batching GPU step if work exists
                if self._active_handles or self._engine_has_pending():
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

                # 6. Idle: fulfill any stats waiters, then block until woken by submission/cancel/stats/stop
                if stats_waiters or cancelled_rids or had_new_subs:
                    self._publish_stats_snapshot(stats_waiters)
                    stats_waiters = []

                with self._sched_cond:
                    if (
                        not self._stopping
                        and not self._pending_submissions
                        and not self._stats_requests
                        and not self._active_handles
                    ):
                        self._sched_cond.wait(timeout=0.5)
        except Exception as exc:
            self._scheduler_error = exc
        finally:
            stop_err = RuntimeError("server scheduler stopped")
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

            with self._metrics_lock:
                self._requests_active = 0
                cached_snap = dict(self._cached_engine_stats)

            with self._sched_cond:
                self._stopping = True
                while self._pending_submissions:
                    sub = self._pending_submissions.popleft()
                    sub.out_queue.put(_TokenEvent(kind="error", error=stop_err))
                while self._stats_requests:
                    stats_waiters.append(self._stats_requests.popleft())
                self._sched_cond.notify_all()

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

    resolved = resolve_hf_model(model_or_dir, local_files_only=local_files_only)
    tokenizer = load_serving_tokenizer(resolved, local_files_only=True)
    model = CausalLM.from_pretrained(resolved, device="cuda", local_files_only=True)

    gc_pf: Any = None
    gc_dc: Any = None
    dual_die_mode = "disabled"
    dual_die_notice: str | None = None
    if dual_die:
        gc_pf, gc_dc, dual_die_mode, dual_die_notice = _configure_dual_die_contexts()

    engine = ContinuousBatchEngine(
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
