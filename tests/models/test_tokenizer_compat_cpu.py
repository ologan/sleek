# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""CPU-only compatibility tests for Rust ``tokenizers`` 0.x and 1.0+ across ``sleek.models``.

Strictly torch-free (``SLEEK_DSL_BLOCK=torch``) and zero-GPU:
  1. Dual ``tokenizers`` 0.x (``Tokenizer.encode(a, pair=b)``) and 1.0+
     (``Tokenizer.compile() -> CompiledTokenizer.encode((a, b))``) mocks.
  2. ``sleek.models.hf.Tokenizer`` (``.raw``, ``.spec``, ``encode``, ``encode_pair``, ``decode``,
     ``vocab_size``, ``token_to_id``, ``id_to_token``, ``apply_chat_template``).
  3. ``sleek.models.load_tokenizer`` and ``sleek.models.serve.tokenizer``
     (``_RustTokenizerAdapter``, ``load_serving_tokenizer``, ``_tok_encode``,
     ``_tok_encode_pair``, ``_tok_decode``, ``_IncrementalTextDecoder``, ``SimpleJsonTokenizer``).
  4. Zero top-level ``tokenizers`` / ``torch`` imports and stdlib-only ``import sleek``.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import sleek.models as sleek_models
from sleek.models.embedding import _tokenizer_encode
from sleek.models.hf import (
    Tokenizer,
    _compile_rust_tokenizer,
    _is_v1_compiled_tokenizer,
    _rust_encode_pair,
)
from sleek.models.reranker import _encode_no_special
from sleek.models.serve.tokenizer import (
    SimpleJsonTokenizer,
    _IncrementalTextDecoder,
    _RustTokenizerAdapter,
    _tok_decode,
    _tok_encode,
    _tok_encode_pair,
    load_serving_tokenizer,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# Deterministic Mock Rust tokenizers (0.x & 1.0+ shapes)
# ---------------------------------------------------------------------------

_MOCK_VOCAB: dict[str, int] = {
    "[PAD]": 0,
    "[UNK]": 1,
    "[CLS]": 101,
    "[SEP]": 102,
    "hello": 10,
    "world": 11,
    "sleek": 12,
    "blackwell": 13,
    "<|im_start|>": 20,
    "<|im_end|>": 21,
}
_MOCK_ID_TO_TOK: dict[int, str] = {v: k for k, v in _MOCK_VOCAB.items()}
_MOCK_SPECIAL_IDS: frozenset[int] = frozenset({0, 101, 102, 20, 21})


@dataclass
class _MockEncoding:
    ids: list[int]


def _encode_words(text: str) -> list[int]:
    if not isinstance(text, str):
        raise TypeError("TextInputSequence must be str")
    out: list[int] = []
    for tok in text.split():
        out.append(_MOCK_VOCAB.get(tok, _MOCK_VOCAB.get(tok.lower(), 1)))
    return out


def _decode_ids(ids: Any, *, skip_special_tokens: bool = True) -> str:
    parts: list[str] = []
    for raw in ids:
        tid = int(raw)
        if skip_special_tokens and tid in _MOCK_SPECIAL_IDS:
            continue
        tok = _MOCK_ID_TO_TOK.get(tid)
        if tok is not None:
            parts.append(tok)
    return " ".join(parts)


class _MockRustTokenizerV0:
    """Faithful mock of ``tokenizers==0.22.x`` ``tokenizers.Tokenizer`` (module ``tokenizers``)."""

    __module__ = "tokenizers"

    def __init__(self, source: str = "<mock>") -> None:
        self.source = source
        self.pair_calls: list[tuple[str, str, bool]] = []

    @classmethod
    def from_file(cls, path: str) -> "_MockRustTokenizerV0":
        return cls(source=str(path))

    def get_vocab_size(self) -> int:
        return max(_MOCK_ID_TO_TOK) + 1

    def token_to_id(self, token: str) -> int | None:
        if not isinstance(token, str):
            raise TypeError("argument 'token': expected str")
        return _MOCK_VOCAB.get(token)

    def id_to_token(self, token_id: int) -> str | None:
        if token_id < 0 or token_id > 0xFFFFFFFF:
            raise OverflowError("can't convert int to u32")
        return _MOCK_ID_TO_TOK.get(int(token_id))

    def encode(
        self,
        sequence: Any,
        pair: Any = None,
        is_pretokenized: bool = False,
        add_special_tokens: bool = True,
    ) -> _MockEncoding:
        del is_pretokenized
        if not isinstance(sequence, str):
            raise TypeError("TextInputSequence must be str")
        ids_a = _encode_words(sequence)
        if pair is None:
            return _MockEncoding(([101] + ids_a + [102]) if add_special_tokens else ids_a)
        if not isinstance(pair, str):
            raise TypeError("TextInputSequence must be str")
        self.pair_calls.append((sequence, pair, bool(add_special_tokens)))
        ids_b = _encode_words(pair)
        if add_special_tokens:
            return _MockEncoding([101] + ids_a + [102] + ids_b + [102])
        return _MockEncoding(ids_a + ids_b)

    def decode(self, ids: Any, skip_special_tokens: bool = True) -> str:
        return _decode_ids(ids, skip_special_tokens=skip_special_tokens)


class CompiledTokenizer:
    """Faithful mock of ``tokenizers>=1.0`` ``tokenizers.CompiledTokenizer`` (note exact class name)."""

    def __init__(self, source: str = "<mock>") -> None:
        self.source = source
        self.tuple_pair_calls: list[tuple[str, str, bool]] = []

    def get_vocab_size(self) -> int:
        return max(_MOCK_ID_TO_TOK) + 1

    def token_to_id(self, token: str) -> int | None:
        if not isinstance(token, str):
            raise TypeError("argument 'token': expected str")
        return _MOCK_VOCAB.get(token)

    def id_to_token(self, token_id: int) -> str | None:
        if token_id < 0 or token_id > 0xFFFFFFFF:
            raise OverflowError("can't convert int to u32")
        return _MOCK_ID_TO_TOK.get(int(token_id))

    def encode(self, input: Any, *, add_special_tokens: bool = True) -> _MockEncoding:  # noqa: A002
        if isinstance(input, tuple) and len(input) == 2:
            a, b = input
            if not isinstance(a, str) or not isinstance(b, str):
                raise TypeError("pair items must be str")
            self.tuple_pair_calls.append((a, b, bool(add_special_tokens)))
            ids_a = _encode_words(a)
            ids_b = _encode_words(b)
            if add_special_tokens:
                return _MockEncoding([101] + ids_a + [102] + ids_b + [102])
            return _MockEncoding(ids_a + ids_b)
        if not isinstance(input, str):
            raise TypeError("input must be str or tuple[str, str]")
        ids_a = _encode_words(input)
        return _MockEncoding(([101] + ids_a + [102]) if add_special_tokens else ids_a)

    def decode(self, ids: Any, skip_special_tokens: bool = True) -> str:
        return _decode_ids(ids, skip_special_tokens=skip_special_tokens)


class _MockRustTokenizerV1Spec:
    """Faithful mock of ``tokenizers>=1.0`` uncompiled ``tokenizers.Tokenizer`` (editable spec only)."""

    def __init__(self, source: str = "<mock>") -> None:
        self.source = source
        self.compile_calls: int = 0

    @classmethod
    def from_file(cls, path: str) -> "_MockRustTokenizerV1Spec":
        return cls(source=str(path))

    def compile(self) -> CompiledTokenizer:
        self.compile_calls += 1
        return CompiledTokenizer(source=self.source)


def _write_minimal_hf_dir(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    tok_json = {
        "version": "1.0",
        "added_tokens": [
            {"id": 0, "content": "[PAD]", "special": True},
            {"id": 101, "content": "[CLS]", "special": True},
            {"id": 102, "content": "[SEP]", "special": True},
            {"id": 20, "content": "<|im_start|>", "special": True},
            {"id": 21, "content": "<|im_end|>", "special": True},
        ],
        "model": {
            "type": "WordPiece",
            "unk_token": "[UNK]",
            "vocab": {
                "[PAD]": 0,
                "[UNK]": 1,
                "[CLS]": 101,
                "[SEP]": 102,
                "hello": 10,
                "world": 11,
                "sleek": 12,
                "blackwell": 13,
            },
        },
        "post_processor": {
            "type": "BertProcessing",
            "cls": ["[CLS]", 101],
            "sep": ["[SEP]", 102],
        },
    }
    (root / "tokenizer.json").write_text(json.dumps(tok_json), encoding="utf-8")
    (root / "tokenizer_config.json").write_text(
        json.dumps({"bos_token": "[CLS]", "eos_token": "[SEP]", "pad_token": "[PAD]"}),
        encoding="utf-8",
    )
    return root


# ---------------------------------------------------------------------------
# 1. Shared Rust 0.x / 1.0+ Helper Tests
# ---------------------------------------------------------------------------


def test_rust_helpers_v0_v1_and_error_handling() -> None:
    v0 = _MockRustTokenizerV0()
    c0 = _compile_rust_tokenizer(v0)
    assert c0 is v0
    assert _is_v1_compiled_tokenizer(v0, c0) is False
    assert _rust_encode_pair(c0, "hello", "world", add_special_tokens=True, tuple_pair=False).ids == [
        101, 10, 102, 11, 102
    ]
    assert v0.pair_calls == [("hello", "world", True)]

    # Uncompiled v1 spec compiles once and reports v1 compiled API
    v1_spec = _MockRustTokenizerV1Spec()
    c1 = _compile_rust_tokenizer(v1_spec)
    assert isinstance(c1, CompiledTokenizer)
    assert v1_spec.compile_calls == 1
    assert _is_v1_compiled_tokenizer(v1_spec, c1) is True
    assert _rust_encode_pair(c1, "hello", "world", add_special_tokens=True, tuple_pair=True).ids == [
        101, 10, 102, 11, 102
    ]
    assert c1.tuple_pair_calls == [("hello", "world", True)]

    # Already-compiled CompiledTokenizer is recognized by class name
    assert _compile_rust_tokenizer(c1) is c1
    assert _is_v1_compiled_tokenizer(c1, c1) is True

    # Fallback path when tuple_pair=False on a v1-style object whose encode rejects pair=
    class _CustomV1Like:
        def encode(self, text: Any, *, add_special_tokens: bool = True) -> _MockEncoding:
            return c1.encode(text, add_special_tokens=add_special_tokens)

    custom_v1 = _CustomV1Like()
    assert _rust_encode_pair(custom_v1, "sleek", "blackwell", add_special_tokens=False, tuple_pair=False).ids == [
        12, 13
    ]

    # Genuine TypeError unrelated to 'pair' must NOT be swallowed
    with pytest.raises(TypeError, match="TextInputSequence"):
        _rust_encode_pair(v0, 123, "world", add_special_tokens=True, tuple_pair=False)  # type: ignore[arg-type]

    # Invalid objects fail loudly
    with pytest.raises(TypeError, match="encode.*compile"):
        _compile_rust_tokenizer(object())

    class _BadSpec:
        def compile(self) -> object:
            return object()

    with pytest.raises(TypeError, match="without callable .encode"):
        _compile_rust_tokenizer(_BadSpec())


# ---------------------------------------------------------------------------
# 2. sleek.models.hf.Tokenizer & sleek.models.load_tokenizer Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["v0", "v1_spec", "v1_compiled"])
def test_hf_tokenizer_dual_v0_v1_api_parity(mode: str) -> None:
    if mode == "v0":
        raw_in: Any = _MockRustTokenizerV0()
    elif mode == "v1_spec":
        raw_in = _MockRustTokenizerV1Spec()
    else:
        raw_in = CompiledTokenizer()

    tok = Tokenizer(raw_in, config={"bos_token": "[CLS]", "eos_token": "[SEP]", "pad_token": "[PAD]"})

    if mode == "v1_spec":
        assert tok.spec is raw_in
        assert tok.raw is not raw_in
        assert isinstance(tok.raw, CompiledTokenizer)
        assert raw_in.compile_calls == 1
        assert tok._tuple_pair is True
    elif mode == "v1_compiled":
        assert tok.spec is raw_in
        assert tok.raw is raw_in
        assert tok._tuple_pair is True
    else:
        assert tok.spec is raw_in
        assert tok.raw is raw_in
        assert tok._tuple_pair is False

    assert tok.vocab_size == 103
    assert tok.encode("hello world", add_special_tokens=True) == [101, 10, 11, 102]
    assert tok.encode("hello world", add_special_tokens=False) == [10, 11]
    assert tok.encode_pair("hello", "world", add_special_tokens=True) == [101, 10, 102, 11, 102]
    assert tok.encode_pair("hello", "world", add_special_tokens=False) == [10, 11]
    assert tok.decode([101, 10, 11, 102], skip_special_tokens=True) == "hello world"
    assert tok.decode(np.array([101, 10, 11, 102], dtype=np.int32), skip_special_tokens=False) == (
        "[CLS] hello world [SEP]"
    )

    # token_to_id & id_to_token parity + edge cases (including ID 0, misses, negatives, overflow, bools)
    assert tok.token_to_id("[PAD]") == 0
    assert tok.token_to_id("sleek") == 12
    assert tok.token_to_id("__missing__") is None
    assert tok.id_to_token(0) == "[PAD]"
    assert tok.id_to_token(np.int64(12)) == "sleek"
    assert tok.id_to_token(99999) is None
    assert tok.id_to_token(-1) is None
    assert tok.id_to_token(1 << 40) is None

    with pytest.raises(TypeError, match="token must be a str"):
        tok.token_to_id(123)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="token_id must be an int"):
        tok.id_to_token(True)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        tok.id_to_token(1.5)  # type: ignore[arg-type]

    chat = tok.apply_chat_template([{"role": "user", "content": "hello world"}], add_generation_prompt=True)
    assert isinstance(chat, str) and "hello world" in chat
    chat_ids = tok.apply_chat_template(
        [{"role": "user", "content": "hello"}],
        add_generation_prompt=True,
        tokenize=True,
    )
    assert isinstance(chat_ids, list) and all(isinstance(x, int) for x in chat_ids)


@pytest.mark.parametrize("is_v1", [False, True])
def test_from_pretrained_and_load_tokenizer_with_fake_rust_package(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    is_v1: bool,
) -> None:
    model_dir = _write_minimal_hf_dir(tmp_path / ("v1" if is_v1 else "v0"))
    fake_mod = types.ModuleType("tokenizers")
    fake_mod.Tokenizer = _MockRustTokenizerV1Spec if is_v1 else _MockRustTokenizerV0  # type: ignore[attr-defined]
    if is_v1:
        fake_mod.CompiledTokenizer = CompiledTokenizer  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "tokenizers", fake_mod)

    tok = Tokenizer.from_pretrained(model_dir, local_files_only=True)
    assert tok.encode("hello sleek") == [101, 10, 12, 102]
    assert tok.encode_pair("hello", "blackwell") == [101, 10, 102, 13, 102]
    assert tok.decode([101, 10, 12, 102]) == "hello sleek"
    if is_v1:
        assert isinstance(tok.spec, _MockRustTokenizerV1Spec)
        assert isinstance(tok.raw, CompiledTokenizer)
        assert tok.spec.compile_calls == 1
    else:
        assert isinstance(tok.spec, _MockRustTokenizerV0)
        assert tok.raw is tok.spec

    # load_tokenizer returns an executable Rust tokenizer directly on both 0.x and 1.0+
    raw_loaded = sleek_models.load_tokenizer(model_dir)
    if is_v1:
        assert isinstance(raw_loaded, CompiledTokenizer)
    else:
        assert isinstance(raw_loaded, _MockRustTokenizerV0)
    assert raw_loaded.encode("hello world").ids == [101, 10, 11, 102]
    assert raw_loaded.decode([101, 10, 11, 102], skip_special_tokens=True) == "hello world"

    # load_serving_tokenizer returns _RustTokenizerAdapter preserving spec & raw without recompiling
    serving_tok = load_serving_tokenizer(model_dir, local_files_only=True)
    assert isinstance(serving_tok, _RustTokenizerAdapter)
    assert serving_tok.encode_pair("hello", "world") == [101, 10, 102, 11, 102]
    if is_v1:
        assert isinstance(serving_tok.spec, _MockRustTokenizerV1Spec)
        assert isinstance(serving_tok.raw, CompiledTokenizer)
        assert serving_tok.spec.compile_calls == 1


# ---------------------------------------------------------------------------
# 3. _RustTokenizerAdapter, _tok_encode*, _tok_decode, SimpleJsonTokenizer
# ---------------------------------------------------------------------------


def test_rust_tokenizer_adapter_preserves_spec_and_single_source_encode_pair() -> None:
    # No redundant encode_pair override on _RustTokenizerAdapter
    assert "encode_pair" not in _RustTokenizerAdapter.__dict__
    assert _RustTokenizerAdapter.encode_pair is Tokenizer.encode_pair

    v1_spec = _MockRustTokenizerV1Spec()
    inner = Tokenizer(v1_spec, config={"bos_token": "[CLS]", "eos_token": "[SEP]"})
    adapter = _RustTokenizerAdapter(inner)
    assert adapter.spec is v1_spec
    assert adapter.raw is inner.raw
    assert v1_spec.compile_calls == 1
    assert adapter._tuple_pair is True
    assert adapter.encode("hello") == [101, 10, 102]
    assert adapter.encode_pair("hello", "world") == [101, 10, 102, 11, 102]
    assert adapter.decode([101, 10, 11, 102]) == "hello world"
    assert adapter.token_to_id("world") == 11
    assert adapter.id_to_token(11) == "world"

    v0 = _MockRustTokenizerV0()
    adapter_v0 = _RustTokenizerAdapter(Tokenizer(v0))
    assert adapter_v0.spec is v0
    assert adapter_v0.raw is v0
    assert adapter_v0._tuple_pair is False
    assert adapter_v0.encode_pair("hello", "world", add_special_tokens=False) == [10, 11]

    with pytest.raises(TypeError, match="Tokenizer"):
        _RustTokenizerAdapter(object())  # type: ignore[arg-type]


def test_tok_helpers_across_compiled_uncompiled_wrapper_and_duck_typed() -> None:
    v0 = _MockRustTokenizerV0()
    v1_compiled = CompiledTokenizer()
    v1_spec = _MockRustTokenizerV1Spec()
    wrapped_v1 = Tokenizer(_MockRustTokenizerV1Spec())
    adapter_v1 = _RustTokenizerAdapter(wrapped_v1)

    for tok in (v0, v1_compiled, v1_spec, wrapped_v1, adapter_v1):
        assert _tok_encode(tok, "hello world") == [101, 10, 11, 102]
        assert _tok_encode_pair(tok, "hello", "world", add_special_tokens=True) == [101, 10, 102, 11, 102]
        assert _tok_encode_pair(tok, "hello", "world", add_special_tokens=False) == [10, 11]
        assert _tok_decode(tok, [101, 10, 11, 102], skip_special_tokens=True) == "hello world"
        assert _tok_decode(tok, [101, 10, 11, 102], skip_special_tokens=False) == "[CLS] hello world [SEP]"

    # _IncrementalTextDecoder compiles uncompiled v1 Tokenizer once in __init__ (not per push)
    inc_spec = _MockRustTokenizerV1Spec()
    inc = _IncrementalTextDecoder(inc_spec, stop_sequences=("STOP",))
    d1, hit1 = inc.push(10)
    d2, hit2 = inc.push(11)
    assert (d1 + d2 + inc.flush()) == "hello world"
    assert not hit1 and not hit2
    assert inc_spec.compile_calls == 1

    # Wrapper exposing only .raw (no encode_pair) with v1 spec, v1 compiled, and duck-typed list return
    class _RawOnlyWrapper:
        def __init__(self, raw_obj: Any) -> None:
            self.raw = raw_obj

    assert _tok_encode_pair(_RawOnlyWrapper(_MockRustTokenizerV0()), "hello", "sleek") == [101, 10, 102, 12, 102]
    assert _tok_encode_pair(_RawOnlyWrapper(CompiledTokenizer()), "hello", "sleek") == [101, 10, 102, 12, 102]
    assert _tok_encode_pair(_RawOnlyWrapper(_MockRustTokenizerV1Spec()), "hello", "sleek") == [
        101, 10, 102, 12, 102
    ]

    # Duck-typed .raw returning plain list[int] (must NOT unconditionally access .ids)
    class _ListReturningRaw:
        def encode(self, a: str, *, pair: str | None = None, add_special_tokens: bool = True) -> list[int]:
            base = _encode_words(a)
            if pair is not None:
                base = base + _encode_words(pair)
            return ([101] + base + [102]) if add_special_tokens else base

    assert _tok_encode_pair(_RawOnlyWrapper(_ListReturningRaw()), "hello", "world", add_special_tokens=True) == [
        101, 10, 11, 102
    ]

    # Minimal duck-typed tokenizers (no encode_pair, no raw, no get_vocab_size, no optional kwargs)
    class _MinimalDuck:
        def encode(self, text: str) -> list[int]:
            return _encode_words(text)

        def decode(self, ids: list[int]) -> str:
            return _decode_ids(ids, skip_special_tokens=True)

    duck = _MinimalDuck()
    assert _tok_encode(duck, "hello world") == [10, 11]
    assert _tok_encode_pair(duck, "hello", "world", add_special_tokens=True) == [10, 11]
    assert _tok_encode_pair(duck, "hello", "world", add_special_tokens=False) == [10, 11]
    assert _tok_decode(duck, [10, 11]) == "hello world"

    # Duck-typed tokenizer with 2-arg encode_pair returning Encoding or list
    class _PairOnlyDuck:
        def encode_pair(self, a: str, b: str) -> _MockEncoding:
            return _MockEncoding(_encode_words(a) + [102] + _encode_words(b))

    assert _tok_encode_pair(_PairOnlyDuck(), "hello", "world") == [10, 102, 11]

    # Duck-typed single-string tokenizer defining get_vocab_size() must NOT be misclassified as Rust
    class _VocabSizeDuck:
        def get_vocab_size(self) -> int:
            return len(_MOCK_VOCAB)

        def encode(self, text: str) -> list[int]:
            if not isinstance(text, str):
                raise TypeError("expected str")
            return _encode_words(text)

    class _VocabSizeSpecialDuck:
        def get_vocab_size(self) -> int:
            return len(_MOCK_VOCAB)

        def encode(self, text: str, *, add_special_tokens: bool = True) -> list[int]:
            if not isinstance(text, str):
                raise TypeError("expected str")
            ids = _encode_words(text)
            return ([101] + ids + [102]) if add_special_tokens else ids

    vs_duck = _VocabSizeDuck()
    assert _tok_encode_pair(vs_duck, "hello", "world", add_special_tokens=True) == [10, 11]
    assert _tok_encode_pair(vs_duck, "hello", "world", add_special_tokens=False) == [10, 11]

    vs_spec_duck = _VocabSizeSpecialDuck()
    assert _tok_encode_pair(vs_spec_duck, "hello", "world", add_special_tokens=True) == [101, 10, 102, 11]
    assert _tok_encode_pair(vs_spec_duck, "hello", "world", add_special_tokens=False) == [10, 11]

    # _tok_decode and _IncrementalTextDecoder fail fast with TypeError when .decode() is absent
    class _NoDecodeAfterCompile:
        def compile(self) -> object:
            return object()

    for bad_dec in (object(), _NoDecodeAfterCompile()):
        with pytest.raises(TypeError, match="decode"):
            _tok_decode(bad_dec, [10, 11])
        with pytest.raises(TypeError, match="decode"):
            _IncrementalTextDecoder(bad_dec)


def test_embedding_and_reranker_compile_uncompiled_v1_tokenizer() -> None:
    v1_emb = _MockRustTokenizerV1Spec()
    assert _tokenizer_encode(v1_emb, "hello world", add_special_tokens=True) == [101, 10, 11, 102]
    assert _tokenizer_encode(v1_emb, "hello world", add_special_tokens=False) == [10, 11]
    assert v1_emb.compile_calls == 2

    v1_rr = _MockRustTokenizerV1Spec()
    assert _encode_no_special(v1_rr, "hello sleek") == [10, 12]
    assert v1_rr.compile_calls == 1

    # Already-compiled v1 and v0 tokenizers also work cleanly
    assert _tokenizer_encode(CompiledTokenizer(), "sleek blackwell", add_special_tokens=False) == [12, 13]
    assert _encode_no_special(CompiledTokenizer(), "sleek blackwell") == [12, 13]
    assert _encode_no_special(_MockRustTokenizerV0(), "sleek blackwell") == [12, 13]

    class _BadSpec:
        def compile(self) -> object:
            return object()

    with pytest.raises(TypeError, match="without callable .encode"):
        _tokenizer_encode(_BadSpec(), "hello")
    with pytest.raises(TypeError, match="without callable .encode"):
        _encode_no_special(_BadSpec(), "hello")


def test_simple_json_tokenizer_token_to_id_and_id_to_token_symmetry(tmp_path: Path) -> None:
    model_dir = _write_minimal_hf_dir(tmp_path / "simple_sym")
    tok = SimpleJsonTokenizer.from_pretrained(model_dir, local_files_only=True)

    # Base vocab and added tokens (including ID 0)
    assert tok.token_to_id("[PAD]") == 0
    assert tok.token_to_id("[CLS]") == 101
    assert tok.token_to_id("hello") == 10
    assert tok.token_to_id("<|im_start|>") == 20
    assert tok.token_to_id("__missing__") is None

    assert tok.id_to_token(0) == "[PAD]"
    assert tok.id_to_token(101) == "[CLS]"
    assert tok.id_to_token(np.int64(10)) == "hello"
    assert tok.id_to_token(20) == "<|im_start|>"
    assert tok.id_to_token(-1) is None
    assert tok.id_to_token(999999) is None

    # Added token precedence when content collides with base vocab
    override_tok = SimpleJsonTokenizer(
        vocab={"[PAD]": 0, "special": 5},
        added_tokens=[{"id": 99, "content": "special", "special": True}],
    )
    assert override_tok.token_to_id("special") == 99
    assert override_tok.id_to_token(99) == "special"

    with pytest.raises(TypeError, match="token must be a str"):
        tok.token_to_id(123)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="token_id must be an int"):
        tok.id_to_token(False)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        tok.id_to_token("10")  # type: ignore[arg-type]

    # Serving helpers work seamlessly on SimpleJsonTokenizer
    assert _tok_encode(tok, "hello world") == [101, 10, 11, 102]
    assert _tok_encode_pair(tok, "hello", "world", add_special_tokens=True) == [101, 10, 102, 11, 102]
    assert _tok_decode(tok, [101, 10, 11, 102]) == "hello world"


# ---------------------------------------------------------------------------
# 4. Stdlib-Only import sleek & Zero Top-Level tokenizers / torch Import Check
# ---------------------------------------------------------------------------


def test_import_sleek_stdlib_only_and_no_top_level_tokenizers_import() -> None:
    env = dict(os.environ)
    env["SLEEK_DSL_BLOCK"] = "torch"
    code = """
import sys
import sleek
assert "torch" not in sys.modules, "torch imported on import sleek"
assert "numpy" not in sys.modules, "numpy imported on import sleek"
assert "tokenizers" not in sys.modules, "tokenizers imported on import sleek"
import sleek.models
import sleek.models.hf
import sleek.models.serve.tokenizer
assert "torch" not in sys.modules, "torch imported on import sleek.models"
assert "tokenizers" not in sys.modules, "tokenizers imported at top level of sleek.models"
print("OK")
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"subprocess failed:\nstdout={proc.stdout}\nstderr={proc.stderr}"
    assert proc.stdout.strip() == "OK"
