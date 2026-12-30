# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Pure-stdlib Hugging Face ``tokenizer.json`` BPE/Unigram/WordPiece fallback and incremental UTF-8/stop decoder."""
from __future__ import annotations

import json
import operator
import os
import re
import threading
import unicodedata
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from ..hf import (
    Tokenizer,
    _compile_rust_tokenizer,
    _is_v1_compiled_tokenizer,
    _rust_encode_pair,
    resolve_hf_model,
)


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


def _flatten_normalizers(node: Any) -> list[dict[str, Any]]:
    if not isinstance(node, dict):
        return []
    if node.get("type") == "Sequence":
        out: list[dict[str, Any]] = []
        for sub in node.get("normalizers") or ():
            out.extend(_flatten_normalizers(sub))
        return out
    return [node]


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


def _is_cjk_char(cp: int) -> bool:
    return (
        (0x4E00 <= cp <= 0x9FFF)
        or (0x3400 <= cp <= 0x4DBF)
        or (0x20000 <= cp <= 0x2A6DF)
        or (0x2A700 <= cp <= 0x2B73F)
        or (0x2B740 <= cp <= 0x2B81F)
        or (0x2B820 <= cp <= 0x2CEAF)
        or (0xF900 <= cp <= 0xFAFF)
        or (0x2F800 <= cp <= 0x2FA1F)
    )


def _is_bert_whitespace(ch: str) -> bool:
    if ch in (" ", "\t", "\n", "\r"):
        return True
    return unicodedata.category(ch) == "Zs"


def _is_bert_control(ch: str) -> bool:
    if ch in ("\t", "\n", "\r"):
        return False
    return unicodedata.category(ch).startswith("C")


def _is_bert_punctuation(ch: str) -> bool:
    cp = ord(ch)
    if (33 <= cp <= 47) or (58 <= cp <= 64) or (91 <= cp <= 96) or (123 <= cp <= 126):
        return True
    return unicodedata.category(ch).startswith("P")


def _bert_normalize(
    text: str,
    *,
    clean_text: bool = True,
    handle_chinese_chars: bool = True,
    strip_accents: bool | None = None,
    lowercase: bool = True,
) -> str:
    """Apply Hugging Face ``BertNormalizer`` rules using Python stdlib ``unicodedata``."""
    if clean_text:
        cleaned: list[str] = []
        for ch in text:
            cp = ord(ch)
            if cp == 0 or cp == 0xFFFD or _is_bert_control(ch):
                continue
            cleaned.append(" " if _is_bert_whitespace(ch) else ch)
        text = "".join(cleaned)
    if handle_chinese_chars:
        padded: list[str] = []
        for ch in text:
            if _is_cjk_char(ord(ch)):
                padded.append(" ")
                padded.append(ch)
                padded.append(" ")
            else:
                padded.append(ch)
        text = "".join(padded)
    do_strip = lowercase if strip_accents is None else bool(strip_accents)
    if do_strip:
        text = "".join(ch for ch in unicodedata.normalize("NFD", text) if unicodedata.category(ch) != "Mn")
    if lowercase:
        text = text.lower()
    return text


def _apply_normalizers(text: str, normalizers: Sequence[dict[str, Any]]) -> str:
    for norm in normalizers:
        ntype = norm.get("type")
        if ntype == "BertNormalizer":
            text = _bert_normalize(
                text,
                clean_text=bool(norm.get("clean_text", True)),
                handle_chinese_chars=bool(norm.get("handle_chinese_chars", True)),
                strip_accents=norm.get("strip_accents"),
                lowercase=bool(norm.get("lowercase", True)),
            )
        elif ntype == "Lowercase":
            text = text.lower()
        elif ntype == "StripAccents":
            text = "".join(ch for ch in unicodedata.normalize("NFD", text) if unicodedata.category(ch) != "Mn")
        elif ntype in ("NFC", "NFD", "NFKC", "NFKD"):
            text = unicodedata.normalize(ntype, text)
    return text


def _bert_pretokenize(text: str) -> list[str]:
    """Apply Hugging Face ``BertPreTokenizer`` (whitespace split + isolate every punctuation char)."""
    tokens: list[str] = []
    for ws_tok in text.split():
        cur: list[str] = []
        for ch in ws_tok:
            if _is_bert_punctuation(ch):
                if cur:
                    tokens.append("".join(cur))
                    cur.clear()
                tokens.append(ch)
            else:
                cur.append(ch)
        if cur:
            tokens.append("".join(cur))
    return tokens


def _compile_hf_split_regex(raw_pattern: str) -> re.Pattern[str] | None:
    """Translate common HF ``Split`` regex patterns (including ``\\p{L}``/``\\p{N}``) into stdlib ``re``."""
    pat = raw_pattern
    pat = pat.replace(r"[^\r\n\p{L}\p{N}]", r"(?:[^\r\n\w]|_)")
    pat = pat.replace(r"[^\s\p{L}\p{N}]", r"(?:[^\s\w]|_)")
    # Only replace standalone \p{L} / \p{N} OUTSIDE [...] character classes; refuse unsupported class syntax.
    out: list[str] = []
    in_class = False
    i = 0
    n = len(pat)
    while i < n:
        ch = pat[i]
        if ch == "\\" and i + 1 < n:
            if not in_class and pat.startswith(r"\p{L}", i):
                out.append(r"[^\W\d_]")
                i += 5
                continue
            if not in_class and pat.startswith(r"\p{N}", i):
                out.append(r"\d")
                i += 5
                continue
            if pat.startswith(r"\p{", i):
                return None
            out.append(pat[i : i + 2])
            i += 2
            continue
        if ch == "[" and not in_class:
            in_class = True
        elif ch == "]" and in_class:
            in_class = False
        out.append(ch)
        i += 1
    try:
        return re.compile("".join(out))
    except re.error:
        return None


def _split_isolated(pattern: re.Pattern[str], text: str) -> list[str]:
    out: list[str] = []
    pos = 0
    for m in pattern.finditer(text):
        s, e = m.span()
        if s > pos:
            out.append(text[pos:s])
        if e > s:
            out.append(text[s:e])
        pos = e
    if pos < len(text):
        out.append(text[pos:])
    return out


def _resolve_template_special(spec: dict[str, Any], special_map: dict[str, Any], vocab: dict[str, int]) -> list[int]:
    key = spec.get("id")
    if not isinstance(key, str):
        return []
    entry = special_map.get(key) if isinstance(special_map, dict) else None
    if isinstance(entry, dict) and isinstance(entry.get("ids"), list):
        return [int(x) for x in entry["ids"] if isinstance(x, int) and not isinstance(x, bool)]
    if key in vocab:
        return [int(vocab[key])]
    return []


def _parse_bert_proc_token(entry: Any, vocab: dict[str, int]) -> int | None:
    if isinstance(entry, (list, tuple)) and len(entry) >= 2:
        tid = entry[1]
        if isinstance(tid, int) and not isinstance(tid, bool) and tid >= 0:
            return int(tid)
        if isinstance(entry[0], str) and entry[0] in vocab:
            return int(vocab[entry[0]])
    elif isinstance(entry, str) and entry in vocab:
        return int(vocab[entry])
    return None


def _extract_post_processor_specials(
    post_processor: Any,
    vocab: dict[str, int],
    config: dict[str, Any],
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Extract single-sequence prefix/suffix special token IDs from HF ``post_processor`` or ``tokenizer_config.json``."""
    prefix_ids: list[int] = []
    suffix_ids: list[int] = []
    found_proc = False

    for proc in _flatten_post_processors(post_processor):
        ptype = proc.get("type")
        if ptype in ("BertProcessing", "RobertaProcessing"):
            found_proc = True
            cls_id = _parse_bert_proc_token(proc.get("cls"), vocab)
            sep_id = _parse_bert_proc_token(proc.get("sep"), vocab)
            if cls_id is not None:
                prefix_ids.append(cls_id)
            if sep_id is not None:
                suffix_ids.append(sep_id)
            continue
        if ptype != "TemplateProcessing":
            continue
        single = proc.get("single")
        if not isinstance(single, list):
            continue
        found_proc = True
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
            resolved = _resolve_template_special(spec, special_map, vocab)
            if resolved:
                if not seen_seq:
                    prefix_ids.extend(resolved)
                else:
                    suffix_ids.extend(resolved)

    if not found_proc and isinstance(config, dict):
        if config.get("add_bos_token") is True:
            bos = _extract_special_str(config.get("bos_token"))
            if bos and bos in vocab:
                prefix_ids.append(int(vocab[bos]))
        if config.get("add_eos_token") is True:
            eos = _extract_special_str(config.get("eos_token"))
            if eos and eos in vocab:
                suffix_ids.append(int(vocab[eos]))

    return tuple(prefix_ids), tuple(suffix_ids)


def _extract_pair_post_processor_specials(
    post_processor: Any,
    vocab: dict[str, int],
    single_prefix: tuple[int, ...],
    single_suffix: tuple[int, ...],
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...], set[int]]:
    """Extract pair ``(prefix, mid, suffix)`` special IDs and any processor-declared special IDs."""
    pair_prefix: list[int] = []
    pair_mid: list[int] = []
    pair_suffix: list[int] = []
    extra_specials: set[int] = set()
    found_pair = False

    for proc in _flatten_post_processors(post_processor):
        ptype = proc.get("type")
        if ptype in ("BertProcessing", "RobertaProcessing"):
            found_pair = True
            cls_id = _parse_bert_proc_token(proc.get("cls"), vocab)
            sep_id = _parse_bert_proc_token(proc.get("sep"), vocab)
            if cls_id is not None:
                pair_prefix.append(cls_id)
                extra_specials.add(cls_id)
            if sep_id is not None:
                pair_mid.append(sep_id)
                if ptype == "RobertaProcessing":
                    pair_mid.append(sep_id)
                pair_suffix.append(sep_id)
                extra_specials.add(sep_id)
            continue
        if ptype != "TemplateProcessing":
            continue
        special_map = proc.get("special_tokens") or {}
        if isinstance(special_map, dict):
            for entry in special_map.values():
                if isinstance(entry, dict) and isinstance(entry.get("ids"), list):
                    for x in entry["ids"]:
                        if isinstance(x, int) and not isinstance(x, bool):
                            extra_specials.add(int(x))
        pair_items = proc.get("pair")
        if not isinstance(pair_items, list):
            continue
        found_pair = True
        seq_count = 0
        for item in pair_items:
            if not isinstance(item, dict):
                continue
            if "Sequence" in item:
                seq_count += 1
                continue
            spec = item.get("SpecialToken")
            if not isinstance(spec, dict):
                continue
            resolved = _resolve_template_special(spec, special_map, vocab)
            if resolved:
                extra_specials.update(resolved)
                if seq_count == 0:
                    pair_prefix.extend(resolved)
                elif seq_count == 1:
                    pair_mid.extend(resolved)
                else:
                    pair_suffix.extend(resolved)

    if not found_pair:
        return single_prefix, (), single_suffix, extra_specials
    return tuple(pair_prefix), tuple(pair_mid), tuple(pair_suffix), extra_specials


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
    """Pure-stdlib Hugging Face ``tokenizer.json`` fallback (ByteLevel / Metaspace BPE, Unigram & WordPiece).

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
        pair_prefix_special_ids: Sequence[int] | None = None,
        pair_mid_special_ids: Sequence[int] | None = None,
        pair_suffix_special_ids: Sequence[int] | None = None,
        extra_special_ids: Sequence[int] = (),
        has_post_processor: bool = False,
        wordpiece: bool = False,
        continuing_subword_prefix: str = "##",
        max_input_chars_per_word: int = 100,
        normalizers: Sequence[dict[str, Any]] = (),
        bert_pretokenizer: bool = False,
        wordpiece_cleanup: bool = True,
        split_patterns: Sequence[re.Pattern[str]] = (),
        config: dict[str, Any] | None = None,
        model_dir: Path | None = None,
    ) -> None:
        if not isinstance(vocab, dict) or not vocab:
            raise ValueError("SimpleJsonTokenizer requires a non-empty 'vocab' mapping.")
        if isinstance(max_input_chars_per_word, bool) or not isinstance(max_input_chars_per_word, int) or max_input_chars_per_word < 0:
            raise ValueError(f"max_input_chars_per_word must be a non-negative int, got {max_input_chars_per_word!r}")
        self._vocab: dict[str, int] = {str(k): int(v) for k, v in vocab.items()}
        self._id_to_token: dict[int, str] = {v: k for k, v in self._vocab.items()}
        self._special_ids: set[int] = {int(x) for x in extra_special_ids}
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
        self._has_post_processor = bool(has_post_processor)
        self._wordpiece_mode = bool(wordpiece)
        self._continuing_subword_prefix = str(continuing_subword_prefix)
        self._max_input_chars_per_word = int(max_input_chars_per_word)
        self._normalizers: tuple[dict[str, Any], ...] = tuple(dict(n) for n in normalizers)
        self._bert_pretokenizer = bool(bert_pretokenizer or wordpiece)
        self._wordpiece_cleanup = bool(wordpiece_cleanup)
        self._split_patterns: tuple[re.Pattern[str], ...] = tuple(split_patterns)
        self._byte_level = False if self._wordpiece_mode else bool(byte_level)
        self._add_prefix_space = bool(add_prefix_space)
        self._use_regex = bool(use_regex)
        self._individual_digits = bool(individual_digits)
        self._metaspace_char = None if self._wordpiece_mode else metaspace_char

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

        self._pair_prefix_special_ids: tuple[int, ...] = (
            self._prefix_special_ids if pair_prefix_special_ids is None else tuple(int(x) for x in pair_prefix_special_ids)
        )
        self._pair_mid_special_ids: tuple[int, ...] = (
            () if pair_mid_special_ids is None else tuple(int(x) for x in pair_mid_special_ids)
        )
        self._pair_suffix_special_ids: tuple[int, ...] = (
            self._suffix_special_ids if pair_suffix_special_ids is None else tuple(int(x) for x in pair_suffix_special_ids)
        )

        unk_str = unk_token if unk_token is not None else _extract_special_str(self.config.get("unk_token"))
        self._unk_id: int = self._vocab.get(unk_str, 0) if unk_str else 0

        self._bpe_cache: dict[str, tuple[str, ...]] = {}
        self._wp_cache: dict[str, tuple[int, ...]] = {}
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
        if not isinstance(data, dict):
            raise ValueError(
                f"SimpleJsonTokenizer.from_file: expected JSON object in {tok_path}, got {type(data).__name__}"
            )
        cfg: dict[str, Any] = {}
        cfg_path = Path(config_json) if config_json is not None else (tok_path.parent / "tokenizer_config.json")
        if cfg_path.is_file():
            raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            if not isinstance(raw_cfg, dict):
                raise ValueError(
                    f"SimpleJsonTokenizer.from_file: expected JSON object in {cfg_path}, got {type(raw_cfg).__name__}"
                )
            cfg = raw_cfg

        raw_model_sec = data.get("model")
        if raw_model_sec is None:
            model_sec: dict[str, Any] = {}
        elif isinstance(raw_model_sec, dict):
            model_sec = raw_model_sec
        else:
            raise ValueError(
                f"SimpleJsonTokenizer.from_file: 'model' must be a JSON object in {tok_path}, "
                f"got {type(raw_model_sec).__name__}"
            )
        model_type = str(model_sec.get("type") or "")
        is_wordpiece = model_type == "WordPiece"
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
        raw_added = data.get("added_tokens")
        if raw_added is None:
            added_tokens: Sequence[dict[str, Any]] = ()
        elif isinstance(raw_added, list):
            added_tokens = raw_added
        else:
            raise ValueError(
                f"SimpleJsonTokenizer.from_file: 'added_tokens' must be a list in {tok_path}, "
                f"got {type(raw_added).__name__}"
            )

        norms = _flatten_normalizers(data.get("normalizer"))
        pretoks = _flatten_pretokenizers(data.get("pre_tokenizer"))
        decs = _flatten_decoders(data.get("decoder"))

        byte_level = False
        add_prefix_space = False
        use_regex = True
        individual_digits = False
        metaspace_char: str | None = None
        bert_pretokenizer = is_wordpiece
        split_patterns: list[re.Pattern[str]] = []
        raw_wp_prefix = model_sec.get("continuing_subword_prefix")
        wp_prefix = "##" if raw_wp_prefix is None else str(raw_wp_prefix)
        raw_wp_max = model_sec.get("max_input_chars_per_word")
        if raw_wp_max is None:
            wp_max_chars = 100
        elif isinstance(raw_wp_max, bool) or not isinstance(raw_wp_max, int):
            raise ValueError(f"max_input_chars_per_word must be an int, got {raw_wp_max!r}")
        else:
            wp_max_chars = int(raw_wp_max)
        wp_cleanup = True

        for pt in pretoks:
            ptype = pt.get("type")
            if ptype == "BertPreTokenizer":
                bert_pretokenizer = True
            elif ptype == "ByteLevel":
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
            elif ptype == "Split" and not pt.get("invert", False) and pt.get("behavior", "Isolated") == "Isolated":
                pat_obj = pt.get("pattern")
                if isinstance(pat_obj, dict):
                    if isinstance(pat_obj.get("Regex"), str):
                        compiled = _compile_hf_split_regex(pat_obj["Regex"])
                        if compiled is not None:
                            split_patterns.append(compiled)
                    elif isinstance(pat_obj.get("String"), str):
                        split_patterns.append(re.compile(re.escape(pat_obj["String"])))

        for dec in decs:
            dtype = dec.get("type")
            if dtype == "ByteLevel":
                byte_level = True
            elif dtype == "WordPiece":
                if dec.get("prefix") is not None:
                    wp_prefix = str(dec["prefix"])
                wp_cleanup = bool(dec.get("cleanup", True))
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
        post_proc = data.get("post_processor")
        has_post_proc = any(
            proc.get("type") in ("BertProcessing", "RobertaProcessing", "TemplateProcessing")
            for proc in _flatten_post_processors(post_proc)
        )
        prefix_special_ids, suffix_special_ids = _extract_post_processor_specials(
            post_proc,
            combined_vocab,
            cfg,
        )
        pair_prefix, pair_mid, pair_suffix, extra_specials = _extract_pair_post_processor_specials(
            post_proc,
            combined_vocab,
            prefix_special_ids,
            suffix_special_ids,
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
            pair_prefix_special_ids=pair_prefix,
            pair_mid_special_ids=pair_mid,
            pair_suffix_special_ids=pair_suffix,
            extra_special_ids=sorted(extra_specials),
            has_post_processor=has_post_proc,
            wordpiece=is_wordpiece,
            continuing_subword_prefix=wp_prefix,
            max_input_chars_per_word=wp_max_chars,
            normalizers=norms,
            bert_pretokenizer=bert_pretokenizer,
            wordpiece_cleanup=wp_cleanup,
            split_patterns=split_patterns,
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

    def token_to_id(self, token: str) -> int | None:
        if not isinstance(token, str):
            raise TypeError(f"token must be a str, got {type(token).__name__}")
        tid = self._added_map.get(token, self._vocab.get(token))
        return None if tid is None else int(tid)

    def id_to_token(self, token_id: int) -> str | None:
        if isinstance(token_id, bool):
            raise TypeError(f"token_id must be an int, got {type(token_id).__name__}")
        return self._id_to_token.get(operator.index(token_id))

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

    def _wordpiece(self, word: str) -> tuple[int, ...]:
        if not word:
            return ()
        with self._cache_lock:
            cached = self._wp_cache.get(word)
        if cached is not None:
            return cached

        if len(word) > self._max_input_chars_per_word:
            res: tuple[int, ...] = (self._unk_id,)
        else:
            vocab = self._vocab
            whole = vocab.get(word)
            if whole is not None:
                res = (whole,)
            else:
                prefix = self._continuing_subword_prefix
                start = 0
                n = len(word)
                out: list[int] = []
                is_bad = False
                while start < n:
                    end = n
                    matched_id: int | None = None
                    while start < end:
                        cand = word[start:end] if start == 0 else (prefix + word[start:end])
                        tid = vocab.get(cand)
                        if tid is not None:
                            matched_id = tid
                            break
                        end -= 1
                    if matched_id is None:
                        is_bad = True
                        break
                    out.append(matched_id)
                    start = end
                res = (self._unk_id,) if is_bad else tuple(out)

        with self._cache_lock:
            if len(self._wp_cache) >= 16384:
                self._wp_cache.clear()
            self._wp_cache[word] = res
        return res

    def _encode_segment(self, text: str, *, is_start: bool = True) -> list[int]:
        if not text:
            return []
        if self._normalizers:
            text = _apply_normalizers(text, self._normalizers)
            if not text:
                return []

        if self._wordpiece_mode:
            words = _bert_pretokenize(text) if self._bert_pretokenizer else text.split()
            wp_ids: list[int] = []
            for w in words:
                wp_ids.extend(self._wordpiece(w))
            return wp_ids

        pieces: list[str] = [text]
        for pat in self._split_patterns:
            split_next: list[str] = []
            for p in pieces:
                split_next.extend(_split_isolated(pat, p))
            pieces = split_next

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

    def _encode_raw(self, text: str) -> list[int]:
        if not text:
            return []
        if self._added_re is None:
            return self._encode_segment(text, is_start=True)
        ids: list[int] = []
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
        return ids

    def encode(self, text: str, *, add_special_tokens: bool = True) -> list[int]:
        orig_ids = self._encode_raw(text)
        if not add_special_tokens:
            return orig_ids
        if self._has_post_processor:
            return list(self._prefix_special_ids) + orig_ids + list(self._suffix_special_ids)
        ids = list(orig_ids)
        if self._prefix_special_ids:
            pref = list(self._prefix_special_ids)
            if orig_ids[: len(pref)] != pref:
                ids = pref + ids
        if self._suffix_special_ids:
            suff = list(self._suffix_special_ids)
            if orig_ids[-len(suff) :] != suff:
                ids = ids + suff
        return ids

    def encode_pair(self, text_a: str, text_b: str, *, add_special_tokens: bool = True) -> list[int]:
        """Encode a sequence pair ``(text_a, text_b)`` applying pair post-processing when ``add_special_tokens=True``."""
        ids_a = self._encode_raw(text_a)
        ids_b = self._encode_raw(text_b)
        if not add_special_tokens:
            return ids_a + ids_b
        return (
            list(self._pair_prefix_special_ids)
            + ids_a
            + list(self._pair_mid_special_ids)
            + ids_b
            + list(self._pair_suffix_special_ids)
        )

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

        if self._wordpiece_mode:
            joined = " ".join(toks)
            if self._continuing_subword_prefix:
                joined = joined.replace(f" {self._continuing_subword_prefix}", "")
            if self._wordpiece_cleanup:
                for src, dst in (
                    (" .", "."),
                    (" ?", "?"),
                    (" !", "!"),
                    (" ,", ","),
                    (" ' ", "'"),
                    (" n't", "n't"),
                    (" 'm", "'m"),
                    (" 's", "'s"),
                    (" 've", "'ve"),
                    (" 're", "'re"),
                ):
                    joined = joined.replace(src, dst)
            return joined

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


class _RustTokenizerAdapter(Tokenizer):
    """Thin adapter over ``sleek.models.hf.Tokenizer`` preserving spec/compiled handles."""

    def __init__(self, inner: Tokenizer) -> None:
        if not isinstance(inner, Tokenizer):
            raise TypeError(f"_RustTokenizerAdapter requires a Tokenizer, got {type(inner).__name__!r}")
        self._spec = inner.spec
        self._tok = inner.raw
        self._tuple_pair: bool = bool(
            getattr(inner, "_tuple_pair", _is_v1_compiled_tokenizer(inner.spec, inner.raw))
        )
        self.config: dict[str, Any] = dict(inner.config)
        self.model_dir = inner.model_dir
        self.chat_template: str | None = inner.chat_template
        self.bos_token: str = inner.bos_token
        self.eos_token: str = inner.eos_token
        self.pad_token: str = inner.pad_token
        self._inner = inner


def load_serving_tokenizer(
    repo_or_dir: str | os.PathLike[str],
    *,
    revision: str | None = None,
    local_files_only: bool = False,
    cache_dir: str | os.PathLike[str] | None = None,
) -> Tokenizer | SimpleJsonTokenizer:
    """Load Rust ``Tokenizer`` (adapted with ``encode_pair``) when installed, falling back to ``SimpleJsonTokenizer``."""
    try:
        tok = Tokenizer.from_pretrained(
            repo_or_dir,
            revision=revision,
            local_files_only=local_files_only,
            cache_dir=cache_dir,
        )
        return _RustTokenizerAdapter(tok)
    except ImportError:
        return SimpleJsonTokenizer.from_pretrained(
            repo_or_dir,
            revision=revision,
            local_files_only=local_files_only,
            cache_dir=cache_dir,
        )


def _tok_encode(tokenizer: Any, text: str) -> list[int]:
    if not callable(getattr(tokenizer, "encode", None)) and callable(getattr(tokenizer, "compile", None)):
        tokenizer = _compile_rust_tokenizer(tokenizer)
    enc = tokenizer.encode(text)
    ids = enc.ids if hasattr(enc, "ids") else enc
    return [int(x) for x in ids]


def _is_raw_rust_tokenizer(obj: Any) -> bool:
    if callable(getattr(obj, "compile", None)):
        return True
    cls = type(obj)
    mod = getattr(cls, "__module__", "")
    return mod == "tokenizers" or mod.startswith("tokenizers.") or cls.__name__ == "CompiledTokenizer"


def _tok_encode_pair(tokenizer: Any, text_a: str, text_b: str, *, add_special_tokens: bool = True) -> list[int]:
    fn = getattr(tokenizer, "encode_pair", None)
    if callable(fn):
        try:
            enc = fn(text_a, text_b, add_special_tokens=add_special_tokens)
        except TypeError:
            enc = fn(text_a, text_b)
        ids = enc.ids if hasattr(enc, "ids") else enc
        return [int(x) for x in ids]

    raw_obj = getattr(tokenizer, "raw", None)
    if raw_obj is None and _is_raw_rust_tokenizer(tokenizer):
        raw_obj = tokenizer
    if raw_obj is not None and (
        callable(getattr(raw_obj, "encode", None)) or callable(getattr(raw_obj, "compile", None))
    ):
        compiled = _compile_rust_tokenizer(raw_obj)
        tuple_pair = getattr(tokenizer, "_tuple_pair", None)
        if tuple_pair is None:
            tuple_pair = _is_v1_compiled_tokenizer(raw_obj, compiled)
        enc = _rust_encode_pair(
            compiled,
            text_a,
            text_b,
            add_special_tokens=add_special_tokens,
            tuple_pair=bool(tuple_pair),
        )
        ids = enc.ids if hasattr(enc, "ids") else enc
        return [int(x) for x in ids]

    def _enc(s: str, *, add_spec: bool) -> list[int]:
        try:
            enc_s = tokenizer.encode(s, add_special_tokens=add_spec)
        except TypeError:
            enc_s = tokenizer.encode(s)
        ids_s = enc_s.ids if hasattr(enc_s, "ids") else enc_s
        return [int(x) for x in ids_s]

    if add_special_tokens:
        return _enc(text_a, add_spec=True) + _enc(text_b, add_spec=False)
    return _enc(text_a, add_spec=False) + _enc(text_b, add_spec=False)


def _tok_decode(tokenizer: Any, token_ids: Sequence[int], *, skip_special_tokens: bool = True) -> str:
    if not callable(getattr(tokenizer, "decode", None)) and callable(getattr(tokenizer, "compile", None)):
        tokenizer = tokenizer.compile()
    if not callable(getattr(tokenizer, "decode", None)):
        raise TypeError(
            f"Expected a tokenizer with callable .decode() (or .compile() returning one), "
            f"got {type(tokenizer).__name__!r}"
        )
    ids = [int(x) for x in token_ids]
    try:
        return str(tokenizer.decode(ids, skip_special_tokens=skip_special_tokens))
    except TypeError:
        return str(tokenizer.decode(ids))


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
        if not callable(getattr(tokenizer, "decode", None)) and callable(getattr(tokenizer, "compile", None)):
            tokenizer = tokenizer.compile()
        if not callable(getattr(tokenizer, "decode", None)):
            raise TypeError(
                f"Expected a tokenizer with callable .decode() (or .compile() returning one), "
                f"got {type(tokenizer).__name__!r}"
            )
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
