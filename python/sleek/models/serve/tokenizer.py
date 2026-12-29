# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Pure-stdlib Hugging Face ``tokenizer.json`` BPE fallback and incremental UTF-8/stop decoder."""
from __future__ import annotations

import json
import os
import re
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from ..hf import Tokenizer, resolve_hf_model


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
