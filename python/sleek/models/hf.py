# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Torch-free Hugging Face Hub snapshot resolution, ``GenerationConfig``, ``Tokenizer``, and sampling.

Reuses Hugging Face's on-disk Hub cache layout (``models--<org>--<repo>/snapshots/<rev>/``),
``config.json``, ``generation_config.json``, ``tokenizer_config.json``, and Rust ``tokenizers``
without requiring ``transformers`` or ``torch``.
"""
from __future__ import annotations

import json
import operator
import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_HF_IGNORE_PATTERNS: tuple[str, ...] = (
    "*.bin",
    "*.bin.index.json",
    "*.pt",
    "*.pth",
    "*.h5",
    "*.ot",
    "*.msgpack",
    "onnx/*",
    "openvino/*",
    "flax*",
)

__all__ = [
    "DEFAULT_HF_IGNORE_PATTERNS",
    "GenerationConfig",
    "Tokenizer",
    "read_modules_json",
    "read_pooling_config",
    "resolve_hf_model",
    "sample_next_token",
]


def _hub_cache_roots(cache_dir: str | os.PathLike[str] | None = None) -> list[Path]:
    roots: list[Path] = []
    if cache_dir is not None:
        cd = Path(cache_dir)
        roots.append(cd)
        if (cd / "hub").is_dir():
            roots.append(cd / "hub")
    for env_key in ("HUGGINGFACE_HUB_CACHE", "HF_HUB_CACHE"):
        v = os.environ.get(env_key)
        if v:
            roots.append(Path(v))
    hf_home = os.environ.get("HF_HOME")
    if hf_home:
        roots.append(Path(hf_home) / "hub")
    xdg_cache = os.environ.get("XDG_CACHE_HOME")
    if xdg_cache:
        roots.append(Path(xdg_cache) / "huggingface" / "hub")
    default_hub = Path.home() / ".cache" / "huggingface" / "hub"
    if default_hub not in roots:
        roots.append(default_hub)
    seen: set[str] = set()
    uniq: list[Path] = []
    for r in roots:
        key = str(r)
        if key not in seen:
            seen.add(key)
            uniq.append(r)
    return uniq


def _is_safe_relative_path(rel: Any) -> bool:
    """Lexically validate a relative subpath without resolving symlinks (preserves HF Hub blob symlinks)."""
    if not isinstance(rel, str) or not rel or "\x00" in rel:
        return False
    if rel.startswith(("/", "\\")):
        return False
    if Path(rel).is_absolute():
        return False
    parts = Path(rel.replace("\\", "/")).parts
    if not parts or ".." in parts:
        return False
    return True


def _snapshot_has_safetensors(snap_dir: Path) -> bool:
    """Return ``True`` when ``snap_dir`` holds a single or complete sharded safetensors checkpoint."""
    if (snap_dir / "model.safetensors").is_file():
        return True
    idx_path = snap_dir / "model.safetensors.index.json"
    if idx_path.is_file():
        try:
            idx = json.loads(idx_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, ValueError):
            return False
        if not isinstance(idx, dict):
            return False
        wmap = idx.get("weight_map")
        if isinstance(wmap, dict) and wmap:
            shards = list(dict.fromkeys(wmap.values()))
            if not all(_is_safe_relative_path(shard) for shard in shards):
                return False
            return all((snap_dir / shard).is_file() for shard in shards)
    return False


def _find_cached_snapshot(
    repo_id: str,
    *,
    revision: str | None = None,
    cache_dir: str | os.PathLike[str] | None = None,
    require_safetensors: bool = False,
) -> Path | None:
    if revision is not None and not _is_safe_relative_path(revision):
        raise ValueError(f"invalid revision {revision!r}: must be a non-empty relative path without '..'")
    if not isinstance(repo_id, str) or not repo_id.strip() or "\x00" in repo_id or "\\" in repo_id:
        return None
    folder_name = "models--" + repo_id.strip().strip("/").replace("/", "--")
    ref_name = revision or "main"

    def _is_usable(cand: Path) -> bool:
        if not (cand / "config.json").is_file():
            return False
        return (not require_safetensors) or _snapshot_has_safetensors(cand)

    for root in _hub_cache_roots(cache_dir):
        model_dir = root / folder_name
        if not model_dir.is_dir():
            continue
        snaps_dir = model_dir / "snapshots"
        if not snaps_dir.is_dir():
            continue
        # 1. Explicit commit hash under snapshots/
        if revision is not None and _is_usable(snaps_dir / revision):
            return snaps_dir / revision
        # 2. refs/<revision or main>
        ref_file = model_dir / "refs" / ref_name
        if ref_file.is_file():
            try:
                rev_hash = ref_file.read_text(encoding="utf-8").strip()
            except (OSError, UnicodeDecodeError):
                rev_hash = ""
            if _is_safe_relative_path(rev_hash):
                cand = snaps_dir / rev_hash
                if _is_usable(cand):
                    return cand
        # 3. Fallback (default revision only): newest usable snapshot directory (preferring complete safetensors)
        if revision is None:
            valid = [d for d in snaps_dir.iterdir() if d.is_dir() and _is_usable(d)]
            if valid:
                valid.sort(key=lambda d: (_snapshot_has_safetensors(d), d.stat().st_mtime), reverse=True)
                return valid[0]
    return None


def resolve_hf_model(
    repo_or_dir: str | os.PathLike[str],
    *,
    revision: str | None = None,
    local_files_only: bool = False,
    cache_dir: str | os.PathLike[str] | None = None,
    ignore_patterns: Sequence[str] | None = DEFAULT_HF_IGNORE_PATTERNS,
) -> Path:
    """Resolve a local model directory OR Hugging Face repo ID (e.g. ``'HuggingFaceTB/SmolLM2-135M'``).

    Checks (in order):
      1. Direct local path (directory or file),
      2. Local HF Hub cache (``$HUGGINGFACE_HUB_CACHE``, ``$HF_HOME/hub``, ``~/.cache/huggingface/hub``)
         without requiring ``huggingface_hub`` (and tolerating skipped ``*.bin`` / ``onnx/*`` files),
      3. Optional ``huggingface_hub.snapshot_download(...)`` when installed (preserving metadata such
         as ``modules.json`` and ``1_Pooling/config.json`` while skipping redundant non-safetensors
         weights listed in ``ignore_patterns``).
    """
    if isinstance(ignore_patterns, (str, bytes)):
        raise TypeError("ignore_patterns must be a sequence of glob strings or None, not str/bytes")
    eff_ignore = list(ignore_patterns) if ignore_patterns else None

    raw = os.fspath(repo_or_dir)
    p = Path(raw)
    if p.exists():
        return p

    cached = _find_cached_snapshot(raw, revision=revision, cache_dir=cache_dir, require_safetensors=True)
    if cached is not None:
        return cached

    partial_cached = _find_cached_snapshot(raw, revision=revision, cache_dir=cache_dir, require_safetensors=False)
    if local_files_only and partial_cached is not None:
        return partial_cached

    try:
        from huggingface_hub import snapshot_download  # type: ignore[import-not-found]
    except ImportError:
        snapshot_download = None

    if snapshot_download is not None:
        if not local_files_only:
            downloaded = snapshot_download(
                repo_id=raw,
                revision=revision,
                cache_dir=(os.fspath(cache_dir) if cache_dir is not None else None),
                ignore_patterns=eff_ignore,
            )
            return Path(downloaded)
        try:
            downloaded = snapshot_download(
                repo_id=raw,
                revision=revision,
                cache_dir=(os.fspath(cache_dir) if cache_dir is not None else None),
                local_files_only=True,
                ignore_patterns=eff_ignore,
            )
            return Path(downloaded)
        except Exception:
            pass

    if partial_cached is not None:
        return partial_cached

    roots_str = ", ".join(str(r) for r in _hub_cache_roots(cache_dir))
    raise FileNotFoundError(
        f"Could not resolve Hugging Face model {raw!r}: not a local path and not found in HF hub caches "
        f"[{roots_str}]. Download the snapshot or pass a local directory path."
    )


def read_modules_json(
    repo_or_dir: str | os.PathLike[str],
    *,
    revision: str | None = None,
    local_files_only: bool = True,
    cache_dir: str | os.PathLike[str] | None = None,
) -> list[dict[str, Any]] | None:
    """Read Sentence-Transformers ``modules.json`` from ``repo_or_dir`` if present, else ``None``."""
    root = resolve_hf_model(
        repo_or_dir, revision=revision, local_files_only=local_files_only, cache_dir=cache_dir
    )
    if root.is_file():
        root = root.parent
    mod_path = root / "modules.json"
    if not mod_path.is_file():
        return None
    raw = json.loads(mod_path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError(f"{mod_path}: modules.json must be a JSON list, got {type(raw).__name__}")
    return [dict(item) for item in raw if isinstance(item, dict)]


def read_pooling_config(
    repo_or_dir: str | os.PathLike[str],
    *,
    revision: str | None = None,
    local_files_only: bool = True,
    cache_dir: str | os.PathLike[str] | None = None,
) -> dict[str, Any] | None:
    """Read ``1_Pooling/config.json`` (or pooling module path from ``modules.json``) if present, else ``None``."""
    root = resolve_hf_model(
        repo_or_dir, revision=revision, local_files_only=local_files_only, cache_dir=cache_dir
    )
    if root.is_file():
        root = root.parent
    candidates: list[Path] = []
    modules = read_modules_json(root, local_files_only=True)
    if modules:
        for entry in modules:
            mtype = str(entry.get("type") or "")
            mpath = entry.get("path")
            if mpath is not None and mpath != "" and "Pooling" in mtype:
                if not _is_safe_relative_path(mpath):
                    raise ValueError(f"{root / 'modules.json'}: unsafe pooling module path {mpath!r}")
                candidates.append(root / mpath / "config.json")
    default_cand = root / "1_Pooling" / "config.json"
    if default_cand not in candidates:
        candidates.append(default_cand)
    for cand in candidates:
        if cand.is_file():
            raw = json.loads(cand.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                raise ValueError(f"{cand}: pooling config.json must be a JSON object, got {type(raw).__name__}")
            return raw
    return None


def _normalize_token_id_list(val: Any) -> tuple[int, ...]:
    if val is None:
        return ()
    if isinstance(val, (list, tuple)):
        return tuple(int(x) for x in val if x is not None)
    return (int(val),)


@dataclass(frozen=True)
class GenerationConfig:
    """Torch-free Hugging Face ``generation_config.json`` representation."""

    bos_token_id: int | None = None
    eos_token_ids: tuple[int, ...] = ()
    pad_token_id: int | None = None
    do_sample: bool = False
    temperature: float = 1.0
    top_k: int = 50
    top_p: float = 1.0
    repetition_penalty: float = 1.0
    max_new_tokens: int = 128

    @property
    def eos_token_id(self) -> int | None:
        return self.eos_token_ids[0] if self.eos_token_ids else None

    @classmethod
    def from_hf_dir(
        cls,
        repo_or_dir: str | os.PathLike[str],
        *,
        revision: str | None = None,
        local_files_only: bool = False,
        cache_dir: str | os.PathLike[str] | None = None,
    ) -> "GenerationConfig":
        """Parse ``generation_config.json`` with clean fallback to ``config.json``."""
        root = resolve_hf_model(
            repo_or_dir, revision=revision, local_files_only=local_files_only, cache_dir=cache_dir
        )
        if root.is_file():
            root = root.parent
        cfg_raw: dict[str, Any] = {}
        cfg_path = root / "config.json"
        if cfg_path.is_file():
            parsed_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            if not isinstance(parsed_cfg, dict):
                raise ValueError(f"{cfg_path}: config.json must be a JSON object, got {type(parsed_cfg).__name__}")
            cfg_raw = parsed_cfg
        gen_raw: dict[str, Any] = {}
        gen_path = root / "generation_config.json"
        if gen_path.is_file():
            parsed_gen = json.loads(gen_path.read_text(encoding="utf-8"))
            if not isinstance(parsed_gen, dict):
                raise ValueError(
                    f"{gen_path}: generation_config.json must be a JSON object, got {type(parsed_gen).__name__}"
                )
            gen_raw = parsed_gen

        def _pick(key: str, default: Any = None) -> Any:
            if key in gen_raw and gen_raw[key] is not None:
                return gen_raw[key]
            if key in cfg_raw and cfg_raw[key] is not None:
                return cfg_raw[key]
            return default

        bos = _pick("bos_token_id")
        pad = _pick("pad_token_id")
        eos_raw = _pick("eos_token_id")
        return cls(
            bos_token_id=(int(bos) if bos is not None else None),
            eos_token_ids=_normalize_token_id_list(eos_raw),
            pad_token_id=(int(pad) if pad is not None else None),
            do_sample=bool(gen_raw.get("do_sample", False)),
            temperature=float(gen_raw.get("temperature", 1.0)),
            top_k=int(gen_raw.get("top_k", 50)),
            top_p=float(gen_raw.get("top_p", 1.0)),
            repetition_penalty=float(gen_raw.get("repetition_penalty", 1.0)),
            max_new_tokens=int(gen_raw.get("max_new_tokens", 128)),
        )


def _extract_special_str(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, str):
        return val
    if isinstance(val, dict) and isinstance(val.get("content"), str):
        return val["content"]
    return str(val)


def _compile_rust_tokenizer(raw_tok: Any) -> Any:
    """Return an executable Rust tokenizer across ``tokenizers`` 0.x and 1.0+."""
    if callable(getattr(raw_tok, "encode", None)):
        return raw_tok
    compile_fn = getattr(raw_tok, "compile", None)
    if callable(compile_fn):
        compiled = compile_fn()
        if callable(getattr(compiled, "encode", None)):
            return compiled
        raise TypeError(
            f"{type(raw_tok).__name__}.compile() returned {type(compiled).__name__!r} without callable .encode"
        )
    raise TypeError(
        f"Expected a Rust tokenizers Tokenizer or CompiledTokenizer with .encode() or .compile(), "
        f"got {type(raw_tok).__name__!r}"
    )


def _is_v1_compiled_tokenizer(raw_spec: Any, compiled: Any) -> bool:
    """Return ``True`` when ``compiled`` follows the ``tokenizers>=1.0`` ``CompiledTokenizer`` API."""
    return (compiled is not raw_spec) or type(compiled).__name__ == "CompiledTokenizer"


def _rust_encode_pair(
    tok: Any,
    text_a: str,
    text_b: str,
    *,
    add_special_tokens: bool = True,
    tuple_pair: bool = False,
) -> Any:
    """Encode ``(text_a, text_b)`` on Rust ``tokenizers`` 0.x (``pair=``) or 1.0+ (tuple input)."""
    if tuple_pair:
        return tok.encode((text_a, text_b), add_special_tokens=add_special_tokens)
    try:
        return tok.encode(text_a, pair=text_b, add_special_tokens=add_special_tokens)
    except TypeError as exc:
        if "pair" not in str(exc):
            raise
        return tok.encode((text_a, text_b), add_special_tokens=add_special_tokens)


class Tokenizer:
    """Ergonomic torch-free wrapper over Rust Hugging Face ``tokenizers`` + ``tokenizer_config.json``."""

    def __init__(self, inner: Any, *, config: dict[str, Any] | None = None, model_dir: Path | None = None):
        self._spec = inner
        self._tok = _compile_rust_tokenizer(inner)
        self._tuple_pair: bool = _is_v1_compiled_tokenizer(inner, self._tok)
        self.config: dict[str, Any] = dict(config or {})
        self.model_dir = model_dir
        self.chat_template: str | None = self.config.get("chat_template")
        self.bos_token: str = _extract_special_str(self.config.get("bos_token"))
        self.eos_token: str = _extract_special_str(self.config.get("eos_token"))
        self.pad_token: str = _extract_special_str(self.config.get("pad_token"))

    @classmethod
    def from_pretrained(
        cls,
        repo_or_dir: str | os.PathLike[str],
        *,
        revision: str | None = None,
        local_files_only: bool = False,
        cache_dir: str | os.PathLike[str] | None = None,
    ) -> "Tokenizer":
        try:
            from tokenizers import Tokenizer as _RustTokenizer
        except ImportError as exc:
            raise ImportError(
                "sleek.models.Tokenizer requires the Rust 'tokenizers' package (pip install tokenizers)"
            ) from exc

        root = resolve_hf_model(
            repo_or_dir, revision=revision, local_files_only=local_files_only, cache_dir=cache_dir
        )
        if root.is_file():
            tok_file = root
            mdir = root.parent
        else:
            tok_file = root / "tokenizer.json"
            mdir = root
        if not tok_file.is_file():
            raise FileNotFoundError(f"tokenizer.json not found in {mdir}")
        cfg_file = mdir / "tokenizer_config.json"
        cfg: dict[str, Any] = {}
        if cfg_file.is_file():
            parsed_tok_cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
            if not isinstance(parsed_tok_cfg, dict):
                raise ValueError(
                    f"{cfg_file}: tokenizer_config.json must be a JSON object, got {type(parsed_tok_cfg).__name__}"
                )
            cfg = parsed_tok_cfg
        return cls(_RustTokenizer.from_file(str(tok_file)), config=cfg, model_dir=mdir)

    @property
    def raw(self) -> Any:
        """Executable underlying Rust tokenizer (``Tokenizer`` on 0.x, ``CompiledTokenizer`` on 1.0+)."""
        return self._tok

    @property
    def spec(self) -> Any:
        """Editable underlying Rust tokenizer spec (pre-compile ``Tokenizer`` on 1.0+, or 0.x ``Tokenizer``)."""
        return self._spec

    @property
    def vocab_size(self) -> int:
        return int(self._tok.get_vocab_size())

    def token_to_id(self, token: str) -> int | None:
        if not isinstance(token, str):
            raise TypeError(f"token must be a str, got {type(token).__name__}")
        tid = self._tok.token_to_id(token)
        return None if tid is None else int(tid)

    def id_to_token(self, token_id: int) -> str | None:
        if isinstance(token_id, bool):
            raise TypeError(f"token_id must be an int, got {type(token_id).__name__}")
        tid = operator.index(token_id)
        if tid < 0 or tid > 0xFFFFFFFF:
            return None
        tok = self._tok.id_to_token(tid)
        return None if tok is None else str(tok)

    def encode(self, text: str, *, add_special_tokens: bool = True) -> list[int]:
        enc = self._tok.encode(text, add_special_tokens=add_special_tokens)
        ids = enc.ids if hasattr(enc, "ids") else enc
        return [int(x) for x in ids]

    def encode_pair(self, text_a: str, text_b: str, *, add_special_tokens: bool = True) -> list[int]:
        enc = _rust_encode_pair(
            self._tok,
            text_a,
            text_b,
            add_special_tokens=add_special_tokens,
            tuple_pair=self._tuple_pair,
        )
        ids = enc.ids if hasattr(enc, "ids") else enc
        return [int(x) for x in ids]

    def decode(self, token_ids: list[int] | np.ndarray, *, skip_special_tokens: bool = True) -> str:
        ids = [int(x) for x in token_ids]
        return str(self._tok.decode(ids, skip_special_tokens=skip_special_tokens))

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        *,
        add_generation_prompt: bool = True,
        tokenize: bool = False,
    ) -> str | list[int]:
        """Format chat ``messages`` using ``tokenizer_config.json``'s Jinja template (with ChatML/Llama3 fallback)."""
        rendered: str | None = None
        if self.chat_template:
            try:
                from jinja2.sandbox import ImmutableSandboxedEnvironment  # type: ignore[import-not-found]

                env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)

                def _raise_exception(msg: str):
                    raise ValueError(msg)

                env.globals["raise_exception"] = _raise_exception
                tmpl = env.from_string(self.chat_template)
                rendered = tmpl.render(
                    messages=messages,
                    bos_token=self.bos_token,
                    eos_token=self.eos_token,
                    pad_token=self.pad_token,
                    add_generation_prompt=add_generation_prompt,
                )
            except ImportError:
                rendered = None
            except Exception:
                rendered = None

        if rendered is None:
            if self.chat_template and "<|start_header_id|>" in self.chat_template:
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


def sample_next_token(
    logits_f32: np.ndarray,
    *,
    do_sample: bool = False,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 1.0,
    repetition_penalty: float = 1.0,
    past_tokens: list[int] | np.ndarray | None = None,
    rng: np.random.Generator | None = None,
) -> int:
    """Pure-NumPy next-token selector supporting greedy, repetition penalty, temperature, top-k, and top-p."""
    logits = np.asarray(logits_f32, dtype=np.float64).reshape(-1).copy()
    if repetition_penalty != 1.0 and past_tokens is not None and len(past_tokens) > 0:
        if repetition_penalty <= 0.0:
            raise ValueError(f"repetition_penalty must be > 0, got {repetition_penalty}")
        uniq = np.unique(np.asarray(past_tokens, dtype=np.int64))
        uniq = uniq[(uniq >= 0) & (uniq < logits.size)]
        vals = logits[uniq]
        logits[uniq] = np.where(vals < 0.0, vals * repetition_penalty, vals / repetition_penalty)

    if not do_sample or temperature <= 0.0:
        return int(np.argmax(logits))

    logits /= float(temperature)
    if top_k > 0 and top_k < logits.size:
        thresh = np.partition(logits, -top_k)[-top_k]
        logits = np.where(logits < thresh, -np.inf, logits)

    # Stable softmax in float64
    max_v = float(np.max(logits))
    probs = np.exp(logits - max_v)
    probs_sum = float(np.sum(probs))
    if not np.isfinite(probs_sum) or probs_sum <= 0.0:
        return int(np.argmax(logits))
    probs /= probs_sum

    if 0.0 < top_p < 1.0:
        order = np.argsort(probs)[::-1]
        sorted_p = probs[order]
        cdf = np.cumsum(sorted_p)
        # Keep tokens up to and including the first token that pushes cumulative prob >= top_p
        keep_n = int(np.searchsorted(cdf, float(top_p), side="left")) + 1
        keep_n = max(1, min(keep_n, order.size))
        kept_idx = order[:keep_n]
        kept_p = sorted_p[:keep_n]
        kept_p = kept_p / float(np.sum(kept_p))
        gen = rng if rng is not None else np.random.default_rng()
        return int(gen.choice(kept_idx, p=kept_p))

    gen = rng if rng is not None else np.random.default_rng()
    return int(gen.choice(logits.size, p=probs))
