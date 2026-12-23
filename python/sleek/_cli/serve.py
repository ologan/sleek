# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""CLI command for ``sleek serve`` / ``python -m sleek serve`` (OpenAI-compatible HTTP/SSE server)."""
from __future__ import annotations

import argparse
import signal
import sys
import threading
from typing import Any

__all__ = ["add_serve_subparser", "cmd_serve"]


def add_serve_subparser(sub: argparse._SubParsersAction) -> argparse.ArgumentParser:
    p = sub.add_parser(
        "serve",
        help="Serve a Hugging Face CausalLM over an OpenAI-compatible HTTP/SSE API (zero PyTorch)",
    )
    p.add_argument("model", help="Hugging Face repo ID (e.g. HuggingFaceTB/SmolLM2-135M) or local model directory")
    p.add_argument("--host", default="127.0.0.1", help="Bind host address (default: 127.0.0.1)")
    p.add_argument("--port", type=int, default=8000, help="Bind TCP port (default: 8000; 0 for ephemeral)")
    p.add_argument(
        "--weights-dtype",
        choices=("bf16", "nvfp4", "nf4"),
        default="bf16",
        help="Linear weight storage dtype: bf16 (default), nvfp4, or nf4 (W4A16)",
    )
    p.add_argument("--max-batch", type=int, default=8, help="Maximum concurrent active sequences (default: 8)")
    p.add_argument("--num-blocks", type=int, default=256, help="Total physical paged-KV blocks (default: 256)")
    p.add_argument(
        "--block-size",
        type=int,
        choices=(16, 32, 64),
        default=16,
        help="Tokens per physical KV block (default: 16)",
    )
    p.add_argument(
        "--max-prefill-chunk",
        type=int,
        default=256,
        help="Maximum prompt tokens per chunked prefill step (default: 256)",
    )
    p.add_argument(
        "--dual-die",
        action="store_true",
        help="Enable dual-die / GreenContext prefill-decode SM isolation (graceful fallback on single-die GPUs)",
    )
    p.add_argument("--no-graph", action="store_true", help="Disable batched decode CUDAGraph capture (run eager)")
    p.add_argument(
        "--local-files-only",
        action="store_true",
        help="Resolve model only from local filesystem or HF cache without network downloads",
    )
    p.add_argument(
        "--api-key",
        default=None,
        help="Require 'Authorization: Bearer <KEY>' on /v1/* endpoints (keeps /health open)",
    )
    p.add_argument("--target", default=None, help="Optional Blackwell PTX target override (e.g. sm_120a, sm_100f)")
    return p


def _format_startup_banner(base_url: str, info: dict[str, Any], *, has_api_key: bool) -> str:
    dtype_s = str(info.get("weights_dtype", "bf16"))
    ratio = info.get("linear_compression_ratio", 1.0)
    if dtype_s != "bf16" and isinstance(ratio, (int, float)) and ratio > 1.0:
        dtype_s = f"{dtype_s} ({ratio:.2f}x linear compression)"
    graph_s = "CUDAGraph (batched decode)" if info.get("use_graph") else "eager (--no-graph)"
    auth_s = "Bearer API key required on /v1/*" if has_api_key else "open (no API key)"
    lines = [
        "Sleek OpenAI-Compatible Serving Server (zero PyTorch, stdlib HTTP/SSE)",
        f"  Model:       {info.get('model')} ({info.get('tokenizer')}, vocab={info.get('vocab_size')})",
        f"  Weights:     {dtype_s}",
        f"  Warm start:  {info.get('warm_start_s', 0.0):.3f}s",
        f"  Decode mode: {graph_s}",
        f"  KV cache:    {info.get('num_blocks')} blocks x {info.get('block_size')} tok "
        f"({info.get('kv_capacity_tokens'):,} tok capacity, max_batch={info.get('max_batch')})",
        f"  Auth:        {auth_s}",
    ]
    notice = info.get("dual_die_notice")
    if notice:
        lines.append(f"  Locality:    {notice}")
    lines.extend(
        [
            f"  Listening:   {base_url}",
            f"  Endpoints:   GET  {base_url}/health",
            f"               GET  {base_url}/v1/models",
            f"               GET  {base_url}/metrics  (or ?format=json)",
            f"               POST {base_url}/v1/completions",
            f"               POST {base_url}/v1/chat/completions",
        ]
    )
    return "\n".join(lines)


def cmd_serve(args: argparse.Namespace) -> int:
    from sleek.models.server import create_server_from_pretrained

    try:
        server, startup_info = create_server_from_pretrained(
            args.model,
            host=args.host,
            port=args.port,
            weights_dtype=args.weights_dtype,
            max_batch=args.max_batch,
            num_blocks=args.num_blocks,
            block_size=args.block_size,
            max_prefill_chunk=args.max_prefill_chunk,
            dual_die=bool(args.dual_die),
            use_graph=not bool(args.no_graph),
            local_files_only=bool(args.local_files_only),
            api_key=args.api_key,
            target=args.target,
        )
    except Exception as exc:
        print(f"sleek serve: startup failed: {exc}", file=sys.stderr)
        return 1

    shutdown_evt = threading.Event()
    prev_sigterm = None
    can_signal = threading.current_thread() is threading.main_thread()

    def _on_sigterm(_signum: int, _frame: Any) -> None:
        shutdown_evt.set()

    if can_signal and hasattr(signal, "SIGTERM"):
        prev_sigterm = signal.getsignal(signal.SIGTERM)
        signal.signal(signal.SIGTERM, _on_sigterm)

    exit_code = 0
    try:
        try:
            server.start()
        except (OSError, RuntimeError) as exc:
            print(f"sleek serve: failed to start server: {exc}", file=sys.stderr)
            exit_code = 1
        else:
            print(
                _format_startup_banner(server.base_url, startup_info, has_api_key=bool(args.api_key)),
                flush=True,
            )
            while not shutdown_evt.wait(timeout=0.5):
                pass
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()
        if can_signal and prev_sigterm is not None and hasattr(signal, "SIGTERM"):
            signal.signal(signal.SIGTERM, prev_sigterm)
    return exit_code
