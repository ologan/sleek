# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Pure-stdlib Model Context Protocol (MCP) stdio server for ``sleek-ptx`` (``sleek-ptx mcp``).

Implements JSON-RPC 2.0 over stdio supporting BOTH:
  * ``Content-Length: N\\r\\n\\r\\n<json>`` header framing (LSP / MCP legacy framing), and
  * newline-delimited JSON-RPC (MCP 2024-11-05+ stdio transport).

Exposes 5 deterministic, read-only PTX/CUBIN verification tools with ZERO third-party dependencies:
  1. ``ptx_check``            -- static fence/TMEM/mbarrier/barrier/PDL/ISA/spill/anti-hack gate
  2. ``ptx_rules``            -- machine-readable rule catalog, hardware contracts & fix templates
  3. ``ptx_sass_stats``       -- embedded device-ELF register, stack, symbol, and SASS mix stats
  4. ``ptx_fingerprint_diff`` -- normalized PTX fingerprint & instruction-multiset diff
  5. ``verify_port_static``   -- pure-CPU static port equivalence audit between ref & port artifacts
"""
from __future__ import annotations

import json
import re
import sys
import tempfile
from pathlib import Path
from typing import Any, BinaryIO

from . import __version__
from ._check import (
    check_artifact as _check_artifact_impl,
    extract_ptx,
    fingerprint_text as _fingerprint_text_inline,
)
from ._rules import get_rule, list_rules
from .ptx_fingerprint import bag_diff
from .sass_stats import inspect_object

SUPPORTED_PROTOCOL_VERSIONS = ("2025-06-18", "2025-03-26", "2024-11-05")
DEFAULT_PROTOCOL_VERSION = "2024-11-05"

_READ_ONLY_ANNOTATIONS: dict[str, Any] = {
    "readOnlyHint": True,
    "destructiveHint": False,
    "idempotentHint": True,
    "openWorldHint": False,
}

TOOL_DEFINITIONS: tuple[dict[str, Any], ...] = (
    {
        "name": "ptx_check",
        "description": (
            "Run sleek-ptx static verification (all 27 rules: proxy fences, mbarrier counts & election, "
            "named & loop barriers, tcgen05/TMEM safety, PDL ordering & drain, target-family ISA checks, "
            "optional --anti-hack checks, and STACK spill check for binaries) on a PTX/CUBIN file or "
            "inline PTX text."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path to .ptx, .cubin, .o, .so, or .fatbin file"},
                "ptx_text": {"type": "string", "description": "Inline PTX source text (alternative to path)"},
                "strict": {"type": "boolean", "default": False, "description": "Escalate advice remarks to errors"},
                "max_stack": {
                    "type": "integer",
                    "default": 0,
                    "description": "Max allowed local stack bytes for binary objects (-1 disables)",
                },
                "pdl_entry_wait": {"type": "boolean", "default": False, "description": "Enforce PDL entry wait"},
                "pdl_expected": {
                    "type": "boolean",
                    "default": False,
                    "description": "Fail SLK-ISA-001 if griddepcontrol.wait is absent",
                },
                "anti_hack": {
                    "type": "boolean",
                    "default": False,
                    "description": "Enable opt-in SLK-AGENT-001/002 PTX integrity checks",
                },
                "rules": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional subset of SLK-* rule IDs to filter findings",
                },
                "include_sarif": {"type": "boolean", "default": False, "description": "Include SARIF 2.1.0 log"},
            },
        },
        "annotations": _READ_ONLY_ANNOTATIONS,
    },
    {
        "name": "ptx_rules",
        "description": (
            "Return the machine-readable sleek-ptx rule catalog with rule IDs, default severities, "
            "PTX ISA hardware contracts, fix templates, and failing/fixed PTX examples."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "category": {
                    "type": "string",
                    "enum": ["fence", "counts", "tcgen05", "pdl", "spill", "isa", "agent"],
                    "description": "Optional rule category filter",
                },
                "rule_id": {"type": "string", "description": "Optional single rule ID lookup (e.g. SLK-FENCE-005)"},
            },
        },
        "annotations": _READ_ONLY_ANNOTATIONS,
    },
    {
        "name": "ptx_sass_stats",
        "description": (
            "Inspect an embedded CUDA device ELF (.cubin, .o, .so, .fatbin) via cuobjdump/nvdisasm "
            "for register counts, local STACK spill bytes, SASS opcode mix, and optional ELF symbols."
        ),
        "inputSchema": {
            "type": "object",
            "required": ["path"],
            "properties": {
                "path": {"type": "string", "description": "Path to compiled CUDA binary (.cubin, .o, .so, .fatbin)"},
                "with_sass": {"type": "boolean", "default": True, "description": "Include nvdisasm SASS opcode mix"},
                "with_symbols": {
                    "type": "boolean",
                    "default": False,
                    "description": "Include cuobjdump --dump-elf-symbols table",
                },
            },
        },
        "annotations": _READ_ONLY_ANNOTATIONS,
    },
    {
        "name": "ptx_fingerprint_diff",
        "description": (
            "Compute normalized PTX fingerprints (norm, bag hashes) and register-erased instruction "
            "multiset diff between two PTX files or inline PTX strings."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "path_a": {"type": "string", "description": "Path to reference PTX file A"},
                "path_b": {"type": "string", "description": "Path to candidate PTX file B"},
                "ptx_a": {"type": "string", "description": "Inline PTX source A (alternative to path_a)"},
                "ptx_b": {"type": "string", "description": "Inline PTX source B (alternative to path_b)"},
                "limit": {"type": "integer", "default": 25, "description": "Max diff lines returned per side"},
            },
        },
        "annotations": _READ_ONLY_ANNOTATIONS,
    },
    {
        "name": "verify_port_static",
        "description": (
            "Run pure-CPU static cross-architecture port verification comparing a reference and ported "
            "PTX/CUBIN artifact across lint verdicts, spill limits, normalized fingerprints, and bag_diff."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "ref_path": {"type": "string", "description": "Reference .ptx/.cubin/.o/.so artifact path"},
                "port_path": {"type": "string", "description": "Ported .ptx/.cubin/.o/.so artifact path"},
                "ref_ptx": {"type": "string", "description": "Inline reference PTX (alternative to ref_path)"},
                "port_ptx": {"type": "string", "description": "Inline ported PTX (alternative to port_path)"},
                "strict": {"type": "boolean", "default": False, "description": "Escalate advice remarks to errors"},
                "max_stack": {"type": "integer", "default": 0, "description": "Max stack bytes for binaries"},
                "pdl_entry_wait": {"type": "boolean", "default": False, "description": "Require PDL entry wait"},
                "pdl_expected": {"type": "boolean", "default": False, "description": "Require griddepcontrol.wait"},
                "anti_hack": {"type": "boolean", "default": False, "description": "Enable --anti-hack checks"},
            },
        },
        "annotations": _READ_ONLY_ANNOTATIONS,
    },
)


def _check_artifact(
    *,
    path: str | None = None,
    ptx_text: str | None = None,
    strict: bool = False,
    max_stack: int = 0,
    pdl_entry_wait: bool = False,
    pdl_expected: bool = False,
    anti_hack: bool = False,
    rules: list[str] | None = None,
    include_sarif: bool = False,
) -> dict[str, Any]:
    rep = _check_artifact_impl(
        path=path,
        ptx_text=ptx_text,
        strict=strict,
        max_stack=max_stack,
        pdl_entry_wait=pdl_entry_wait,
        pdl_expected=pdl_expected,
        anti_hack=anti_hack,
        rules=rules,
        include_sarif=include_sarif,
    )
    out: dict[str, Any] = {
        "ok": rep["ok"],
        "verdict": rep["verdict"],
        "source": rep["source"],
        "kind": rep["kind"],
        "target": rep["target"],
        "ptx_extracted": rep["ptx_extracted"],
        "lint_verdict": rep["lint_verdict"],
        "pdl_verdict": rep["pdl_verdict"],
        "max_reg": rep["max_reg"],
        "max_stack": rep["max_stack"],
        "norm": rep["norm"],
        "bag": rep["bag"],
        "errors": rep["errors"],
        "advice": rep["advice"],
        "findings": rep["findings"],
    }
    if "sarif" in rep:
        out["sarif"] = rep["sarif"]
    return out


def _tool_ptx_check(args: dict[str, Any]) -> dict[str, Any]:
    return _check_artifact(
        path=args.get("path"),
        ptx_text=args.get("ptx_text"),
        strict=bool(args.get("strict", False)),
        max_stack=int(args.get("max_stack", 0)),
        pdl_entry_wait=bool(args.get("pdl_entry_wait", False)),
        pdl_expected=bool(args.get("pdl_expected", False)),
        anti_hack=bool(args.get("anti_hack", False)),
        rules=args.get("rules"),
        include_sarif=bool(args.get("include_sarif", False)),
    )


def _tool_ptx_rules(args: dict[str, Any]) -> dict[str, Any]:
    rule_id = args.get("rule_id")
    if rule_id is not None:
        r = get_rule(str(rule_id))
        return {"version": __version__, "count": 1, "rules": [r.to_dict()]}
    category = args.get("category")
    rules = list_rules(category=str(category) if category is not None else None)
    return {
        "version": __version__,
        "count": len(rules),
        "rules": [r.to_dict() for r in rules],
    }


def _tool_ptx_sass_stats(args: dict[str, Any]) -> dict[str, Any]:
    path = args.get("path")
    if not path:
        raise ValueError("'path' is required")
    return inspect_object(
        str(path),
        with_sass=bool(args.get("with_sass", True)),
        with_symbols=bool(args.get("with_symbols", False)),
    )


def _tool_ptx_fingerprint_diff(args: dict[str, Any]) -> dict[str, Any]:
    path_a = args.get("path_a")
    path_b = args.get("path_b")
    ptx_a = args.get("ptx_a")
    ptx_b = args.get("ptx_b")
    limit = int(args.get("limit", 25))
    if (path_a is None) == (ptx_a is None):
        raise ValueError("provide exactly one of 'path_a' or 'ptx_a'")
    if (path_b is None) == (ptx_b is None):
        raise ValueError("provide exactly one of 'path_b' or 'ptx_b'")

    text_a = Path(str(path_a)).read_text(encoding="utf-8", errors="replace") if path_a is not None else str(ptx_a)
    text_b = Path(str(path_b)).read_text(encoding="utf-8", errors="replace") if path_b is not None else str(ptx_b)
    _, norm_a, bag_a = _fingerprint_text_inline(text_a)
    _, norm_b, bag_b = _fingerprint_text_inline(text_b)

    with tempfile.TemporaryDirectory(prefix="sleek_mcp_diff_") as td:
        fa = Path(td) / "a.ptx"
        fb = Path(td) / "b.ptx"
        fa.write_text(text_a, encoding="utf-8")
        fb.write_text(text_b, encoding="utf-8")
        only_a, only_b = bag_diff(str(fa), str(fb), return_counts=True)

    return {
        "a": {"source": path_a or "inline_a.ptx", "norm": norm_a, "bag": bag_a},
        "b": {"source": path_b or "inline_b.ptx", "norm": norm_b, "bag": bag_b},
        "same_norm": bool(norm_a and norm_b and norm_a == norm_b),
        "same_bag": bool(bag_a and bag_b and bag_a == bag_b),
        "only_in_a_count": int(sum(only_a.values())),
        "only_in_b_count": int(sum(only_b.values())),
        "only_in_a": [[line, int(cnt)] for line, cnt in only_a.most_common(limit)],
        "only_in_b": [[line, int(cnt)] for line, cnt in only_b.most_common(limit)],
    }


def _tool_verify_port_static(args: dict[str, Any]) -> dict[str, Any]:
    ref_path = args.get("ref_path")
    port_path = args.get("port_path")
    ref_ptx = args.get("ref_ptx")
    port_ptx = args.get("port_ptx")
    if (ref_path is None) == (ref_ptx is None):
        raise ValueError("provide exactly one of 'ref_path' or 'ref_ptx'")
    if (port_path is None) == (port_ptx is None):
        raise ValueError("provide exactly one of 'port_path' or 'port_ptx'")

    common = {
        "strict": bool(args.get("strict", False)),
        "max_stack": int(args.get("max_stack", 0)),
        "pdl_entry_wait": bool(args.get("pdl_entry_wait", False)),
        "pdl_expected": bool(args.get("pdl_expected", False)),
        "anti_hack": bool(args.get("anti_hack", False)),
    }
    ref_rep = _check_artifact(path=ref_path, ptx_text=ref_ptx, **common)
    port_rep = _check_artifact(path=port_path, ptx_text=port_ptx, **common)

    def _get_text(p_str: str | None, inline: str | None) -> str:
        if inline is not None:
            return str(inline)
        return extract_ptx(str(p_str))

    t_ref = _get_text(ref_path, ref_ptx)
    t_port = _get_text(port_path, port_ptx)

    only_ref_cnt = 0
    only_port_cnt = 0
    only_ref_top: list[list[Any]] = []
    only_port_top: list[list[Any]] = []
    if t_ref.strip() and t_port.strip():
        with tempfile.TemporaryDirectory(prefix="sleek_mcp_vport_") as td:
            rf = Path(td) / "ref.ptx"
            pf = Path(td) / "port.ptx"
            rf.write_text(t_ref, encoding="utf-8")
            pf.write_text(t_port, encoding="utf-8")
            oa, ob = bag_diff(str(rf), str(pf), return_counts=True)
            only_ref_cnt = int(sum(oa.values()))
            only_port_cnt = int(sum(ob.values()))
            only_ref_top = [[line, int(c)] for line, c in oa.most_common(25)]
            only_port_top = [[line, int(c)] for line, c in ob.most_common(25)]

    same_norm = bool(ref_rep["norm"] and port_rep["norm"] and ref_rep["norm"] == port_rep["norm"])
    same_bag = bool(ref_rep["bag"] and port_rep["bag"] and ref_rep["bag"] == port_rep["bag"])
    passed = bool(ref_rep["ok"] and port_rep["ok"])
    if not passed:
        classification = "mismatch"
    elif same_norm and same_bag:
        classification = "bit_exact"
    else:
        classification = "within_bound"

    return {
        "passed": passed,
        "classification": classification,
        "same_norm": same_norm,
        "same_bag": same_bag,
        "only_in_ref_count": only_ref_cnt,
        "only_in_port_count": only_port_cnt,
        "only_in_ref": only_ref_top,
        "only_in_port": only_port_top,
        "ref": ref_rep,
        "port": port_rep,
    }


_TOOL_HANDLERS = {
    "ptx_check": _tool_ptx_check,
    "ptx_rules": _tool_ptx_rules,
    "ptx_sass_stats": _tool_ptx_sass_stats,
    "ptx_fingerprint_diff": _tool_ptx_fingerprint_diff,
    "verify_port_static": _tool_verify_port_static,
}


def handle_jsonrpc_message(msg: Any) -> dict[str, Any] | None:
    """Process a single decoded JSON-RPC 2.0 request/notification and return response dict (or None)."""
    if not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0":
        return {
            "jsonrpc": "2.0",
            "id": msg.get("id") if isinstance(msg, dict) else None,
            "error": {"code": -32600, "message": "Invalid Request: expected JSON-RPC 2.0 object"},
        }

    method = msg.get("method")
    req_id = msg.get("id")
    is_notification = "id" not in msg
    params = msg.get("params")
    if params is None:
        params = {}
    if not isinstance(method, str):
        if is_notification:
            return None
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32600, "message": "Invalid Request: missing string 'method'"},
        }

    # Notifications require no response per JSON-RPC 2.0 & MCP spec
    if method == "notifications/initialized" or method.startswith("notifications/"):
        return None

    if method == "ping":
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}

    if method == "initialize":
        req_ver = params.get("protocolVersion") if isinstance(params, dict) else None
        proto = req_ver if isinstance(req_ver, str) and req_ver in SUPPORTED_PROTOCOL_VERSIONS else DEFAULT_PROTOCOL_VERSION
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": proto,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": "sleek-ptx", "version": __version__},
            },
        }

    if method == "tools/list":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {"tools": list(TOOL_DEFINITIONS)},
        }

    if method == "tools/call":
        if not isinstance(params, dict) or not isinstance(params.get("name"), str):
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32602, "message": "Invalid params: expected object with string 'name'"},
            }
        tool_name = params["name"]
        tool_args = params.get("arguments")
        if tool_args is None:
            tool_args = {}
        if not isinstance(tool_args, dict):
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32602, "message": "Invalid params: 'arguments' must be an object"},
            }
        handler = _TOOL_HANDLERS.get(tool_name)
        if handler is None:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32601, "message": f"Unknown tool: {tool_name!r}"},
            }
        try:
            payload = handler(tool_args)
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(payload, indent=2)}],
                    "structuredContent": payload,
                    "isError": False,
                },
            }
        except Exception as exc:
            err_payload = {"error": str(exc), "error_type": type(exc).__name__}
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(err_payload, indent=2)}],
                    "structuredContent": err_payload,
                    "isError": True,
                },
            }

    if is_notification:
        return None
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method!r}"},
    }


_CONTENT_LENGTH_RE = re.compile(rb"^content-length\s*:\s*(\d+)\s*$", flags=re.I)


def read_frame(in_stream: BinaryIO) -> tuple[bytes | None, str]:
    """Read one MCP frame from ``in_stream``; returns ``(raw_json_bytes, mode)`` where mode is ``'lsp'`` or ``'jsonl'``."""
    while True:
        first = in_stream.readline()
        if not first:
            return None, "jsonl"
        stripped = first.strip()
        if not stripped:
            continue
        # Line-delimited JSON fallback (starts with '{' or '[')
        if stripped.startswith((b"{", b"[")):
            return stripped, "jsonl"
        # Content-Length header framing
        content_len: int | None = None
        m = _CONTENT_LENGTH_RE.match(stripped)
        if m:
            content_len = int(m.group(1))
        while True:
            hdr = in_stream.readline()
            if not hdr:
                return None, "lsp"
            h_strip = hdr.strip()
            if not h_strip:
                break
            m2 = _CONTENT_LENGTH_RE.match(h_strip)
            if m2:
                content_len = int(m2.group(1))
        if content_len is None or content_len < 0:
            raise ValueError("malformed MCP header frame: missing Content-Length")
        body = in_stream.read(content_len)
        if len(body) < content_len:
            return None, "lsp"
        return body, "lsp"


def write_frame(out_stream: BinaryIO, payload: dict[str, Any], *, mode: str = "jsonl") -> None:
    """Serialize and write one JSON-RPC response frame to ``out_stream``."""
    raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    if mode == "lsp":
        out_stream.write(f"Content-Length: {len(raw)}\r\n\r\n".encode("ascii"))
        out_stream.write(raw)
    else:
        out_stream.write(raw + b"\n")
    out_stream.flush()


def serve_stdio(
    in_stream: BinaryIO | None = None,
    out_stream: BinaryIO | None = None,
    *,
    framing: str = "auto",
) -> int:
    """Run the blocking MCP JSON-RPC 2.0 stdio server loop until EOF."""
    inp = in_stream if in_stream is not None else sys.stdin.buffer
    out = out_stream if out_stream is not None else sys.stdout.buffer

    while True:
        try:
            raw, detected_mode = read_frame(inp)
        except ValueError as exc:
            resp = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": str(exc)}}
            write_frame(out, resp, mode=("lsp" if framing == "lsp" else "jsonl"))
            continue
        if raw is None:
            return 0
        out_mode = detected_mode if framing == "auto" else framing
        try:
            msg = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            resp = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"Parse error: {exc}"}}
            write_frame(out, resp, mode=out_mode)
            continue
        reply = handle_jsonrpc_message(msg)
        if reply is not None:
            write_frame(out, reply, mode=out_mode)


__all__ = [
    "DEFAULT_PROTOCOL_VERSION",
    "SUPPORTED_PROTOCOL_VERSIONS",
    "TOOL_DEFINITIONS",
    "handle_jsonrpc_message",
    "read_frame",
    "serve_stdio",
    "write_frame",
]
