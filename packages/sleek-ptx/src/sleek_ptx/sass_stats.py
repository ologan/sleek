# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Embedded CUDA device-ELF resource and SASS inspector for DSL-built objects (`.o`, `.so`, `.cubin`).

Pure Python + standard CUDA CLI tools (`cuobjdump`, `nvdisasm`). Reads the actual device code
emitted by the product compiler (`nvidia-cutlass-dsl`), never re-assembling PTX with a mismatched
local `ptxas`.
"""
from __future__ import annotations

import re
import shutil
import struct
import subprocess
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

EM_CUDA = 190
SHT_NOBITS = 8

_RES_FUNC_RE = re.compile(r"^\s*Function\s+([^\s:]+):\s*$")
_RES_KV_RE = re.compile(r"([A-Z0-9_\[\]]+):(\d+)")
_SASS_INSN_RE = re.compile(r"/\*[0-9a-fA-F]+\*/\s+(?:@!?U?P\d+\s+)?([A-Z][A-Z0-9_.]*)")
# CUDA 13.5+ human-readable `cuobjdump --dump-elf-symbols` rows:
#   FUNC   GLOBAL  DEFAULT  ENTRY            k
#   OBJECT WEAK    DEFAULT  -             U  .nv.reservedSmem.offset0
_ELF_SYM_RE = re.compile(
    r"^\s*(FUNC|OBJECT|NOTYPE|SECTION|FILE|TLS|COMMON)\s+"
    r"(LOCAL|GLOBAL|WEAK)\s+"
    r"(DEFAULT|INTERNAL|HIDDEN|PROTECTED)\s+"
    r"(\S+)\s+"
    r"(?:([A-Z])\s+)?"
    r"(\S+)\s*$"
)

TRACKED_OPCODES = (
    "UTCHMMA",
    "UTMALDG",
    "UTMASTG",
    "LDTM",
    "STTM",
    "ELECT",
    "BAR",
    "SYNCS",
    "FENCE",
    "FENCE.VIEW.ASYNC.T",
    "MUFU",
    "FFMA",
    "FMUL",
    "FADD",
)


def extract_device_elfs(path: str | Path) -> list[bytes]:
    """Extract all 64-bit CUDA device ELF images (``e_machine == 190``) embedded in ``path``."""
    data = Path(path).read_bytes()
    out: list[bytes] = []
    # Check offset 0 too in case ``path`` is already a standalone .cubin
    i = data.find(b"\x7fELF", 0)
    while i != -1:
        if i + 0x40 <= len(data) and data[i + 4] == 2:
            e_machine = struct.unpack_from("<H", data, i + 18)[0]
            if e_machine == EM_CUDA:
                phoff, shoff = struct.unpack_from("<QQ", data, i + 0x20)
                phentsize, phnum, shentsize, shnum = struct.unpack_from("<HHHH", data, i + 0x36)
                end = max(shoff + shentsize * shnum, phoff + phentsize * phnum)
                valid = True
                for k in range(shnum):
                    off = i + shoff + k * shentsize
                    if off + 0x28 > len(data):
                        valid = False
                        break
                    typ = struct.unpack_from("<I", data, off + 4)[0]
                    o, size = struct.unpack_from("<QQ", data, off + 0x18)
                    if typ != SHT_NOBITS:
                        end = max(end, o + size)
                if valid and end >= 0x40 and i + end <= len(data):
                    out.append(data[i : i + end])
                    i = data.find(b"\x7fELF", i + end)
                    continue
        i = data.find(b"\x7fELF", i + 4)
    return out


def _parse_resource_usage(text: str) -> list[dict[str, Any]]:
    funcs: list[dict[str, Any]] = []
    cur: dict[str, Any] | None = None
    for ln in text.splitlines():
        m = _RES_FUNC_RE.match(ln)
        if m:
            cur = {"function": m.group(1), "reg": 0, "stack": 0, "shared": 0, "local": 0}
            funcs.append(cur)
            continue
        if cur is not None and "REG:" in ln:
            kv = {k: int(v) for k, v in _RES_KV_RE.findall(ln)}
            cur["reg"] = kv.get("REG", 0)
            cur["stack"] = kv.get("STACK", 0)
            cur["shared"] = kv.get("SHARED", 0)
            cur["local"] = kv.get("LOCAL", 0)
            cur["raw"] = kv
    return funcs


def _parse_sass(text: str) -> dict[str, Any]:
    total = 0
    by_root: Counter[str] = Counter()
    by_exact: Counter[str] = Counter()
    for ln in text.splitlines():
        m = _SASS_INSN_RE.search(ln)
        if not m:
            continue
        total += 1
        op = m.group(1)
        root = op.split(".", 1)[0]
        by_root[root] += 1
        by_exact[op] += 1
    tracked: dict[str, int] = {}
    for k in TRACKED_OPCODES:
        if "." in k:
            tracked[k] = int(sum(v for op, v in by_exact.items() if op == k or op.startswith(k + ".")))
        else:
            tracked[k] = int(by_root.get(k, 0))
    return {
        "total_instructions": total,
        "tracked": tracked,
        "top_opcodes": dict(by_root.most_common(20)),
    }


def parse_elf_symbols(text: str) -> list[dict[str, str]]:
    """Parse CUDA 13.5+ human-readable ``cuobjdump --dump-elf-symbols`` symbol table output."""
    syms: list[dict[str, str]] = []
    for ln in text.splitlines():
        m = _ELF_SYM_RE.match(ln)
        if not m:
            continue
        sym_type, bind, vis, section, flag, name = m.groups()
        syms.append(
            {
                "type": sym_type,
                "bind": bind,
                "visibility": vis,
                "section": section,
                "flag": flag or "",
                "name": name,
            }
        )
    return syms


def inspect_symbols(path: str | Path) -> dict[str, Any]:
    """Inspect human-readable ELF symbol tables across embedded CUDA device ELFs (CUDA 13.5+ ``cuobjdump``)."""
    p = Path(path)
    elfs = extract_device_elfs(p)
    if not elfs:
        raise RuntimeError(f"no embedded CUDA device ELF (e_machine={EM_CUDA}) found in {p}")
    cuobjdump = shutil.which("cuobjdump")
    if not cuobjdump:
        raise FileNotFoundError("cuobjdump not found in PATH")
    all_syms: list[dict[str, str]] = []
    entries: list[str] = []
    with tempfile.TemporaryDirectory(prefix="sleek_syms_") as td:
        for idx, blob in enumerate(elfs):
            cubin = Path(td) / f"dev_{idx}.cubin"
            cubin.write_bytes(blob)
            r = subprocess.run(
                [cuobjdump, "--dump-elf-symbols", str(cubin)],
                capture_output=True, text=True, check=True,
            )
            syms = parse_elf_symbols(r.stdout)
            for s in syms:
                s["cubin_index"] = str(idx)
                all_syms.append(s)
                if s["type"] == "FUNC" and s["section"] == "ENTRY":
                    entries.append(s["name"])
    return {
        "path": str(p),
        "device_elfs": len(elfs),
        "entry_kernels": entries,
        "symbol_count": len(all_syms),
        "symbols": all_syms,
    }


def inspect_object(path: str | Path, *, with_sass: bool = True, with_symbols: bool = False) -> dict[str, Any]:
    """Inspect embedded CUDA device ELF(s) inside a host `.o`, `.so`, or raw `.cubin`."""
    p = Path(path)
    elfs = extract_device_elfs(p)
    if not elfs:
        raise RuntimeError(f"no embedded CUDA device ELF (e_machine={EM_CUDA}) found in {p}")
    cuobjdump = shutil.which("cuobjdump")
    nvdisasm = shutil.which("nvdisasm")
    if not cuobjdump:
        raise FileNotFoundError("cuobjdump not found in PATH")
    if with_sass and not nvdisasm:
        raise FileNotFoundError("nvdisasm not found in PATH")

    cubin_reports: list[dict[str, Any]] = []
    max_reg = 0
    max_stack = 0
    total_insns = 0
    agg_tracked: Counter[str] = Counter()

    with tempfile.TemporaryDirectory(prefix="sleek_sass_") as td:
        for idx, blob in enumerate(elfs):
            cubin = Path(td) / f"dev_{idx}.cubin"
            cubin.write_bytes(blob)
            r_res = subprocess.run(
                [cuobjdump, "--dump-resource-usage", str(cubin)],
                capture_output=True, text=True, check=True,
            )
            funcs = _parse_resource_usage(r_res.stdout)
            for fn in funcs:
                max_reg = max(max_reg, int(fn["reg"]))
                max_stack = max(max_stack, int(fn["stack"]))
            entry: dict[str, Any] = {
                "cubin_index": idx,
                "cubin_bytes": len(blob),
                "functions": funcs,
            }
            if with_symbols:
                r_sym = subprocess.run(
                    [cuobjdump, "--dump-elf-symbols", str(cubin)],
                    capture_output=True, text=True, check=True,
                )
                entry["symbols"] = parse_elf_symbols(r_sym.stdout)
            if with_sass:
                r_dis = subprocess.run(
                    [nvdisasm, "-c", str(cubin)],
                    capture_output=True, text=True, check=True,
                )
                sass = _parse_sass(r_dis.stdout)
                entry["sass"] = sass
                total_insns += int(sass["total_instructions"])
                for k, v in sass["tracked"].items():
                    agg_tracked[k] += int(v)
            cubin_reports.append(entry)

    return {
        "path": str(p),
        "device_elfs": len(elfs),
        "max_reg": max_reg,
        "max_stack": max_stack,
        "total_instructions": total_insns,
        "tracked": {k: int(agg_tracked.get(k, 0)) for k in TRACKED_OPCODES},
        "cubins": cubin_reports,
    }
