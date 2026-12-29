# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Pure-stdlib minimum CUDA SM target classifier for PTX text.

Determines the lowest/most-portable Blackwell SM target capable of compiling a PTX
module without losing required hardware features, strictly preserving the
``sm_103f -> sm_103a`` (and ``sm_107f -> sm_107a``, ``sm_110f -> sm_110a``)
block-scaled resolution required when ``tcgen05.mma.*.block_scale`` targets
Blackwell Ultra / Rubin / Thor.
"""
from __future__ import annotations

import re
from typing import Any

from ._isa import parse_target
from ._parse import opcode_of, split_functions, statements, strip_comments

_TARGET_FMT_RE = re.compile(r"^sm_(\d+)([af]?)$")
_BLOCKSCALE_F_TO_A: dict[str, str] = {
    "sm_103f": "sm_103a",
    "sm_107f": "sm_107a",
    "sm_110f": "sm_110a",
}

_TCGEN05_RE = re.compile(r"^tcgen05\.")
_TCGEN05_BLOCK_SCALE_RE = re.compile(r"^tcgen05\.mma\b.*\.block_scale\b")
_TCGEN05_PORTABLE_BLOCK_RE = re.compile(r"\.block(?:16|32)\b")
_TCGEN05_SCALE_VEC_RE = re.compile(r"\.scale_vec::")
_TCGEN05_KIND_I8_RE = re.compile(r"^tcgen05\.mma\b.*\.kind::i8\b")
_TCGEN05_LD_RED_RE = re.compile(r"^tcgen05\.ld\.red\b")
_CVT_RS_RE = re.compile(r"^cvt\.rs\b")
_REDUX_F32_RE = re.compile(r"^redux\.sync\.[^ ]*\.f32\b")
_TRACE_MARK_RE = re.compile(r"^trace\.mark\b")
_MMA_SYNC_BLOCKSCALED_RE = re.compile(r"^mma\.sync\b.*\b(?:block_scale|kind::mxf|mxf4|mxf8)\b")


def _parse_req(target: str | None) -> tuple[str | None, int | None, str]:
    if not target:
        return None, None, ""
    t = str(target).strip()
    m = _TARGET_FMT_RE.match(t)
    if not m:
        raise ValueError(f"invalid SM target string: {target!r} (expected e.g. 'sm_100f', 'sm_103a', 'sm_120a')")
    return t, int(m.group(1)), m.group(2)


def classify_ptx_target(
    ptx_text: str,
    *,
    requested_target: str | None = None,
    block_scaled: bool | None = None,
) -> dict[str, Any]:
    """Classify the minimum compatible CUDA SM target and detected ISA features for ``ptx_text``."""
    declared_target, declared_sm, _ = parse_target(ptx_text)
    req_target, req_sm, _ = _parse_req(requested_target)
    hint_target = req_target or declared_target
    hint_sm = req_sm if req_sm is not None else declared_sm

    clean = strip_comments(ptx_text)
    has_tcgen05 = False
    has_block_scale = bool(block_scaled)
    has_arch_scale_vec = False
    has_kind_i8 = False
    has_ld_red = False
    has_cvt_rs = False
    has_redux_f32 = False
    has_trace_mark = False
    has_sm12x_blockscaled = False

    for _kind, _name, body in split_functions(clean):
        for stmt in statements(body):
            op = opcode_of(stmt)
            if _TCGEN05_RE.match(op):
                has_tcgen05 = True
                if _TCGEN05_BLOCK_SCALE_RE.match(op):
                    has_block_scale = True
                    if _TCGEN05_SCALE_VEC_RE.search(op) and not _TCGEN05_PORTABLE_BLOCK_RE.search(op):
                        has_arch_scale_vec = True
                if _TCGEN05_KIND_I8_RE.match(op):
                    has_kind_i8 = True
                if _TCGEN05_LD_RED_RE.match(op):
                    has_ld_red = True
            elif _CVT_RS_RE.match(op):
                has_cvt_rs = True
            elif _REDUX_F32_RE.match(op):
                has_redux_f32 = True
            elif _TRACE_MARK_RE.match(op):
                has_trace_mark = True
            elif _MMA_SYNC_BLOCKSCALED_RE.match(op):
                has_sm12x_blockscaled = True

    features: list[str] = []
    reasons: list[str] = []
    if has_tcgen05:
        features.append("tcgen05")
    if has_block_scale:
        features.append("tcgen05_block_scale")
    if has_arch_scale_vec:
        features.append("tcgen05_scale_vec_arch")
    if has_kind_i8:
        features.append("tcgen05_kind_i8")
    if has_ld_red:
        features.append("tcgen05_ld_red")
    if has_cvt_rs:
        features.append("cvt_rs")
    if has_redux_f32:
        features.append("redux_sync_f32")
    if has_trace_mark:
        features.append("trace_mark")
    if has_sm12x_blockscaled:
        features.append("warp_mma_blockscaled")

    # Combine minimum SM level and arch-specific `a`-suffix requirements orthogonally
    # so combined features (e.g. tcgen05.ld.red + cvt.rs.* or scale_vec::) upgrade cleanly.
    min_sm = 0
    needs_a = False

    if has_trace_mark:
        min_sm = max(min_sm, 107)
        reasons.append("trace.mark requires sm_107*")
    if has_ld_red:
        if hint_sm in (107, 110) and not has_redux_f32:
            min_sm = max(min_sm, hint_sm)
        else:
            min_sm = max(min_sm, 103)
        reasons.append("tcgen05.ld.red requires >= sm_103")
    if has_tcgen05 or has_redux_f32:
        min_sm = max(min_sm, 100)
    if has_block_scale and hint_sm in (103, 107, 110):
        needs_a = True
        min_sm = max(min_sm, hint_sm)
        if hint_target in _BLOCKSCALE_F_TO_A:
            reasons.append(f"block-scaled tcgen05 resolves {hint_target} -> {_BLOCKSCALE_F_TO_A[hint_target]}")
        elif hint_target and hint_target.endswith("a"):
            reasons.append(f"block-scaled tcgen05 preserves {hint_target}")
        else:
            reasons.append(f"block-scaled tcgen05 resolves {hint_target} -> sm_{hint_sm}a")
    if has_arch_scale_vec:
        needs_a = True
        min_sm = max(min_sm, hint_sm if hint_sm in (103, 107, 110) else 100)
        reasons.append("scale_vec:: block-scaled tcgen05 requires arch-specific `a` target")
    if has_cvt_rs:
        needs_a = True
        min_sm = max(min_sm, hint_sm if hint_sm in (103, 107) else 100)
        reasons.append("cvt.rs.* requires arch-specific `a` target")
    if has_kind_i8:
        needs_a = True
        if hint_sm == 110 and not has_redux_f32 and not has_trace_mark:
            min_sm = max(min_sm, 110)
            reasons.append("tcgen05.mma.*.kind::i8 is arch-specific (sm_110a on Thor)")
        else:
            # Preserve any higher min_sm (e.g. tcgen05.ld.red=103) so conflicting features are never downgraded.
            min_sm = max(min_sm, 100)
            reasons.append("tcgen05.mma.*.kind::i8 is arch-specific (sm_100a; removed on sm_103*/sm_107*)")

    if min_sm > 0:
        min_t = f"sm_{min_sm}{'a' if needs_a else 'f'}"
        if not reasons:
            reasons.append(f"portable datacenter Blackwell ({min_t})")
    elif has_sm12x_blockscaled or (hint_sm is not None and 120 <= hint_sm < 130):
        base_sm = 121 if hint_sm == 121 else 120
        if not has_sm12x_blockscaled and hint_target and hint_target.endswith("f"):
            needs_a = False
            min_t = f"sm_{base_sm}f"
        else:
            needs_a = True
            min_t = f"sm_{base_sm}a"
        reasons.append(f"consumer Blackwell target ({min_t})")
    else:
        min_t = "sm_100f"
        reasons.append("generic portable PTX (default sm_100f)")

    return {
        "min_target": min_t,
        "declared_target": declared_target or "",
        "requested_target": req_target or "",
        "arch_specific": needs_a or min_t.endswith("a"),
        "features": features,
        "reasons": reasons,
    }


def min_target_for_ptx(
    ptx_text: str,
    *,
    requested_target: str | None = None,
    block_scaled: bool | None = None,
) -> str:
    """Return the minimum compatible SM target string for ``ptx_text``.

    Preserves ``sm_103f -> sm_103a`` (and ``sm_107f -> sm_107a``, ``sm_110f -> sm_110a``)
    resolution whenever block-scaled ``tcgen05`` instructions are present or
    ``block_scaled=True``.
    """
    return str(
        classify_ptx_target(
            ptx_text,
            requested_target=requested_target,
            block_scaled=block_scaled,
        )["min_target"]
    )


__all__ = [
    "classify_ptx_target",
    "min_target_for_ptx",
]
