# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Declarative Checks Table for all user-facing and internal error codes.

Single source of truth generating the error-code table in ``docs/dsl/LANGUAGE.md`` §8.
Pure Python (Layer L0).
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CheckRule:
    code: str
    category: str       # "surface" | "expr" | "plan" | "rewrite" | "lock" | "internal"
    meaning: str
    user_facing: bool = True
    fix_pattern: str = ""


CHECK_TABLE: tuple[CheckRule, ...] = (
    # ---- Surface / typing / structure
    CheckRule("E-DIM", "surface", "not a dim; bad typical extent; `.major`/`.along` names a dim the tensor does not have"),
    CheckRule("E-TYPE", "surface", "not a tensor type; store into an input; untyped math-form parameter or output"),
    CheckRule("E-NAME", "surface", "a name declared twice; an epilogue result that does not exist; two unnamed values (math form)"),
    CheckRule("E-BLOCK", "surface", "a block-scaled type the emitter cannot build (supported: operands MX8/MXFP4/NVFP4, outputs MX8/MXFP4, free-family MX8)"),
    CheckRule("E-DTYPE", "surface", "operands of different types; no MMA for operand types; unsupported dtype for op"),
    CheckRule("E-EXTENT", "surface", "operands sharing no/two dims; epilogue input or output not shaped like the product; mismatched inner dims"),
    CheckRule("E-LAYOUT", "surface", "an operand not contiguous along the reduction dim, or batch dim placed innermost"),
    CheckRule("E-FAMILY", "surface", "out-of-family construct (second product/epilogue, product of computed value, non-tap reduction in GEMM epilogue)"),
    CheckRule("E-ARCH", "surface", "an op or feature the target architecture lacks (e.g. tcgen05 on sm_120a, warp_mma on sm_100f)"),
    CheckRule("E-DOMAIN", "surface", "`domains=` / `p.domain` naming an unknown input, invalid tensor domain, or non-numeric scalar domain"),
    CheckRule("E-INPLACE", "surface", "invalid in-place pair (input unread, output unstored, mismatched dtype/dims/major, or unsupported family)"),
    CheckRule("E-TAP", "surface", "tap target not an FP32 scalar or reduce op other than `absmax`"),
    CheckRule("E-ROUND2", "surface", "storing a value of one 16-bit dtype into another (would round twice)"),
    CheckRule("E-PICK", "surface", "`ex.pick` without a plain product, non-integer index, or non-FP32 target"),
    CheckRule("E-TARGET", "surface", "unknown target architecture name"),
    # ---- Expression tree (expr.py)
    CheckRule("E-EXPR-DTYPE", "expr", "arithmetic on non-float value (integers are not widened); unsupported tensor dtype in `fuse`"),
    CheckRule("E-EXPR-ROUND2", "expr", "narrowing `cast` (use `round_to`); `round_to` of an already-rounded value"),
    CheckRule("E-EXPR-ROUNDTO", "expr", "`round_to` to anything other than bf16/f16"),
    CheckRule("E-EXPR-AXIS", "expr", "reduction axis not -1 or None; `keepdims` with `axis=None`; reducing a row value over everything"),
    CheckRule("E-EXPR-BOOL", "expr", "traced value used as Python truth value; comparison used as a number (select with `ex.where`)"),
    CheckRule("E-EXPR-CONST", "expr", "math function applied to Python constant only (compute in Python)"),
    CheckRule("E-EXPR-POW", "expr", "non-integer exponent in `**`"),
    CheckRule("E-EXPR-BLOCK", "expr", "invalid `ex.blocks` (non-full value, non-power-of-two n, arithmetic on blocks, unsupported block reduction)"),
    CheckRule("E-EXPR-PICK", "expr", "invalid `ex.pick` (non-full FP32 value, non-int32/int64 row index, or arithmetic on pick result)"),
    CheckRule("E-EXPR-PAIR", "expr", "invalid `ex.pairs` / `ex.interleave` usage or mixing pair-grid with full-size values"),
    CheckRule("E-EXPR-AT", "expr", "invalid `ex.at` small-row column lookup"),
    CheckRule("E-EXPR-SEG", "expr", "invalid `ex.segsum` segmented reduction operands"),
    CheckRule("E-EXPR-RESULT", "expr", "epilogue returns a Python value instead of a traced expression"),
    CheckRule("E-EXPR-OUT", "expr", "epilogue returns an unrounded 16-bit value or `fuse` has mixed float input dtypes without `out=`"),
    CheckRule("E-EXPR-TYPE", "expr", "unsupported operand type, non-boolean `ex.where` condition, or cast to non-float"),
    CheckRule("E-EXPR-EMIT", "expr", "expression op has no CuTe DSL spelling in this emitter context"),
    CheckRule("E-GRAD", "expr", "unsupported derivative in `grad.vjp` (e.g. `round_to`, global max/min, or unused input)"),
    # ---- Planning, selection, rewrites, contracts, schedules
    CheckRule("E-PIN", "plan", "pinned field does not exist, violates legal domain, or fails a cross-field constraint"),
    CheckRule("E-SCHEDULE", "plan", "unknown or unsupported tile_schedule value"),
    CheckRule("E-SHAPE", "plan", "refused schedule combination (e.g. pingpong with BF16, invalid symmetric precondition, unsupported tile)"),
    CheckRule("E-SMEM", "plan", "plan exceeds target shared-memory capacity (often caused by pinned stage count)"),
    CheckRule("E-QUANT-VIA", "plan", "unknown quantiser mechanism or invalid 4-bit/unrounded smem quantiser"),
    CheckRule("E-QUANT-ROUND", "plan", "quantising a value rounded to something other than bf16"),
    CheckRule("E-VALUES", "plan", "value node mixing incompatible input load forms"),
    CheckRule("E-SOFTMAX-ORDER", "plan", "invalid `SoftmaxOrder` specification on `ex.row_softmax` or `ex.attention`"),
    CheckRule("E-ATTN-VARIANT", "plan", "invalid `AttentionVariant` configuration or unsupported feature combination"),
    CheckRule("E-ATTN-CONFLICT", "plan", "conflicting attention options or unsupported feature combination"),
    CheckRule("E-ATTN-CAUSAL-SCALE-LEAK", "plan", "causal FP8 attention with future-token-coupled V scale requires `bf16_diagonal_band=True` or safe V scaling"),
    CheckRule("E-SCORE-MOD", "plan", "invalid declarative `score_mod` or `mask_mod` expression"),
    CheckRule("E-SCORE-MOD-BRANCH", "plan", "unsupported control-flow branch inside declarative `score_mod` or `mask_mod`"),
    CheckRule("E-TMEM", "plan", "tensor memory (`tmem`) column allocation exceeds target capacity or alignment"),
    CheckRule("E-WS", "plan", "warp-specialized `tcgen05` schedule violation (register pool, TMEM budget, SMEM cap, deadlock, or aliasing)"),
    CheckRule("E-SELECT", "plan", "unambiguous kernel selection table matched zero or multiple `KernelRule`s"),
    CheckRule("E-CONTRACT", "rewrite", "undeclared `OPT_CONTRACT`, unknown contract name, or declared contract with zero rules fired"),
    CheckRule("E-REWRITE", "rewrite", "unknown rewrite rule name in `rewrite.rules`"),
    CheckRule("E-INTERP", "plan", "interpreter lacks an op or required input"),
    CheckRule("E-DIAGNOSTIC", "verify", "diagnostic plan field set; diagnostic kernels write alternate outputs and cannot be verified or recorded"),
    # ---- Locks
    CheckRule("E-LOCK", "lock", "committed lock file differs from live plan default"),
    CheckRule("E-LOCK-NEW", "lock", "live plan introduced a new field absent from the committed lock"),
    CheckRule("E-LOCK-GONE", "lock", "committed lock contains a field removed from the live plan"),
    CheckRule("E-LOCK-SCHEMA", "lock", "lock file schema version is older than current `LOCK_SCHEMA`"),
    CheckRule("E-LOCK-MISSING", "lock", "`sleek.hosted`: catalog keeps locks (`LOCKS`) but has none for the program"),
    # ---- Internal / generator invariant guards
    CheckRule("E-PROV", "internal", "plan rule labelled `derived` read a reference constant or `measured` lacked valid `evidence_card`", user_facing=False),
    CheckRule("E-SYNC", "internal", "emitted classic kernel synchronisation differs from declared schedule", user_facing=False),
    CheckRule("E-SCHEMA", "internal", "PlanSchema definition error (no default rule matched or missing family schema)", user_facing=False),
    CheckRule("E-SCHEMA-CYCLE", "internal", "cyclic field dependency detected in PlanSchema DAG", user_facing=False),
    CheckRule("E-PLAN", "internal", "internal plan check failure on lowered IR", user_facing=False),
    CheckRule("E-PLAN-EPI", "internal", "internal epilogue plan invariant failure on lowered IR", user_facing=False),
    CheckRule("E-PLAN-TILE", "internal", "internal tile plan invariant failure on lowered IR", user_facing=False),
    CheckRule("E-SCALES", "internal", "internal scale-tensor invariant failure on lowered IR", user_facing=False),
    CheckRule("E-MMA-OP", "internal", "internal MMA op invariant failure on lowered IR", user_facing=False),
    CheckRule("E-TILE", "internal", "internal tile invariant failure on lowered IR", user_facing=False),
    CheckRule("E-ROLE", "internal", "internal role invariant failure on lowered IR", user_facing=False),
    CheckRule("E-FILL", "internal", "internal channel fill invariant failure on lowered IR", user_facing=False),
    CheckRule("E-STORE", "internal", "internal store invariant failure on lowered IR", user_facing=False),
    CheckRule("E-QUANT-DTYPE", "internal", "internal quantise dtype invariant failure on lowered IR", user_facing=False),
    CheckRule("E-QUANT-SCALES", "internal", "internal quantise scale invariant failure on lowered IR", user_facing=False),
    CheckRule("E-REGS", "internal", "internal register-budget invariant failure on lowered IR", user_facing=False),
    CheckRule("E-EMIT", "internal", "emitted sink field and value count mismatch", user_facing=False),
)

CHECK_BY_CODE: dict[str, CheckRule] = {r.code: r for r in CHECK_TABLE}

TABLE_BEGIN = "<!-- BEGIN GENERATED ERROR TABLE (sleek/dsl/_core/check_table.py) -->"
TABLE_END = "<!-- END GENERATED ERROR TABLE -->"


def render_error_table_markdown() -> str:
    """Render the canonical Markdown error-code table for ``docs/dsl/LANGUAGE.md`` §8."""
    lines = [
        TABLE_BEGIN,
        "| code | category | meaning |",
        "|---|---|---|",
    ]
    for r in CHECK_TABLE:
        cat = r.category if r.user_facing else f"{r.category} (guard)"
        lines.append(f"| `{r.code}` | {cat} | {r.meaning} |")
    lines.append(TABLE_END)
    return "\n".join(lines)
