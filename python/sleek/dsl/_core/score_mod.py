# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Declarative, differentiable algebraic expression tree for Tier-1 attention ``score_mod`` (Layer 0).

Pure Python standard library at import time (NumPy is imported lazily inside ``eval_numpy_f64``).
Supports elementwise logit transforms ``f(score, q_pos, k_pos, head, h_q)`` with:
  - Deterministic canonical JSON serialization (for ``PlanField("attn.score_mod")`` hashing),
  - Exact symbolic differentiation ``diff_score()`` with algebraic constant folding (for
    zero-extra-register SM10x backward derivative folding ``st_arr = p * df/d(score)``),
  - CuTe DSL SSA codegen shared across ``sm_120a``, ``sm_100f``/``sm_103f`` forward & backward,
  - Vectorized pure-NumPy float64 oracle evaluation.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any

from .base import EmitError, Where

_LN2 = math.log(2.0)
_INV_LN2 = 1.0 / _LN2
_VALID_VARS = frozenset({"score", "q_pos", "k_pos", "head", "h_q", "head_bias", "batch"})
_VALID_UNARY = frozenset({"neg", "abs", "tanh", "log2", "exp2"})
_VALID_BINARY = frozenset({"add", "sub", "mul", "div", "min", "max"})
_VALID_CMP = frozenset({"lt", "le", "gt", "ge", "eq", "ne"})
_VALID_BOOL = frozenset({"and", "or", "not"})


def _coerce(v: Any) -> ScoreExpr:
    if isinstance(v, ScoreExpr):
        return v
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        fv = float(v)
        if not math.isfinite(fv):
            raise EmitError(
                "E-SCORE-MOD",
                f"score_mod constant must be finite, got {v!r}",
                Where.here(),
                "use finite numeric constants inside score_mod expressions",
            )
        return Const(fv)
    raise EmitError(
        "E-SCORE-MOD",
        f"unsupported score_mod operand {v!r} ({type(v).__name__})",
        Where.here(),
        "compose score_mod from (score, q_pos, k_pos, head, h_q), finite numbers, and sleek.dsl.attention helpers",
    )


@dataclass(frozen=True)
class ScoreCond:
    """Boolean predicate over ``ScoreExpr`` values for ``where(cond, a, b)`` and ``mask_mod``.

    Supports comparisons (``<, <=, >, >=``) and boolean combinators (``&``, ``|``, ``~``).
    """

    op: str
    lhs: Any
    rhs: Any = None

    def __post_init__(self) -> None:
        if self.op not in _VALID_CMP and self.op not in _VALID_BOOL:
            raise EmitError(
                "E-SCORE-MOD",
                f"unsupported condition op {self.op!r}",
                Where.here(),
                "use <, <=, >, >=, &, |, or ~",
            )

    def __and__(self, other: ScoreCond) -> ScoreCond:
        if not isinstance(other, ScoreCond):
            raise EmitError("E-SCORE-MOD", f"& requires ScoreCond, got {type(other).__name__}", Where.here(), "")
        return ScoreCond("and", self, other)

    def __or__(self, other: ScoreCond) -> ScoreCond:
        if not isinstance(other, ScoreCond):
            raise EmitError("E-SCORE-MOD", f"| requires ScoreCond, got {type(other).__name__}", Where.here(), "")
        return ScoreCond("or", self, other)

    def __invert__(self) -> ScoreCond:
        return ScoreCond("not", self, None)

    def __bool__(self) -> bool:
        raise EmitError(
            "E-SCORE-MOD-BRANCH",
            "cannot branch with Python `if`/`and`/`or`/`not` on symbolic ScoreCond",
            Where.here(),
            "use `&`, `|`, `~` to combine masks and `where(cond, a, b)` for conditional score values",
        )

    def to_dict(self) -> dict[str, Any]:
        if self.op == "not":
            return {"op": "not", "lhs": self.lhs.to_dict()}
        return {"op": self.op, "lhs": self.lhs.to_dict(), "rhs": self.rhs.to_dict()}

    def to_canonical_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))

    @staticmethod
    def from_dict(d: dict[str, Any]) -> ScoreCond:
        op = str(d["op"])
        if op == "not":
            return ScoreCond("not", ScoreCond.from_dict(d["lhs"]), None)
        if op in ("and", "or"):
            return ScoreCond(op, ScoreCond.from_dict(d["lhs"]), ScoreCond.from_dict(d["rhs"]))
        return ScoreCond(op, ScoreExpr.from_dict(d["lhs"]), ScoreExpr.from_dict(d["rhs"]))

    @staticmethod
    def from_canonical_json(text: str) -> ScoreCond:
        try:
            data = json.loads(text)
        except Exception as exc:
            raise EmitError("E-SCORE-MOD", f"invalid attn.mask_mod JSON: {exc}", Where.here(), "pass a valid ScoreCond") from exc
        if not isinstance(data, dict):
            raise EmitError("E-SCORE-MOD", "attn.mask_mod JSON must decode to an object", Where.here(), "pass a valid ScoreCond")
        return ScoreCond.from_dict(data)


class ScoreExpr:
    """Base class for immutable algebraic attention score-modification expressions."""

    def __add__(self, other: Any) -> ScoreExpr:
        return _bin("add", self, _coerce(other))

    def __radd__(self, other: Any) -> ScoreExpr:
        return _bin("add", _coerce(other), self)

    def __sub__(self, other: Any) -> ScoreExpr:
        return _bin("sub", self, _coerce(other))

    def __rsub__(self, other: Any) -> ScoreExpr:
        return _bin("sub", _coerce(other), self)

    def __mul__(self, other: Any) -> ScoreExpr:
        return _bin("mul", self, _coerce(other))

    def __rmul__(self, other: Any) -> ScoreExpr:
        return _bin("mul", _coerce(other), self)

    def __truediv__(self, other: Any) -> ScoreExpr:
        return _bin("div", self, _coerce(other))

    def __rtruediv__(self, other: Any) -> ScoreExpr:
        return _bin("div", _coerce(other), self)

    def __neg__(self) -> ScoreExpr:
        return _un("neg", self)

    def __abs__(self) -> ScoreExpr:
        return _un("abs", self)

    def __lt__(self, other: Any) -> ScoreCond:
        return ScoreCond("lt", self, _coerce(other))

    def __le__(self, other: Any) -> ScoreCond:
        return ScoreCond("le", self, _coerce(other))

    def __gt__(self, other: Any) -> ScoreCond:
        return ScoreCond("gt", self, _coerce(other))

    def __ge__(self, other: Any) -> ScoreCond:
        return ScoreCond("ge", self, _coerce(other))

    def __bool__(self) -> bool:
        raise EmitError(
            "E-SCORE-MOD-BRANCH",
            "cannot branch with Python `if`/`and`/`or`/`not` on symbolic ScoreExpr",
            Where.here(),
            "use `where(cond, a, b)` for conditional score values instead of Python `if`",
        )

    def to_dict(self) -> dict[str, Any]:
        raise NotImplementedError

    def to_canonical_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))

    @staticmethod
    def from_dict(d: dict[str, Any]) -> ScoreExpr:
        k = d.get("k")
        if k == "var":
            return Var(str(d["name"]))
        if k == "const":
            return Const(float(d["val"]))
        if k == "un":
            return _un(str(d["op"]), ScoreExpr.from_dict(d["x"]))
        if k == "bin":
            return _bin(str(d["op"]), ScoreExpr.from_dict(d["a"]), ScoreExpr.from_dict(d["b"]))
        if k == "where":
            return WhereExpr(
                ScoreCond.from_dict(d["cond"]),
                ScoreExpr.from_dict(d["t"]),
                ScoreExpr.from_dict(d["f"]),
            )
        raise EmitError("E-SCORE-MOD", f"unknown ScoreExpr node kind {k!r}", Where.here(), "check attn.score_mod JSON")

    @staticmethod
    def from_canonical_json(text: str) -> ScoreExpr:
        try:
            data = json.loads(text)
        except Exception as exc:
            raise EmitError("E-SCORE-MOD", f"invalid attn.score_mod JSON: {exc}", Where.here(), "pass a valid ScoreExpr") from exc
        if not isinstance(data, dict):
            raise EmitError("E-SCORE-MOD", "attn.score_mod JSON must decode to an object", Where.here(), "pass a valid ScoreExpr")
        return ScoreExpr.from_dict(data)

    def diff_score(self) -> ScoreExpr:
        """Exact symbolic partial derivative ``d(self)/d(score)`` with constant folding."""
        raise NotImplementedError


@dataclass(frozen=True)
class Var(ScoreExpr):
    name: str

    def __post_init__(self) -> None:
        if self.name not in _VALID_VARS:
            raise EmitError("E-SCORE-MOD", f"unknown score_mod variable {self.name!r}", Where.here(), f"use one of {sorted(_VALID_VARS)}")

    def to_dict(self) -> dict[str, Any]:
        return {"k": "var", "name": self.name}

    def diff_score(self) -> ScoreExpr:
        return Const(1.0 if self.name == "score" else 0.0)


@dataclass(frozen=True)
class Const(ScoreExpr):
    val: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "val", float(self.val))

    def to_dict(self) -> dict[str, Any]:
        return {"k": "const", "val": self.val}

    def diff_score(self) -> ScoreExpr:
        return Const(0.0)


@dataclass(frozen=True)
class Unary(ScoreExpr):
    op: str
    x: ScoreExpr

    def __post_init__(self) -> None:
        if self.op not in _VALID_UNARY:
            raise EmitError("E-SCORE-MOD", f"unsupported unary op {self.op!r}", Where.here(), f"one of {sorted(_VALID_UNARY)}")

    def to_dict(self) -> dict[str, Any]:
        return {"k": "un", "op": self.op, "x": self.x.to_dict()}

    def diff_score(self) -> ScoreExpr:
        dx = self.x.diff_score()
        if isinstance(dx, Const) and dx.val == 0.0:
            return Const(0.0)
        if self.op == "neg":
            return _un("neg", dx)
        if self.op == "abs":
            return WhereExpr(ScoreCond("lt", self.x, Const(0.0)), _un("neg", dx), dx)
        if self.op == "tanh":
            t = _un("tanh", self.x)
            return _bin("mul", _bin("sub", Const(1.0), _bin("mul", t, t)), dx)
        if self.op == "log2":
            return _bin("div", _bin("mul", Const(_INV_LN2), dx), self.x)
        if self.op == "exp2":
            return _bin("mul", _bin("mul", Const(_LN2), _un("exp2", self.x)), dx)
        raise EmitError("E-SCORE-MOD", f"cannot differentiate unary op {self.op!r}", Where.here(), "")


@dataclass(frozen=True)
class Binary(ScoreExpr):
    op: str
    a: ScoreExpr
    b: ScoreExpr

    def __post_init__(self) -> None:
        if self.op not in _VALID_BINARY:
            raise EmitError("E-SCORE-MOD", f"unsupported binary op {self.op!r}", Where.here(), f"one of {sorted(_VALID_BINARY)}")

    def to_dict(self) -> dict[str, Any]:
        return {"k": "bin", "op": self.op, "a": self.a.to_dict(), "b": self.b.to_dict()}

    def diff_score(self) -> ScoreExpr:
        da = self.a.diff_score()
        db = self.b.diff_score()
        if isinstance(da, Const) and da.val == 0.0 and isinstance(db, Const) and db.val == 0.0:
            return Const(0.0)
        if self.op == "add":
            return _bin("add", da, db)
        if self.op == "sub":
            return _bin("sub", da, db)
        if self.op == "mul":
            return _bin("add", _bin("mul", da, self.b), _bin("mul", self.a, db))
        if self.op == "div":
            num = _bin("sub", _bin("mul", da, self.b), _bin("mul", self.a, db))
            return _bin("div", num, _bin("mul", self.b, self.b))
        if self.op == "min":
            return WhereExpr(ScoreCond("le", self.a, self.b), da, db)
        if self.op == "max":
            return WhereExpr(ScoreCond("ge", self.a, self.b), da, db)
        raise EmitError("E-SCORE-MOD", f"cannot differentiate binary op {self.op!r}", Where.here(), "")


@dataclass(frozen=True)
class WhereExpr(ScoreExpr):
    cond: ScoreCond
    t: ScoreExpr
    f: ScoreExpr

    def to_dict(self) -> dict[str, Any]:
        return {"k": "where", "cond": self.cond.to_dict(), "t": self.t.to_dict(), "f": self.f.to_dict()}

    def diff_score(self) -> ScoreExpr:
        dt = self.t.diff_score()
        df = self.f.diff_score()
        if dt == df:
            return dt
        return WhereExpr(self.cond, dt, df)


def _un(op: str, x: ScoreExpr) -> ScoreExpr:
    if isinstance(x, Const):
        v = x.val
        if op == "neg":
            return Const(-v)
        if op == "abs":
            return Const(abs(v))
        if op == "tanh":
            return Const(math.tanh(v))
        if op == "log2" and v > 0.0:
            return Const(math.log2(v))
        if op == "exp2":
            return Const(2.0 ** v)
    if op == "neg" and isinstance(x, Unary) and x.op == "neg":
        return x.x
    return Unary(op, x)


def _bin(op: str, a: ScoreExpr, b: ScoreExpr) -> ScoreExpr:
    if isinstance(a, Const) and isinstance(b, Const):
        av, bv = a.val, b.val
        if op == "add":
            return Const(av + bv)
        if op == "sub":
            return Const(av - bv)
        if op == "mul":
            return Const(av * bv)
        if op == "div" and bv != 0.0:
            return Const(av / bv)
        if op == "min":
            return Const(min(av, bv))
        if op == "max":
            return Const(max(av, bv))
    if op == "add":
        if isinstance(a, Const) and a.val == 0.0:
            return b
        if isinstance(b, Const) and b.val == 0.0:
            return a
    elif op == "sub":
        if isinstance(b, Const) and b.val == 0.0:
            return a
        if isinstance(a, Const) and a.val == 0.0:
            return _un("neg", b)
    elif op == "mul":
        if (isinstance(a, Const) and a.val == 0.0) or (isinstance(b, Const) and b.val == 0.0):
            return Const(0.0)
        if isinstance(a, Const) and a.val == 1.0:
            return b
        if isinstance(b, Const) and b.val == 1.0:
            return a
        if isinstance(a, Const) and a.val == -1.0:
            return _un("neg", b)
        if isinstance(b, Const) and b.val == -1.0:
            return _un("neg", a)
    elif op == "div":
        if isinstance(a, Const) and a.val == 0.0:
            return Const(0.0)
        if isinstance(b, Const) and b.val == 1.0:
            return a
    return Binary(op, a, b)


# Public symbolic variables & math helpers
SCORE = Var("score")
Q_POS = Var("q_pos")
K_POS = Var("k_pos")
HEAD = Var("head")
H_Q = Var("h_q")
HEAD_BIAS = Var("head_bias")
BATCH = Var("batch")


def tanh(x: Any) -> ScoreExpr:
    return _un("tanh", _coerce(x))


def log2(x: Any) -> ScoreExpr:
    return _un("log2", _coerce(x))


def exp2(x: Any) -> ScoreExpr:
    return _un("exp2", _coerce(x))


def minimum(a: Any, b: Any) -> ScoreExpr:
    return _bin("min", _coerce(a), _coerce(b))


def maximum(a: Any, b: Any) -> ScoreExpr:
    return _bin("max", _coerce(a), _coerce(b))


def clamp(x: Any, lo: Any, hi: Any) -> ScoreExpr:
    return minimum(maximum(x, lo), hi)


def where(cond: ScoreCond, a: Any, b: Any) -> ScoreExpr:
    if not isinstance(cond, ScoreCond):
        raise EmitError(
            "E-SCORE-MOD",
            f"where(cond, a, b) requires a ScoreCond comparison (e.g. q - k < 128), got {type(cond).__name__}",
            Where.here(),
            "compare symbolic ScoreExpr operands using <, <=, >, or >=",
        )
    ta, fb = _coerce(a), _coerce(b)
    if ta == fb:
        return ta
    return WhereExpr(cond, ta, fb)


_TORCH_BATCH_NAMES = frozenset({"b", "batch", "batch_idx", "b_idx"})
_TORCH_HEAD_NAMES = frozenset({"h", "head", "head_idx", "h_idx"})


def _is_torch_score_mod_sig(pos_params: list[Any]) -> bool:
    """Detect PyTorch FlexAttention ``(score, b, h, q_idx, kv_idx)`` vs Sleek ``(s, q, k, h, h_q)``."""
    if len(pos_params) < 5:
        return False
    p1 = pos_params[1].name.lower()
    p2 = pos_params[2].name.lower()
    p3 = pos_params[3].name.lower()
    p4 = pos_params[4].name.lower()
    if p1 in _TORCH_BATCH_NAMES:
        return True
    if p2 in _TORCH_HEAD_NAMES and p3.startswith("q") and p4.startswith("k"):
        return True
    return False


def _is_torch_mask_mod_sig(pos_params: list[Any]) -> bool:
    """Detect PyTorch FlexAttention ``(b, h, q_idx, kv_idx)`` vs Sleek ``(q, k, h, h_q)``."""
    if len(pos_params) < 4:
        return False
    p0 = pos_params[0].name.lower()
    p1 = pos_params[1].name.lower()
    p2 = pos_params[2].name.lower()
    p3 = pos_params[3].name.lower()
    if p0 in _TORCH_BATCH_NAMES and p1 in _TORCH_HEAD_NAMES:
        return True
    if p2.startswith("q") and p3.startswith("k"):
        return True
    return False


def trace_score_mod(fn_or_expr: Any, *, style: str = "auto") -> ScoreExpr | None:
    """Normalize a ``score_mod`` callable, ``ScoreExpr``, or canonical JSON string.

    Auto-detects both Sleek-native ``(score, q_pos, k_pos, head, h_q[, head_bias])`` and
    PyTorch FlexAttention ``(score, b, h, q_idx, kv_idx[, head_bias])`` signatures.
    """
    if fn_or_expr is None:
        return None
    if isinstance(fn_or_expr, ScoreExpr):
        return fn_or_expr
    if isinstance(fn_or_expr, str):
        return ScoreExpr.from_canonical_json(fn_or_expr)
    if callable(fn_or_expr):
        import inspect as _inspect

        sig = _inspect.signature(fn_or_expr)
        pos_params = [
            p for p in sig.parameters.values()
            if p.kind in (_inspect.Parameter.POSITIONAL_ONLY, _inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        use_torch = (style == "torch") or (style == "auto" and _is_torch_score_mod_sig(pos_params))
        if use_torch:
            if len(pos_params) >= 6:
                out = fn_or_expr(SCORE, BATCH, HEAD, Q_POS, K_POS, HEAD_BIAS)
            else:
                out = fn_or_expr(SCORE, BATCH, HEAD, Q_POS, K_POS)
        else:
            if len(pos_params) >= 6:
                out = fn_or_expr(SCORE, Q_POS, K_POS, HEAD, H_Q, HEAD_BIAS)
            else:
                out = fn_or_expr(SCORE, Q_POS, K_POS, HEAD, H_Q)
        if not isinstance(out, ScoreExpr):
            return _coerce(out)
        return out
    raise EmitError(
        "E-SCORE-MOD",
        f"score_mod must be None, a ScoreExpr, a canonical JSON string, or a callable(s, q, k, h, h_q[, bias]) / callable(score, b, h, q_idx, kv_idx), got {type(fn_or_expr).__name__}",
        Where.here(),
        "pass e.g. score_mod=lambda score, b, h, q_idx, kv_idx: score - 0.1 * abs(q_idx - kv_idx)",
    )


def trace_mask_mod(fn_or_cond: Any, *, style: str = "auto") -> ScoreCond | None:
    """Normalize a ``mask_mod`` callable, ``ScoreCond``, or canonical JSON string.

    Auto-detects both Sleek-native ``(q_pos, k_pos, head, h_q)`` and
    PyTorch FlexAttention ``(b, h, q_idx, kv_idx)`` signatures.
    """
    if fn_or_cond is None:
        return None
    if isinstance(fn_or_cond, ScoreCond):
        return fn_or_cond
    if isinstance(fn_or_cond, str):
        return ScoreCond.from_canonical_json(fn_or_cond)
    if callable(fn_or_cond):
        import inspect as _inspect

        sig = _inspect.signature(fn_or_cond)
        pos_params = [
            p for p in sig.parameters.values()
            if p.kind in (_inspect.Parameter.POSITIONAL_ONLY, _inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        use_torch = (style == "torch") or (style == "auto" and _is_torch_mask_mod_sig(pos_params))
        out = fn_or_cond(BATCH, HEAD, Q_POS, K_POS) if use_torch else fn_or_cond(Q_POS, K_POS, HEAD, H_Q)
        if not isinstance(out, ScoreCond):
            raise EmitError(
                "E-SCORE-MOD",
                f"mask_mod callable must return a ScoreCond, got {type(out).__name__}",
                Where.here(),
                "pass e.g. mask_mod=lambda b, h, q_idx, kv_idx: (kv_idx < 256) | (kv_idx <= q_idx)",
            )
        return out
    raise EmitError(
        "E-SCORE-MOD",
        f"mask_mod must be None, a ScoreCond, canonical JSON, or callable(q, k, h, h_q) / callable(b, h, q_idx, kv_idx), got {type(fn_or_cond).__name__}",
        Where.here(),
        "pass e.g. mask_mod=lambda b, h, q_idx, kv_idx: (kv_idx < 256) | (kv_idx <= q_idx)",
    )


def _walk_cond(c: ScoreCond, on_expr) -> None:
    if c.op == "not":
        _walk_cond(c.lhs, on_expr)
    elif c.op in ("and", "or"):
        _walk_cond(c.lhs, on_expr)
        _walk_cond(c.rhs, on_expr)
    else:
        on_expr(c.lhs)
        on_expr(c.rhs)


def uses_vars(expr: ScoreExpr | ScoreCond | None) -> frozenset[str]:
    if expr is None:
        return frozenset()
    out: set[str] = set()

    def _walk(e: ScoreExpr) -> None:
        if isinstance(e, Var):
            out.add(e.name)
        elif isinstance(e, Unary):
            _walk(e.x)
        elif isinstance(e, Binary):
            _walk(e.a)
            _walk(e.b)
        elif isinstance(e, WhereExpr):
            _walk_cond(e.cond, _walk)
            _walk(e.t)
            _walk(e.f)

    if isinstance(expr, ScoreCond):
        _walk_cond(expr, _walk)
    else:
        _walk(expr)
    return frozenset(out)


def uses_ops(expr: ScoreExpr | ScoreCond | None) -> frozenset[str]:
    if expr is None:
        return frozenset()
    out: set[str] = set()

    def _walk(e: ScoreExpr) -> None:
        if isinstance(e, Unary):
            out.add(e.op)
            _walk(e.x)
        elif isinstance(e, Binary):
            out.add(e.op)
            _walk(e.a)
            _walk(e.b)
        elif isinstance(e, WhereExpr):
            out.add("where")
            _walk_cond(e.cond, _walk)
            _walk(e.t)
            _walk(e.f)

    if isinstance(expr, ScoreCond):
        _walk_cond(expr, _walk)
    else:
        _walk(expr)
    return frozenset(out)


_CMP_PY = {"lt": "<", "le": "<=", "gt": ">", "ge": ">=", "eq": "==", "ne": "!="}


def emit_cute_cond(
    cond: ScoreCond,
    var_map: dict[str, str],
    *,
    float_type: str = "F32",
    prefix: str = "_mc",
    tanh_fn: str = "_tanh_approx",
    ex2_fn: str = "_ex2_hw",
    lg2_fn: str = "_lg2_approx",
) -> tuple[list[str], str]:
    """Emit CuTe DSL SSA lines computing a boolean ``ScoreCond`` expression."""
    lines: list[str] = []
    counter = [0]

    def _fresh(rhs: str) -> str:
        name = f"{prefix}_{counter[0]}"
        counter[0] += 1
        lines.append(f"{name} = {rhs}")
        return name

    def _emit_c(c: ScoreCond) -> str:
        if c.op == "not":
            sub = _emit_c(c.lhs)
            return _fresh(f"cutlass.select_({sub}, False, True)")
        if c.op == "and":
            a = _emit_c(c.lhs)
            b = _emit_c(c.rhs)
            return _fresh(f"({a} & {b})")
        if c.op == "or":
            a = _emit_c(c.lhs)
            b = _emit_c(c.rhs)
            return _fresh(f"({a} | {b})")
        ls, lv = emit_cute_expr(
            c.lhs, var_map, float_type=float_type, prefix=f"{prefix}l_{counter[0]}",
            tanh_fn=tanh_fn, ex2_fn=ex2_fn, lg2_fn=lg2_fn,
        )
        lines.extend(ls)
        rs, rv = emit_cute_expr(
            c.rhs, var_map, float_type=float_type, prefix=f"{prefix}r_{counter[0]}",
            tanh_fn=tanh_fn, ex2_fn=ex2_fn, lg2_fn=lg2_fn,
        )
        lines.extend(rs)
        return _fresh(f"({lv} {_CMP_PY[c.op]} {rv})")

    res = _emit_c(cond)
    return lines, res


def _simplify_once(expr: ScoreExpr, rules: list[str]) -> ScoreExpr:
    """Single bottom-up algebraic simplification pass preserving IEEE-754 finite semantics."""
    if isinstance(expr, (Var, Const)):
        return expr
    if isinstance(expr, Unary):
        x = _simplify_once(expr.x, rules)
        if expr.op == "neg" and isinstance(x, Unary) and x.op == "neg":
            rules.append("cancel_double_neg")
            return x.x
        if expr.op == "abs" and isinstance(x, Unary) and x.op in ("abs", "neg"):
            rules.append("fold_abs")
            return _un("abs", x.x)
        return _un(expr.op, x)
    if isinstance(expr, WhereExpr):
        t = _simplify_once(expr.t, rules)
        f = _simplify_once(expr.f, rules)
        if t == f:
            rules.append("fold_trivial_where")
            return t
        return WhereExpr(expr.cond, t, f)
    if isinstance(expr, Binary):
        a = _simplify_once(expr.a, rules)
        b = _simplify_once(expr.b, rules)
        op = expr.op
        # Division by finite non-zero constant -> multiply by reciprocal (matches codegen & unlocks const folding)
        if op == "div" and isinstance(b, Const) and b.val != 0.0 and math.isfinite(1.0 / b.val):
            rules.append("div_const_to_mul")
            op = "mul"
            b = Const(1.0 / b.val)
        # Fold sign into constant factor: (-x) * c -> x * (-c), c * (-x) -> (-c) * x
        if op == "mul":
            if isinstance(a, Unary) and a.op == "neg" and isinstance(b, Const):
                rules.append("fold_neg_const")
                a, b = a.x, Const(-b.val)
            elif isinstance(b, Unary) and b.op == "neg" and isinstance(a, Const):
                rules.append("fold_neg_const")
                a, b = Const(-a.val), b.x
            # Associative constant folding across nested products (all 4 operand orders)
            if isinstance(b, Const) and isinstance(a, Binary) and a.op == "mul":
                if isinstance(a.b, Const) and math.isfinite(a.b.val * b.val):
                    prod = a.b.val * b.val
                    if abs(prod - 1.0) <= 1e-12:
                        rules.append("cancel_reciprocal_const")
                        return a.a
                    if abs(prod + 1.0) <= 1e-12:
                        rules.append("cancel_reciprocal_const")
                        return _un("neg", a.a)
                    rules.append("fold_mul_consts")
                    return _bin("mul", a.a, Const(prod))
                if isinstance(a.a, Const) and math.isfinite(a.a.val * b.val):
                    prod = a.a.val * b.val
                    if abs(prod - 1.0) <= 1e-12:
                        rules.append("cancel_reciprocal_const")
                        return a.b
                    if abs(prod + 1.0) <= 1e-12:
                        rules.append("cancel_reciprocal_const")
                        return _un("neg", a.b)
                    rules.append("fold_mul_consts")
                    return _bin("mul", a.b, Const(prod))
            if isinstance(a, Const) and isinstance(b, Binary) and b.op == "mul":
                if isinstance(b.b, Const) and math.isfinite(a.val * b.b.val):
                    prod = a.val * b.b.val
                    if abs(prod - 1.0) <= 1e-12:
                        rules.append("cancel_reciprocal_const")
                        return b.a
                    if abs(prod + 1.0) <= 1e-12:
                        rules.append("cancel_reciprocal_const")
                        return _un("neg", b.a)
                    rules.append("fold_mul_consts")
                    return _bin("mul", b.a, Const(prod))
                if isinstance(b.a, Const) and math.isfinite(a.val * b.a.val):
                    prod = a.val * b.a.val
                    if abs(prod - 1.0) <= 1e-12:
                        rules.append("cancel_reciprocal_const")
                        return b.b
                    if abs(prod + 1.0) <= 1e-12:
                        rules.append("cancel_reciprocal_const")
                        return _un("neg", b.b)
                    rules.append("fold_mul_consts")
                    return _bin("mul", b.b, Const(prod))
            # Canonicalize constant to the RHS so CSE matches `x * c` and `c * x`
            if isinstance(a, Const) and not isinstance(b, Const):
                a, b = b, a
        elif op == "add":
            if isinstance(b, Const) and isinstance(a, Binary) and a.op == "add" and isinstance(a.b, Const):
                rules.append("fold_add_consts")
                return _bin("add", a.a, Const(a.b.val + b.val))
            if isinstance(b, Const) and isinstance(a, Binary) and a.op == "sub" and isinstance(a.b, Const):
                rules.append("fold_add_consts")
                return _bin("add", a.a, Const(b.val - a.b.val))
            if isinstance(a, Const) and not isinstance(b, Const):
                a, b = b, a
        elif op == "sub":
            if isinstance(b, Const) and isinstance(a, Binary) and a.op == "add" and isinstance(a.b, Const):
                rules.append("fold_add_consts")
                return _bin("add", a.a, Const(a.b.val - b.val))
            if isinstance(b, Const) and isinstance(a, Binary) and a.op == "sub" and isinstance(a.b, Const):
                rules.append("fold_add_consts")
                return _bin("sub", a.a, Const(a.b.val + b.val))
        elif op in ("min", "max") and a == b:
            rules.append(f"fold_idempotent_{op}")
            return a
        return _bin(op, a, b)
    return expr


def simplify_score_expr(expr: ScoreExpr) -> tuple[ScoreExpr, tuple[str, ...]]:
    """Fixed-point pure-stdlib algebraic simplification for ``ScoreExpr`` & ``diff_score()``.

    Returns ``(simplified_expr, applied_rules)`` where ``applied_rules`` is a deduplicated
    ordered tuple of rule names suitable for ``sleek.explain()``.
    """
    cur = expr
    all_rules: list[str] = []
    for _ in range(8):
        step_rules: list[str] = []
        nxt = _simplify_once(cur, step_rules)
        all_rules.extend(step_rules)
        if nxt == cur:
            break
        cur = nxt
    dedup = tuple(dict.fromkeys(all_rules))
    return cur, dedup


def _collect_nontrivial_subexprs(expr: ScoreExpr) -> list[ScoreExpr]:
    out: list[ScoreExpr] = []
    seen: set[ScoreExpr] = set()

    def _walk(e: ScoreExpr) -> None:
        if isinstance(e, (Var, Const)) or e in seen:
            return
        if isinstance(e, Unary):
            _walk(e.x)
        elif isinstance(e, Binary):
            _walk(e.a)
            _walk(e.b)
        elif isinstance(e, WhereExpr):
            _walk(e.t)
            _walk(e.f)
        seen.add(e)
        out.append(e)

    _walk(expr)
    return out


def shared_score_subexprs(first: ScoreExpr, second: ScoreExpr) -> tuple[str, ...]:
    """Return human-readable maximal shared subexpressions (e.g. ``tanh(...)``) reused by ``second``."""
    first_subs = set(_collect_nontrivial_subexprs(first))
    if not first_subs:
        return ()
    shared_nodes: list[ScoreExpr] = []
    seen: set[ScoreExpr] = set()

    def _find_maximal(e: ScoreExpr) -> None:
        if isinstance(e, (Var, Const)) or e in seen:
            return
        if e in first_subs:
            seen.add(e)
            shared_nodes.append(e)
            return
        if isinstance(e, Unary):
            _find_maximal(e.x)
        elif isinstance(e, Binary):
            _find_maximal(e.a)
            _find_maximal(e.b)
        elif isinstance(e, WhereExpr):
            _find_maximal(e.t)
            _find_maximal(e.f)

    _find_maximal(second)
    return tuple(format_score_expr(n) for n in shared_nodes)


def _emit_cute_exprs(
    exprs: tuple[ScoreExpr, ...],
    var_map: dict[str, str],
    *,
    float_type: str = "F32",
    prefix: str = "_sm",
    tanh_fn: str = "_tanh_approx",
    ex2_fn: str = "_ex2_hw",
    lg2_fn: str = "_lg2_approx",
    simplify: bool = True,
) -> tuple[list[str], list[str], tuple[str, ...]]:
    """Shared CSE SSA emitter for one or more ``ScoreExpr`` trees."""
    opt_exprs = tuple(simplify_score_expr(e)[0] if simplify else e for e in exprs)
    lines: list[str] = []
    memo: dict[ScoreExpr, str] = {}
    first_owned: set[ScoreExpr] = set()
    shared_reused: list[ScoreExpr] = []
    counter = [0]

    def _fresh(rhs: str) -> str:
        name = f"{prefix}_{counter[0]}"
        counter[0] += 1
        lines.append(f"{name} = {rhs}")
        return name

    def _emit(e: ScoreExpr, *, track_reuse: bool = False) -> str:
        if e in memo:
            if track_reuse and e in first_owned and not isinstance(e, (Var, Const)) and e not in shared_reused:
                shared_reused.append(e)
            return memo[e]
        if isinstance(e, Var):
            res = var_map[e.name]
        elif isinstance(e, Const):
            res = f"{float_type}({e.val!r})"
        elif isinstance(e, Unary):
            xv = _emit(e.x, track_reuse=track_reuse)
            if e.op == "neg":
                res = _fresh(f"-{xv}")
            elif e.op == "abs":
                res = _fresh(f"cutlass.select_({xv} < {float_type}(0.0), -{xv}, {xv})")
            elif e.op == "tanh":
                res = _fresh(f"{tanh_fn}({xv})")
            elif e.op == "log2":
                res = _fresh(f"{lg2_fn}({xv})")
            elif e.op == "exp2":
                res = _fresh(f"{ex2_fn}({xv})")
            else:
                raise EmitError("E-SCORE-MOD", f"unsupported unary op {e.op!r}", Where.here(), "")
        elif isinstance(e, Binary):
            av, bv = _emit(e.a, track_reuse=track_reuse), _emit(e.b, track_reuse=track_reuse)
            if e.op == "add":
                res = _fresh(f"({av} + {bv})")
            elif e.op == "sub":
                res = _fresh(f"({av} - {bv})")
            elif e.op == "mul":
                res = _fresh(f"({av} * {bv})")
            elif e.op == "div":
                if isinstance(e.b, Const) and e.b.val != 0.0:
                    res = _fresh(f"({av} * {float_type}({(1.0 / e.b.val)!r}))")
                else:
                    res = _fresh(f"({av} / {bv})")
            elif e.op == "min":
                res = _fresh(f"cute.arch.fmin({av}, {bv})")
            elif e.op == "max":
                res = _fresh(f"cute.arch.fmax({av}, {bv})")
            else:
                raise EmitError("E-SCORE-MOD", f"unsupported binary op {e.op!r}", Where.here(), "")
        elif isinstance(e, WhereExpr):
            clines, cvar = emit_cute_cond(
                e.cond, var_map, float_type=float_type, prefix=f"{prefix}c_{counter[0]}",
                tanh_fn=tanh_fn, ex2_fn=ex2_fn, lg2_fn=lg2_fn,
            )
            lines.extend(clines)
            tv = _emit(e.t, track_reuse=track_reuse)
            fv = _emit(e.f, track_reuse=track_reuse)
            res = _fresh(f"cutlass.select_({cvar}, {tv}, {fv})")
        else:
            raise EmitError("E-SCORE-MOD", f"unknown ScoreExpr node {type(e).__name__}", Where.here(), "")
        memo[e] = res
        return res

    outs: list[str] = []
    for idx, ex in enumerate(opt_exprs):
        outs.append(_emit(ex, track_reuse=(idx > 0)))
        if idx == 0:
            first_owned = set(memo.keys())
    return lines, outs, tuple(format_score_expr(n) for n in shared_reused)


def emit_cute_expr(
    expr: ScoreExpr,
    var_map: dict[str, str],
    *,
    float_type: str = "F32",
    prefix: str = "_sm",
    tanh_fn: str = "_tanh_approx",
    ex2_fn: str = "_ex2_hw",
    lg2_fn: str = "_lg2_approx",
    simplify: bool = True,
) -> tuple[list[str], str]:
    """Emit simplified, CSE-deduplicated CuTe DSL SSA lines computing ``expr`` in float32.

    Returns ``(statements, result_var_name)``.
    """
    lines, outs, _ = _emit_cute_exprs(
        (expr,),
        var_map,
        float_type=float_type,
        prefix=prefix,
        tanh_fn=tanh_fn,
        ex2_fn=ex2_fn,
        lg2_fn=lg2_fn,
        simplify=simplify,
    )
    return lines, outs[0]


def emit_cute_expr_pair(
    first: ScoreExpr,
    second: ScoreExpr,
    var_map: dict[str, str],
    *,
    float_type: str = "F32",
    prefix: str = "_sm",
    tanh_fn: str = "_tanh_approx",
    ex2_fn: str = "_ex2_hw",
    lg2_fn: str = "_lg2_approx",
    simplify: bool = True,
) -> tuple[list[str], str, str, tuple[str, ...]]:
    """Emit simplified CuTe DSL SSA for ``(first, second)`` sharing one CSE table.

    Used by attention backward emitters so ``score_mod`` recomputation and ``diff_score()``
    evaluate shared subexpressions (such as ``tanh(...)`` or ``exp2(...)``) only once.
    Returns ``(statements, first_var, second_var, shared_subexprs)``.
    """
    lines, outs, shared = _emit_cute_exprs(
        (first, second),
        var_map,
        float_type=float_type,
        prefix=prefix,
        tanh_fn=tanh_fn,
        ex2_fn=ex2_fn,
        lg2_fn=lg2_fn,
        simplify=simplify,
    )
    return lines, outs[0], outs[1], shared


_BIN_PREC = {"add": 10, "sub": 10, "mul": 20, "div": 20}
_BIN_SYM = {"add": "+", "sub": "-", "mul": "*", "div": "/"}


def _fmt_const(v: float) -> str:
    if v == int(v) and abs(v) < 1e9:
        return f"{v:.1f}"
    return f"{v:.6g}"


def format_score_expr(expr: ScoreExpr, _parent_prec: int = 0) -> str:
    """Render a symbolic ``ScoreExpr`` as clean human-readable infix math for ``explain()``."""
    if isinstance(expr, Var):
        return expr.name
    if isinstance(expr, Const):
        return _fmt_const(expr.val)
    if isinstance(expr, Unary):
        if expr.op == "neg":
            inner = format_score_expr(expr.x, 30)
            s = f"-{inner}"
            return f"({s})" if _parent_prec > 30 else s
        return f"{expr.op}({format_score_expr(expr.x, 0)})"
    if isinstance(expr, Binary):
        if expr.op in ("min", "max"):
            return f"{expr.op}({format_score_expr(expr.a, 0)}, {format_score_expr(expr.b, 0)})"
        prec = _BIN_PREC[expr.op]
        a_s = format_score_expr(expr.a, prec)
        b_prec = prec + 1 if expr.op in ("sub", "div") else prec
        b_s = format_score_expr(expr.b, b_prec)
        s = f"{a_s} {_BIN_SYM[expr.op]} {b_s}"
        return f"({s})" if prec < _parent_prec else s
    if isinstance(expr, WhereExpr):
        return (
            f"where({format_score_cond(expr.cond)}, "
            f"{format_score_expr(expr.t, 0)}, {format_score_expr(expr.f, 0)})"
        )
    return repr(expr)


def format_score_cond(cond: ScoreCond, _parent_prec: int = 0) -> str:
    """Render a symbolic ``ScoreCond`` predicate as clean human-readable infix syntax."""
    if cond.op == "not":
        return f"~({format_score_cond(cond.lhs, 30)})"
    if cond.op == "and":
        s = f"{format_score_cond(cond.lhs, 20)} & {format_score_cond(cond.rhs, 20)}"
        return f"({s})" if _parent_prec > 20 else s
    if cond.op == "or":
        s = f"{format_score_cond(cond.lhs, 10)} | {format_score_cond(cond.rhs, 10)}"
        return f"({s})" if _parent_prec > 10 else s
    s = f"{format_score_expr(cond.lhs, 0)} {_CMP_PY[cond.op]} {format_score_expr(cond.rhs, 0)}"
    return f"({s})" if _parent_prec > 0 else s


__all__ = [
    "ScoreCond",
    "ScoreExpr",
    "Var",
    "Const",
    "Unary",
    "Binary",
    "WhereExpr",
    "SCORE",
    "Q_POS",
    "K_POS",
    "HEAD",
    "H_Q",
    "HEAD_BIAS",
    "BATCH",
    "tanh",
    "log2",
    "exp2",
    "minimum",
    "maximum",
    "clamp",
    "where",
    "trace_score_mod",
    "trace_mask_mod",
    "format_score_expr",
    "format_score_cond",
    "uses_vars",
    "uses_ops",
    "simplify_score_expr",
    "shared_score_subexprs",
    "emit_cute_expr",
    "emit_cute_expr_pair",
    "emit_cute_cond",
]
