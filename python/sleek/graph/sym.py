# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Symbolic host-side tracing primitives (``SymInt``, ``SymPtr``, ``SymTensor``) and guard isolation.

Pure-Python stdlib core (zero CUDA/driver imports) that compiles symbolic expressions and boolean
guards into flat bytecode for ``sleek._native.NativePatchExecutor``.
"""
from __future__ import annotations

import contextlib
import math
import threading
from dataclasses import dataclass, field
from typing import Any

# Opcode constants shared with crates/sleek-native/src/graph_ops.rs
OP_CONST = 0
OP_INPUT_DIM = 1
OP_INPUT_STRIDE = 2
OP_INPUT_PTR = 3
OP_INPUT_SCALAR_I64 = 4
OP_SLOT_PTR = 5
OP_ADD = 10
OP_SUB = 11
OP_MUL = 12
OP_FLOORDIV = 13
OP_CEILDIV = 14
OP_MOD = 15
OP_MIN = 16
OP_MAX = 17
OP_ALIGN_UP = 18
OP_SHL = 19
OP_SHR = 20
OP_BITAND = 21

GUARD_EQ = 0
GUARD_NE = 1
GUARD_LT = 2
GUARD_LE = 3
GUARD_GT = 4
GUARD_GE = 5
GUARD_DIVISIBLE = 6
GUARD_PTR_ALIGNED = 7
GUARD_INT32_BOUNDS = 8
GUARD_PINNED_PTR_EQ = 9


class UnsafeConcretizationError(RuntimeError):
    """Raised during strict symbolic tracing when an op silently reads a concrete int or device pointer."""


class ParameterizationError(RuntimeError):
    """Raised when a captured graph node cannot be safely parameterized (e.g. unattributed byte diff)."""


_TRACE_TLS = threading.local()


def active_trace() -> SymTraceContext | None:
    """Return the active ``SymTraceContext`` on this thread, or ``None``."""
    stack: list[SymTraceContext] | None = getattr(_TRACE_TLS, "stack", None)
    return stack[-1] if stack else None


def _as_sym_int(v: int | SymInt) -> SymInt:
    if isinstance(v, SymInt):
        return v
    if isinstance(v, bool) or not isinstance(v, int):
        raise TypeError(f"Expected int or SymInt, got {type(v).__name__}")
    return SymInt.const(v)


def _eval_binop(op: int, a: int, b: int) -> int:
    if op == OP_ADD:
        return a + b
    if op == OP_SUB:
        return a - b
    if op == OP_MUL:
        return a * b
    if op == OP_FLOORDIV:
        if b == 0:
            raise ZeroDivisionError("division by zero in SymInt")
        return a // b
    if op == OP_CEILDIV:
        if b <= 0:
            raise ValueError(f"ceil_div requires positive divisor, got {b}")
        return 0 if a <= 0 else (a + b - 1) // b
    if op == OP_MOD:
        if b == 0:
            raise ZeroDivisionError("modulo by zero in SymInt")
        return a % b
    if op == OP_MIN:
        return a if a < b else b
    if op == OP_MAX:
        return a if a > b else b
    if op == OP_ALIGN_UP:
        if b <= 0:
            raise ValueError(f"align_up requires positive alignment, got {b}")
        return 0 if a <= 0 else ((a + b - 1) // b) * b
    if op == OP_SHL:
        return a << b
    if op == OP_SHR:
        return a >> b
    if op == OP_BITAND:
        return a & b
    raise ValueError(f"unknown SymInt binop {op}")


_BINOP_SYM = {
    OP_ADD: "+",
    OP_SUB: "-",
    OP_MUL: "*",
    OP_FLOORDIV: "//",
    OP_CEILDIV: "ceil_div",
    OP_MOD: "%",
    OP_MIN: "min",
    OP_MAX: "max",
    OP_ALIGN_UP: "align_up",
    OP_SHL: "<<",
    OP_SHR: ">>",
    OP_BITAND: "&",
}


class SymInt:
    """Symbolic integer expression carrying a concrete ``hint`` for capture-time control flow."""

    __slots__ = ("op", "arg0", "arg1", "hint", "name", "_uses_slot")

    def __init__(
        self,
        op: int,
        arg0: Any,
        arg1: Any,
        hint: int,
        *,
        name: str = "",
        uses_slot: bool | None = None,
    ) -> None:
        self.op = int(op)
        self.arg0 = arg0
        self.arg1 = arg1
        self.hint = int(hint)
        self.name = name
        if uses_slot is not None:
            self._uses_slot = bool(uses_slot)
        elif op == OP_SLOT_PTR:
            self._uses_slot = True
        elif isinstance(arg0, SymInt) or isinstance(arg1, SymInt):
            self._uses_slot = bool(
                (isinstance(arg0, SymInt) and arg0._uses_slot)
                or (isinstance(arg1, SymInt) and arg1._uses_slot)
            )
        else:
            self._uses_slot = False

    @classmethod
    def const(cls, value: int) -> SymInt:
        v = int(value)
        return cls(OP_CONST, v, 0, v, name=str(v), uses_slot=False)

    @classmethod
    def input_dim(cls, flat_idx: int, hint: int, *, name: str = "") -> SymInt:
        return cls(OP_INPUT_DIM, int(flat_idx), 0, int(hint), name=name or f"dim[{flat_idx}]", uses_slot=False)

    @classmethod
    def input_stride(cls, flat_idx: int, hint: int, *, name: str = "") -> SymInt:
        return cls(OP_INPUT_STRIDE, int(flat_idx), 0, int(hint), name=name or f"stride[{flat_idx}]", uses_slot=False)

    @classmethod
    def input_ptr(cls, input_idx: int, hint: int, *, name: str = "") -> SymInt:
        return cls(OP_INPUT_PTR, int(input_idx), 0, int(hint), name=name or f"ptr[{input_idx}]", uses_slot=False)

    @classmethod
    def input_scalar(cls, scalar_idx: int, hint: int, *, name: str = "") -> SymInt:
        return cls(
            OP_INPUT_SCALAR_I64,
            int(scalar_idx),
            0,
            int(hint),
            name=name or f"scalar[{scalar_idx}]",
            uses_slot=False,
        )

    @classmethod
    def slot_ptr(cls, slot_idx: int, hint: int, *, name: str = "") -> SymInt:
        return cls(OP_SLOT_PTR, int(slot_idx), 0, int(hint), name=name or f"slot[{slot_idx}]", uses_slot=True)

    @property
    def is_const(self) -> bool:
        return self.op == OP_CONST

    @property
    def uses_slot(self) -> bool:
        return self._uses_slot

    def _bin(self, op: int, other: int | SymInt, *, reverse: bool = False) -> SymInt:
        rhs = _as_sym_int(other)
        lhs = rhs if reverse else self
        rhs_eff = self if reverse else rhs
        if lhs.is_const and rhs_eff.is_const:
            return SymInt.const(_eval_binop(op, lhs.hint, rhs_eff.hint))
        # Algebraic identities
        if op == OP_ADD:
            if lhs.is_const and lhs.hint == 0:
                return rhs_eff
            if rhs_eff.is_const and rhs_eff.hint == 0:
                return lhs
        elif op == OP_SUB:
            if rhs_eff.is_const and rhs_eff.hint == 0:
                return lhs
        elif op == OP_MUL:
            if (lhs.is_const and lhs.hint == 0) or (rhs_eff.is_const and rhs_eff.hint == 0):
                return SymInt.const(0)
            if lhs.is_const and lhs.hint == 1:
                return rhs_eff
            if rhs_eff.is_const and rhs_eff.hint == 1:
                return lhs
        elif op in (OP_FLOORDIV, OP_CEILDIV) and rhs_eff.is_const and rhs_eff.hint == 1:
            return lhs
        elif op == OP_ALIGN_UP and rhs_eff.is_const and rhs_eff.hint == 1:
            return lhs
        return SymInt(op, lhs, rhs_eff, _eval_binop(op, lhs.hint, rhs_eff.hint))

    def __add__(self, other: int | SymInt) -> SymInt:
        return self._bin(OP_ADD, other)

    def __radd__(self, other: int | SymInt) -> SymInt:
        return self._bin(OP_ADD, other, reverse=True)

    def __sub__(self, other: int | SymInt) -> SymInt:
        return self._bin(OP_SUB, other)

    def __rsub__(self, other: int | SymInt) -> SymInt:
        return self._bin(OP_SUB, other, reverse=True)

    def __mul__(self, other: int | SymInt) -> SymInt:
        return self._bin(OP_MUL, other)

    def __rmul__(self, other: int | SymInt) -> SymInt:
        return self._bin(OP_MUL, other, reverse=True)

    def __floordiv__(self, other: int | SymInt) -> SymInt:
        return self._bin(OP_FLOORDIV, other)

    def __rfloordiv__(self, other: int | SymInt) -> SymInt:
        return self._bin(OP_FLOORDIV, other, reverse=True)

    def __mod__(self, other: int | SymInt) -> SymInt:
        return self._bin(OP_MOD, other)

    def __rmod__(self, other: int | SymInt) -> SymInt:
        return self._bin(OP_MOD, other, reverse=True)

    def __lshift__(self, other: int | SymInt) -> SymInt:
        return self._bin(OP_SHL, other)

    def __rshift__(self, other: int | SymInt) -> SymInt:
        return self._bin(OP_SHR, other)

    def __and__(self, other: int | SymInt) -> SymInt:
        return self._bin(OP_BITAND, other)

    def __rand__(self, other: int | SymInt) -> SymInt:
        return self._bin(OP_BITAND, other, reverse=True)

    def ceil_div(self, other: int | SymInt) -> SymInt:
        return self._bin(OP_CEILDIV, other)

    def align_up(self, alignment: int | SymInt) -> SymInt:
        return self._bin(OP_ALIGN_UP, alignment)

    def __eq__(self, other: object) -> Any:  # type: ignore[override]
        if not isinstance(other, (int, SymInt)):
            return False
        rhs = _as_sym_int(other)
        if self.is_const and rhs.is_const:
            return self.hint == rhs.hint
        return SymBool(GUARD_EQ, self, rhs, self.hint == rhs.hint)

    def __ne__(self, other: object) -> Any:  # type: ignore[override]
        if not isinstance(other, (int, SymInt)):
            return True
        rhs = _as_sym_int(other)
        if self.is_const and rhs.is_const:
            return self.hint != rhs.hint
        return SymBool(GUARD_NE, self, rhs, self.hint != rhs.hint)

    def __lt__(self, other: int | SymInt) -> SymBool:
        rhs = _as_sym_int(other)
        return SymBool(GUARD_LT, self, rhs, self.hint < rhs.hint)

    def __le__(self, other: int | SymInt) -> SymBool:
        rhs = _as_sym_int(other)
        return SymBool(GUARD_LE, self, rhs, self.hint <= rhs.hint)

    def __gt__(self, other: int | SymInt) -> SymBool:
        rhs = _as_sym_int(other)
        return SymBool(GUARD_GT, self, rhs, self.hint > rhs.hint)

    def __ge__(self, other: int | SymInt) -> SymBool:
        rhs = _as_sym_int(other)
        return SymBool(GUARD_GE, self, rhs, self.hint >= rhs.hint)

    def __int__(self) -> int:
        if self.is_const:
            return self.hint
        tr = active_trace()
        if tr is not None:
            return tr.on_concretize_int(self, reason="int(SymInt)")
        return self.hint

    def __index__(self) -> int:
        if self.is_const:
            return self.hint
        tr = active_trace()
        if tr is not None:
            return tr.on_concretize_int(self, reason="index(SymInt)")
        return self.hint

    def __hash__(self) -> int:
        return hash((self.op, id(self.arg0) if isinstance(self.arg0, SymInt) else self.arg0,
                     id(self.arg1) if isinstance(self.arg1, SymInt) else self.arg1))

    def format_expr(self) -> str:
        if self.op in (OP_CONST, OP_INPUT_DIM, OP_INPUT_STRIDE, OP_INPUT_PTR, OP_INPUT_SCALAR_I64, OP_SLOT_PTR):
            return self.name or str(self.hint)
        sym = _BINOP_SYM[self.op]
        a_s = self.arg0.format_expr()
        b_s = self.arg1.format_expr()
        if sym in ("ceil_div", "min", "max", "align_up"):
            return f"{sym}({a_s}, {b_s})"
        return f"({a_s} {sym} {b_s})"

    def __repr__(self) -> str:
        return f"SymInt({self.format_expr()}, hint={self.hint})"


def ceil_div(a: int | SymInt, b: int | SymInt) -> SymInt:
    return _as_sym_int(a).ceil_div(b)


def align_up(a: int | SymInt, align: int | SymInt) -> SymInt:
    return _as_sym_int(a).align_up(align)


def sym_min(a: int | SymInt, b: int | SymInt) -> SymInt:
    return _as_sym_int(a)._bin(OP_MIN, b)


def sym_max(a: int | SymInt, b: int | SymInt) -> SymInt:
    return _as_sym_int(a)._bin(OP_MAX, b)


_NEGATE_GUARD = {
    GUARD_EQ: GUARD_NE,
    GUARD_NE: GUARD_EQ,
    GUARD_LT: GUARD_GE,
    GUARD_LE: GUARD_GT,
    GUARD_GT: GUARD_LE,
    GUARD_GE: GUARD_LT,
}

_GUARD_SYM = {
    GUARD_EQ: "==",
    GUARD_NE: "!=",
    GUARD_LT: "<",
    GUARD_LE: "<=",
    GUARD_GT: ">",
    GUARD_GE: ">=",
    GUARD_DIVISIBLE: "% == 0",
    GUARD_PTR_ALIGNED: "ptr_aligned",
    GUARD_INT32_BOUNDS: "int32_bounds",
    GUARD_PINNED_PTR_EQ: "pinned_ptr ==",
}


@dataclass(frozen=True)
class SymGuard:
    """One symbolic guard predicate registered during tracing (either top-level or node-local)."""

    kind: int
    lhs: SymInt | None = None
    rhs: SymInt | None = None
    input_idx: int = 0
    imm: int = 0
    reason: str = ""
    scope: str = "graph"  # "graph" (top-level cache key) or "local:<name>" (node-local dispatch)

    def describe(self) -> str:
        if self.kind == GUARD_PTR_ALIGNED:
            return f"input[{self.input_idx}].ptr % {self.imm} == 0" + (f" ({self.reason})" if self.reason else "")
        if self.kind == GUARD_PINNED_PTR_EQ:
            return f"input[{self.input_idx}].pinned_ptr == {self.imm:#x}" + (f" ({self.reason})" if self.reason else "")
        if self.kind == GUARD_DIVISIBLE and self.lhs is not None:
            return f"{self.lhs.format_expr()} % {self.imm} == 0" + (f" ({self.reason})" if self.reason else "")
        if self.kind == GUARD_INT32_BOUNDS and self.lhs is not None:
            return f"int32_bounds({self.lhs.format_expr()})" + (f" ({self.reason})" if self.reason else "")
        if self.lhs is not None and self.rhs is not None:
            return f"{self.lhs.format_expr()} {_GUARD_SYM[self.kind]} {self.rhs.format_expr()}" + (
                f" ({self.reason})" if self.reason else ""
            )
        return f"guard(kind={self.kind})"


class SymBool:
    """Deferred boolean predicate on ``SymInt`` values; registers a ``SymGuard`` when branched on."""

    __slots__ = ("kind", "lhs", "rhs", "hint")

    def __init__(self, kind: int, lhs: SymInt, rhs: SymInt, hint: bool) -> None:
        self.kind = int(kind)
        self.lhs = lhs
        self.rhs = rhs
        self.hint = bool(hint)

    def __bool__(self) -> bool:
        tr = active_trace()
        if tr is not None:
            eff_kind = self.kind if self.hint else _NEGATE_GUARD[self.kind]
            tr.record_guard(SymGuard(kind=eff_kind, lhs=self.lhs, rhs=self.rhs, reason="branch"))
        return self.hint

    def __repr__(self) -> str:
        return f"SymBool({self.lhs.format_expr()} {_GUARD_SYM[self.kind]} {self.rhs.format_expr()}, hint={self.hint})"


@dataclass(frozen=True)
class SymFloat:
    """Symbolic ``float32`` scalar input patched directly into Rust kernel arguments."""

    index: int
    hint: float
    name: str = ""

    def __float__(self) -> float:
        return float(self.hint)


@dataclass(frozen=True)
class SymPtr:
    """Symbolic device pointer with guaranteed alignment and ``StaticAddress`` pinning metadata."""

    base_kind: str  # "input" or "slot"
    index: int
    offset_bytes: SymInt
    probe_ptr: int
    alignment: int = 256
    address_pinned: bool = False
    name: str = ""

    @property
    def expr(self) -> SymInt:
        if self.address_pinned:
            return SymInt.const(self.probe_ptr) + self.offset_bytes
        base = (
            SymInt.input_ptr(self.index, self.probe_ptr, name=self.name or f"in_ptr[{self.index}]")
            if self.base_kind == "input"
            else SymInt.slot_ptr(self.index, self.probe_ptr, name=self.name or f"slot_ptr[{self.index}]")
        )
        return base + self.offset_bytes

    def offset_by(self, delta_bytes: int | SymInt) -> SymPtr:
        d = _as_sym_int(delta_bytes)
        new_off = self.offset_bytes + d
        new_align = math.gcd(self.alignment, abs(d.hint)) if d.is_const else 1
        return SymPtr(
            base_kind=self.base_kind,
            index=self.index,
            offset_bytes=new_off,
            probe_ptr=self.probe_ptr + d.hint,
            alignment=max(1, new_align),
            address_pinned=self.address_pinned,
            name=self.name,
        )

    def raw_ptr(self) -> int:
        """Read concrete probe pointer (refused in strict tracing unless ``address_pinned=True``)."""
        if self.address_pinned:
            return self.probe_ptr
        tr = active_trace()
        if tr is not None and tr.strict:
            raise UnsafeConcretizationError(
                f"Unsafe concretization of symbolic pointer {self.name or f'{self.base_kind}[{self.index}]'}: "
                "use a graph-aware launcher or pin_address() for StaticAddress buffers"
            )
        return self.probe_ptr


class SymTensor:
    """Symbolic tensor proxy traced inside ``ParameterizedGraph`` (zero host tensor overhead at replay)."""

    __slots__ = ("sym_ptr", "shape", "_strides", "dtype", "probe", "slot_id", "name", "_is_output")

    def __init__(
        self,
        sym_ptr: SymPtr,
        shape: tuple[SymInt, ...],
        strides: tuple[SymInt, ...],
        dtype: Any,
        *,
        probe: Any = None,
        slot_id: int | None = None,
        name: str = "",
    ) -> None:
        self.sym_ptr = sym_ptr
        self.shape = tuple(_as_sym_int(s) for s in shape)
        self._strides = tuple(_as_sym_int(s) for s in strides)
        self.dtype = dtype
        self.probe = probe
        self.slot_id = slot_id
        self.name = name
        self._is_output = False

    @property
    def ndim(self) -> int:
        return len(self.shape)

    def dim(self) -> int:
        return len(self.shape)

    @property
    def is_cuda(self) -> bool:
        return True

    @property
    def address_pinned(self) -> bool:
        return self.sym_ptr.address_pinned

    def stride(self, dim: int | None = None):
        if dim is None:
            return self._strides
        return self._strides[dim]

    def element_size(self) -> int:
        return int(self.dtype.itemsize)

    def numel(self) -> SymInt:
        acc = SymInt.const(1)
        for s in self.shape:
            acc = acc * s
        return acc

    def nbytes(self) -> SymInt:
        return self.numel() * int(self.dtype.itemsize)

    def concrete_shape(self) -> tuple[int, ...]:
        return tuple(s.hint for s in self.shape)

    def concrete_strides(self) -> tuple[int, ...]:
        return tuple(s.hint for s in self._strides)

    def is_contiguous(self) -> bool:
        acc = 1
        for s, st in zip(reversed(self.shape), reversed(self._strides), strict=True):
            if s.hint != 1:
                if st.hint != acc:
                    return False
                acc *= s.hint
        return True

    def data_ptr(self) -> int:
        return self.sym_ptr.raw_ptr()

    def view(self, *shape: int | SymInt) -> SymTensor:
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])  # type: ignore[assignment]
        sym_shape = [_as_sym_int(s) for s in shape]
        # Support single -1 inferred dim symbolically
        neg = [i for i, s in enumerate(sym_shape) if s.is_const and s.hint == -1]
        if len(neg) > 1:
            raise ValueError("only one dimension can be inferred (-1)")
        if len(neg) == 1:
            known = SymInt.const(1)
            for i, s in enumerate(sym_shape):
                if i != neg[0]:
                    known = known * s
            sym_shape[neg[0]] = self.numel() // known
        strides: list[SymInt] = []
        acc = SymInt.const(1)
        for s in reversed(sym_shape):
            strides.append(acc)
            acc = acc * s
        strides.reverse()
        probe_v = self.probe.view(*[s.hint for s in sym_shape]) if self.probe is not None else None
        return SymTensor(
            self.sym_ptr,
            tuple(sym_shape),
            tuple(strides),
            self.dtype,
            probe=probe_v,
            slot_id=self.slot_id,
            name=f"{self.name}.view",
        )

    def slice_dim0(self, start: int | SymInt, length: int | SymInt) -> SymTensor:
        """Symbolic zero-copy slice along dim 0 (propagates offset & alignment metadata)."""
        st_s = _as_sym_int(start)
        ln_s = _as_sym_int(length)
        delta_bytes = st_s * self._strides[0] * int(self.dtype.itemsize)
        new_ptr = self.sym_ptr.offset_by(delta_bytes)
        new_shape = (ln_s,) + self.shape[1:]
        probe_v = (
            self.probe[st_s.hint : st_s.hint + ln_s.hint] if self.probe is not None else None
        )
        return SymTensor(
            new_ptr,
            new_shape,
            self._strides,
            self.dtype,
            probe=probe_v,
            slot_id=self.slot_id,
            name=f"{self.name}[{st_s.format_expr()}:]",
        )

    def __repr__(self) -> str:
        sh = ", ".join(s.format_expr() for s in self.shape)
        return f"SymTensor(shape=({sh}), dtype={self.dtype.name}, ptr={self.sym_ptr.name or self.sym_ptr.base_kind})"


@dataclass
class LocalDispatchScope:
    """Scoped local kernel dispatch guard collector (isolated from top-level graph guards)."""

    name: str
    guards: list[SymGuard] = field(default_factory=list)


class SymTraceContext:
    """Active symbolic tracing context collecting top-level guards, local scopes, and concretization checks."""

    def __init__(self, *, strict: bool = True, alignment_bytes: int = 32) -> None:
        self.strict = bool(strict)
        self.alignment_bytes = int(alignment_bytes)
        self.guards: list[SymGuard] = []
        self.warnings: list[str] = []
        self._local_stack: list[LocalDispatchScope] = []
        self._guard_keys: set[tuple[Any, ...]] = set()

    def _guard_dedup_key(self, g: SymGuard) -> tuple[Any, ...]:
        return (
            g.scope,
            g.kind,
            g.lhs.format_expr() if g.lhs is not None else None,
            g.rhs.format_expr() if g.rhs is not None else None,
            g.input_idx,
            g.imm,
        )

    def record_guard(self, guard: SymGuard) -> None:
        if self._local_stack:
            scope = self._local_stack[-1]
            g = SymGuard(
                kind=guard.kind,
                lhs=guard.lhs,
                rhs=guard.rhs,
                input_idx=guard.input_idx,
                imm=guard.imm,
                reason=guard.reason,
                scope=f"local:{scope.name}",
            )
            key = self._guard_dedup_key(g)
            if key not in self._guard_keys:
                self._guard_keys.add(key)
                scope.guards.append(g)
            return
        key = self._guard_dedup_key(guard)
        if key not in self._guard_keys:
            self._guard_keys.add(key)
            self.guards.append(guard)

    def guard_int(self, sym: int | SymInt, *, reason: str = "explicit_specialize") -> int:
        """Explicitly specialize a ``SymInt`` to its concrete hint, registering an equality guard."""
        if not isinstance(sym, SymInt) or sym.is_const:
            return int(sym)
        self.record_guard(SymGuard(kind=GUARD_EQ, lhs=sym, rhs=SymInt.const(sym.hint), reason=reason))
        return sym.hint

    def guard_divisible(self, sym: int | SymInt, divisor: int, *, reason: str = "divisibility") -> None:
        d = int(divisor)
        if d <= 1:
            return
        s = _as_sym_int(sym)
        if s.hint % d != 0:
            raise ParameterizationError(f"divisibility guard failed during trace: {s.format_expr()}={s.hint} % {d} != 0")
        if not s.is_const:
            self.record_guard(SymGuard(kind=GUARD_DIVISIBLE, lhs=s, imm=d, reason=reason))

    def guard_int32(self, sym: int | SymInt, *, reason: str = "int32_arg") -> None:
        s = _as_sym_int(sym)
        if not (-(1 << 31) <= s.hint < (1 << 31)):
            raise ParameterizationError(f"int32 bounds guard failed during trace: {s.format_expr()}={s.hint}")
        if not s.is_const:
            self.record_guard(SymGuard(kind=GUARD_INT32_BOUNDS, lhs=s, reason=reason))

    def guard_ptr_aligned(self, ptr: SymPtr, align_bytes: int, *, reason: str = "alignment") -> None:
        al = int(align_bytes)
        if al <= 1:
            return
        if ptr.probe_ptr % al != 0:
            raise ParameterizationError(
                f"pointer alignment guard failed during trace: {ptr.name} ({ptr.probe_ptr:#x}) not {al}-byte aligned"
            )
        if ptr.address_pinned:
            return
        if ptr.base_kind == "input":
            if ptr.offset_bytes.is_const and ptr.offset_bytes.hint == 0:
                self.record_guard(SymGuard(kind=GUARD_PTR_ALIGNED, input_idx=ptr.index, imm=al, reason=reason))
            else:
                self.record_guard(SymGuard(kind=GUARD_DIVISIBLE, lhs=ptr.expr, imm=al, reason=reason))

    def guard_pinned_ptr(self, ptr: SymPtr, *, reason: str = "StaticAddress") -> None:
        if ptr.base_kind == "input":
            self.record_guard(
                SymGuard(kind=GUARD_PINNED_PTR_EQ, input_idx=ptr.index, imm=ptr.probe_ptr, reason=reason)
            )

    def on_concretize_int(self, sym: SymInt, *, reason: str) -> int:
        if self.strict:
            raise UnsafeConcretizationError(
                f"Unsafe concretization via {reason} on symbolic integer {sym.format_expr()} (hint={sym.hint}); "
                "use trace.guard_int(x) to explicitly specialize or pass SymInt directly to a graph-aware op"
            )
        self.warnings.append(f"implicit concretization: {sym.format_expr()} == {sym.hint} ({reason})")
        return self.guard_int(sym, reason=f"implicit:{reason}")

    @contextlib.contextmanager
    def local_dispatch(self, name: str):
        """Isolate kernel-local dispatch guards (e.g. alignment vectorization) from top-level graph guards."""
        scope = LocalDispatchScope(name=str(name))
        self._local_stack.append(scope)
        try:
            yield scope
        finally:
            self._local_stack.pop()

    def __enter__(self) -> SymTraceContext:
        stack: list[SymTraceContext] | None = getattr(_TRACE_TLS, "stack", None)
        if stack is None:
            stack = []
            _TRACE_TLS.stack = stack
        stack.append(self)
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        stack: list[SymTraceContext] | None = getattr(_TRACE_TLS, "stack", None)
        if stack and stack[-1] is self:
            stack.pop()


class SymExprCompiler:
    """Compile Python ``SymInt`` DAGs + ``SymGuard``s into two-phase Rust ``SymExprProgram`` bytecode."""

    def __init__(self) -> None:
        self._phase_a: list[tuple[int, int, int]] = []
        self._phase_b: list[tuple[int, int, int]] = []
        self._memo_a: dict[tuple[int, int, int], int] = {}
        self._memo_b: dict[tuple[int, int, int], int] = {}
        self._finalized: bool = False
        self._split_idx: int = 0
        self._b_remap: dict[int, int] = {}

    def _emit_a(self, sym: SymInt) -> int:
        if sym.uses_slot:
            raise ParameterizationError(f"Phase-A expression {sym.format_expr()} cannot depend on SlotPtr")
        op = sym.op
        if op in (OP_CONST, OP_INPUT_DIM, OP_INPUT_STRIDE, OP_INPUT_PTR, OP_INPUT_SCALAR_I64):
            key = (op, int(sym.arg0), 0)
        else:
            ra = self._emit_a(sym.arg0)
            rb = self._emit_a(sym.arg1)
            key = (op, ra, rb)
        idx = self._memo_a.get(key)
        if idx is None:
            idx = len(self._phase_a)
            self._phase_a.append(key)
            self._memo_a[key] = idx
        return idx

    def emit_phase_a(self, sym: int | SymInt) -> int:
        """Emit an input-only symbolic expression (for guards, output shapes, and arena sizes)."""
        if self._finalized:
            raise RuntimeError("SymExprCompiler already finalized")
        return self._emit_a(_as_sym_int(sym))

    def _emit_b(self, sym: SymInt) -> int:
        if not sym.uses_slot:
            # Tag Phase-A register index as negative -(r + 1) until finalize
            return -(self._emit_a(sym) + 1)
        op = sym.op
        if op == OP_SLOT_PTR:
            key = (OP_SLOT_PTR, int(sym.arg0), 0)
        else:
            ra = self._emit_b(sym.arg0)
            rb = self._emit_b(sym.arg1)
            key = (op, ra, rb)
        idx = self._memo_b.get(key)
        if idx is None:
            idx = len(self._phase_b)
            self._phase_b.append(key)
            self._memo_b[key] = idx
        return idx

    def emit_phase_b(self, sym: int | SymInt) -> tuple[bool, int]:
        """Emit a possibly SlotPtr-dependent expression; returns ``(is_phase_b, local_idx)``."""
        if self._finalized:
            raise RuntimeError("SymExprCompiler already finalized")
        s = _as_sym_int(sym)
        raw = self._emit_b(s)
        if raw < 0:
            return (False, (-raw) - 1)
        return (True, raw)

    def compile_guard(self, g: SymGuard) -> tuple[int, int, int, int]:
        """Compile one ``SymGuard`` against Phase-A registers into Rust ``GuardOp`` tuple."""
        if g.kind == GUARD_PTR_ALIGNED:
            return (GUARD_PTR_ALIGNED, int(g.input_idx), 0, int(g.imm))
        if g.kind == GUARD_PINNED_PTR_EQ:
            return (GUARD_PINNED_PTR_EQ, int(g.input_idx), 0, int(g.imm))
        if g.kind == GUARD_DIVISIBLE:
            assert g.lhs is not None
            ra = self.emit_phase_a(g.lhs)
            return (GUARD_DIVISIBLE, ra, 0, int(g.imm))
        if g.kind == GUARD_INT32_BOUNDS:
            assert g.lhs is not None
            ra = self.emit_phase_a(g.lhs)
            return (GUARD_INT32_BOUNDS, ra, 0, 0)
        assert g.lhs is not None and g.rhs is not None
        ra = self.emit_phase_a(g.lhs)
        rb = self.emit_phase_a(g.rhs)
        return (int(g.kind), ra, rb, 0)

    def finalize(self) -> tuple[list[tuple[int, int, int]], int]:
        """Finalize into ``(flat_ops, split_idx)`` and enable ``resolve(ref)`` for Phase-B handles."""
        self._split_idx = len(self._phase_a)
        ops = list(self._phase_a)
        for op, a, b in self._phase_b:
            if op == OP_SLOT_PTR:
                ops.append((op, a, 0))
            else:
                ra = ((-a) - 1) if a < 0 else (self._split_idx + a)
                rb = ((-b) - 1) if b < 0 else (self._split_idx + b)
                ops.append((op, ra, rb))
        self._finalized = True
        return ops, self._split_idx

    def resolve(self, ref: tuple[bool, int]) -> int:
        if not self._finalized:
            raise RuntimeError("call finalize() before resolve()")
        is_b, idx = ref
        return (self._split_idx + idx) if is_b else idx


__all__ = [
    "SymInt",
    "SymFloat",
    "SymBool",
    "SymPtr",
    "SymTensor",
    "SymGuard",
    "LocalDispatchScope",
    "SymTraceContext",
    "SymExprCompiler",
    "UnsafeConcretizationError",
    "ParameterizationError",
    "active_trace",
    "ceil_div",
    "align_up",
    "sym_min",
    "sym_max",
]
