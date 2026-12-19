# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""The program surface: typed values, dims, tensor types, and the graph-backed Program wrapper.

Programs are authored with ``@kernel`` (see ``mathform.py``), which builds a ``ProgramGraph``
directly and wraps it in ``Program(graph)``.  ``Program.core_text()`` prints the canonical
core description; ``Program.lower()`` lowers the ``ProgramGraph`` to ``ir.Program``.  Pure Python.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

from . import expr as _expr
from .base import DType, EmitError, Where, dt

# the surface (LANGUAGE.md): what a program may name
__all__ = ["Program", "BF16", "F16", "F32", "E4M3", "E5M2", "E2M1", "I32", "U32", "U16", "U8", "I64", "MX8", "MX8_E5M2", "MXFP4", "NVFP4", "BlockScaled",
           "round_to", "f32", "cast", "erf", "absf", "dt", "ex"]

# re-exported expression functions
ex = _expr.ex
round_to = _expr.ex.round_to
f32 = _expr.ex.f32
cast = _expr.ex.cast            # widening only; a narrowing cast is refused (use round_to)
erf = _expr.ex.erf
absf = _expr.ex.abs


_SEQ = [0]


def _seq():
    _SEQ[0] += 1
    return _SEQ[0]


@dataclass(frozen=True)
class Dim:
    name: str
    typical: object = None           # an int, or None
    where: object = field(default=None, compare=False)
    seq: int = field(default_factory=_seq, compare=False)     # creation order (the math form's dims line)

    def __repr__(self):
        return self.name


@dataclass(frozen=True)
class Spec:
    """A tensor type with its extents: data (``BF16[F, T]``), block-scaled (``MX8[F, C]``) or scalar."""
    kind: str                         # "data" | "block" | "scalar" | "blocks" (L2: one FP32 per row and block of `per` columns)
    dtype: DType                      # the element dtype
    dims: tuple = ()
    contiguous: object = None         # the dim with stride 1 (default: the last)
    along: object = None              # block-scaled: the dim the blocks run along (default: contiguous)
    bs: object = None                 # the BlockScaled type
    where: object = field(default=None, compare=False)
    per: int = 0                      # "blocks": columns per block (the tensor is dims[0] x dims[1] / per)
    device: bool = False              # W1, a "scalar" input: one FP32 in device memory, read when the kernel runs (not a launch argument)
    seg: object = None                # W2, a data input: (offsets name, positions name, the program's rows dim)
    gather: object = None             # W2, a data input: the name of an integer row vector whose entries pick this tensor's rows
    batch: object = None              # batched rows: the batch dim L, the slowest dim of the host tensor (L, rows, cols); the program is the same for every entry
    pair_mode: str = ""               # R29b CODA: "" | "compact" (2N->N SwiGLU fwd output) | "expand" (N->2N paired SwiGLU bwd tensor)

    def __call__(self, value):
        """Math form (Step 5b): an output of this explicit spec holding ``value`` (e.g. ``BF16[R1, N](y)``)."""
        return StoreSpec(self, value, Where.here())

    def paired(self):
        """R29b CODA: ``BF16[M, N].paired()``: a 2-D float epilogue input with interleaved column pairs ``[M, 2N]``."""
        if self.kind != "data" or len(self.dims) != 2 or not self.dtype.is_float:
            raise EmitError("E-TYPE", ".paired(): a 2-D float data input over the product dims", Where.here(),
                            "BF16[M, N].paired()")
        return replace(self, pair_mode="expand", where=Where.here())

    def batched(self, dim):
        """Batched rows: ``F16[M, D].batched(G)``: the host tensor is (G, M, D) (strides of any kind but a unit column); a
        program of batched tensors runs its rows independently for every entry of the batch."""
        if self.kind != "data" or not isinstance(dim, Dim) or dim in self.dims:
            raise EmitError("E-TYPE", ".batched(dim): a data tensor and a batch dim that is not one of its dims", Where.here(),
                            "F16[M, D].batched(G)")
        return replace(self, batch=dim, where=Where.here())

    def by(self, index):
        """W2: ``BF16[V, C].by("ids")``: the table whose row ``ids[m]`` is the program's row ``m`` (a gathered operand: the
        program sees the full-size matrix ``table[ids]``; ``ids`` is an int32 / int64 vector over the program's rows)."""
        if self.kind != "data" or len(self.dims) != 2 or not isinstance(index, str):
            raise EmitError("E-TYPE", ".by(index name): a 2-D data input gathered by an integer vector's name", Where.here(),
                            'BF16[V, C].by("ids")')
        return replace(self, gather=index, where=Where.here())

    def columns(self, *values):
        """Math form, W2: ``F32[M, Q].columns(a, b, ...)``: a packed row output (``Q`` a fixed extent) whose column i holds the row
        value i."""
        return StoreSpec(self, tuple(values), Where.here())

    def even(self, value):
        """Math form, W3: ``F32[H].even(v)``: the even rows' row value, element r // 2 of a half-length output."""
        return StoreSpec(self, value, Where.here(), -1, 0)

    def total(self, value):
        """Math form, W3: ``F32[T].total(v)`` (T of extent 1): the row value ``v`` summed over every row."""
        return StoreSpec(self, value, Where.here(), -1, -1, True)

    def per_cta(self, value):
        """CUB pilot, math form: ``F32[G].per_cta(v)``: the row value ``v`` of CTA b into element b of a vector over its own dim G (the CTAs'
        partials: the launch has as many CTAs as the vector has elements)."""
        return StoreSpec(self, value, Where.here(), cta=True)

    def bins(self, value):
        """CUB pilot step 6a, math form: ``I32[B].bins(v)``: a 1-D histogram output over its own bin dim B."""
        return StoreSpec(self, value, Where.here(), bins=True)

    def odd(self, value):
        """Math form, W3: as ``even``, for the odd rows."""
        return StoreSpec(self, value, Where.here(), -1, 1)

    def segments(self, offsets, pos, rows):
        """W2: ``BF16[S, C].segments("offsets", "pos", rows=V)``: a source matrix seen as V segments, row v the rows
        ``pos[offsets[v]] .. pos[offsets[v + 1] - 1]`` (``offsets``: an int32 vector of V + 1, ``pos``: an int32 vector over
        the S source rows).  Only ``ex.segsum`` reads it: the segment's sum in FP32 in ascending order of ``offsets``."""
        if self.kind != "data" or len(self.dims) != 2 or not isinstance(offsets, str) or not isinstance(pos, str):
            raise EmitError("E-TYPE", ".segments(offsets name, positions name, rows=dim): a 2-D data input", Where.here(),
                            'BF16[S, C].segments("offsets", "pos", rows=V)')
        return replace(self, seg=(offsets, pos, rows), where=Where.here())

    def major(self, d):
        """The contiguous dimension (the default is the last).  A block-scaled tensor's blocks run along
        it unless its type says otherwise (``MX8.along(d)``)."""
        if d not in self.dims:
            raise EmitError("E-DIM", f"{d} is not a dim of {self}", Where.here(), f"one of {self.dims}")
        along = None
        if self.kind == "block":
            along = self.bs.blocked if self.bs.blocked is not None else d
        return Spec(self.kind, self.dtype, self.dims, d, along, self.bs, Where.here())

    def __repr__(self):
        name = self.bs.name if self.kind == "block" else self.dtype.name
        if self.kind == "blocks":
            name = f"{name}.blocks({self.per})"
        elif self.kind == "col_blocks":
            name = f"{name}.col_blocks({self.per})"
        if self.device:
            name += ".device"
        if self.pair_mode:
            name += f".{self.pair_mode}"
        return f"{name}[{', '.join(d.name for d in self.dims)}]"


class TensorType:
    """``BF16[F, T]``: a dense tensor of this dtype, contiguous along its last dim by default."""

    def __init__(self, d: DType):
        self.d = d

    def __getitem__(self, dims):
        dims = dims if isinstance(dims, tuple) else (dims,)
        _check_dims(dims)
        return Spec("data", self.d, dims, dims[-1], None, None, Where.here())

    @property
    def scalar(self):
        """A one-element output (a tap's target)."""
        return Spec("scalar", self.d, (), None, None, None, Where.here())

    @property
    def device_scalar(self):
        """W1: a run-time scalar that lives in device memory (one FP32 element the kernel reads): its value may change
        between replays of a captured graph, as a by-value ``scalar`` cannot."""
        return Spec("scalar", self.d, (), None, None, None, Where.here(), 0, True)

    @property
    def colsum(self):
        """W1: ``BF16.colsum(value)``: a vector over the columns holding the sum of a full-size value over every row,
        rounded once into this dtype (the plan fixes the order: per-lane rows, the warps, the CTAs)."""
        if self.d not in (dt.f32, dt.bf16):
            raise EmitError("E-TYPE", f"{self.d.name}.colsum: a column sum is stored in FP32 or BF16", Where.here(),
                            "F32.colsum or BF16.colsum")
        return _ColSumType(self.d)

    @property
    def colmean(self):
        """W1: ``F32.colmean(value)``: the column sum divided by the number of rows (one FP32 division after the merge)."""
        if self.d is not dt.f32:
            raise EmitError("E-TYPE", f"{self.d.name}.colmean: a column mean is stored in FP32", Where.here(), "F32.colmean")
        return _ColSumType(self.d, mean=True)

    def blocks(self, n):
        """L2: ``F32.blocks(n)[M, N]``, one FP32 per row and block of ``n`` columns (extents M x N / n, contiguous along
        the blocks): a block reduction's target (``Program.reduce_blocks``)."""
        d = self.d
        if d != dt.f32:
            raise EmitError("E-BLOCK", f"{d.name}.blocks: a block reduction is stored in FP32", Where.here(), "F32.blocks(n)")
        if isinstance(n, bool) or not isinstance(n, int) or n < 2 or n & (n - 1):
            raise EmitError("E-BLOCK", f"F32.blocks({n!r}): a block is a power of two of columns", Where.here(),
                            "F32.blocks(128)")

        class _Blocks:
            def __getitem__(_, dims):
                dims = dims if isinstance(dims, tuple) else (dims,)
                _check_dims(dims)
                if len(dims) != 2:
                    raise EmitError("E-BLOCK", f"F32.blocks({n})[{', '.join(map(str, dims))}]: the value's two dims",
                                    Where.here(), f"F32.blocks({n})[M, N]")
                return Spec("blocks", d, dims, dims[-1], None, None, Where.here(), n)
        return _Blocks()

    def col_blocks(self, m):
        """R29b CODA: ``F32.col_blocks(m)[M, N]``, one FP32 per row-block of ``m`` rows and column
        (extents ``M / m x N``, contiguous along ``N``): target of ``ex.sum(ex.col_blocks(x, m), axis=0)``."""
        d = self.d
        if d != dt.f32:
            raise EmitError("E-BLOCK", f"{d.name}.col_blocks: a column-block reduction is stored in FP32", Where.here(), "F32.col_blocks(m)")
        if isinstance(m, bool) or not isinstance(m, int) or m < 2 or m & (m - 1):
            raise EmitError("E-BLOCK", f"F32.col_blocks({m!r}): a block is a power of two of rows", Where.here(), "F32.col_blocks(128)")

        class _ColBlocks:
            def __getitem__(_, dims):
                dims = dims if isinstance(dims, tuple) else (dims,)
                _check_dims(dims)
                if len(dims) != 2:
                    raise EmitError("E-BLOCK", f"F32.col_blocks({m})[{', '.join(map(str, dims))}]: the value's two dims",
                                    Where.here(), f"F32.col_blocks({m})[M, N]")
                return Spec("col_blocks", d, dims, dims[-1], None, None, Where.here(), m)
        return _ColBlocks()

    @property
    def compact_pairs(self):
        """R29b CODA: ``BF16.compact_pairs(y)``: dimension-reducing pairwise GEMM output ``[M, N/2]`` (SwiGLU forward)."""
        return _PairStoreType(self, "compact")

    @property
    def paired(self):
        """R29b CODA: ``BF16.paired(ex.pack_pairs(u, v))``: dimension-expanding interleaved GEMM output ``[M, 2N]`` (SwiGLU backward)."""
        return _PairStoreType(self, "expand")

    def __call__(self, value):
        """Math form (mathform.py): an output of this dtype holding ``value``."""
        return StoreSpec(self, value, Where.here())

    def major(self, d):
        """Math form: ``BF16.major(R)(y)``, an output of this dtype contiguous along ``d``
        ."""
        if not isinstance(d, Dim):
            raise EmitError("E-DIM", f"major {d!r}: not a dim", Where.here(), "BF16.major(R)")
        return _MajorType(self.d, d)


class _ColSumType(TensorType):
    """W1, ``F32.colsum`` / ``BF16.colsum``: an output over the columns holding a full-size value summed over every row
    (``F32.colsum(dy * xhat)``): RMSNorm's dgamma.  ``mean``: divided by the rows after the merge (``F32.colmean``)."""

    def __init__(self, d, mean=False):
        super().__init__(d)
        self.mean = mean


class _MajorType(TensorType):
    """``BF16.major(d)``: the dense type whose tensors are contiguous along ``d``."""

    def __init__(self, d, contiguous):
        super().__init__(d)
        self.contiguous = contiguous

    def __getitem__(self, dims):
        return super().__getitem__(dims).major(self.contiguous)


class _PairStoreType:
    """R29b CODA: ``BF16.compact_pairs(y)`` / ``MX8.compact_pairs(y)`` / ``BF16.paired(...)`` store wrapper."""

    def __init__(self, inner, pair_mode: str):
        self.inner = inner
        self.pair_mode = pair_mode

    def __getitem__(self, dims):
        sp = self.inner[dims]
        return replace(sp, pair_mode=self.pair_mode, where=Where.here())

    def __call__(self, value):
        return StoreSpec(self, value, Where.here())


@dataclass(frozen=True)
class StoreSpec:
    """The math form's output: a type applied to a value (``BF16(y)``, ``MX8.along(F)(dx)``)."""
    type: object
    value: object
    where: object = None
    column: int = -1                  # W2: item i of ``Spec.columns(...)``: column i of a packed row output
    parity: int = -1                  # W3: ``Spec.even(v)`` / ``Spec.odd(v)``: element r // 2 of a half-length output, by the rows of this parity
    total: bool = False               # W3: ``Spec.total(v)``: the row value summed over every row into a one-element output
    column: int = -1                  # W2: value i of ``Spec.columns(...)``: column i of a packed row output
    cta: bool = False                 # CUB pilot: ``Spec.per_cta(v)``: element b of a vector, written by CTA b (its partial)
    bins: bool = False                # CUB pilot step 6a: ``Spec.bins(v)``: 1-D histogram output over its own dim B


@dataclass(frozen=True)
class BlockScaled:
    """A block-scaled element type: ``elem`` values, one ``scale`` per ``block`` elements along one dim.

    rule        how a block's scale is chosen -- "mx": E8M0 = 2^ceil(log2(amax / max(elem))) (OCP MX)
    rounding    how a value becomes an element -- "rn_satfinite": round to nearest even, saturate
    layout      the scale tensor's layout -- "cutlass_128x4": CUTLASS's blocked SF layout
    blocked     the dim the blocks run along; None = the contiguous one.  ``MX8.along(d)`` sets it.
    """
    elem: DType
    scale: DType = dt.e8m0
    block: int = 32
    rule: str = "mx"
    rounding: str = "rn_satfinite"
    layout: str = "cutlass_128x4"
    blocked: object = None
    name: str = "MX8"

    def __getitem__(self, dims):
        dims = dims if isinstance(dims, tuple) else (dims,)
        _check_dims(dims)
        if self.blocked is not None and self.blocked not in dims:
            raise EmitError("E-DIM", f"blocks along {self.blocked}, which is not a dim of {dims}", Where.here(),
                            f"along one of {dims}")
        return Spec("block", self.elem, dims, dims[-1], self.blocked or dims[-1], self, Where.here())

    def __call__(self, value):
        """Math form (mathform.py): an output of this type holding ``value``."""
        return StoreSpec(self, value, Where.here())

    def along(self, d):
        """The same type with its blocks along ``d`` (an output chooses its own block dim)."""
        if not isinstance(d, Dim):
            raise EmitError("E-DIM", f"along {d!r}: not a dim", Where.here(), "MX8.along(F)")
        return BlockScaled(self.elem, self.scale, self.block, self.rule, self.rounding, self.layout, d, self.name)

    def flat(self):
        """The same block-scaled type with a flat 2-D scale buffer ``[rows, blocks]`` instead of 128x4 blocked."""
        return BlockScaled(self.elem, self.scale, self.block, self.rule, self.rounding, "flat_2d", self.blocked, self.name)

    @property
    def compact_pairs(self):
        """R29b CODA: ``MX8.compact_pairs(y)``: compact half-width ``[M, N/2]`` block-scaled GEMM output (SwiGLU forward)."""
        return _PairStoreType(self, "compact")

    @property
    def paired(self):
        """R29b CODA: ``MX8.paired(ex.pack_pairs(u, v))``: expanded double-width ``[M, 2N]`` block-scaled GEMM output (SwiGLU backward)."""
        return _PairStoreType(self, "expand")

    # (elem, scale, block, rule) the emitter builds, as product operands / as quantised outputs
    OPERANDS = {(dt.e4m3, dt.e8m0, 32, "mx"): "MXFP8 (MmaMXF8Op)", (dt.e5m2, dt.e8m0, 32, "mx"): "MXFP8-E5M2 (MmaMXF8F6F4Op)",
                (dt.e2m1, dt.e8m0, 32, "mx"): "MXFP4 (MmaMXF4Op)",
                (dt.e2m1, dt.e4m3, 16, "nv"): "NVFP4 (MmaMXF4NVF4Op)"}
    OUTPUTS = {(dt.e4m3, dt.e8m0, 32, "mx"): "MXFP8", (dt.e5m2, dt.e8m0, 32, "mx"): "MXFP8-E5M2",
               (dt.e2m1, dt.e8m0, 32, "mx"): "MXFP4", (dt.e2m1, dt.e4m3, 16, "nv"): "NVFP4"}

    def realisable(self, where, role="input"):
        """What the emitter can build; anything else fails naming what is missing (docs/FORMATS.md)."""
        key = (self.elem, self.scale, self.block, self.rule)
        missing = []
        if self.rounding != "rn_satfinite":
            missing.append(f"rounding {self.rounding!r} ('rn_satfinite' only)")
        ok_layouts = ("cutlass_128x4",) if role == "input" else ("cutlass_128x4", "flat_2d")
        if self.layout not in ok_layouts:
            missing.append(f"scale layout {self.layout!r} ({ok_layouts} only)")
        built = self.OPERANDS if role == "input" else self.OUTPUTS
        if key not in built:
            if role != "input" and key in self.OPERANDS:
                missing.append(f"{self.name} outputs: the quantisers' block -> thread maps are written for "
                               "32-element blocks; 16-element blocks are not built (MXFP4 outputs are)")
            else:
                missing.append(f"{self.elem} elements with {self.scale} scales per {self.block} (rule "
                               f"{self.rule!r}); built: {', '.join(built.values())}")
        if missing:
            raise EmitError("E-BLOCK", "this block-scaled type cannot be realised: " + "; ".join(missing), where,
                            "MX8 for an output; MX8, MXFP4 or NVFP4 for a product operand" if role != "input"
                            else "one of MX8, MXFP4, NVFP4")


BF16, F16, F32, E4M3, E5M2, E2M1 = TensorType(dt.bf16), TensorType(dt.f16), TensorType(dt.f32), TensorType(dt.e4m3), TensorType(dt.e5m2), TensorType(dt.e2m1)
I32, U32, U16, U8, I64 = TensorType(dt.i32), TensorType(dt.u32), TensorType(dt.u16), TensorType(dt.u8), TensorType(dt.i64)  # L2/CUB: index vectors, flags, and integer data tensors
MX8 = BlockScaled(dt.e4m3, scale=dt.e8m0, block=32)
MX8_E5M2 = BlockScaled(dt.e5m2, scale=dt.e8m0, block=32, name="MX8_E5M2")
# library definitions of the FP4 formats (docs/FORMATS.md; UE4M3 scales are held as E4M3 bytes)
MXFP4 = BlockScaled(dt.e2m1, scale=dt.e8m0, block=32, name="MXFP4")
NVFP4 = BlockScaled(dt.e2m1, scale=dt.e4m3, block=16, rule="nv", name="NVFP4")


def _check_dims(dims):
    for d in dims:
        if not isinstance(d, Dim):
            raise EmitError("E-DIM", f"{d!r} is not a dim", Where.here(), "declare dims with dims(M=..., N=...)")


@dataclass(eq=False)
class Tensor:
    name: str
    spec: Spec
    role: str                         # "input" | "output"
    where: object = None

    def __repr__(self):
        return f"{self.name}: {self.spec}"


@dataclass(eq=False)
class ColumnOf(Tensor):
    """W2: column ``column`` of a packed row output (``F32[M, Q]``, ``Q`` a fixed extent)."""
    base: object = None
    column: int = 0


@dataclass(eq=False)
class ParityOf(Tensor):
    """W3: a half-length row output (``F32[H]``) written by the rows of one parity: row ``r`` of that parity stores element ``r // 2``."""
    base: object = None
    parity: int = 0


@dataclass(eq=False)
class CtaOf(Tensor):
    """CUB pilot: a vector over a dim of its own (``F32[G]``), element b written by CTA b."""
    base: object = None


@dataclass(eq=False)
class BinsOf(Tensor):
    """CUB pilot step 6a: a 1-D histogram count vector over its own bin dim ``B`` (``I32[B]``)."""
    base: object = None


@dataclass(eq=False)
class TotalOf(Tensor):
    """W3: a one-element output (``F32[T]``, T of extent 1) holding a row value summed over every row."""
    base: object = None


@dataclass(eq=False)
class Acc:
    """The product: acc[m, n] = sum_k a[m, k] b[n, k], in float32."""
    a: Tensor
    b: Tensor
    m: Dim
    n: Dim
    k: Dim
    where: object = None
    l: object = None                  # a batched product: the batch dim, the leading dim of every operand


@dataclass(eq=False)
class ChainAcc:
    """Chained second product ``acc2[m, d] = sum_s mid(acc[m, s]) v[s, d]`` in float32."""
    first: Acc
    mid: object                       # traced expression node over first product's acc (ends in round_to BF16)
    v: Tensor                         # right operand BF16[S, D], D-contiguous
    m: Dim
    s: Dim
    d: Dim
    where: object = None


@dataclass(eq=False)
class Value:
    name: str
    node: object                      # the traced root
    inputs: tuple                     # the epilogue inputs it reads (Tensor)
    where: object = None

    @property
    def dtype(self):
        return self.node.dtype


class Values(dict):
    """The named results of the epilogue: ``v.dx`` or ``v["dx"]``."""

    def __getattr__(self, k):
        try:
            return self[k]
        except KeyError:
            raise EmitError("E-NAME", f"the epilogue has no result {k!r}", Where.here(), f"one of {sorted(self)}")


class Program:
    """Thin graph-backed program object returned by ``@kernel``.

    Holds ``self.graph`` (a ``ProgramGraph``) as its only program state (plus lazy lowered IR cache ``_ir``)
    and has no imperative builder methods. Read-only view properties derive everything from ``self.graph``.
    """

    __slots__ = ("graph",)

    def __init__(self, graph):
        from .graph.program import ProgramGraph
        if not isinstance(graph, ProgramGraph):
            raise TypeError(f"Program requires a ProgramGraph (retired builder API removed in Step 3), got {type(graph).__name__}")
        self.graph = graph

    @property
    def name(self) -> str:
        return self.graph.name

    @name.setter
    def name(self, value: str):
        import dataclasses
        self.graph = dataclasses.replace(self.graph, name=value)

    @property
    def target(self) -> str:
        return self.graph.target

    @target.setter
    def target(self, value: str):
        self.graph = self.graph.with_target(value)

    @property
    def where(self):
        return self.graph.where

    @property
    def symmetric(self) -> bool:
        return self.graph.symmetric

    @property
    def contracts(self) -> tuple[str, ...]:
        return self.graph.contracts

    @property
    def sugar(self):
        return self.graph.sugar

    def contract(self, name: str):
        """Declare an explicit OPT_CONTRACT on program text (never set by defaults or selection rules)."""
        import dataclasses
        if name not in self.graph.contracts:
            self.graph = dataclasses.replace(self.graph, contracts=self.graph.contracts + (str(name),))
        return self

    def pin(self, fields, why, targets=None):
        """Pin plan fields (name -> value) with a reason (optionally scoped to ``targets``); every pin shows in explain()."""
        self.graph = self.graph.with_pins(fields, why, Where.here(), targets=targets)
        return self

    def unpin(self, key: str):
        """Remove a previously pinned plan field from ``self.graph``."""
        self.graph = self.graph.without_pin(key)
        return self

    def core_text(self, canonical: bool = False) -> str:
        """The core program text printed directly from ``self.graph``."""
        return self.graph.core_text(canonical=canonical)

    def core_hash(self) -> str:
        """Target-independent SHA-256 prefix of ``core_text(canonical=True)``."""
        return self.graph.core_hash()

    @property
    def args(self):
        return [self.graph.values[nm] for nm in self.graph.ir_input_order]

    def _dim_objs(self) -> dict[str, Dim]:
        g = self.graph
        out: dict[str, Dim] = {}
        dnames = dict(g.dim_names)
        decl_typ = {dn: typ for dn, typ in g.dim_decls if typ is not None}
        for k, typ in g.dims:
            dw, dseq = g.dim_meta[k]
            uname = dnames[k]
            eff_typ = typ if typ is not None else decl_typ.get(uname)
            out[uname] = Dim(uname, eff_typ, dw, dseq)
        for dn, typ in g.dim_decls:
            if dn not in out:
                dw, dseq = g.dim_meta[f"decl:{dn}"] if f"decl:{dn}" in g.dim_meta else (None, 0)
                out[dn] = Dim(dn, typ, dw, dseq)
        return out

    @property
    def dim_list(self) -> list[Dim]:
        dm = self._dim_objs()
        return [dm[dn] for dn, _ in self.graph.dim_decls]

    @property
    def tensors(self) -> list[Tensor]:
        from .graph.program import _decl_to_lang_tensor
        dm = self._dim_objs()
        return [_decl_to_lang_tensor(td, dm, self.graph.node_where[f"decl:{td.name}"]) for td in self.graph.decls]

    @property
    def epi_inputs(self) -> tuple[Tensor, ...]:
        by_n = {t.name: t for t in self.tensors}
        return tuple(by_n[nm] for nm in self.graph.epi_input_order)

    @property
    def pins(self) -> dict:
        return {k: (v, self.graph.pin_why[k]) for k, v in self.graph.pins.items()}

    @property
    def pin_where(self) -> dict:
        return dict(self.graph.pin_where)

    @property
    def domains(self) -> dict:
        return dict(self.graph.domains)

    @property
    def family(self) -> str:
        return self.graph.effective_family()

    @property
    def shape(self):
        if not self.graph.shape_dims:
            return None
        dm = self._dim_objs()
        return (dm[self.graph.shape_dims[0]], dm[self.graph.shape_dims[1]])

    @property
    def batch_dim(self):
        if not self.graph.batch_dim_name:
            return None
        return self._dim_objs()[self.graph.batch_dim_name]

    @property
    def acc(self):
        from .graph.nodes import ProductOp
        g = self.graph
        if not g.has_product or g.effective_family() != "gemm":
            return None
        pop = next((op for op in g.ops if isinstance(op, ProductOp) and not op.gqa), None)
        if pop is None:
            return None
        by_n = {t.name: t for t in self.tensors}
        dm = self._dim_objs()
        dnames = dict(g.dim_names)
        return Acc(
            by_n[pop.a],
            by_n[pop.b],
            dm[dnames["M"]],
            dm[dnames["N"]],
            dm[dnames["K"]],
            g.node_where[f"op:{pop.op_id}"],
            dm[dnames["L"]] if pop.batched else None,
        )

    @property
    def chain(self):
        from .graph.nodes import ProductOp, _restore_spans
        g = self.graph
        pop = next((op for op in g.ops if isinstance(op, ProductOp) and not op.gqa), None)
        if pop is None or pop.chain_v is None or pop.chain_mid is None:
            return None
        a = self.acc
        by_n = {t.name: t for t in self.tensors}
        mid = _restore_spans(pop.chain_mid, g.expr_spans[f"chain:{pop.op_id}"])
        return ChainAcc(a, mid, by_n[pop.chain_v], a.m, a.n, a.k, g.node_where[f"chain:{pop.op_id}"])

    @property
    def values(self) -> Values:
        from .graph.nodes import MapOp, ReduceOp, StoreOp, _restore_spans
        g = self.graph
        by_n = {t.name: t for t in self.tensors}
        vv = Values()
        span_built: dict[int, _expr.Node] = {}
        if g.has_product:
            epi_by_name: dict[str, tuple[str, _expr.Node, tuple[str, ...], Where | None]] = {}
            for op in g.ops:
                if isinstance(op, MapOp) and op.is_epilogue:
                    for vid in op.outputs:
                        node = _restore_spans(op.bodies[vid], g.expr_spans[f"epi:{op.op_id}:{vid}"], span_built)
                        ins = tuple(nm for nm in op.inputs if nm != op.acc_name)
                        epi_by_name[vid] = (vid, node, ins, g.node_where[f"op:{op.op_id}"])
            order = g.value_order if g.value_order else tuple(epi_by_name.keys())
            for k in order:
                vid, node, ins, w = epi_by_name[k]
                vv[k] = Value(vid, node, tuple(by_n[nm] for nm in ins), w)
        else:
            free_bodies: dict[str, _expr.Node] = {}
            for op in g.ops:
                if isinstance(op, MapOp) and not op.is_epilogue:
                    free_bodies.update(op.bodies)
            val_map: dict[str, Value] = {}
            for op in g.ops:
                if isinstance(op, StoreOp) and op.val_name not in val_map:
                    if op.source in free_bodies:
                        node = _restore_spans(free_bodies[op.source], g.expr_spans[f"free:{op.source}"], span_built)
                        val_map[op.val_name] = Value(
                            op.val_name, node, tuple(by_n[nm] for nm in op.val_inputs), g.node_where[f"free_val:{op.source}"]
                        )
                    else:
                        w_op = g.node_where.get(f"op:{op.op_id}")
                        val_map[op.val_name] = Value(
                            op.val_name,
                            _expr.Node("in", (), dt.f32, "full", (0, op.source), w_op),
                            tuple(by_n[nm] for nm in op.val_inputs if nm in by_n),
                            w_op,
                        )
                elif isinstance(op, ReduceOp) and op.kind == "col" and op.source not in val_map:
                    node = _restore_spans(op.body, g.expr_spans[f"colred:{op.op_id}"], span_built)
                    val_map[op.source] = Value(
                        op.source, node, tuple(by_n[nm] for nm in op.val_inputs), g.node_where[f"colred_val:{op.op_id}"]
                    )
            order = g.value_order if g.value_order else tuple(val_map.keys())
            for k in order:
                vv[k] = val_map[k]
        return vv

    @property
    def stores(self) -> list:
        from .graph.nodes import QuantiseOp, StoreOp
        g = self.graph
        vv = self.values
        by_n = {t.name: t for t in self.tensors}
        out = []
        if g.has_product:
            for op in g.ops:
                if isinstance(op, StoreOp):
                    if g.values[op.dest].mirror_of is not None:
                        continue
                    out.append((vv[op.source], by_n[op.dest], g.node_where[f"op:{op.op_id}"]))
                elif isinstance(op, QuantiseOp) and op.is_gemm_sink:
                    out.append((vv[op.source], by_n[op.out_codes], g.node_where[f"op:{op.op_id}"]))
        else:
            for op in g.ops:
                if isinstance(op, StoreOp):
                    for vi in op.val_inputs:
                        _ = by_n[vi]
                    base = by_n[op.dest]
                    if op.dest_column >= 0:
                        t_out = ColumnOf(base.name, base.spec, base.role, base.where, base, op.dest_column)
                    elif op.dest_parity >= 0:
                        t_out = ParityOf(base.name, base.spec, base.role, base.where, base, op.dest_parity)
                    elif op.dest_total:
                        t_out = TotalOf(base.name, base.spec, base.role, base.where, base)
                    elif op.dest_cta:
                        t_out = CtaOf(base.name, base.spec, base.role, base.where, base)
                    elif op.dest_bins:
                        t_out = BinsOf(base.name, base.spec, base.role, base.where, base)
                    else:
                        t_out = base
                    out.append((vv.get(op.val_name), t_out, g.node_where.get(f"op:{op.op_id}", g.where)))
        return out

    @property
    def taps(self) -> list:
        from .graph.nodes import TapOp
        vv = self.values
        by_n = {t.name: t for t in self.tensors}
        return [(vv[op.source], by_n[op.dest], self.graph.node_where[f"op:{op.op_id}"]) for op in self.graph.ops if isinstance(op, TapOp)]

    @property
    def blockreds(self) -> list:
        from .graph.nodes import ReduceOp
        vv = self.values
        by_n = {t.name: t for t in self.tensors}
        return [
            (vv[op.source], op.reduce_op, by_n[op.out], self.graph.node_where[f"op:{op.op_id}"])
            for op in self.graph.ops
            if isinstance(op, ReduceOp) and op.kind == "block"
        ]

    @property
    def blockred_eps(self) -> dict[str, float]:
        from .graph.nodes import ReduceOp
        return {
            op.out: op.eps
            for op in self.graph.ops
            if isinstance(op, ReduceOp) and op.kind == "block" and op.reduce_op == "rstd"
        }

    @property
    def picks(self) -> list:
        from .graph.nodes import GatherOp
        vv = self.values
        by_n = {t.name: t for t in self.tensors}
        return [
            (vv[op.source], by_n[op.index], by_n[op.out], self.graph.node_where[f"op:{op.op_id}"])
            for op in self.graph.ops
            if isinstance(op, GatherOp) and op.is_gemm_sink
        ]

    @property
    def colreds(self) -> list:
        from .graph.nodes import ReduceOp
        vv = self.values
        by_n = {t.name: t for t in self.tensors}
        return [
            (vv[op.source], by_n[op.out], self.graph.node_where[f"op:{op.op_id}"])
            for op in self.graph.ops
            if isinstance(op, ReduceOp) and op.kind == "col"
        ]

    @property
    def colmean(self) -> set[str]:
        return set(self.graph.colmean)

    @property
    def inplace_pairs(self) -> list:
        by_n = {t.name: t for t in self.tensors}
        return [(by_n[o], by_n[i], self.graph.where) for o, i in self.graph.inplace]

    @property
    def block_nodes(self) -> tuple:
        return self.graph.block_nodes

    @property
    def pick_nodes(self) -> tuple:
        return self.graph.pick_nodes


def seg_check(node, segnames):
    """W2: a segmented source is read only by ex.segsum, which reads only a segmented source."""
    for n in _expr.nodes_of(node):
        if n.op == "segsum" and n.args[0].attr[1] not in segnames:
            raise EmitError("E-EXPR-SEG", f"ex.segsum of {n.args[0].attr[1]}: not declared with .segments(...)", n.where,
                            'declare it x: BF16[S, C].segments("offsets", "pos", rows=V)')
        for a in n.args[(1 if n.op == "segsum" else 0):]:
            if a.op == "in" and a.attr[1] in segnames:
                raise EmitError("E-EXPR-SEG", f"{a.attr[1]} is a segmented source: only ex.segsum reads it", n.where,
                                f"ex.segsum({a.attr[1]})")
    if node.op == "in" and node.attr[1] in segnames:
        raise EmitError("E-EXPR-SEG", f"{node.attr[1]} is a segmented source: only ex.segsum reads it", node.where,
                        f"ex.segsum({node.attr[1]})")


def free_check(node):
    """A program without a product: row reductions only (a reduction over everything is two programs)."""
    for n in _expr.nodes_of(node):
        if n.op in _expr.ALLRED:
            raise EmitError("E-FAMILY", f"a reduction over everything ({n.op}) in one program: a program is one "
                            "kernel", n.where, "reduce each row (axis=-1) here, the row values in a second program")
