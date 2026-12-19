# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Clean-room Blackwell 512-column TMEM accumulator buffering and overlap planner.

Blackwell ``tcgen05`` Tensor Memory (TMEM) holds at most 512 columns per CTA
(``128 rows x 512 cols x 4 B = 256 KiB``), allocated in power-of-two column counts
(``{32, 64, 128, 256, 512}``). When a 2-stage accumulator (e.g., ``N_tile = 256``)
plus trailing TMEM residents (MXFP8/NVFP4 scale factors, TMEM ``A`` operand, or
attention scratch tiles) exceeds 512 disjoint columns, overlapping the two logical
accumulator stages by a multiple of the epilogue drain subtile width preserves
MMA/epilogue overlap while staying strictly within the 512-column hardware limit.

Strictly standard-library Python (Layer 0): no third-party imports.
"""
from __future__ import annotations

from dataclasses import dataclass

from ..base import EmitError
from .spec import TCGEN05_VALID_TMEM_COLS, TmemPacker, TmemResident

_SORTED_VALID_COLS: tuple[int, ...] = tuple(sorted(TCGEN05_VALID_TMEM_COLS))


@dataclass(frozen=True)
class TmemAuxRequest:
    """One non-accumulator resident packed after the accumulator span in TMEM."""

    name: str
    cols: int
    dtype: str = "f32"
    layout: str = "scale"
    stages: int = 1
    align_cols: int = 1


@dataclass(frozen=True)
class TmemSlot:
    """Column placement ``[col_start, col_end)`` of one logical accumulator stage."""

    stage: int
    col_start: int
    cols: int

    @property
    def col_end(self) -> int:
        return self.col_start + self.cols


@dataclass(frozen=True)
class TmemBufferPlan:
    """Validated compile-time TMEM column layout and drain-before-overwrite contract."""

    mode: str  # "disjoint" | "overlapped"
    acc_cols: int
    acc_stages: int
    epilogue_subtile_cols: int
    acc_slots: tuple[TmemSlot, ...]
    overlap_cols: int
    drain_subtiles_before_reuse: int
    aux_residents: tuple[TmemResident, ...]
    acc_span_cols: int
    used_cols: int
    alloc_cols: int
    max_cols: int
    acc_dtype: str = "f32"

    @property
    def uses_overlap(self) -> bool:
        return self.mode == "overlapped"

    @property
    def free_cols(self) -> int:
        return self.alloc_cols - self.used_cols

    def to_residents(self) -> tuple[TmemResident, ...]:
        """Materialize ``TmemResident`` entries ready for ``Tcgen05Spec`` validation."""
        packer = TmemPacker(limit=self.max_cols)
        if not self.uses_overlap:
            packer.alloc("acc", self.acc_cols, self.acc_dtype, "acc", stages=self.acc_stages)
        else:
            s0, s1 = self.acc_slots
            packer.alloc("acc_0", s0.cols, self.acc_dtype, "acc", stages=1, alias_group="acc_overlap")
            packer.alias(
                "acc_1",
                "acc_0",
                s1.cols,
                self.acc_dtype,
                "acc",
                col_offset=s1.col_start - s0.col_start,
                stages=1,
                alias_group="acc_overlap",
            )
        for aux in self.aux_residents:
            align = aux.col_start if aux.col_start > packer._cursor else 1
            packer.alloc(aux.name, aux.cols, aux.dtype, aux.layout, stages=aux.stages, align=align)
        return packer.build()

    def explain(self) -> str:
        """Human-readable summary of TMEM slots, trailing residents, and drain safety."""
        lines = [
            f"TmemBufferPlan(mode={self.mode}, acc={self.acc_stages}x{self.acc_cols} [{self.acc_dtype}], "
            f"used={self.used_cols}/{self.alloc_cols} cols, free={self.free_cols}, max={self.max_cols})",
        ]
        for sl in self.acc_slots:
            lines.append(f"  acc[{sl.stage}]       cols=[{sl.col_start:3d}..{sl.col_end:3d}) ({sl.cols} cols)")
        if self.uses_overlap:
            ov_lo = self.acc_slots[1].col_start
            ov_hi = self.acc_slots[0].col_end
            lines.append(
                f"  overlap      cols=[{ov_lo:3d}..{ov_hi:3d}) ({self.overlap_cols} cols) -> "
                f"epilogue must drain >= {self.drain_subtiles_before_reuse} subtile(s) "
                f"of {self.epilogue_subtile_cols} cols before producer reuses opposite stage"
            )
        for r in self.aux_residents:
            lines.append(
                f"  aux {r.name:<8s} cols=[{r.col_start:3d}..{r.col_end:3d}) "
                f"({r.stages}x{r.cols} {r.dtype} {r.layout})"
            )
        return "\n".join(lines)


def _round_up_alloc_cols(used: int, max_cols: int) -> int:
    for c in _SORTED_VALID_COLS:
        if c >= used and c <= max_cols:
            return c
    raise EmitError(
        "E-TMEM",
        f"TMEM footprint {used} cols exceeds maximum hardware allocation ({max_cols} cols)",
        None,
        "reduce accumulator width/stages, enable overlap, or shrink trailing scale/operand footprint",
    )


def _pack_aux(start_col: int, aux_requests: tuple[TmemAuxRequest, ...]) -> tuple[tuple[TmemResident, ...], int]:
    cursor = start_col
    packed: list[TmemResident] = []
    seen: set[str] = set()
    for req in aux_requests:
        if not req.name or req.name in seen or req.name in ("acc", "acc_0", "acc_1"):
            raise EmitError("E-TMEM", f"duplicate or reserved TMEM auxiliary name {req.name!r}", None, "use unique names")
        if req.cols <= 0 or req.stages <= 0 or req.align_cols <= 0:
            raise EmitError(
                "E-TMEM",
                f"invalid TMEM auxiliary request {req.name!r}: cols={req.cols}, stages={req.stages}, align={req.align_cols}",
                None,
                "provide positive column count, stage count, and alignment",
            )
        seen.add(req.name)
        col_start = ((cursor + req.align_cols - 1) // req.align_cols) * req.align_cols
        res = TmemResident(
            name=req.name,
            col_start=col_start,
            cols=req.cols,
            dtype=req.dtype,
            layout=req.layout,
            stages=req.stages,
        )
        packed.append(res)
        cursor = res.col_end
    return tuple(packed), cursor


def plan_tmem_layout(
    acc_cols: int,
    acc_stages: int = 2,
    *,
    epilogue_subtile_cols: int = 32,
    aux_requests: tuple[TmemAuxRequest, ...] | list[TmemAuxRequest] = (),
    allow_overlap: bool = True,
    acc_dtype: str = "f32",
    max_cols: int = 512,
) -> TmemBufferPlan:
    """Plan disjoint or overlapped Blackwell TMEM accumulator buffering plus trailing residents.

    Chooses disjoint buffering whenever ``acc_stages * acc_cols`` plus aligned trailing residents
    fits within ``max_cols`` (512 on Blackwell). When ``allow_overlap=True`` and ``acc_stages == 2``
    would otherwise exceed ``max_cols``, computes the minimal legal overlap width (a multiple of
    ``epilogue_subtile_cols`` strictly less than ``acc_cols``) and derives the exact number of
    epilogue subtiles that must drain before the MMA producer may overwrite the shared band.
    """
    if acc_cols <= 0 or acc_stages <= 0:
        raise EmitError("E-TMEM", f"acc_cols ({acc_cols}) and acc_stages ({acc_stages}) must be positive", None, "")
    if epilogue_subtile_cols <= 0 or acc_cols % epilogue_subtile_cols != 0:
        raise EmitError(
            "E-TMEM",
            f"acc_cols ({acc_cols}) must be a positive multiple of epilogue_subtile_cols ({epilogue_subtile_cols})",
            None,
            "choose epilogue_subtile_cols dividing acc_cols (e.g. 16, 32, or 64)",
        )
    if max_cols not in TCGEN05_VALID_TMEM_COLS:
        raise EmitError("E-TMEM", f"max_cols ({max_cols}) must be in {sorted(TCGEN05_VALID_TMEM_COLS)}", None, "")
    if acc_cols > max_cols:
        raise EmitError("E-TMEM", f"single accumulator stage ({acc_cols} cols) exceeds max_cols ({max_cols})", None, "")

    aux_tuple = tuple(aux_requests)

    # 1. Try clean disjoint layout first.
    disjoint_span = acc_stages * acc_cols
    aux_res, disjoint_end = _pack_aux(disjoint_span, aux_tuple)
    if disjoint_end <= max_cols:
        slots = tuple(TmemSlot(stage=i, col_start=i * acc_cols, cols=acc_cols) for i in range(acc_stages))
        alloc_cols = _round_up_alloc_cols(disjoint_end, max_cols)
        return TmemBufferPlan(
            mode="disjoint",
            acc_cols=acc_cols,
            acc_stages=acc_stages,
            epilogue_subtile_cols=epilogue_subtile_cols,
            acc_slots=slots,
            overlap_cols=0,
            drain_subtiles_before_reuse=0,
            aux_residents=aux_res,
            acc_span_cols=disjoint_span,
            used_cols=disjoint_end,
            alloc_cols=alloc_cols,
            max_cols=max_cols,
            acc_dtype=acc_dtype,
        )

    # 2. If disjoint does not fit, try minimal legal 2-stage accumulator overlap.
    if not allow_overlap or acc_stages != 2:
        raise EmitError(
            "E-TMEM",
            f"disjoint TMEM layout needs {disjoint_end} cols > {max_cols} "
            f"(acc={acc_stages}x{acc_cols}, overlap={'disabled' if not allow_overlap else f'unsupported for stages={acc_stages}'})",
            None,
            "enable allow_overlap=True with acc_stages=2, or reduce acc_cols / aux footprint",
        )

    max_subtiles = (acc_cols // epilogue_subtile_cols) - 1
    for drain_n in range(1, max_subtiles + 1):
        ov = drain_n * epilogue_subtile_cols
        span = 2 * acc_cols - ov
        cand_aux, cand_end = _pack_aux(span, aux_tuple)
        if cand_end <= max_cols:
            slots = (
                TmemSlot(stage=0, col_start=0, cols=acc_cols),
                TmemSlot(stage=1, col_start=acc_cols - ov, cols=acc_cols),
            )
            alloc_cols = _round_up_alloc_cols(cand_end, max_cols)
            return TmemBufferPlan(
                mode="overlapped",
                acc_cols=acc_cols,
                acc_stages=2,
                epilogue_subtile_cols=epilogue_subtile_cols,
                acc_slots=slots,
                overlap_cols=ov,
                drain_subtiles_before_reuse=drain_n,
                aux_residents=cand_aux,
                acc_span_cols=span,
                used_cols=cand_end,
                alloc_cols=alloc_cols,
                max_cols=max_cols,
                acc_dtype=acc_dtype,
            )

    raise EmitError(
        "E-TMEM",
        f"TMEM layout infeasible even with maximum 2-stage overlap: acc_cols={acc_cols}, "
        f"epilogue_subtile_cols={epilogue_subtile_cols}, disjoint_end={disjoint_end} > max_cols={max_cols}",
        None,
        "use acc_stages=1 or shrink accumulator / scale-factor column footprint",
    )


__all__ = [
    "TmemAuxRequest",
    "TmemSlot",
    "TmemBufferPlan",
    "plan_tmem_layout",
]
