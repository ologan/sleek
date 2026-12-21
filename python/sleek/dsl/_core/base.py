# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Element types, memory spaces, layout families, targets and the user-facing error type.

Pure Python: nothing here imports cutlass.
"""
from __future__ import annotations

import inspect
import os
import sys
from dataclasses import dataclass


# ------------------------------------------------------------------------------ errors
class EmitError(Exception):
    """A program the generator refuses.  Carries the user's line and the fix."""

    def __init__(self, code: str, message: str, where: "Where | None", fix: str):
        self.code, self.message, self.where, self.fix = code, message, where, fix
        loc = f"{where.file}:{where.line}: " if where else ""
        src = f"\n    {where.text}" if where and where.text else ""
        super().__init__(f"{loc}error[{code}]: {message}{src}\n  fix: {fix}")

    def __reduce__(self):
        return (EmitError, (self.code, self.message, self.where, self.fix))


class InternalScheduleError(RuntimeError):
    """Internal schedule-builder / emitter invariant failure."""

    def __init__(self, message: str, *, where: "Where | None" = None):
        self.message = message
        self.where = where
        loc = f"{where.file}:{where.line}: " if where else ""
        super().__init__(f"{loc}internal schedule error: {message}")


@dataclass(frozen=True)
class Where:
    """The user's source line that created a program node."""
    file: str
    line: int
    text: str

    @staticmethod
    def here(skip_files=()) -> "Where":
        """The first stack frame outside this package (the user's call site). The frames are walked one by one and only a
        candidate's source line is read (`inspect.getframeinfo` of that frame, as `inspect.stack()` gives it): `inspect.stack()`
        read every frame's, about 70 ms a call under pytest."""
        pkg = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        frame = sys._getframe(1)
        while frame is not None:
            if not os.path.abspath(frame.f_code.co_filename).startswith(pkg + os.sep):
                fr = inspect.getframeinfo(frame, 1)
                f = os.path.abspath(fr.filename)
                if not f.startswith(pkg + os.sep) and f not in skip_files:
                    text = (fr.code_context[0].strip() if fr.code_context else "")
                    return Where(os.path.relpath(f), fr.lineno, text)
            frame = frame.f_back
        return Where("<unknown>", 0, "")

    def tag(self) -> str:
        return f"{os.path.basename(self.file)}:{self.line}"


# ------------------------------------------------------------------------------ dtypes
@dataclass(frozen=True)
class DType:
    name: str        # Sleek / torch spelling
    cutlass: str     # cutlass.<name>
    width: int       # bits
    kind: str        # "float" | "int" | "scale"

    @property
    def is_float(self):
        return self.kind == "float"

    @property
    def is_int(self):
        return self.kind == "int"

    @property
    def computes_in_fp32(self):
        """design rule: 16- and 8-bit floats compute in float32 and round once."""
        return self.kind == "float" and self.width < 32

    def __str__(self):
        return self.name


class dt:
    f32 = DType("float32", "Float32", 32, "float")
    bf16 = DType("bfloat16", "BFloat16", 16, "float")
    f16 = DType("float16", "Float16", 16, "float")
    e4m3 = DType("float8_e4m3fn", "Float8E4M3FN", 8, "float")
    e5m2 = DType("float8_e5m2", "Float8E5M2", 8, "float")
    e8m0 = DType("float8_e8m0fnu", "Float8E8M0FNU", 8, "scale")
    e2m1 = DType("float4_e2m1fn", "Float4E2M1FN", 4, "float")   # declarable (MXFP4 / NVFP4); not built
    i32 = DType("int32", "Int32", 32, "int")
    u32 = DType("uint32", "Uint32", 32, "int")
    u16 = DType("uint16", "Uint16", 16, "int")
    u8 = DType("uint8", "Uint8", 8, "int")
    i64 = DType("int64", "Int64", 64, "int")      # L2: a GEMM epilogue's index vector (head_lse's targets)
    bool = DType("bool", "Boolean", 1, "bool")    # a comparison's result (the expression tree only; not stored)
    ALL = None  # filled below


dt.ALL = {d.name: d for d in (dt.f32, dt.bf16, dt.f16, dt.e4m3, dt.e5m2, dt.e8m0, dt.e2m1, dt.i32, dt.u32, dt.u16, dt.u8, dt.i64)}


# ------------------------------------------------------------------------------ memory spaces
GMEM, SMEM, RMEM = "gmem", "smem", "rmem"


# ------------------------------------------------------------------------------ targets
@dataclass(frozen=True)
class Target:
    arch: str                 # "sm_120a", "sm_100f", "sm_103f", ...
    smem_capacity: int        # bytes per block (explicit, never queried)
    num_sms: int              # a card fact kept only for the card table's default; the plan
                              # does not read it (max_active_clusters is a launch argument)
    features: frozenset       # what the architecture provides
    regs_per_sm: int = 65536  # 32-bit registers per SM (one CTA per SM gets them all)
    max_threads: int = 1024   # threads per block
    # Published architecture hardware rates (provenance = "published" until measured).
    tmem_cols: int = 0                    # Tensor Memory columns per SM (512 on SM100/SM103; 0 on SM120)
    smem_read_bytes_per_clk: int = 128    # Published SMEM read bandwidth per SM per clock (32 banks x 4 B)
    tc_bf16_flops_per_clk: int = 0        # Published dense BF16 tensor-core FLOPs/clk/SM (8192 on SM100/SM103)
    mufu_ops_per_clk: int = 16            # Published SFU/MUFU ops/clk/SM (16 on SM100/SM120; 32 on SM103)
    max_cluster_smem_cap: int = 0         # Configurable per-CTA SMEM cap (bytes)
    rate_provenance: str = "published"    # Explicit provenance tag for unmeasured architecture rates
    family: str = "sm12x"                 # Blackwell ISA family: "sm10x" (datacenter tcgen05) | "sm12x" (workstation/edge warp MMA)
    parent: str | None = None             # Parent target in the NVIDIA ISA feature tree (e.g. "sm_100f" -> "sm_103f")

    def has(self, feature):
        return feature in self.features

    @property
    def is_sm10x(self) -> bool:
        return self.family == "sm10x"

    @property
    def is_sm12x(self) -> bool:
        return self.family == "sm12x"


@dataclass(frozen=True)
class Card:
    """Facts about one board, apart from its architecture: what measured defaults were
    measured on, and what a launch may read."""
    name: str
    arch: str
    num_sms: int
    l2_bytes: int


CARDS = {
    "rtx5070ti": Card("RTX 5070 Ti", "sm_120a", 70, 48 << 20),
    "dgx_spark": Card("DGX Spark", "sm_121a", 48, 24 << 20),
    "b200": Card("B200", "sm_100a", 148, 126 << 20),
    # Measured on Modal NVIDIA B300 SXM6 AC (results/modal/goldens/b300.json, 2026-12-10: 148 SMs, CC 10.3)
    "b300": Card("B300", "sm_103a", 148, 126 << 20),
}
DEFAULT_CARD = "rtx5070ti"      # the card every measured provenance in plan.py names


def default_card_for(arch: str) -> str:
    """Return the default card key for an architecture (``sm_120a`` -> ``rtx5070ti``)."""
    for key, card in CARDS.items():
        if card.arch == arch:
            return key
    if arch == "sm_100f":
        return "b200"
    if arch == "sm_103f":
        return "b300"
    return DEFAULT_CARD


from . import target_caps as _target_caps

# Blackwell ISA feature hierarchy:
#   BLACKWELL_COMMON_FEATURES (TMA, mbarrier, ldmatrix/stmatrix, setmaxnreg, pdl, shfl, atomic_fmax_f32)
#     ├── SM12X_BASE_FEATURES (+ warp_mma_f16bf16, warp_mma_blockscaled) -> sm_120a, sm_121a
#     └── SM10X_BASE_FEATURES (+ tcgen05, redux_f32) -> sm_100f/sm_100a -> sm_103f/sm_103a
BLACKWELL_COMMON_FEATURES = frozenset({
    "tma", "ldmatrix", "stmatrix", "mbarrier", "setmaxnreg",
    "atomic_fmax_f32", "shfl", "pdl",
    # Empirically verified under ptxas 13.5.79 / PTX ISA 9.5 across all Blackwell targets:
    "ptx95_trig_2pi", "ptx95_locality_sregs", "atom_b16", "atom_b128", "cp_wait_sync_restrict",
})
SM12X_BASE_FEATURES = BLACKWELL_COMMON_FEATURES | frozenset({
    "warp_mma_f16bf16", "warp_mma_blockscaled",
})
_SM100_BASE_FEATURES = BLACKWELL_COMMON_FEATURES | frozenset({
    "warp_mma_f16bf16", "tcgen05", "redux_f32",
})
_SM100A_FEATURES = _SM100_BASE_FEATURES | _target_caps.features_for_target("sm_100a")
_SM103A_FEATURES = _SM100_BASE_FEATURES | _target_caps.features_for_target("sm_103a")
# sm_100f admits only the intersection of sm_100a, sm_103a, and the
# forms that actually assemble on sm_100f under the product compiler (plus warp_mma_f16bf16 removed).
_SM100F_PROBED = _target_caps.features_for_target("sm_100f")
_SM100F_FEATURES = ((_SM100_BASE_FEATURES - {"warp_mma_f16bf16"})
                    | (_target_caps.features_for_target("sm_100a")
                       & _target_caps.features_for_target("sm_103a")
                       & _SM100F_PROBED))
_SM103F_PROBED = _target_caps.features_for_target("sm_103f")
_SM103F_FEATURES = ((_SM100_BASE_FEATURES - {"warp_mma_f16bf16"})
                    | (_target_caps.features_for_target("sm_103a")
                       & _SM103F_PROBED))

TARGETS = {
    "sm_120a": Target(
        "sm_120a", 101376, 70, SM12X_BASE_FEATURES,
        tmem_cols=0, smem_read_bytes_per_clk=128, tc_bf16_flops_per_clk=1024,
        mufu_ops_per_clk=16, max_cluster_smem_cap=101376,
        family="sm12x", parent=None,
    ),
    "sm_121a": Target(
        "sm_121a", 101376, 48, SM12X_BASE_FEATURES,
        tmem_cols=0, smem_read_bytes_per_clk=128, tc_bf16_flops_per_clk=1024,
        mufu_ops_per_clk=16, max_cluster_smem_cap=101376,
        family="sm12x", parent="sm_120a",
    ),
    "sm_100a": Target(
        "sm_100a", 232448, 148, _SM100A_FEATURES,
        tmem_cols=512, smem_read_bytes_per_clk=128, tc_bf16_flops_per_clk=8192,
        mufu_ops_per_clk=16, max_cluster_smem_cap=232448,
        family="sm10x", parent="sm_100f",
    ),
    # Measured on Modal NVIDIA B300 SXM6 AC (results/modal/goldens/b300.json, 2026-12-10: 148 SMs)
    "sm_103a": Target(
        "sm_103a", 232448, 148, _SM103A_FEATURES,
        tmem_cols=512, smem_read_bytes_per_clk=128, tc_bf16_flops_per_clk=8192,
        mufu_ops_per_clk=32, max_cluster_smem_cap=232448,
        family="sm10x", parent="sm_103f",
    ),
    # sm_100f is the production SM100/SM103 family target;
    # tcgen05 is its ONLY tensor-core path (warp_mma=0) and conservative SM100 rates apply.
    "sm_100f": Target(
        "sm_100f", 232448, 148, _SM100F_FEATURES,
        tmem_cols=512, smem_read_bytes_per_clk=128, tc_bf16_flops_per_clk=8192,
        mufu_ops_per_clk=16, max_cluster_smem_cap=232448,
        family="sm10x", parent=None,
    ),
    # sm_103f is the SM103+ family-forward target (B300+): tcgen05-only with SM103 hardware
    # tcgen05.ld.red TMEM reducing loads and 2x SFU (mufu_ops_per_clk=32).
    "sm_103f": Target(
        "sm_103f", 232448, 148, _SM103F_FEATURES,
        tmem_cols=512, smem_read_bytes_per_clk=128, tc_bf16_flops_per_clk=8192,
        mufu_ops_per_clk=32, max_cluster_smem_cap=232448,
        family="sm10x", parent="sm_100f",
    ),
}

# MMA ops the generator knows: name -> (operand dtypes, accumulator dtype, inst shape, feature)
MMA_OPS = {
    "MmaF16BF16Op": ({dt.bf16, dt.f16}, dt.f32, (16, 8, 16), "warp_mma_f16bf16"),
    "MmaMXF8Op": ({dt.e4m3, dt.e5m2}, dt.f32, (16, 8, 32), "warp_mma_blockscaled"),
    "MmaMXF8F6F4Op": ({dt.e4m3, dt.e5m2, dt.e2m1}, dt.f32, (16, 8, 32), "warp_mma_blockscaled"),
    # kind::mxf4 (E8M0, 32 per scale) and kind::mxf4nvf4 (UE4M3, 16 per scale)
    "MmaMXF4Op": ({dt.e2m1}, dt.f32, (16, 8, 64), "warp_mma_blockscaled"),
    "MmaMXF4NVF4Op": ({dt.e2m1}, dt.f32, (16, 8, 64), "warp_mma_blockscaled"),
    "tcgen05.MmaF16BF16Op": ({dt.bf16, dt.f16}, dt.f32, (128, 256, 16), "tcgen05"),
    "tcgen05.MmaMXF8F6F4Op": ({dt.e4m3, dt.e5m2, dt.e2m1}, dt.f32, (128, 128, 32), "tcgen05"),
    "tcgen05.MmaMXF4Op": ({dt.e2m1}, dt.f32, (128, 128, 64), "tcgen05"),
    "tcgen05.MmaMXF4NVF4Op": ({dt.e2m1}, dt.f32, (128, 128, 64), "tcgen05"),
}

# Layout conversions, by (from, to): cost class.  Used by the layout check's message.
CONVERSIONS = {
    ("smem_stage", "mma_operand_regs"): ("ldmatrix", "smem->registers, one instruction per 8x8x4"),
    ("mma_accumulator", "smem_epilogue"): ("stmatrix", "registers->smem, epilogue staging"),
    ("mma_accumulator", "mma_operand_regs"): ("re-view", "free: the FlashAttention-2 trick, same registers"),
    ("mma_accumulator", "row_blocks"): ("smem round trip", "registers->smem->registers, one barrier"),
    ("mma_accumulator", "warp_row_blocks"): ("warp shuffle", "shfl.sync inside a warp"),
}


def is_blockscaled_program(prog) -> bool:
    """Return True if ``prog`` uses block-scaled FP4/MXFP8 tcgen05 MMA (``scales`` or MX8 grouped GEMM)."""
    g = getattr(prog, "graph", prog)
    ops = getattr(g, "ops", None)
    if not ops:
        return False
    for op in ops:
        if getattr(op, "scales", None):
            return True
        if getattr(op, "op_name", None) == "grouped_matmul":
            attr = getattr(op, "attr", None)
            if isinstance(attr, tuple) and len(attr) >= 3 and bool(attr[2]):
                return True
    return False


def resolve_compile_target(prog, target: str) -> str:
    """Resolve the effective CUDA compilation target for ``prog``.

    Under CUTLASS 4.9.0, ``tcgen05.BlockScaledMmaOp.admissible_archs`` supports
    ``[sm_100a, sm_100f, sm_103a, sm_107a, sm_110a]`` and rejects ``sm_103f``.
    Automatically resolve ``sm_103f`` -> ``sm_103a`` for block-scaled FP4/MXFP8 programs
    targeting B300 native so portable/native comparisons work seamlessly.
    """
    t = str(target or "")
    if t == "sm_103f" and is_blockscaled_program(prog):
        return "sm_103a"
    return t
