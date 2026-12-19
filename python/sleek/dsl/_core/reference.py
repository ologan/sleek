# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Every constant a plan field takes from a reference kernel, in one table.

The reference kernels are hand-written CuTe DSL kernels that the generator's first output reproduced
PTX-for-PTX ([ev:reference-kernels]); they are not part of this package.  Each was written after the
CUTLASS examples named below, so its choices are the examples' unless a comment says otherwise.

A plan field may be labelled *derived* only if its value is computed from the program, the target,
device facts and other plan fields -- never from this table.  Reads go through ``ref()``, which
records them; ``plan.make_plan`` refuses (E-PROV) a field labelled derived whose computation read
the table, and tests/test_provenance.py checks that every field that reads it says ``arbitrary`` (or
``pinned``).  Measured values are not here: they live in ``plan.MEASURED`` and cite their evidence.
Pure Python.
"""

_READS = []

REFERENCE = {
    # (MMA op, schedule shape) -> the reference kernel and the choices only it fixes
    ("MmaF16BF16Op", "cooperative"): {
        "ref": "a hand-written BF16 GEMM on the Task Scheduling API, one 8-warp math group (after the CUTLASS "
               "SM120 example blackwell_geforce/kernel/dense_gemm/dense_gemm.py)",
        "tile_mnk": (128, 128, 64),          # the reference's tile; BF16 is throttled on this card, not swept
        "mainloop": "ldmatrix_first",        # the two orders measured within 1.5 %, either way
        "store_atom": ("sm90", 4),           # sm90_get_smem_store_op: StMatrix x4
        "atom_layout": (4, 2, 1),
    },
    ("MmaMXF8Op", "cooperative"): {
        "ref": "a hand-written MXFP8 GEMM on the Task Scheduling API, one 8-warp math group (after the CUTLASS "
               "SM120 example dense_blockscaled_gemm_persistent_cooperative.py)",
        "mainloop": "ldmatrix_first",        # the CUTLASS examples' order
        "store_atom": ("sm120", 2),          # sm120_get_smem_store_op: StMatrix x2
        "atom_layout": (4, 2, 1),
    },
    ("MmaF16BF16Op", "pingpong"): {
        "ref": "a hand-written SM120 BF16 ping-pong GEMM (128x128, two 4-warp math groups alternating tiles), "
               "on the cooperative BF16 reference's operand path; selectable by a pin only",
        "tile_mnk": (128, 128, 64),          # reference 128x128 tile; bK 64 as the cooperative BF16 reference
        "mainloop": "ldmatrix_first",        # as both BF16 and MXFP8 references
        "store_atom": ("sm90", 4),           # sm90_get_smem_store_op for a 16-bit C (the BF16 reference's atom)
        "atom_layout": (2, 2, 1),            # four warps per group, as the MXFP8 ping-pong reference
    },
    ("MmaMXF8Op", "pingpong"): {
        "ref": "a hand-written MXFP8 ping-pong GEMM on cutlass.pipeline (after the CUTLASS SM120 example "
               "dense_blockscaled_gemm_persistent_pingpong.py)",
        "mainloop": "ldmatrix_first",        # the CUTLASS ping-pong example's order
        "store_atom": ("sm120", 2),
        "atom_layout": (2, 2, 1),
    },
    # the CUTLASS SM90/SM120 examples' warp-specialised register split (setmaxnreg)
    "regs.compute": 232,
    "regs.load": 40,
    # one producer warp, as every reference
    "warps.load": 1,
    # the examples' stage heuristic: capacity - 1 KiB - 1 KiB - epilogue buffers
    "smem_reserve": 2048,
    # epilogue staging stages: "4 unless that leaves fewer than 2 operand stages" (the examples)
    "epi_stage": 4,
    # sm90_utils.compute_epilogue_tile_shape for a non-cooperative 16-bit C: (min(64, bM), min(32, bN))
    "epi_tile": (64, 32),
    # the reference quantisers: the shuffle variant's exchange buffer (f32) and the smem variant's row pitch
    "xch_floats": 1024,
    "v_pitch": 136,
}


def ref(*path):
    """Read the reference table (recorded: see plan.make_plan)."""
    v = REFERENCE
    for p in path:
        v = v[p]
    _READS.append("/".join(str(p) for p in path))
    return v


def has(*path):
    """Whether the table has an entry (not recorded: deciding to read is not reading)."""
    v = REFERENCE
    for p in path:
        if not isinstance(v, dict) or p not in v:
            return False
        v = v[p]
    return True


def take_reads():
    out = tuple(_READS)
    _READS.clear()
    return out
