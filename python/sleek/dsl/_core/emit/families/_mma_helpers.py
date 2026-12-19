# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Printers for the small device functions that the warp-MMA kernels share.

The kernels built on the m16n8k16 warp-level multiply (BF16 or FP16 inputs,
FP32 accumulator) use the same few helpers: a swizzled shared-memory tile
layout, a row/column view and an A-operand view of an accumulator fragment, a
transposed view of a shared-memory tile, and sum and max reductions over the
four lanes that hold one row of a fragment.

Each printer writes one helper into a generated module through the caller's
writer w: w(text) writes one line, and the lines written inside
"with w.block():" are indented one level. Each printed function is followed by
one blank line. The printed code refers to the layout-algebra module by the
name cute, and to the type names passed in as text. This module needs nothing
but Python itself.
"""

__all__ = [
    "emit_smem_swizzle_layout",
    "emit_acc_rowcol_view",
    "emit_smem_transpose_view",
    "emit_acc_to_a_frag",
    "emit_quad_reductions",
]

# Every swizzle permutes 8-element (16-byte) chunks by the row index within a
# group of 8 rows: base 3, shift 3. Only the number of bits varies.
_SWIZZLE_BASE = 3
_SWIZZLE_SHIFT = 3
_ATOM_ROWS = 8


def _print_lines(w, lines):
    """Write each line; a nested list is written one block deeper."""
    for line in lines:
        if isinstance(line, list):
            with w.block():
                _print_lines(w, line)
        else:
            w(line)


def _swizzled_atom_lines(width, bits):
    """Lines that build the swizzled atom and leave it in the name swizzled.

    width and bits are printed as given, so they may be numbers or names. The
    atom is 8 rows of width 16-bit elements, row-major, composed with
    Swizzle(bits, 3, 3) at offset 0.
    """
    return [
        f"atom = cute.make_layout(({_ATOM_ROWS}, {width}), stride=({width}, 1))",
        f"swizzled = cute.make_composed_layout(cute.make_swizzle({bits}, {_SWIZZLE_BASE}, {_SWIZZLE_SHIFT}), 0, atom)",
    ]


def emit_smem_swizzle_layout(w, *, fn_name="_smem_tile_layout", dynamic_width=False):
    """Print fn_name(rows, cols), the shared-memory layout of a 16-bit tile.

    The printed function tiles a swizzled atom of 8 rows over (rows, cols),
    rows first. By default the atom rows are 64 elements (128 bytes) wide and
    the swizzle has 3 bits. With dynamic_width the printed function picks
    32-element (64-byte) rows and 2 bits when cols is below 64, and the
    default atom otherwise; cols must be known when the kernel is traced.
    """
    if dynamic_width:
        body = ["width, bits = (32, 2) if cols < 64 else (64, 3)"]
        body += _swizzled_atom_lines("width", "bits")
    else:
        body = _swizzled_atom_lines(64, 3)
    body.append("return cute.tile_to_shape(swizzled, (rows, cols), (0, 1))")
    _print_lines(w, [f"def {fn_name}(rows, cols):", body, ""])


def emit_acc_rowcol_view(w, *, fn_name="_acc_rowcol"):
    """Print fn_name(frag), a (rows, columns) view of an accumulator fragment.

    The fragment's layout is ((2, 2), m_rep, n_rep): per 16x8 atom, a thread
    holds two adjacent columns (inner 2) in two rows 8 apart (outer 2). The
    printed function returns a tensor over the same registers whose layout is
    ((2, m_rep), (2, n_rep)), rows in the first mode and columns in the
    second. It rearranges a compact layout over the fragment's shape into that
    form and composes the fragment's layout with it; no value is copied.
    """
    # (rows, columns) = ((outer 2, m_rep), (inner 2, n_rep)), read from the
    # shape or the stride of the compact layout idx.
    pick = "(({0}[0][1], {0}[1]), ({0}[0][0], {0}[2]))"
    _print_lines(w, [
        f"def {fn_name}(frag):",
        [
            "idx = cute.make_layout(frag.layout.shape)",
            "view = cute.make_layout(",
            [
                pick.format("idx.shape") + ",",
                "stride=" + pick.format("idx.stride") + ",",
            ],
            ")",
            "return cute.make_tensor(frag.iterator, cute.composition(frag.layout, view))",
        ],
        "",
    ])


def emit_smem_transpose_view(w, *, fn_name="_transpose_2d"):
    """Print fn_name(tile), the (N, M) view of a 2-D shared-memory tile (M, N).

    Element (j, i) of the view is element (i, j) of the tile: the tile is
    composed with the row-major layout (N, M):(M, 1).
    """
    _print_lines(w, [
        f"def {fn_name}(tile):",
        [
            "m = cute.size(tile, mode=[0])",
            "n = cute.size(tile, mode=[1])",
            "return cute.composition(tile, cute.make_layout((n, m), stride=(m, 1)))",
        ],
        "",
    ])


def emit_acc_to_a_frag(w, *, fn_name="_acc_to_a_frag", dst_dtype="cutlass.BFloat16"):
    """Print the jit function fn_name(acc_frag), an accumulator as an A operand.

    The printed function converts the accumulator fragment to dst_dtype in a
    new register fragment of the same layout, then regroups it: each pair of
    adjacent 8-column atoms along N becomes one 16-wide K block of the A
    operand of the next m16n8k16 multiply. The layout ((2, 2), m_rep, n_rep)
    becomes ((2, 2, 2), m_rep, n_rep / 2) with every stride kept. The caller
    guarantees that n_rep is even.
    """
    # Leaves of the divided layout ((v0, v1), m_rep, (pair, n_rep / 2)),
    # in the order of the new layout ((v0, v1, pair), m_rep, n_rep / 2).
    order = ("[0][0]", "[0][1]", "[2][0]", "[1]", "[2][1]")

    def regrouped(attr):
        e = [f"div.{attr}{o}" for o in order]
        return f"(({e[0]}, {e[1]}, {e[2]}), {e[3]}, {e[4]})"

    _print_lines(w, [
        "@cute.jit",
        f"def {fn_name}(acc_frag: cute.Tensor):",
        [
            f"frag = cute.make_fragment_like(acc_frag, {dst_dtype})",
            f"frag.store(acc_frag.load().to({dst_dtype}))",
            "div = cute.logical_divide(frag.layout, (None, None, 2))",
            "layout = cute.make_layout(",
            [regrouped("shape") + ",", "stride=" + regrouped("stride") + ","],
            ")",
            "return cute.make_tensor(frag.iterator, layout)",
        ],
        "",
    ])


def emit_quad_reductions(w, *, f32_type="cutlass.Float32"):
    """Print the jit functions _quad_sum(x) and _quad_max(x), x of f32_type.

    Each reduces a value over the four consecutive lanes that hold one row of
    an m16n8k16 fragment, with two butterfly shuffles over the full warp
    (offset 2, then 1; mask -1, clamp 31). Every lane of the quad ends with
    the sum or the maximum.
    """
    def step(combine, offset):
        partner = f"cute.arch.shuffle_sync_bfly(x, offset={offset}, mask=-1, mask_and_clamp=31)"
        return combine(partner)

    reductions = (
        ("_quad_sum", lambda p: f"x + {p}"),
        ("_quad_max", lambda p: f"cute.arch.fmax(x, {p})"),
    )
    for name, combine in reductions:
        _print_lines(w, [
            "@cute.jit",
            f"def {name}(x: {f32_type}):",
            [f"x = {step(combine, 2)}", f"return {step(combine, 1)}"],
            "",
        ])
