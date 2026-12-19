# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Tile scheduling by cluster launch control, for Blackwell kernels.

The host launches one cluster per output tile, as an ordinary grid. A cluster
that has finished its tile asks the hardware to cancel the launch of a cluster
that has not started yet and takes over that cluster's tile. When nothing is
left to cancel, the answer says so and the cluster exits. The instructions are
described in the PTX ISA under ``clusterlaunchcontrol.try_cancel`` and
``clusterlaunchcontrol.query_cancel``.

``TileGrid`` is built on the host. It fixes the launch grid and the order in
which grid positions map to tiles, and it is passed to the kernel.
``TileScheduler`` is built in the kernel. It gives a CTA its first tile,
issues the cancel request and turns the answer into the next tile.
``Tile`` is a tile coordinate with a validity flag.

The kernel owns the response buffer, the mbarrier and whatever pipeline hands
the answer around. Nothing here allocates, waits or synchronises.
"""

import cutlass
from cutlass import Boolean, Int32, cute
from .ops import FastDivmod

__all__ = ["Tile", "TileGrid", "TileScheduler", "ATTN_L2_SECTION_BYTES", "attn_l2_swizzle_group"]

# Default Blackwell L2 cache section budget (50 MiB) for attention L2-swizzled LPT tile grouping.
ATTN_L2_SECTION_BYTES = 50 * 1024 * 1024


def attn_l2_swizzle_group(
    n_q_tiles: int,
    kv_bytes_per_head: int,
    l2_section_bytes: int = ATTN_L2_SECTION_BYTES,
) -> int:
    """Compute a static L2-swizzled reverse-m_block band width (1, 2, or 4) for attention LPT.

    Grouping consecutive longest-causal Q tiles per head keeps each KV head's K/V prefix hot
    inside a 50 MiB L2 section while preserving reverse-m_block LPT wave balance.
    """
    if n_q_tiles < 4 or kv_bytes_per_head <= 0:
        return 1
    heads_per_section = max(1, l2_section_bytes // kv_bytes_per_head)
    if heads_per_section >= 4 and n_q_tiles >= 8:
        return 4
    if heads_per_section >= 2:
        return 2
    return 1


class Tile:
    """A tile coordinate ``(m, n, l)`` and whether it is real work.

    ``coord`` holds three ``Int32``. ``valid`` is converted to ``Boolean``.
    When ``valid`` is false the coordinate means nothing. A ``Tile`` can be
    carried through dynamic loops: its values are the three coordinates and
    then the flag.
    """

    def __init__(self, coord, valid):
        self.coord = tuple(Int32(c) for c in coord)
        self.valid = Boolean(valid)

    def __extract_mlir_values__(self):
        return cutlass.extract_mlir_values(self.coord) + cutlass.extract_mlir_values(
            self.valid
        )

    def __new_from_mlir_values__(self, values):
        values = list(values)
        if len(values) != 4:
            raise ValueError(
                f"a Tile is rebuilt from 4 values, received {len(values)}"
            )
        return type(self)(values[:3], values[3])


class TileGrid:
    """Launch grid of a cluster-launch-control kernel, and its tile order.

    ``tiles_mnl`` is the problem's size in CTA tiles along M, N and the batch.
    Each entry is a Python int or a run-time ``Int32``. ``cluster_mnk`` is the
    cluster shape in CTAs; its last entry must be 1. With ``group`` above 1,
    clusters sweep bands ``group`` clusters wide, and ``m_fastest`` says
    whether consecutive clusters step along M (True) or along N (False).

    Build it on the host inside a jitted function, before the launch, and pass
    it to the kernel. Across that boundary it carries, in order, the run-time
    values of ``tiles_mnl``, ``cluster_mnk``, ``group`` and ``m_fastest``,
    then, when ``group`` is 1 and N is fastest, the fast divisors by the
    cluster counts along N and along M.

    ``cluster_layout`` maps a cluster's coordinate ``(m, n, l)`` to its
    position in the launch order. With ``group`` above 1 the grouped count is
    padded to a multiple of ``group``, so some positions fall outside the
    problem. Their tiles are returned like any other, and the kernel skips a
    tile at or beyond ``tiles_mnl``.
    """

    def __init__(self, tiles_mnl, cluster_mnk, group=1, m_fastest=True):
        if cluster_mnk[2] != 1:
            raise ValueError(
                f"cluster_mnk must have 1 as its last entry, got {cluster_mnk}"
            )
        if group < 1:
            raise ValueError(f"group must be 1 or more, got {group}")
        divisors = ()
        if group == 1 and not m_fastest:
            count_m, count_n = _cluster_counts(tiles_mnl, cluster_mnk)
            divisors = (
                FastDivmod(count_n),
                FastDivmod(count_m),
            )
        self._assign(tiles_mnl, cluster_mnk, group, m_fastest, divisors)

    def _assign(self, tiles_mnl, cluster_mnk, group, m_fastest, divisors):
        """Store the fields and derive the cluster layout from them."""
        self.tiles_mnl = tiles_mnl
        self.cluster_mnk = cluster_mnk
        self.cluster_mn = (cluster_mnk[0], cluster_mnk[1])
        self.group = group
        self.m_fastest = m_fastest
        self._divisors = divisors
        count_m, count_n = _cluster_counts(tiles_mnl, cluster_mnk)
        batch = tiles_mnl[2]
        g = group
        if g == 1:
            self.cluster_layout = cute.make_layout((count_m, count_n, batch))
        elif m_fastest:
            wide_n = cute.round_up(count_n, g)
            self.cluster_layout = cute.make_layout(
                (count_m, (g, wide_n // g), batch),
                stride=(g, (1, g * count_m), count_m * wide_n),
            )
        else:
            wide_m = cute.round_up(count_m, g)
            self.cluster_layout = cute.make_layout(
                ((g, wide_m // g), count_n, batch),
                stride=((1, g * count_n), g, wide_m * count_n),
            )

    @property
    def _is_identity(self):
        return self.group == 1 and self.m_fastest

    def launch_grid(self):
        """The grid to launch with, as a 3-tuple of block counts."""
        cm, cn = self.cluster_mn
        if self._is_identity:
            tm, tn, batch = self.tiles_mnl
            return (cute.round_up(tm, cm), cute.round_up(tn, cn), batch)
        return (cm, cn, cute.size(self.cluster_layout))

    @classmethod
    def for_attn_lpt(cls, grid_h, n_q_cta, cluster_mn=(1, 1), l2_group=1):
        """Build an L2-swizzled LPT attention TileGrid (heads along mode 0, reverse-m_block bands along mode 1)."""
        return cls(
            (grid_h, n_q_cta, Int32(1)),
            (cluster_mn[0], cluster_mn[1], 1),
            group=l2_group,
            m_fastest=True,
        )

    def _fields(self):
        return (
            self.tiles_mnl,
            self.cluster_mnk,
            self.group,
            self.m_fastest,
            self._divisors,
        )

    def __extract_mlir_values__(self):
        return cutlass.extract_mlir_values(self._fields())

    def __new_from_mlir_values__(self, values):
        fields = cutlass.new_from_mlir_values(self._fields(), list(values))
        rebuilt = object.__new__(type(self))
        rebuilt._assign(*fields)
        return rebuilt


def _cluster_counts(tiles_mnl, cluster_mnk):
    """Clusters needed to cover the tiles along M and along N."""
    return (
        cute.ceil_div(tiles_mnl[0], cluster_mnk[0]),
        cute.ceil_div(tiles_mnl[1], cluster_mnk[1]),
    )


class TileScheduler:
    """Hands out tiles to the CTAs of a kernel launched over a ``TileGrid``.

    Make one with ``create`` inside the kernel. ``first_tile`` is the tile of
    the CTA's own grid position. After that, ``request_next`` asks the
    hardware to cancel a cluster that has not started, and
    ``tile_from_response`` reads the answer once the caller has waited on the
    mbarrier. Every CTA of a cluster gets the same answer and adds its own
    offset within the cluster.

    It can be carried through dynamic loops. Its values are the CTA's offset
    in its cluster, the response pointer and the CTA's block index. The grid
    and the fence flag are fixed at trace time.
    """

    def __init__(self, grid, offset, response_ptr, block_idx, fence=True):
        self.grid = grid
        self.offset = tuple(offset)
        self.response_ptr = response_ptr
        self.block_idx = tuple(block_idx)
        self.fence = fence

    @classmethod
    def create(cls, grid, block_idx, grid_dim, response_ptr, fence=True):
        """Build the scheduler of this CTA.

        ``block_idx`` and ``grid_dim`` are the 3-tuples of
        ``cute.arch.block_idx()`` and ``cute.arch.grid_dim()``; the grid
        dimensions are not needed. ``response_ptr`` points to the 16-byte,
        16-byte aligned shared-memory word the hardware answers into. With
        ``fence`` set, every read of an answer is followed by a proxy fence.
        """
        x, y, z = (Int32(v) for v in block_idx)
        cm, cn = grid.cluster_mn
        offset = (x % cm, y % cn, Int32(0))
        return cls(grid, offset, response_ptr, (x, y, z), fence)

    @staticmethod
    def launch_grid(grid):
        """Same as ``grid.launch_grid()``."""
        return grid.launch_grid()

    def first_tile(self):
        """The tile of this CTA's own block index. It is always valid."""
        base = tuple(b - o for b, o in zip(self.block_idx, self.offset))
        return self._tile_at(base, True)

    def request_next(self, mbarrier_ptr):
        """Ask for a cluster to take over, from one elected thread of the warp.

        The answer lands in this scheduler's response buffer and completes on
        ``mbarrier_ptr``. Nothing waits here: the caller arms the mbarrier and
        waits on it before calling ``tile_from_response``.
        """
        with cute.arch.elect_one():
            cute.arch.issue_clc_query(mbarrier_ptr, self.response_ptr)

    def request_next_at(self, mbarrier_ptr, response_ptr):
        """Issue a staged CLC cancel query into ``response_ptr`` (for multi-stage / late-claim rings)."""
        with cute.arch.elect_one():
            cute.arch.issue_clc_query(mbarrier_ptr, response_ptr)

    def tile_from_response(self, response_ptr):
        """Decode the answer at ``response_ptr`` into this CTA's next tile.

        The answer is written through the async proxy and read here through
        the generic one, so with the fence flag set a proxy fence follows the
        read; a later request cannot then overwrite the buffer under it. The
        tile is invalid when no cluster was cancelled.
        """
        x, y, z, cancelled = cute.arch.clc_response(response_ptr)
        if self.fence:
            cute.arch.fence_proxy("async.shared", space="cta")
        return self._tile_at((x, y, z), cancelled)

    def _tile_at(self, base, valid):
        """Map a cluster's base block index to this CTA's tile."""
        grid = self.grid
        bx, by, bz = base
        if grid._is_identity:
            corner = (bx, by, bz)
        else:
            if grid._divisors:
                rest, cluster_n = divmod(bz, grid._divisors[0])
                batch, cluster_m = divmod(rest, grid._divisors[1])
            else:
                cluster_m, cluster_n, batch = grid.cluster_layout.get_flat_coord(bz)
            cm, cn = grid.cluster_mn
            corner = (cluster_m * cm, cluster_n * cn, batch)
        return Tile(tuple(c + o for c, o in zip(corner, self.offset)), valid)

    def _carried(self):
        return (self.offset, self.response_ptr, self.block_idx)

    def __extract_mlir_values__(self):
        return cutlass.extract_mlir_values(self._carried())

    def __new_from_mlir_values__(self, values):
        offset, response_ptr, block_idx = cutlass.new_from_mlir_values(
            self._carried(), list(values)
        )
        return type(self)(self.grid, offset, response_ptr, block_idx, self.fence)
