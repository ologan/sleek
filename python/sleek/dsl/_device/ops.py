# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Clean-room Blackwell CuTe DSL device helpers (Layer 3).

Reusable pointer, packed-vector bitcast, cluster DSMEM store, warp prefix scan,
and lean ``< 2^31`` unsigned ``FastDivmod`` primitives shared across Sleek
emitters and tile schedulers.

Technique notes:
- Lean 3-op unsigned ``< 2^31`` ``FastDivmod`` (host-precomputed multiplier +
  shift without full-u32 add-back, following Granlund-Montgomery / CUTLASS
  ``FastDivmod``).
- ``elem_pointer``, ``domain_offset_aligned``, ``store_shared_remote``,
  ``pack_f32x2_to_i64`` / ``unpack_i64_to_f32x2``, and ``warp_prefix_sum``
  follow standard Blackwell PTX / CuTe DSL idioms.
"""
from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint32, Uint64, const_expr
from cutlass._mlir.dialects import llvm
from cutlass.base_dsl.typing import Integer, Vector
from cutlass.cutlass_dsl import dsl_user_op

__all__ = [
    "ceil_log2_i32",
    "FastDivmod",
    "elem_pointer",
    "domain_offset_aligned",
    "pack_f32x2_to_i64",
    "unpack_i64_to_f32x2",
    "store_shared_remote",
    "warp_prefix_sum",
]


def ceil_log2_i32(n: Integer) -> Int32:
    """Compute ``ceil(log2(n))`` for ``1 <= n < 2^31`` via ``32 - ctlz(n - 1)``.

    Passes ``is_zero_poison=False`` so ``n == 1`` gives ``ctlz(0) == 32`` and
    returns ``0`` cleanly on both host launch-prep and device paths.
    """
    shifted = (Int32(n) - Int32(1)).ir_value()
    return Int32(32) - Int32(llvm.intr_ctlz(shifted, False))


class FastDivmod:
    """Host-precomputed magic-number unsigned divmod for ``0 <= dividend < 2^31``.

    Uses ``shift = max(ceil_log2(d) - 1, 0)`` and ``magic = ceil(2^(32+shift) / d)``
    stored mod ``2^32`` (``magic == 0`` marks ``d == 1``). On device each divmod
    takes one ``mul_hi`` + right-shift + select + multiply-sub instead of a full
    integer divide or 2-shift full-u32 add-back chain.
    """

    def __init__(self, divisor: Integer):
        if isinstance(divisor, int):
            if divisor <= 0 or divisor >= (1 << 31):
                raise ValueError(f"FastDivmod divisor must be in [1, 2^31 - 1], got {divisor}")
            divisor = Int32(divisor)
        self.divisor = divisor
        sh = cutlass.max(ceil_log2_i32(divisor) - Int32(1), Int32(0))
        d64 = Uint64(Uint32(divisor))
        hi_num = Uint64(Uint32(1) << Uint32(sh)) * Uint64(0x100000000)
        mult = (hi_num + d64 - Uint64(1)) // d64
        self.magic = Uint32(mult & Uint64(0xFFFFFFFF))
        self.shift = Uint32(sh)

    def divmod(self, dividend: Integer) -> tuple[Int32, Int32]:
        """Return ``(dividend // divisor, dividend % divisor)`` for ``0 <= dividend < 2^31``."""
        prod_hi = Uint32(cute.arch.mul_hi(Uint32(dividend), self.magic))
        raw_q = Int32(prod_hi >> self.shift)
        div_i32 = Int32(dividend)
        q = Int32(cutlass.select_(self.magic == Uint32(0), div_i32, raw_q))
        r = div_i32 - q * Int32(self.divisor)
        return q, r

    def __rdivmod__(self, dividend: Integer) -> tuple[Int32, Int32]:
        return self.divmod(dividend)

    def __rfloordiv__(self, dividend: Integer) -> Int32:
        q, _ = self.divmod(dividend)
        return q

    def __rmod__(self, dividend: Integer) -> Int32:
        _, r = self.divmod(dividend)
        return r

    def _state_fields(self):
        return (self.magic, self.shift, self.divisor)

    def __extract_mlir_values__(self):
        return cutlass.extract_mlir_values(self._state_fields())

    def __new_from_mlir_values__(self, values):
        magic, shift, divisor = cutlass.new_from_mlir_values(self._state_fields(), list(values))
        obj = object.__new__(FastDivmod)
        obj.magic = magic
        obj.shift = shift
        obj.divisor = divisor
        return obj


@dsl_user_op
def elem_pointer(tensor: cute.Tensor, coord: cute.Coord, *, loc=None, ip=None) -> cute.Pointer:
    """Compute a ``cute.Pointer`` to ``tensor[coord]`` without materializing a scalar load."""
    offset = cute.crd2idx(coord, tensor.layout, loc=loc, ip=ip)
    return tensor.iterator + offset


@dsl_user_op
def domain_offset_aligned(
    coord: cute.Coord, tensor: cute.Tensor, *, loc=None, ip=None
) -> cute.Tensor:
    """Offset a pointer-backed tensor by ``coord`` while preserving its assumed alignment."""
    if not isinstance(tensor.iterator, cute.Pointer):
        raise TypeError("domain_offset_aligned requires a pointer-backed cute.Tensor")
    base_ptr = elem_pointer(tensor, coord, loc=loc, ip=ip)
    aligned_ptr = cute.make_ptr(
        tensor.element_type,
        base_ptr.toint(),
        tensor.memspace,
        assumed_align=tensor.iterator.alignment,
    )
    return cute.make_tensor(aligned_ptr, tensor.layout)


@dsl_user_op
def pack_f32x2_to_i64(lo: Float32, hi: Float32, *, loc=None, ip=None) -> Int64:
    """Bitcast a pair of ``Float32`` scalars into a single 64-bit ``Int64`` register."""
    pair_vec = Vector.from_elements((Float32(lo), Float32(hi)), Float32, loc=loc, ip=ip)
    return pair_vec.bitcast(Int64, loc=loc, ip=ip).to_elements(loc=loc, ip=ip)[0]


@dsl_user_op
def unpack_i64_to_f32x2(word: Int64, *, loc=None, ip=None) -> tuple[Float32, Float32]:
    """Bitcast a 64-bit ``Int64`` register back into two ``Float32`` scalars."""
    word_vec = Vector.from_elements((Int64(word),), Int64, loc=loc, ip=ip)
    lo, hi = word_vec.bitcast(Float32, loc=loc, ip=ip).to_elements(loc=loc, ip=ip)
    return lo, hi


@dsl_user_op
def store_shared_remote(
    payload,
    dst_smem_ptr: cute.Pointer,
    mbar_ptr: cute.Pointer,
    peer_rank: cute.typing.Int,
    *,
    loc=None,
    ip=None,
) -> None:
    """Issue a 4-, 8-, or 16-byte asynchronous DSMEM store to a peer CTA in the cluster."""
    items = payload if isinstance(payload, (tuple, list)) else (payload,)
    words = []
    for item in items:
        val = Float32(item) if isinstance(item, float) else Int32(item) if isinstance(item, int) else item
        ty = type(val)
        if const_expr(ty is Int32):
            words.append(val)
        elif const_expr(ty.width == 32):
            words.append(val.bitcast(Int32, loc=loc, ip=ip))
        else:
            words.extend(
                Vector.from_elements((val,), ty, loc=loc, ip=ip)
                .bitcast(Int32, loc=loc, ip=ip)
                .to_elements(loc=loc, ip=ip)
            )
    n_words = len(words)
    if n_words not in (1, 2, 4):
        raise ValueError(f"store_shared_remote requires 4, 8, or 16 bytes, got {n_words * 4} bytes")
    packed = words[0] if const_expr(n_words == 1) else tuple(words)
    cute.arch.store_async_dsmem(dst_smem_ptr, packed, mbar_ptr, peer_rank, loc=loc, ip=ip)


@cute.jit
def warp_prefix_sum(val: Int32, lane: Int32 | None = None) -> Int32:
    """Inclusive 32-lane warp prefix sum using ``shfl.sync.up``."""
    lane_id = cute.arch.lane_idx() if const_expr(lane is None) else lane
    acc = val
    for step in cutlass.range_constexpr(5):
        delta = 1 << step
        prev = cute.arch.shuffle_sync_up(acc, offset=delta, mask_and_clamp=0)
        if lane_id >= Int32(delta):
            acc = acc + prev
    return acc
