# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Canonical block-scaled storage format (``BlockScaled``) and producer policy (``QuantPolicy``).

Pure Python standard library only (plus ``.base``): zero third-party or runtime imports.
Provides CuTe 4.9.0-aligned scale-factor layout, padded shape, offset, and byte-size
calculations alongside the ``@kernel`` DSL surface methods.
"""
from __future__ import annotations

import math
import operator
from dataclasses import dataclass, replace

from .base import DType, EmitError, Where, dt

__all__ = [
    "BlockScaled",
    "QuantPolicy",
    "MX8",
    "MXFP8_E4M3",
    "MX8_E5M2",
    "MXFP8_E5M2",
    "MXFP8_FLAT",
    "MXFP4",
    "NVFP4",
    "NVFP4_SM103",
    "NVFP4_RNE",
    "NVFP4_MODELOPT",
    "FP8_BLOCK_1X128",
    "FP8_BLOCK_128X128",
]

_UNSET = object()

_VALID_SCALE_LAYOUTS = ("cutlass_128x4", "sm103_8x4x4", "flat_2d")
_VALID_SCALE_RULES = ("mx", "nv_rne", "nv_ceil", "fp32_amax")
_VALID_ROUNDINGS = ("rn_satfinite", "rs_satfinite")
_VALID_TRANSFORMS = ("h16_rht",)
_VALID_NAN_POLICIES = ("propagate", "quiet_saturate")


def _is_bool_like(val: object) -> bool:
    return isinstance(val, bool) or type(val).__name__ in ("bool", "bool_")


def _type_label(val: object) -> str:
    t = type(val)
    mod = t.__module__
    if mod and mod != int.__module__:
        return f"{mod}.{t.__qualname__}"
    return t.__qualname__


def _strict_int(name: str, val: object) -> int:
    if _is_bool_like(val):
        raise TypeError(f"{name} must be an int (not bool), got {_type_label(val)} ({val!r})")
    if isinstance(val, int):
        return int(val)
    if not isinstance(val, type):
        try:
            return operator.index(val)
        except TypeError:
            pass
    raise TypeError(f"{name} must be an int, got {_type_label(val)} ({val!r})")


def _normalize_block_pair(val: object, name: str) -> tuple[int, int]:
    if not isinstance(val, tuple) or len(val) != 2:
        raise TypeError(f"{name} must be a 2-tuple of positive ints, got {val!r}")
    br = _strict_int(f"{name}[0]", val[0])
    bc = _strict_int(f"{name}[1]", val[1])
    if br <= 0 or bc <= 0:
        raise ValueError(f"{name} entries must be positive, got {(br, bc)}")
    return (br, bc)


def _normalize_block_arg(val: object) -> tuple[int, int]:
    if _is_bool_like(val):
        raise TypeError(
            f"block must be a positive int or 2-tuple of positive ints (not bool), "
            f"got {_type_label(val)} ({val!r})"
        )
    if isinstance(val, tuple):
        return _normalize_block_pair(val, "block")
    if not isinstance(val, type):
        try:
            bc = operator.index(val)
        except TypeError:
            pass
        else:
            if bc <= 0:
                raise ValueError(f"block must be positive, got {bc}")
            return (1, bc)
    raise TypeError(
        f"block must be a positive int or 2-tuple of positive ints, got {_type_label(val)} ({val!r})"
    )


def _validate_logical_shape(logical_shape: object) -> tuple[int, ...]:
    if not isinstance(logical_shape, (tuple, list)):
        raise TypeError(
            f"logical_shape must be a tuple or list of positive ints, got {type(logical_shape).__name__}"
        )
    if len(logical_shape) < 2:
        raise ValueError(f"logical_shape must have rank >= 2, got {tuple(logical_shape)!r}")
    out = tuple(_strict_int(f"logical_shape[{i}]", d) for i, d in enumerate(logical_shape))
    if any(d <= 0 for d in out):
        raise ValueError(f"logical_shape entries must be positive, got {out!r}")
    return out


def _validate_is_k_major(is_k_major: object) -> bool:
    if not isinstance(is_k_major, bool):
        raise TypeError(f"is_k_major must be a bool, got {type(is_k_major).__name__}")
    return is_k_major


def _ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


@dataclass(frozen=True, init=False)
class BlockScaled:
    """Canonical block-scaled storage format: ``elem`` values with one ``scale`` per ``block_shape`` tile.

    Fields:
      elem          element dtype (e.g. ``dt.e4m3``, ``dt.e5m2``, ``dt.e2m1``)
      scale         block scale dtype (e.g. ``dt.e8m0``, ``dt.e4m3``, ``dt.f32``)
      block_shape   2-tuple ``(br, bc)`` of logical elements per scale factor (default ``(1, 32)``)
      rule          scale rule (``"mx"``, ``"nv"``, ``"nv_rne"``, ``"fp32_amax"``)
      rounding      element rounding mode (``"rn_satfinite"``)
      layout        scale tensor layout (``"cutlass_128x4"``, ``"sm103_8x4x4"``, ``"flat_2d"``)
      blocked       ``@kernel`` dim the blocks run along; ``None`` = contiguous dim (set via ``.along(d)``)
      name          canonical format label (e.g. ``"MX8"``, ``"NVFP4_RNE"``)
      tensor_scale  optional second-level per-tensor scale dtype (e.g. ``dt.f32`` for ``NVFP4_MODELOPT``)
    """

    elem: DType
    scale: DType = dt.e8m0
    block_shape: tuple[int, int] = (1, 32)
    rule: str = "mx"
    rounding: str = "rn_satfinite"
    layout: str = "cutlass_128x4"
    blocked: object = None
    name: str = "MX8"
    tensor_scale: DType | None = None

    def __init__(
        self,
        elem: DType,
        scale: DType = dt.e8m0,
        block: int | tuple[int, int] | object = _UNSET,
        rule: str = "mx",
        rounding: str = "rn_satfinite",
        layout: str = "cutlass_128x4",
        blocked: object = None,
        name: str = "MX8",
        tensor_scale: DType | None = None,
        *,
        block_shape: tuple[int, int] | object = _UNSET,
    ) -> None:
        if not isinstance(elem, DType):
            raise TypeError(f"BlockScaled.elem must be a DType, got {type(elem).__name__}")
        if not isinstance(scale, DType):
            raise TypeError(f"BlockScaled.scale must be a DType, got {type(scale).__name__}")
        norm_bs_kw = None if block_shape is _UNSET else _normalize_block_pair(block_shape, "block_shape")
        if block is not _UNSET:
            norm_bs = _normalize_block_arg(block)
        elif norm_bs_kw is not None:
            norm_bs = norm_bs_kw
        else:
            norm_bs = (1, 32)
        if not isinstance(rule, str):
            raise TypeError(f"BlockScaled.rule must be str, got {type(rule).__name__}")
        if not isinstance(rounding, str):
            raise TypeError(f"BlockScaled.rounding must be str, got {type(rounding).__name__}")
        if not isinstance(layout, str):
            raise TypeError(f"BlockScaled.layout must be str, got {type(layout).__name__}")
        if not isinstance(name, str):
            raise TypeError(f"BlockScaled.name must be str, got {type(name).__name__}")
        if tensor_scale is not None and not isinstance(tensor_scale, DType):
            raise TypeError(
                f"BlockScaled.tensor_scale must be a DType or None, got {type(tensor_scale).__name__}"
            )
        object.__setattr__(self, "elem", elem)
        object.__setattr__(self, "scale", scale)
        object.__setattr__(self, "block_shape", norm_bs)
        object.__setattr__(self, "rule", rule)
        object.__setattr__(self, "rounding", rounding)
        object.__setattr__(self, "layout", layout)
        object.__setattr__(self, "blocked", blocked)
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "tensor_scale", tensor_scale)

    def __reduce__(self):
        return (
            type(self),
            (
                self.elem,
                self.scale,
                self.block_shape,
                self.rule,
                self.rounding,
                self.layout,
                self.blocked,
                self.name,
                self.tensor_scale,
            ),
        )

    @property
    def block(self) -> int:
        """1-D block vector length (requires ``block_shape[0] == 1``)."""
        if self.block_shape[0] != 1:
            raise ValueError(
                f"{self.name} has 2-D block_shape={self.block_shape}; "
                "1-D .block is only defined when block_shape[0] == 1"
            )
        return self.block_shape[1]

    @property
    def sf_vec_size(self) -> int:
        """CuTe scale-factor vector size (delegates to ``.block``; raises on 2-D blocks)."""
        return self.block

    @property
    def elem_bits(self) -> int:
        """Element bit width."""
        return self.elem.width

    @property
    def is_2d_block(self) -> bool:
        """True when blocks span more than one row (``block_shape[0] > 1``)."""
        return self.block_shape[0] > 1

    # ------------------------------------------------------------------ layout & byte-size math
    def _require_blocked_sf_1d(self, method: str) -> int:
        if self.is_2d_block:
            raise ValueError(
                f"{self.name}.{method}: layout {self.layout!r} requires a 1-D block_shape (1, vec), "
                f"got {self.block_shape}"
            )
        if self.scale.width != 8:
            raise ValueError(
                f"{self.name}.{method}: layout {self.layout!r} requires 8-bit scales, "
                f"got {self.scale.name} ({self.scale.width} bits)"
            )
        return self.block

    def padded_scale_shape(
        self,
        logical_shape: tuple[int, ...],
        *,
        is_k_major: bool = True,
    ) -> tuple[int, ...]:
        """Logical padded scale shape aligned with CuTe 4.9.0.

        For ``cutlass_128x4`` and ``sm103_8x4x4``:
          ``(*batch, ceil(mn / 128) * 128, ceil(G / 4) * 4)`` where ``(mn, k) = (M, K)`` if
          ``is_k_major`` else ``(K, M)``, and ``G = ceil(k / sf_vec_size)``.
        For ``flat_2d``:
          unpadded ``(*batch, ceil(d0 / br), ceil(d1 / bc))`` with ``(d0, d1) = (M, K)`` if
          ``is_k_major`` else ``(K, M)``.
        """
        shape = _validate_logical_shape(logical_shape)
        k_maj = _validate_is_k_major(is_k_major)
        batch, m, k = shape[:-2], shape[-2], shape[-1]
        d0, d1 = (m, k) if k_maj else (k, m)
        if self.layout in ("cutlass_128x4", "sm103_8x4x4"):
            vec = self._require_blocked_sf_1d("padded_scale_shape")
            g = _ceil_div(d1, vec)
            return (*batch, _ceil_div(d0, 128) * 128, _ceil_div(g, 4) * 4)
        if self.layout == "flat_2d":
            br, bc = self.block_shape
            return (*batch, _ceil_div(d0, br), _ceil_div(d1, bc))
        raise ValueError(
            f"{self.name}.padded_scale_shape: unsupported scale layout {self.layout!r}; "
            f"expected one of {_VALID_SCALE_LAYOUTS}"
        )

    def scale_batch_stride(
        self,
        logical_shape: tuple[int, ...],
        *,
        is_k_major: bool = True,
    ) -> int:
        """Per-slice scale element stride (bytes for 8-bit scales) for 3-D/batched tensors."""
        pad_sh = self.padded_scale_shape(logical_shape, is_k_major=is_k_major)
        return pad_sh[-2] * pad_sh[-1]

    def scale_bytes(
        self,
        logical_shape: tuple[int, ...],
        *,
        is_k_major: bool = True,
    ) -> int:
        """Total scale buffer byte length for ``logical_shape``."""
        shape = _validate_logical_shape(logical_shape)
        k_maj = _validate_is_k_major(is_k_major)
        if self.scale.width <= 0 or (self.scale.width % 8) != 0:
            raise ValueError(f"{self.name}.scale_bytes: scale width {self.scale.width} is not byte-aligned")
        if self.layout in ("cutlass_128x4", "sm103_8x4x4"):
            self._require_blocked_sf_1d("scale_bytes")
            pad_sh = self.padded_scale_shape(shape, is_k_major=k_maj)
            return math.prod(pad_sh)
        if self.layout == "flat_2d":
            pad_sh = self.padded_scale_shape(shape, is_k_major=k_maj)
            return math.prod(pad_sh) * (self.scale.width // 8)
        raise ValueError(
            f"{self.name}.scale_bytes: unsupported scale layout {self.layout!r}; "
            f"expected one of {_VALID_SCALE_LAYOUTS}"
        )

    def scale_shape(
        self,
        logical_shape: tuple[int, ...],
        *,
        is_k_major: bool = True,
    ) -> tuple[int, ...]:
        """Sleek C-ABI physical storage shape of the scale buffer.

        Returns 1-D ``(scale_bytes,)`` uint8 storage for ``cutlass_128x4`` / ``sm103_8x4x4``,
        and 2-D/N-D ``(*batch, ceil(d0 / br), ceil(d1 / bc))`` for ``flat_2d``.
        """
        shape = _validate_logical_shape(logical_shape)
        k_maj = _validate_is_k_major(is_k_major)
        if self.layout in ("cutlass_128x4", "sm103_8x4x4"):
            return (self.scale_bytes(shape, is_k_major=k_maj),)
        if self.layout == "flat_2d":
            return self.padded_scale_shape(shape, is_k_major=k_maj)
        raise ValueError(
            f"{self.name}.scale_shape: unsupported scale layout {self.layout!r}; "
            f"expected one of {_VALID_SCALE_LAYOUTS}"
        )

    def scale_offset(
        self,
        m: int,
        kg: int,
        num_groups: int,
        *,
        batch: int = 0,
        mn: int | None = None,
    ) -> int:
        """Exact linear scale element offset (byte offset for 8-bit scales) for scale coordinate ``(m, kg)``.

        Parameters:
          m           row / non-blocked index (or row-block index for 2-D ``flat_2d``)
          kg          group index along the blocked axis (``0 <= kg < num_groups``)
          num_groups  total scale groups ``G`` along the blocked axis
          batch       optional batch slice index (default ``0``)
          mn          slice extent along the ``m`` axis (required when ``batch > 0``)
        """
        m_i = _strict_int("m", m)
        kg_i = _strict_int("kg", kg)
        g_i = _strict_int("num_groups", num_groups)
        b_i = _strict_int("batch", batch)
        mn_i = None if mn is None else _strict_int("mn", mn)

        if g_i <= 0:
            raise ValueError(f"{self.name}.scale_offset: num_groups must be positive, got {g_i}")
        if m_i < 0:
            raise ValueError(f"{self.name}.scale_offset: m must be non-negative, got {m_i}")
        if kg_i < 0 or kg_i >= g_i:
            raise ValueError(f"{self.name}.scale_offset: kg={kg_i} out of range [0, {g_i})")
        if b_i < 0:
            raise ValueError(f"{self.name}.scale_offset: batch must be non-negative, got {b_i}")
        if mn_i is not None:
            if mn_i <= 0:
                raise ValueError(f"{self.name}.scale_offset: mn must be positive, got {mn_i}")
            if m_i >= mn_i:
                raise ValueError(f"{self.name}.scale_offset: m={m_i} out of range [0, {mn_i})")
        elif b_i > 0:
            raise ValueError(f"{self.name}.scale_offset: mn is required when batch > 0 (batch={b_i})")

        if self.layout == "cutlass_128x4":
            self._require_blocked_sf_1d("scale_offset")
            g_tiles = _ceil_div(g_i, 4)
            off = (
                ((m_i // 128) * g_tiles + (kg_i // 4)) * 512
                + (m_i % 32) * 16
                + ((m_i % 128) // 32) * 4
                + (kg_i % 4)
            )
            if b_i > 0:
                assert mn_i is not None
                off += b_i * (_ceil_div(mn_i, 128) * g_tiles * 512)
            return off

        if self.layout == "sm103_8x4x4":
            self._require_blocked_sf_1d("scale_offset")
            g_tiles = _ceil_div(g_i, 4)
            m_in = m_i % 128
            off = (
                ((m_i // 128) * g_tiles + (kg_i // 4)) * 512
                + (m_in % 8) * 16
                + ((m_in // 8) % 4) * 128
                + (m_in // 32) * 4
                + (kg_i % 4)
            )
            if b_i > 0:
                assert mn_i is not None
                off += b_i * (_ceil_div(mn_i, 128) * g_tiles * 512)
            return off

        if self.layout == "flat_2d":
            off = m_i * g_i + kg_i
            if b_i > 0:
                assert mn_i is not None
                off += b_i * (mn_i * g_i)
            return off

        raise ValueError(
            f"{self.name}.scale_offset: unsupported scale layout {self.layout!r}; "
            f"expected one of {_VALID_SCALE_LAYOUTS}"
        )

    def code_shape(
        self,
        logical_shape: tuple[int, ...],
        *,
        is_k_major: bool = True,
    ) -> tuple[int, ...]:
        """Physical storage shape of quantized element codes (packing sub-byte codes along the blocked axis)."""
        shape = _validate_logical_shape(logical_shape)
        k_maj = _validate_is_k_major(is_k_major)
        bits = self.elem_bits
        if bits <= 0:
            raise ValueError(f"{self.name}.code_shape: invalid elem_bits {bits}")
        if bits < 8:
            if (8 % bits) != 0:
                raise ValueError(f"{self.name}.code_shape: sub-byte elem_bits={bits} must divide 8")
            pack = 8 // bits
            batch, m, k = shape[:-2], shape[-2], shape[-1]
            if k_maj:
                if (k % pack) != 0:
                    raise ValueError(
                        f"{self.name}.code_shape: last dim {k} must be divisible by {pack} for {bits}-bit packing"
                    )
                return (*batch, m, k // pack)
            if (m % pack) != 0:
                raise ValueError(
                    f"{self.name}.code_shape: dim -2 ({m}) must be divisible by {pack} for {bits}-bit packing"
                )
            return (*batch, m // pack, k)
        if (bits % 8) != 0:
            raise ValueError(f"{self.name}.code_shape: elem_bits={bits} must be byte-aligned")
        return shape

    def code_bytes(
        self,
        logical_shape: tuple[int, ...],
        *,
        is_k_major: bool = True,
    ) -> int:
        """Total byte length of quantized element codes for ``logical_shape``."""
        c_shape = self.code_shape(logical_shape, is_k_major=is_k_major)
        elem_b = 1 if self.elem_bits < 8 else (self.elem_bits // 8)
        return math.prod(c_shape) * elem_b

    # ------------------------------------------------------------------ @kernel DSL surface
    def __getitem__(self, dims):
        from . import lang

        dims = dims if isinstance(dims, tuple) else (dims,)
        lang._check_dims(dims)
        if self.blocked is not None and self.blocked not in dims:
            raise EmitError(
                "E-DIM",
                f"blocks along {self.blocked}, which is not a dim of {dims}",
                Where.here(),
                f"along one of {dims}",
            )
        return lang.Spec("block", self.elem, dims, dims[-1], self.blocked or dims[-1], self, Where.here())

    def __call__(self, value, *, norm_const=None):
        """Math form output of this block-scaled type holding ``value``."""
        from . import lang

        w = Where.here()
        nc = lang._normalize_norm_const(norm_const, w)
        return lang.StoreSpec(self, value, w, norm_const=nc)

    def along(self, d):
        """The same type with its blocks along ``d`` (an output chooses its own block dim)."""
        from . import lang

        if not isinstance(d, lang.Dim):
            raise EmitError("E-DIM", f"along {d!r}: not a dim", Where.here(), "MX8.along(F)")
        return replace(self, blocked=d)

    def flat(self):
        """The same block-scaled type with a flat 2-D scale buffer ``[rows, blocks]`` instead of 128x4 blocked."""
        return replace(self, layout="flat_2d")

    @property
    def compact_pairs(self):
        """Compact half-width ``[M, N/2]`` block-scaled GEMM output (pairwise forward)."""
        from . import lang

        return lang._PairStoreType(self, "compact")

    @property
    def paired(self):
        """Expanded double-width ``[M, 2N]`` block-scaled GEMM output (pairwise backward)."""
        from . import lang

        return lang._PairStoreType(self, "expand")

    # (elem, scale, block, rule) the emitter builds, as product operands / as quantised outputs
    OPERANDS = {
        (dt.e4m3, dt.e8m0, 32, "mx"): "MXFP8 (MmaMXF8Op)",
        (dt.e5m2, dt.e8m0, 32, "mx"): "MXFP8-E5M2 (MmaMXF8F6F4Op)",
        (dt.e2m1, dt.e8m0, 32, "mx"): "MXFP4 (MmaMXF4Op)",
        (dt.e2m1, dt.e4m3, 16, "nv"): "NVFP4 (MmaMXF4NVF4Op)",
        (dt.e2m1, dt.e4m3, 16, "nv_rne"): "NVFP4_RNE (MmaMXF4NVF4Op)",
    }
    OUTPUTS = {
        (dt.e4m3, dt.e8m0, 32, "mx"): "MXFP8",
        (dt.e5m2, dt.e8m0, 32, "mx"): "MXFP8-E5M2",
        (dt.e2m1, dt.e8m0, 32, "mx"): "MXFP4",
        (dt.e2m1, dt.e4m3, 16, "nv"): "NVFP4",
        (dt.e2m1, dt.e4m3, 16, "nv_rne"): "NVFP4_RNE",
    }

    def realisable(self, where, role="input"):
        """What the emitter can build; anything else fails naming what is missing (docs/FORMATS.md)."""
        fix_hint = (
            "MX8 for an output; MX8, MXFP4 or NVFP4 for a product operand"
            if role != "input"
            else "one of MX8, MXFP4, NVFP4"
        )
        if self.is_2d_block:
            raise EmitError(
                "E-BLOCK",
                f"this block-scaled type cannot be realised: 2-D block_shape {self.block_shape} "
                f"({self.name}) is not built for @kernel emitters (1-D blocks only)",
                where,
                fix_hint,
            )
        key = (self.elem, self.scale, self.block, self.rule)
        missing = []
        if self.tensor_scale is not None:
            missing.append(
                f"tensor_scale {self.tensor_scale} is not built for @kernel emitters "
                "(use NVFP4_RNE(..., norm_const=inv_s) for two-level scaling)"
            )
        if self.rounding != "rn_satfinite":
            missing.append(f"rounding {self.rounding!r} ('rn_satfinite' only)")
        is_nvfp4_vec16 = (self.elem == dt.e2m1 and self.scale == dt.e4m3 and self.block == 16)
        if role == "input":
            ok_layouts = ("cutlass_128x4", "sm103_8x4x4") if is_nvfp4_vec16 else ("cutlass_128x4",)
        else:
            ok_layouts = ("cutlass_128x4", "sm103_8x4x4", "flat_2d") if is_nvfp4_vec16 else ("cutlass_128x4", "flat_2d")
        if self.layout not in ok_layouts:
            missing.append(f"scale layout {self.layout!r} ({ok_layouts} only)")
        built = self.OPERANDS if role == "input" else self.OUTPUTS
        if key not in built:
            missing.append(
                f"{self.elem} elements with {self.scale} scales per {self.block} (rule "
                f"{self.rule!r}); built: {', '.join(built.values())}"
            )
        if missing:
            raise EmitError(
                "E-BLOCK",
                "this block-scaled type cannot be realised: " + "; ".join(missing),
                where,
                fix_hint,
            )


@dataclass(frozen=True)
class QuantPolicy:
    """Orthogonal quantization producer policy decoupled from physical ``BlockScaled`` storage."""

    scale_rule: str | None = None
    rounding: str = "rn_satfinite"
    quant_block_shape: tuple[int, int] | None = None
    transform: str | None = None
    two_level: bool | None = None
    nan_policy: str = "propagate"
    eps: float | None = None

    def __post_init__(self) -> None:
        if self.scale_rule is not None:
            if not isinstance(self.scale_rule, str):
                raise TypeError(
                    f"QuantPolicy.scale_rule must be str or None, got {type(self.scale_rule).__name__}"
                )
            if self.scale_rule not in _VALID_SCALE_RULES:
                raise ValueError(
                    f"QuantPolicy.scale_rule must be one of {_VALID_SCALE_RULES}, got {self.scale_rule!r}"
                )
        if not isinstance(self.rounding, str):
            raise TypeError(f"QuantPolicy.rounding must be str, got {type(self.rounding).__name__}")
        if self.rounding not in _VALID_ROUNDINGS:
            raise ValueError(
                f"QuantPolicy.rounding must be one of {_VALID_ROUNDINGS}, got {self.rounding!r}"
            )
        if self.quant_block_shape is not None:
            norm_qbs = _normalize_block_pair(self.quant_block_shape, "QuantPolicy.quant_block_shape")
            object.__setattr__(self, "quant_block_shape", norm_qbs)
        if self.transform is not None:
            if not isinstance(self.transform, str):
                raise TypeError(
                    f"QuantPolicy.transform must be str or None, got {type(self.transform).__name__}"
                )
            if self.transform not in _VALID_TRANSFORMS:
                raise ValueError(
                    f"QuantPolicy.transform must be None or one of {_VALID_TRANSFORMS}, got {self.transform!r}"
                )
        if self.two_level is not None and not isinstance(self.two_level, bool):
            raise TypeError(
                f"QuantPolicy.two_level must be bool or None, got {type(self.two_level).__name__}"
            )
        if not isinstance(self.nan_policy, str):
            raise TypeError(f"QuantPolicy.nan_policy must be str, got {type(self.nan_policy).__name__}")
        if self.nan_policy not in _VALID_NAN_POLICIES:
            raise ValueError(
                f"QuantPolicy.nan_policy must be one of {_VALID_NAN_POLICIES}, got {self.nan_policy!r}"
            )
        if self.eps is not None:
            if _is_bool_like(self.eps) or not isinstance(self.eps, (int, float)):
                raise TypeError(
                    f"QuantPolicy.eps must be a finite non-negative float or None (not bool), "
                    f"got {_type_label(self.eps)}"
                )
            try:
                eps_f = float(self.eps)
            except OverflowError:
                raise ValueError(f"QuantPolicy.eps must be finite and >= 0, got {self.eps!r}") from None
            if not math.isfinite(eps_f) or eps_f < 0.0:
                raise ValueError(f"QuantPolicy.eps must be finite and >= 0, got {self.eps!r}")
            object.__setattr__(self, "eps", 0.0 if eps_f == 0.0 else eps_f)


# ---------------------------------------------------------------------- Canonical format presets
# Existing @kernel presets (bit-identical names, dtypes, rules, layouts for zero lock churn)
MX8 = BlockScaled(dt.e4m3, scale=dt.e8m0, block=32)
MXFP8_E4M3 = MX8
MX8_E5M2 = BlockScaled(dt.e5m2, scale=dt.e8m0, block=32, name="MX8_E5M2")
MXFP8_E5M2 = MX8_E5M2
MXFP4 = BlockScaled(dt.e2m1, scale=dt.e8m0, block=32, name="MXFP4")
NVFP4 = BlockScaled(dt.e2m1, scale=dt.e4m3, block=16, rule="nv", name="NVFP4")
NVFP4_SM103 = replace(NVFP4, layout="sm103_8x4x4", name="NVFP4_SM103")
NVFP4_RNE = BlockScaled(dt.e2m1, scale=dt.e4m3, block=16, rule="nv_rne", name="NVFP4_RNE")

# CuTe-aligned flat & blockwise presets
NVFP4_MODELOPT = BlockScaled(
    dt.e2m1,
    scale=dt.e4m3,
    block=16,
    rule="nv_rne",
    layout="flat_2d",
    name="NVFP4_MODELOPT",
    tensor_scale=dt.f32,
)
MXFP8_FLAT = BlockScaled(
    dt.e4m3,
    scale=dt.e8m0,
    block=32,
    rule="mx",
    layout="flat_2d",
    name="MXFP8_FLAT",
)
FP8_BLOCK_1X128 = BlockScaled(
    dt.e4m3,
    scale=dt.f32,
    block_shape=(1, 128),
    rule="fp32_amax",
    layout="flat_2d",
    name="FP8_BLOCK_1X128",
)
FP8_BLOCK_128X128 = BlockScaled(
    dt.e4m3,
    scale=dt.f32,
    block_shape=(128, 128),
    rule="fp32_amax",
    layout="flat_2d",
    name="FP8_BLOCK_128X128",
)
