# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Reusable PTX 8.8+ instruction snippet emitters (zero spills)."""
from __future__ import annotations

import struct

from ..target import ptx_version_for, supports_v8_256b


def f32_hex(val: float) -> str:
    """Exact IEEE-754 single-precision hex literal for PTX (``0fXXXXXXXX``)."""
    bits = struct.unpack("<I", struct.pack("<f", float(val)))[0]
    return f"0f{bits:08X}"


_LOG2E_HEX = f32_hex(1.4426950408889634)
_LN2_HEX = f32_hex(0.6931471805599453)
_ONE_HEX = "0f3F800000"
_POS_20_HEX = "0f41A00000"
_POS_60_HEX = "0f42700000"
_NEG_60_HEX = "0fC2700000"


def ptx_header_lines(target: str) -> list[str]:
    """Return standard 64-bit PTX module header lines (``.version``, ``.target``, ``.address_size 64``, blank)."""
    tgt = str(target).strip()
    return [
        f".version {ptx_version_for(tgt)}",
        f".target {tgt}",
        ".address_size 64",
        "",
    ]


def pdl_tag(pdl: bool) -> str:
    """Return kernel symbol suffix ``""`` when PDL is enabled or ``"_nopdl"`` when disabled."""
    return "" if pdl else "_nopdl"


def emit_pdl_wait(pdl: bool, *, indent: str = "    ") -> list[str]:
    """Emit ``griddepcontrol.wait;`` when ``pdl`` is True, else an empty list."""
    return [f"{indent}griddepcontrol.wait;"] if pdl else []


def emit_pdl_launch(pdl: bool, *, indent: str = "    ") -> list[str]:
    """Emit ``griddepcontrol.launch_dependents;`` when ``pdl`` is True, else an empty list."""
    return [f"{indent}griddepcontrol.launch_dependents;"] if pdl else []


def ld_global_v4_op(target: str | None, *, nc: bool = False) -> str:
    """Return 128-bit global load opcode (with ``L2::256B`` prefetch on SM10x, optional ``.nc``)."""
    nc_mod = ".nc" if nc else ""
    l2_mod = ".L2::256B" if supports_v8_256b(target) else ""
    return f"ld.global{nc_mod}{l2_mod}.v4.b32"


def ld_global_v2_op(target: str | None, *, nc: bool = False) -> str:
    """Return 64-bit global load opcode (with ``L2::256B`` prefetch on SM10x, optional ``.nc``)."""
    nc_mod = ".nc" if nc else ""
    l2_mod = ".L2::256B" if supports_v8_256b(target) else ""
    return f"ld.global{nc_mod}{l2_mod}.v2.b32"


def emit_sigmoid_f32(
    dst: str,
    x: str,
    tmp: str = "%f_t",
    *,
    indent: str = "    ",
) -> list[str]:
    """Emit numerically stable FP32 ``sigmoid(x) = 1 / (1 + exp(-clamp(x, -60, 60)))``."""
    return [
        f"{indent}max.f32 {tmp}, {x}, {_NEG_60_HEX};",
        f"{indent}min.f32 {tmp}, {tmp}, {_POS_60_HEX};",
        f"{indent}neg.f32 {tmp}, {tmp};",
        f"{indent}mul.f32 {tmp}, {tmp}, {_LOG2E_HEX};",
        f"{indent}ex2.approx.f32 {tmp}, {tmp};",
        f"{indent}add.f32 {tmp}, {tmp}, {_ONE_HEX};",
        f"{indent}rcp.rn.f32 {dst}, {tmp};",
    ]


def emit_silu_f32(
    dst: str,
    x: str,
    tmp: str = "%f_t",
    *,
    indent: str = "    ",
) -> list[str]:
    """Emit numerically stable FP32 ``silu(x) = x * sigmoid(x)`` (``tmp`` must be distinct from ``x``)."""
    lines = emit_sigmoid_f32(tmp, x, tmp, indent=indent)
    lines.append(f"{indent}mul.f32 {dst}, {x}, {tmp};")
    return lines


def emit_softplus_f32(
    dst: str,
    x: str,
    tmp: str = "%f_t",
    p_hi: str = "%p_hi",
    *,
    indent: str = "    ",
) -> list[str]:
    """Emit numerically stable FP32 ``softplus(x) = x > 20 ? x : ln(1 + exp(max(x, -60)))``."""
    return [
        f"{indent}setp.gt.f32 {p_hi}, {x}, {_POS_20_HEX};",
        f"{indent}min.f32 {tmp}, {x}, {_POS_20_HEX};",
        f"{indent}max.f32 {tmp}, {tmp}, {_NEG_60_HEX};",
        f"{indent}mul.f32 {tmp}, {tmp}, {_LOG2E_HEX};",
        f"{indent}ex2.approx.f32 {tmp}, {tmp};",
        f"{indent}add.f32 {tmp}, {tmp}, {_ONE_HEX};",
        f"{indent}lg2.approx.f32 {tmp}, {tmp};",
        f"{indent}mul.f32 {tmp}, {tmp}, {_LN2_HEX};",
        f"{indent}selp.f32 {dst}, {x}, {tmp}, {p_hi};",
    ]


def emit_bf16_v4_unpack(
    r_prefix: str,
    f_prefix: str,
    f_off: int = 0,
    *,
    lo_reg: str = "%r_lo",
    hi_reg: str = "%r_hi",
    indent: str = "    ",
) -> list[str]:
    """Unpack 4 ``b32`` BF16x2 regs ``{r_prefix}0..3`` into 8 FP32 regs ``{f_prefix}{f_off..f_off+7}``."""
    out: list[str] = []
    for j in range(4):
        out.extend(
            [
                f"{indent}shl.b32 {lo_reg}, {r_prefix}{j}, 16;",
                f"{indent}and.b32 {hi_reg}, {r_prefix}{j}, 0xFFFF0000;",
                f"{indent}mov.b32 {f_prefix}{f_off + 2 * j}, {lo_reg};",
                f"{indent}mov.b32 {f_prefix}{f_off + 2 * j + 1}, {hi_reg};",
            ]
        )
    return out


def emit_ld_elem(
    dt: str,
    dst_f32: str,
    ptr_u64: str,
    h_reg: str = "%h0",
    *,
    indent: str = "    ",
) -> list[str]:
    """Emit a global scalar load converting ``bfloat16``/``float16``/``float32`` to FP32 ``dst_f32``."""
    norm = str(dt).strip().lower()
    if norm in ("bfloat16", "bf16"):
        return [
            f"{indent}ld.global.u16 {h_reg}, [{ptr_u64}];",
            f"{indent}cvt.f32.bf16 {dst_f32}, {h_reg};",
        ]
    if norm in ("float16", "f16"):
        return [
            f"{indent}ld.global.u16 {h_reg}, [{ptr_u64}];",
            f"{indent}cvt.f32.f16 {dst_f32}, {h_reg};",
        ]
    if norm in ("float32", "f32"):
        return [f"{indent}ld.global.f32 {dst_f32}, [{ptr_u64}];"]
    raise ValueError(f"Unsupported PTX element dtype: {dt!r}")


def emit_st_elem(
    dt: str,
    src_f32: str,
    ptr_u64: str,
    h_reg: str = "%h0",
    *,
    indent: str = "    ",
) -> list[str]:
    """Emit a global scalar store converting FP32 ``src_f32`` to ``bfloat16``/``float16``/``float32``."""
    norm = str(dt).strip().lower()
    if norm in ("bfloat16", "bf16"):
        return [
            f"{indent}cvt.rn.bf16.f32 {h_reg}, {src_f32};",
            f"{indent}st.global.u16 [{ptr_u64}], {h_reg};",
        ]
    if norm in ("float16", "f16"):
        return [
            f"{indent}cvt.rn.f16.f32 {h_reg}, {src_f32};",
            f"{indent}st.global.u16 [{ptr_u64}], {h_reg};",
        ]
    if norm in ("float32", "f32"):
        return [f"{indent}st.global.f32 [{ptr_u64}], {src_f32};"]
    raise ValueError(f"Unsupported PTX element dtype: {dt!r}")


def emit_warp_reduce_sum(
    val_reg: str,
    tmp_reg: str = "%sh",
    *,
    indent: str = "    ",
) -> list[str]:
    """Emit a 32-lane butterfly warp sum reduction into ``val_reg`` (all lanes hold the warp sum)."""
    lines: list[str] = []
    for off in (16, 8, 4, 2, 1):
        lines.append(f"{indent}shfl.sync.bfly.b32 {tmp_reg}, {val_reg}, {off}, 31, 0xffffffff;")
        lines.append(f"{indent}add.f32 {val_reg}, {val_reg}, {tmp_reg};")
    return lines


def _emit_cta_reduce_sum(
    num_warps: int,
    val_reg: str,
    smem_sym: str,
    *,
    lane_reg: str,
    warp_reg: str,
    tmp_f32: str,
    tmp_u64: str,
    ptr_u64: str,
    pred_reg: str,
    label: str,
    indent: str,
) -> list[str]:
    lines = emit_warp_reduce_sum(val_reg, tmp_f32, indent=indent)
    lines.extend(
        [
            f"{indent}setp.eq.u32 {pred_reg}, {lane_reg}, 0;",
            f"{indent}@!{pred_reg} bra {label};",
            f"{indent}mul.wide.u32 {tmp_u64}, {warp_reg}, 4;",
            f"{indent}mov.u64 {ptr_u64}, {smem_sym};",
            f"{indent}add.u64 {ptr_u64}, {ptr_u64}, {tmp_u64};",
            f"{indent}st.shared.f32 [{ptr_u64}], {val_reg};",
            f"{label}:",
            f"{indent}bar.sync 0;",
            f"{indent}ld.shared.f32 {val_reg}, [{smem_sym}+0];",
        ]
    )
    for w_i in range(1, num_warps):
        lines.append(f"{indent}ld.shared.f32 {tmp_f32}, [{smem_sym}+{w_i * 4}];")
        lines.append(f"{indent}add.f32 {val_reg}, {val_reg}, {tmp_f32};")
    return lines


def emit_cta_reduce_sum_128(
    val_reg: str,
    smem_sym: str,
    *,
    lane_reg: str = "%lane",
    warp_reg: str = "%warp",
    tmp_f32: str = "%sh",
    tmp_u64: str = "%tmp_rd0",
    ptr_u64: str = "%p_off",
    pred_reg: str = "%p_l0",
    label: str = "AFTER_CTA_RED128_ST",
    indent: str = "    ",
) -> list[str]:
    """Emit a bit-deterministic 128-thread (4-warp) CTA FP32 sum reduction using ``smem_sym[4]``.

    Every thread in the CTA exits with the identical sum in ``val_reg`` (accumulated in fixed
    warp order ``0..3``). Requires ``.shared .align 4 .f32 {smem_sym}[4];``.
    """
    return _emit_cta_reduce_sum(
        4,
        val_reg,
        smem_sym,
        lane_reg=lane_reg,
        warp_reg=warp_reg,
        tmp_f32=tmp_f32,
        tmp_u64=tmp_u64,
        ptr_u64=ptr_u64,
        pred_reg=pred_reg,
        label=label,
        indent=indent,
    )


def emit_cta_reduce_sum_256(
    val_reg: str,
    smem_sym: str,
    *,
    lane_reg: str = "%lane",
    warp_reg: str = "%warp",
    tmp_f32: str = "%sh",
    tmp_u64: str = "%tmp_rd0",
    ptr_u64: str = "%p_off",
    pred_reg: str = "%p_l0",
    label: str = "AFTER_CTA_RED_ST",
    indent: str = "    ",
) -> list[str]:
    """Emit a bit-deterministic 256-thread (8-warp) CTA FP32 sum reduction using ``smem_sym[8]``.

    Every thread in the CTA exits with the identical sum in ``val_reg`` (accumulated in fixed
    warp order ``0..7``). Requires ``.shared .align 4 .f32 {smem_sym}[8];``.
    """
    return _emit_cta_reduce_sum(
        8,
        val_reg,
        smem_sym,
        lane_reg=lane_reg,
        warp_reg=warp_reg,
        tmp_f32=tmp_f32,
        tmp_u64=tmp_u64,
        ptr_u64=ptr_u64,
        pred_reg=pred_reg,
        label=label,
        indent=indent,
    )


