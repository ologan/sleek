# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""CuTe AOT runners and offline precompile spec builders for NVFP4 / MXFP8 dequant, GEMV, and multi-linear GEMV."""
from __future__ import annotations

import numbers
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ..ptx import (
    dtype_name,
    pdl_tag,
    resolve_target,
    supports_clc,
    supports_l2_256b_hint,
    supports_pdl,
    supports_v8_256b,
)
from ._common import (
    _MODELOPT_BIAS_DTYPES,
    _MODELOPT_X_DTYPES,
    _normalize_modelopt_epilogue,
    _quant_gemv_tags,
    _quant_pdl_tag,
)
from ._cute_gemv import _smem_x_config
from ._cute_ops import QuantAotLauncher, get_quant_runner

_CUTE_GEMV_MOD = "sleek.quant._cute_gemv"
_CUTE_GEMV_FILE = Path(__file__).resolve().with_name("_cute_gemv.py")


def _require_int_choice(val: Any, valid: tuple[int, ...], name: str, fn_name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, numbers.Integral):
        raise TypeError(f"{fn_name}: {name} must be an integer, got {type(val).__name__} ({val!r})")
    iv = int(val)
    if iv not in valid:
        raise ValueError(f"{fn_name}: {name} must be in {valid}, got {val!r}")
    return iv


def _validate_gemv_args(
    fn_name: str,
    target: str,
    x_dtype: str,
    bias_dtype: str,
    b_tile: int,
    epilogue: str,
    warps_per_row: int,
    subwarp: int,
    use_clc: bool,
    *,
    v8_256b: bool = False,
) -> tuple[str, str, str, int, str, int, int, bool, bool, bool]:
    tgt = str(resolve_target(target))
    x_dt = dtype_name(x_dtype)
    if x_dt not in _MODELOPT_X_DTYPES:
        raise ValueError(f"{fn_name}: x_dtype must be in {_MODELOPT_X_DTYPES}, got {x_dtype!r}")
    b_dt = "none" if bias_dtype in (None, "none") else dtype_name(bias_dtype)
    if b_dt not in _MODELOPT_BIAS_DTYPES:
        raise ValueError(f"{fn_name}: bias_dtype must be in {_MODELOPT_BIAS_DTYPES}, got {bias_dtype!r}")
    bt = _require_int_choice(b_tile, (1, 4, 8), "b_tile", fn_name)
    epi = _normalize_modelopt_epilogue(epilogue, fn_name)
    wpr = _require_int_choice(warps_per_row, (1, 2, 4), "warps_per_row", fn_name)
    sw = _require_int_choice(subwarp, (8, 16, 32), "subwarp", fn_name)
    if wpr > 1 and sw != 32:
        raise ValueError(f"{fn_name}: warps_per_row={wpr} > 1 requires subwarp=32, got subwarp={sw}")
    has_v8 = supports_v8_256b(tgt)
    use_l2 = supports_l2_256b_hint(tgt)
    use_v8 = bool(v8_256b)
    if use_v8:
        if not has_v8:
            raise ValueError(f"{fn_name}: v8_256b=True requires SM10x target, got {tgt!r}")
        if not (bt == 1 and sw == 32):
            raise ValueError(f"{fn_name}: v8_256b=True requires b_tile=1 and subwarp=32; got b_tile={bt}, subwarp={sw}")
    clc = bool(use_clc)
    if clc and not (bt == 1 and wpr == 1 and sw == 32):
        raise ValueError(
            f"{fn_name}: use_clc=True requires b_tile=1, warps_per_row=1, subwarp=32; "
            f"got b_tile={bt}, warps_per_row={wpr}, subwarp={sw}"
        )
    return tgt, x_dt, b_dt, bt, epi, wpr, sw, use_v8, clc, use_l2


def _nvfp4_gemv_max_regs(
    bt: int,
    x_dt: str,
    wpr: int,
    sw: int,
    *,
    use_l2: bool = False,
    bias_dt: str = "none",
    epilogue: str = "none",
) -> int | None:
    if (x_dt == "float32" and bt == 8 and use_l2) or (
        bt == 8 and wpr == 4 and use_l2 and (bias_dt != "none" or epilogue != "none")
    ):
        return None
    k_step = wpr * sw * 32
    use_smem, *_ = _smem_x_config(bt, k_step, 32, x_dt, wpr=wpr)
    return 64 if use_smem else None


def _mxfp8_gemv_max_regs(bt: int, x_dt: str, wpr: int, sw: int, use_v8: bool) -> int | None:
    k_per_lane = 32 if use_v8 else 16
    k_step = wpr * sw * k_per_lane
    use_smem, *_ = _smem_x_config(bt, k_step, k_per_lane, x_dt, wpr=wpr)
    return 64 if use_smem else None


def _get_nvfp4_modelopt_dequant_runner(target: str, pdl: bool) -> QuantAotLauncher:
    eff_target = str(resolve_target(target))
    use_pdl = bool(pdl) and supports_pdl(eff_target)
    kname = f"sleek_nvfp4_modelopt_dequant_bf16{_quant_pdl_tag(use_pdl)}"
    return get_quant_runner(
        ("nvfp4_dequant", eff_target, use_pdl),
        _CUTE_GEMV_MOD,
        "make_nvfp4_modelopt_dequant_bf16_kernel",
        dict(pdl=use_pdl),
        target=eff_target,
        export_name=kname,
        mod_file=_CUTE_GEMV_FILE,
    )


def _get_mxfp8_dequant_runner(target: str, pdl: bool) -> QuantAotLauncher:
    eff_target = str(resolve_target(target))
    use_pdl = bool(pdl) and supports_pdl(eff_target)
    kname = f"sleek_mxfp8_dequant_bf16{_quant_pdl_tag(use_pdl)}"
    return get_quant_runner(
        ("mxfp8_dequant", eff_target, use_pdl),
        _CUTE_GEMV_MOD,
        "make_mxfp8_dequant_bf16_kernel",
        dict(pdl=use_pdl),
        target=eff_target,
        export_name=kname,
        mod_file=_CUTE_GEMV_FILE,
    )


def _get_nvfp4_modelopt_gemv_runner(
    target: str,
    x_dt: str,
    bias_dt: str,
    b_tile: int,
    pdl: bool,
    *,
    epilogue: str = "none",
    warps_per_row: int = 1,
    subwarp: int = 32,
    use_clc: bool = False,
) -> QuantAotLauncher:
    tgt, eff_x, eff_b, bt, epi, wpr, sw, _, clc, use_l2 = _validate_gemv_args(
        "_get_nvfp4_modelopt_gemv_runner",
        target,
        x_dt,
        bias_dt,
        b_tile,
        epilogue,
        warps_per_row,
        subwarp,
        use_clc,
    )
    use_pdl = bool(pdl) and supports_pdl(tgt)
    kname = f"sleek_nvfp4_modelopt_gemv_{eff_x}_b{eff_b}_bt{bt}{_quant_gemv_tags(epi, wpr, sw, use_pdl, use_clc=clc)}"
    max_regs = _nvfp4_gemv_max_regs(bt, eff_x, wpr, sw, use_l2=use_l2, bias_dt=eff_b, epilogue=epi)
    return get_quant_runner(
        ("nvfp4_gemv", tgt, eff_x, eff_b, bt, use_pdl, epi, wpr, sw, clc),
        _CUTE_GEMV_MOD,
        "make_nvfp4_modelopt_gemv_kernel",
        dict(
            x_dtype=eff_x,
            bias_dtype=eff_b,
            b_tile=bt,
            pdl=use_pdl,
            epilogue=epi,
            warps_per_row=wpr,
            subwarp=sw,
            use_clc=clc,
            l2_256b=use_l2,
        ),
        target=tgt,
        export_name=kname,
        max_regs=max_regs,
        mod_file=_CUTE_GEMV_FILE,
    )


def _get_mxfp8_gemv_runner(
    target: str,
    x_dt: str,
    bias_dt: str,
    b_tile: int,
    pdl: bool,
    *,
    epilogue: str = "none",
    warps_per_row: int = 1,
    subwarp: int = 32,
    v8_256b: bool = False,
    use_clc: bool = False,
) -> QuantAotLauncher:
    tgt, eff_x, eff_b, bt, epi, wpr, sw, use_v8, clc, use_l2 = _validate_gemv_args(
        "_get_mxfp8_gemv_runner",
        target,
        x_dt,
        bias_dt,
        b_tile,
        epilogue,
        warps_per_row,
        subwarp,
        use_clc,
        v8_256b=v8_256b,
    )
    use_pdl = bool(pdl) and supports_pdl(tgt)
    kname = (
        f"sleek_mxfp8_gemv_{eff_x}_b{eff_b}_bt{bt}"
        f"{_quant_gemv_tags(epi, wpr, sw, use_pdl, v8_256b=use_v8, use_clc=clc)}"
    )
    max_regs = _mxfp8_gemv_max_regs(bt, eff_x, wpr, sw, use_v8)
    return get_quant_runner(
        ("mxfp8_gemv", tgt, eff_x, eff_b, bt, use_pdl, epi, wpr, sw, use_v8, clc),
        _CUTE_GEMV_MOD,
        "make_mxfp8_gemv_kernel",
        dict(
            x_dtype=eff_x,
            bias_dtype=eff_b,
            b_tile=bt,
            pdl=use_pdl,
            epilogue=epi,
            warps_per_row=wpr,
            subwarp=sw,
            v8_256b=use_v8,
            use_clc=clc,
            l2_256b=use_l2,
        ),
        target=tgt,
        export_name=kname,
        max_regs=max_regs,
        mod_file=_CUTE_GEMV_FILE,
    )


def _get_multi_linear_gemv_runner(
    target: str,
    b_tile: int,
    use_clc: bool,
    pdl: bool,
) -> QuantAotLauncher:
    tgt = str(resolve_target(target))
    bt = int(b_tile)
    if bt not in (1, 4, 8):
        raise ValueError(f"_get_multi_linear_gemv_runner: b_tile must be 1, 4, or 8, got {bt}")
    eff_clc = bool(use_clc) and supports_clc(tgt)
    if eff_clc and bt != 1:
        raise ValueError(f"_get_multi_linear_gemv_runner: use_clc=True requires b_tile=1, got b_tile={bt}")
    use_pdl = bool(pdl) and supports_pdl(tgt)
    use_l2 = supports_l2_256b_hint(tgt)
    clc_tag = "_clc" if eff_clc else ""
    kname = f"sleek_multi_linear_gemv_bt{bt}{clc_tag}{pdl_tag(use_pdl)}"
    return get_quant_runner(
        ("multi_linear_gemv", tgt, bt, eff_clc, use_pdl),
        _CUTE_GEMV_MOD,
        "make_multi_linear_gemv_kernel",
        dict(b_tile=bt, use_clc=eff_clc, pdl=use_pdl, l2_256b=use_l2),
        target=tgt,
        export_name=kname,
        max_regs=(64 if bt > 1 else None),
        mod_file=_CUTE_GEMV_FILE,
    )


def list_multi_linear_aot_specs(
    target: str,
    *,
    pdl: bool | None = None,
    cache_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Return CuTe AOT factory spec dicts for :func:`multi_linear_gemv` offline precompilation."""
    tgt = str(resolve_target(target))
    eff_pdl = (True if pdl is None else bool(pdl)) and supports_pdl(tgt)
    use_l2 = supports_l2_256b_hint(tgt)

    def _spec(bt: int, clc: bool) -> dict[str, Any]:
        clc_tag = "_clc" if clc else ""
        s: dict[str, Any] = {
            "mod_name": _CUTE_GEMV_MOD,
            "qualname": "make_multi_linear_gemv_kernel",
            "factory_kwargs": dict(b_tile=bt, use_clc=clc, pdl=eff_pdl, l2_256b=use_l2),
            "target": tgt,
            "name": f"sleek_multi_linear_gemv_bt{bt}{clc_tag}{pdl_tag(eff_pdl)}",
            "max_regs": (64 if bt > 1 else None),
            "allow_spill": False,
            "mod_file": str(_CUTE_GEMV_FILE),
        }
        if cache_dir is not None:
            s["cache_dir"] = str(cache_dir)
        return s

    specs = [_spec(1, False), _spec(4, False), _spec(8, False)]
    if supports_clc(tgt):
        specs.insert(1, _spec(1, True))
    return specs


def list_quant_gemv_aot_specs(
    target: str,
    *,
    pdl: bool | None = None,
    cache_dir: str | Path | None = None,
    epilogues: Sequence[str] = ("none",),
    bias_dtypes: Sequence[str] = ("none",),
    b_tiles: Sequence[int] = (1, 4, 8),
    warps_per_rows: Sequence[int] = (1, 2, 4),
    subwarps: Sequence[int] = (32,),
) -> list[dict[str, Any]]:
    """Return core CuTe AOT factory spec dicts for ModelOpt NVFP4 / MXFP8 dequant & decode GEMV."""
    fn = "list_quant_gemv_aot_specs"
    tgt = str(resolve_target(target))
    eff_pdl = (True if pdl is None else bool(pdl)) and supports_pdl(tgt)
    has_v8 = supports_v8_256b(tgt)
    use_l2 = supports_l2_256b_hint(tgt)

    if isinstance(epilogues, (str, bytes, bytearray)):
        raise TypeError(f"{fn}: epilogues must be a sequence of strings, not {type(epilogues).__name__} ({epilogues!r})")
    if isinstance(bias_dtypes, (str, bytes, bytearray)):
        raise TypeError(f"{fn}: bias_dtypes must be a sequence of dtype names, not {type(bias_dtypes).__name__} ({bias_dtypes!r})")
    epi_list = list(dict.fromkeys(_normalize_modelopt_epilogue(ep, fn) for ep in epilogues))
    bdt_list: list[str] = []
    for raw_b in bias_dtypes:
        b_dt = "none" if raw_b in (None, "none") else dtype_name(raw_b)
        if b_dt not in _MODELOPT_BIAS_DTYPES:
            raise ValueError(f"{fn}: bias_dtype must be in {_MODELOPT_BIAS_DTYPES}, got {raw_b!r}")
        if b_dt not in bdt_list:
            bdt_list.append(b_dt)
    bt_list: list[int] = []
    for raw_bt in b_tiles:
        bt = _require_int_choice(raw_bt, (1, 4, 8), "b_tile", fn)
        if bt not in bt_list:
            bt_list.append(bt)
    wpr_list: list[int] = []
    for raw_wpr in warps_per_rows:
        wpr = _require_int_choice(raw_wpr, (1, 2, 4), "warps_per_row", fn)
        if wpr not in wpr_list:
            wpr_list.append(wpr)
    sw_list: list[int] = []
    for raw_sw in subwarps:
        sw = _require_int_choice(raw_sw, (8, 16, 32), "subwarp", fn)
        if sw not in sw_list:
            sw_list.append(sw)

    wpr_sw_pairs: list[tuple[int, int]] = []
    if 1 in wpr_list:
        for sw in sw_list:
            wpr_sw_pairs.append((1, sw))
    for wpr in wpr_list:
        if wpr > 1:
            wpr_sw_pairs.append((wpr, 32))

    specs: list[dict[str, Any]] = []

    def _add(qualname: str, fk: dict[str, Any], name: str, max_regs: int | None = None) -> None:
        s: dict[str, Any] = {
            "mod_name": _CUTE_GEMV_MOD,
            "qualname": qualname,
            "factory_kwargs": fk,
            "target": tgt,
            "name": name,
            "max_regs": max_regs,
            "allow_spill": False,
            "mod_file": str(_CUTE_GEMV_FILE),
        }
        if cache_dir is not None:
            s["cache_dir"] = str(cache_dir)
        specs.append(s)

    _add("make_nvfp4_modelopt_dequant_bf16_kernel", dict(pdl=eff_pdl), f"sleek_nvfp4_modelopt_dequant_bf16{_quant_pdl_tag(eff_pdl)}")
    _add("make_mxfp8_dequant_bf16_kernel", dict(pdl=eff_pdl), f"sleek_mxfp8_dequant_bf16{_quant_pdl_tag(eff_pdl)}")

    for epi in epi_list:
        for b_dt in bdt_list:
            for bt in bt_list:
                for wpr, sw in wpr_sw_pairs:
                    _add(
                        "make_nvfp4_modelopt_gemv_kernel",
                        dict(
                            x_dtype="bfloat16",
                            bias_dtype=b_dt,
                            b_tile=bt,
                            pdl=eff_pdl,
                            epilogue=epi,
                            warps_per_row=wpr,
                            subwarp=sw,
                            use_clc=False,
                            l2_256b=use_l2,
                        ),
                        f"sleek_nvfp4_modelopt_gemv_bfloat16_b{b_dt}_bt{bt}{_quant_gemv_tags(epi, wpr, sw, eff_pdl)}",
                        _nvfp4_gemv_max_regs(bt, "bfloat16", wpr, sw, use_l2=use_l2, bias_dt=b_dt, epilogue=epi),
                    )
                    _add(
                        "make_mxfp8_gemv_kernel",
                        dict(
                            x_dtype="bfloat16",
                            bias_dtype=b_dt,
                            b_tile=bt,
                            pdl=eff_pdl,
                            epilogue=epi,
                            warps_per_row=wpr,
                            subwarp=sw,
                            v8_256b=False,
                            use_clc=False,
                            l2_256b=use_l2,
                        ),
                        f"sleek_mxfp8_gemv_bfloat16_b{b_dt}_bt{bt}{_quant_gemv_tags(epi, wpr, sw, eff_pdl)}",
                        _mxfp8_gemv_max_regs(bt, "bfloat16", wpr, sw, False),
                    )
            if has_v8 and 1 in bt_list:
                for wpr in wpr_list:
                    if wpr not in (1, 2) or (wpr, 32) not in wpr_sw_pairs:
                        continue
                    _add(
                        "make_mxfp8_gemv_kernel",
                        dict(
                            x_dtype="bfloat16",
                            bias_dtype=b_dt,
                            b_tile=1,
                            pdl=eff_pdl,
                            epilogue=epi,
                            warps_per_row=wpr,
                            subwarp=32,
                            v8_256b=True,
                            use_clc=False,
                            l2_256b=True,
                        ),
                        f"sleek_mxfp8_gemv_bfloat16_b{b_dt}_bt1{_quant_gemv_tags(epi, wpr, 32, eff_pdl, v8_256b=True)}",
                        _mxfp8_gemv_max_regs(1, "bfloat16", wpr, 32, True),
                    )
            if supports_clc(tgt) and 1 in bt_list and (1, 32) in wpr_sw_pairs:
                _add(
                    "make_nvfp4_modelopt_gemv_kernel",
                    dict(
                        x_dtype="bfloat16",
                        bias_dtype=b_dt,
                        b_tile=1,
                        pdl=eff_pdl,
                        epilogue=epi,
                        warps_per_row=1,
                        subwarp=32,
                        use_clc=True,
                        l2_256b=use_l2,
                    ),
                    f"sleek_nvfp4_modelopt_gemv_bfloat16_b{b_dt}_bt1{_quant_gemv_tags(epi, 1, 32, eff_pdl, use_clc=True)}",
                    _nvfp4_gemv_max_regs(1, "bfloat16", 1, 32, use_l2=use_l2, bias_dt=b_dt, epilogue=epi),
                )
                for v8_opt in ((False, True) if has_v8 else (False,)):
                    _add(
                        "make_mxfp8_gemv_kernel",
                        dict(
                            x_dtype="bfloat16",
                            bias_dtype=b_dt,
                            b_tile=1,
                            pdl=eff_pdl,
                            epilogue=epi,
                            warps_per_row=1,
                            subwarp=32,
                            v8_256b=v8_opt,
                            use_clc=True,
                            l2_256b=use_l2,
                        ),
                        f"sleek_mxfp8_gemv_bfloat16_b{b_dt}_bt1{_quant_gemv_tags(epi, 1, 32, eff_pdl, v8_256b=v8_opt, use_clc=True)}",
                        _mxfp8_gemv_max_regs(1, "bfloat16", 1, 32, v8_opt),
                    )
    return specs
