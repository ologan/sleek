# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Layer-2 CuTe DSL 4.9 (FrontendNext) kernel factories for Blackwell NVFP4 quantization & amax.

Hosts all 7 pure CuTe NVFP4 quantization and per-tensor/dual-amax factories compiled via
``sleek._aot.compile_cute_factory_aot`` and loaded via ``sleek._aot.load_aot_cobject``:
  1. ``make_nvfp4_amax_part`` (3 modes: ``"none"``, ``"row"`` H16-RHT, ``"col"`` XOR-swizzled 16x128 strip)
  2. ``make_nvfp4_amax_finalize`` (single-CTA deterministic amax -> ``[s_tensor, inv_s_tensor]``)
  3. ``make_nvfp4_amax_dual_part`` (single-read division-free raw + col-H16-RHT amax + optional colsum)
  4. ``make_nvfp4_amax_dual_finalize`` (single-CTA dual finalizer -> ``sbuf_none`` + ``sbuf_col``)
  5. ``make_nvfp4_quant_row_1x16`` (128x64 CTA, 128-bit LDG, 32B code STG, full-warp 512B ``v4.u32`` scale STG)
  6. ``make_nvfp4_quant_col_1x16`` (64x64 XOR-swizzled SMEM transpose, 32B code STG, full-warp 256B ``v2.u32`` scale STG)
  7. ``make_nvfp4_quant_weight_2d_16x16`` (64x64 16x16-warp-block 2D weight quantizer, bit-exact ``W == W^T``)

Hard invariants:
  - Intentionally omits ``from __future__ import annotations`` so CuTe 4.9.0 FrontendNext
    resolves lazy ``cutlass`` runtime annotations cleanly on Python 3.14.
  - ZERO top-level ``cutlass``, ``cuda``, or ``torch`` imports (all lazy inside functions).
  - Strict Layer-2 DAG (imports only Layer 0..2 modules; never ``blockwise_fp8``, ``splitk``, or ``autograd``).
  - Pure arithmetic/conversion ``inline_ptx`` helpers pass ``has_side_effects=False``.
  - Respects CuTe 4.9.0 ``_ptx_register_constraint`` widths ``{1, 16, 32, 64}`` (no ``Uint8`` regs).
  - 0 B local-memory stack spills, 0 float atomics, Blackwell PDL, clean symbols.
"""

import struct
from pathlib import Path

NVFP4_SF_VEC = 16
NVFP4_E2M1_MAX = 6.0
NVFP4_UE4M3_MAX = 448.0
NVFP4_TENSOR_AMAX = NVFP4_E2M1_MAX * NVFP4_UE4M3_MAX  # 2688.0
NVFP4_DEFAULT_SIGN_MASK = 0x5A3C
NVFP4_MIN_S_TENSOR = 2.0**-116  # prevents 1 / s_tensor or inv_s / 2^-9 from overflowing FP32
NVFP4_VALID_IN_DTYPES = ("bfloat16", "float16", "float32")
NVFP4_VALID_RHT_MODES = ("none", "row", "col")

_NVFP4_IN_DTYPES = NVFP4_VALID_IN_DTYPES
_NVFP4_RHT_MODES = NVFP4_VALID_RHT_MODES
_MOD_NAME = "sleek.quant._blockscaled._nvfp4_cute"
_MOD_FILE = Path(__file__).resolve()

_OPS_CACHE = None


def _f32_hex(val: float) -> str:
    return "0f" + f"{struct.unpack('>I', struct.pack('>f', float(val)))[0]:08X}"


_HEX_2688 = _f32_hex(2688.0)
_HEX_MIN_S = _f32_hex(2.0**-116)
_HEX_ONE = _f32_hex(1.0)
_HEX_TWO = _f32_hex(2.0)
_HEX_FOUR = _f32_hex(4.0)
_HEX_SIX = _f32_hex(6.0)
_HEX_HALF = _f32_hex(0.5)


def _elem_shift(dt: str) -> int:
    return 2 if dt == "float32" else 1


def _check_in_dtype(in_dtype: str, op_name: str) -> str:
    dt = str(in_dtype).strip().lower()
    if dt not in NVFP4_VALID_IN_DTYPES:
        raise ValueError(f"{op_name} expects in_dtype in {NVFP4_VALID_IN_DTYPES}, got {in_dtype!r}")
    return dt


def _target_caps(target: str):
    from sleek.ptx import supports_f32x2, supports_pdl

    return supports_pdl(target), supports_f32x2(target)


def _use_l2_256b(target: str) -> bool:
    from sleek.ptx import supports_v8_256b

    return supports_v8_256b(target)


def supports_hw_e2m1_sr(target) -> bool:
    """Return True iff ``target`` assembles native PTX ``cvt.rs.satfinite.e2m1x4.f32`` hardware SR.

    Empirically verified on ``ptxas 13.5``: supported on arch-specific datacenter Blackwell targets
    (``sm_100a``, ``sm_103a``, ``sm_107a``) and unsupported on portable family targets (``sm_100f``,
    ``sm_103f``, ``sm_107f``) and workstation Blackwell (``sm_120a``, ``sm_121a``).
    """
    return str(target or "").strip().lower() in ("sm_100a", "sm_103a", "sm_107a")


def _strict_int(name: str, val) -> int:
    if isinstance(val, bool) or type(val).__name__ in ("bool", "bool_"):
        raise TypeError(f"{name} must be an int (not bool), got {type(val).__name__} ({val!r})")
    if isinstance(val, int):
        return int(val)
    if hasattr(val, "__index__"):
        return int(val.__index__())
    raise TypeError(f"{name} must be an int (not bool), got {type(val).__name__} ({val!r})")


def nvfp4_scale_buffer_bytes(rows: int, cols: int) -> int:
    """Return byte length of the 128x4 blocked UE4M3 scale buffer for ``[rows, cols]`` (``cols % 16 == 0``)."""
    r, c = _strict_int("rows", rows), _strict_int("cols", cols)
    if c <= 0 or (c % 16) != 0:
        raise ValueError(f"nvfp4_scale_buffer_bytes requires cols > 0 and cols % 16 == 0, got {cols}")
    if r < 0:
        raise ValueError(f"nvfp4_scale_buffer_bytes requires rows >= 0, got {rows}")
    if r == 0:
        return 0
    return ((r + 127) // 128) * ((c + 63) // 64) * 512


def nvfp4_amax_grid_x(
    numel: int,
    *,
    rht_mode: str = "none",
    rows: int = 0,
    cols: int = 0,
) -> int:
    """Return deterministic Stage-1 CTA count ``n_ctas in [1, 256]`` for ``nvfp4_amax_part``."""
    n = _strict_int("numel", numel)
    r = _strict_int("rows", rows)
    c = _strict_int("cols", cols)
    mode = str(rht_mode).strip().lower()
    if mode not in NVFP4_VALID_RHT_MODES:
        raise ValueError(f"Unsupported rht_mode {rht_mode!r}; expected one of {NVFP4_VALID_RHT_MODES}")
    if mode == "col":
        n_strips = (r // 16) * ((c + 127) // 128)
        return max(1, min(256, n_strips))
    if n <= 0:
        return 1
    return max(1, min(256, (n + 2047) // 2048))


def nvfp4_amax_use_single_cta(
    numel: int,
    *,
    rht_mode: str = "none",
    rows: int = 0,
    cols: int = 0,
    in_dtype: str = "bfloat16",
    aligned_32b: bool = True,
) -> bool:
    """Return True iff single-CTA fused ``nvfp4_amax`` beats 2-stage ``part + finalize``.

    Always True when ``numel > 0`` and ``nvfp4_amax_grid_x == 1`` so a single-CTA-capable
    ``nvfp4_amax_part`` is never launched with ``grid_x == 1`` into ``part_buf``. Extends
    single-CTA fusion across small tensors up to the empirically measured RTX 5070 Ti
    crossover (eliminating ``nvfp4_amax_finalize`` launch and ``part_buf`` traffic with
    0-bit exact parity):
      - ``rht_mode == "none"`` (32B aligned): ``<= 32 KiB`` (``<= 16384`` 16-bit, ``<= 8192`` FP32)
      - ``rht_mode == "row"``: ``<= 4096`` 16-bit, ``<= 2048`` FP32
      - ``rht_mode == "col"``: ``<= 2`` strips (16-bit), ``<= 1`` strip (FP32)
    """
    n = _strict_int("numel", numel)
    r = _strict_int("rows", rows)
    c = _strict_int("cols", cols)
    if n <= 0:
        return False
    dt = _check_in_dtype(in_dtype, "nvfp4_amax_use_single_cta")
    mode = str(rht_mode).strip().lower()
    if mode not in NVFP4_VALID_RHT_MODES:
        raise ValueError(f"Unsupported rht_mode {rht_mode!r}; expected one of {NVFP4_VALID_RHT_MODES}")
    is_f32 = dt == "float32"
    if mode == "col":
        n_strips = (r // 16) * ((c + 127) // 128)
        return n_strips <= (1 if is_f32 else 2)
    if mode == "row":
        return n <= (2048 if is_f32 else 4096)
    if not bool(aligned_32b):
        return n <= 2048
    return n <= (8192 if is_f32 else 16384)


def nvfp4_amax_dual_grid(
    rows: int,
    cols: int,
    *,
    max_ctas: int = 256,
    max_gx_m: int = 128,
):
    """Return deterministic 2D Stage-1 grid ``(gx_m, gy_k)`` for ``nvfp4_amax_dual_part``."""
    r = _strict_int("rows", rows)
    c = _strict_int("cols", cols)
    mc = _strict_int("max_ctas", max_ctas)
    mg = _strict_int("max_gx_m", max_gx_m)
    if r <= 0 or c <= 0:
        return (1, 1)
    n_mblks = max(1, r // 16)
    gy_k = max(1, (c + 127) // 128)
    cap_x = max(1, min(mg, max(1, mc // gy_k)))
    gx_m = min(n_mblks, cap_x)
    return (gx_m, gy_k)


def nvfp4_amax_part_spec(
    target: str,
    in_dtype: str = "bfloat16",
    rht_mode: str = "none",
    pdl: bool = True,
    write_sbuf_if_single_cta: bool = True,
):
    dt = _check_in_dtype(in_dtype, "nvfp4_amax_part")
    mode = str(rht_mode).strip().lower()
    if mode not in NVFP4_VALID_RHT_MODES:
        raise ValueError(f"nvfp4_amax_part: unsupported rht_mode {rht_mode!r}")
    has_pdl, use_f32x2 = _target_caps(target)
    use_pdl = bool(pdl) and has_pdl
    use_l2 = _use_l2_256b(target)
    s1 = bool(write_sbuf_if_single_cta)
    pdl_tag = "_pdl" if use_pdl else ""
    s1_tag = "_s1" if s1 else ""
    name = f"sleek_nvfp4_amax_part{s1_tag}_{dt}_{mode}{pdl_tag}"
    return {
        "in_dtype": dt,
        "rht_mode": mode,
        "use_f32x2": use_f32x2,
        "pdl": use_pdl,
        "use_l2": use_l2,
        "write_sbuf_if_single_cta": s1,
    }, name


def nvfp4_amax_finalize_spec(target: str, pdl: bool = True):
    has_pdl, _ = _target_caps(target)
    use_pdl = bool(pdl) and has_pdl
    name = f"sleek_nvfp4_amax_finalize{'_pdl' if use_pdl else ''}"
    return {"pdl": use_pdl}, name


def nvfp4_amax_dual_part_spec(
    target: str,
    in_dtype: str = "bfloat16",
    with_colsum: bool = False,
    pdl: bool = True,
):
    dt = _check_in_dtype(in_dtype, "nvfp4_amax_dual_part")
    cs = bool(with_colsum)
    has_pdl, use_f32x2 = _target_caps(target)
    use_pdl = bool(pdl) and has_pdl
    cs_tag = "_colsum" if cs else ""
    pdl_tag = "_pdl" if use_pdl else ""
    name = f"sleek_nvfp4_amax_dual{cs_tag}_part_{dt}{pdl_tag}"
    return {"in_dtype": dt, "with_colsum": cs, "use_f32x2": use_f32x2, "pdl": use_pdl}, name


def nvfp4_amax_dual_finalize_spec(target: str, pdl: bool = True):
    has_pdl, _ = _target_caps(target)
    use_pdl = bool(pdl) and has_pdl
    name = f"sleek_nvfp4_amax_dual_finalize{'_pdl' if use_pdl else ''}"
    return {"pdl": use_pdl}, name


def nvfp4_quant_row_spec(
    target: str,
    in_dtype: str = "bfloat16",
    use_rht: bool = False,
    use_sr: bool = False,
    hw_sr=None,
    pdl: bool = True,
):
    dt = _check_in_dtype(in_dtype, "nvfp4_quant_row_1x16")
    rht = bool(use_rht)
    sr = bool(use_sr)
    eff_hw_sr = (supports_hw_e2m1_sr(target) if hw_sr is None else bool(hw_sr)) if sr else False
    if eff_hw_sr and not supports_hw_e2m1_sr(target):
        raise ValueError(f"hw_sr=True requires sm_100a/sm_103a/sm_107a, got {target!r}")
    has_pdl, use_f32x2 = _target_caps(target)
    use_pdl = bool(pdl) and has_pdl
    sr_tag = "_hwsr" if eff_hw_sr else ("_sr" if sr else "_rtn")
    name = f"sleek_nvfp4_qrow_{dt}_rht{int(rht)}{sr_tag}{'_pdl' if use_pdl else ''}"
    return {
        "in_dtype": dt,
        "use_rht": rht,
        "use_sr": sr,
        "hw_sr": eff_hw_sr,
        "use_f32x2": use_f32x2,
        "pdl": use_pdl,
    }, name


def nvfp4_quant_row_per_row_spec(
    target: str,
    in_dtype: str = "bfloat16",
    pdl: bool = True,
):
    dt = _check_in_dtype(in_dtype, "nvfp4_quant_row_1x16_per_row")
    has_pdl, use_f32x2 = _target_caps(target)
    use_pdl = bool(pdl) and has_pdl
    use_l2 = _use_l2_256b(target)
    name = f"sleek_nvfp4_qrow_perrow_{dt}{'_pdl' if use_pdl else ''}"
    return {
        "in_dtype": dt,
        "use_f32x2": use_f32x2,
        "pdl": use_pdl,
        "use_l2": use_l2,
    }, name


def nvfp4_quant_col_spec(
    target: str,
    in_dtype: str = "bfloat16",
    use_rht: bool = False,
    use_sr: bool = False,
    hw_sr=None,
    pdl: bool = True,
):
    dt = _check_in_dtype(in_dtype, "nvfp4_quant_col_1x16")
    rht = bool(use_rht)
    sr = bool(use_sr)
    eff_hw_sr = (supports_hw_e2m1_sr(target) if hw_sr is None else bool(hw_sr)) if sr else False
    if eff_hw_sr and not supports_hw_e2m1_sr(target):
        raise ValueError(f"hw_sr=True requires sm_100a/sm_103a/sm_107a, got {target!r}")
    has_pdl, use_f32x2 = _target_caps(target)
    use_pdl = bool(pdl) and has_pdl
    sr_tag = "_hwsr" if eff_hw_sr else ("_sr" if sr else "_rtn")
    name = f"sleek_nvfp4_qcol_{dt}_rht{int(rht)}{sr_tag}{'_pdl' if use_pdl else ''}"
    return {
        "in_dtype": dt,
        "use_rht": rht,
        "use_sr": sr,
        "hw_sr": eff_hw_sr,
        "use_f32x2": use_f32x2,
        "pdl": use_pdl,
    }, name


def nvfp4_quant_weight_2d_spec(
    target: str,
    in_dtype: str = "bfloat16",
    emit_row: bool = True,
    emit_col: bool = True,
    pdl: bool = True,
):
    dt = _check_in_dtype(in_dtype, "nvfp4_quant_weight_2d_16x16")
    er, ec = bool(emit_row), bool(emit_col)
    if not (er or ec):
        raise ValueError("nvfp4_quant_weight_2d_16x16 requires emit_row=True or emit_col=True")
    has_pdl, use_f32x2 = _target_caps(target)
    use_pdl = bool(pdl) and has_pdl
    mode_tag = "rc" if (er and ec) else ("r" if er else "c")
    name = f"sleek_nvfp4_qw2d_{dt}_{mode_tag}{'_pdl' if use_pdl else ''}"
    return {"in_dtype": dt, "emit_row": er, "emit_col": ec, "use_f32x2": use_f32x2, "pdl": use_pdl}, name


def list_nvfp4_quant_per_row_aot_specs(
    target: str,
    *,
    in_dtypes=("bfloat16",),
    pdl=None,
    cache_dir=None,
) -> list:
    """Return Layer-2 CuTe AOT factory specs for fused single-pass per-row NVFP4 quantization."""
    tgt = str(target)
    eff_pdl = True if pdl is None else bool(pdl)
    specs = []
    for dt in in_dtypes:
        kw, export_name = nvfp4_quant_row_per_row_spec(tgt, dt, pdl=eff_pdl)
        sp = {
            "mod_name": _MOD_NAME,
            "qualname": "make_nvfp4_quant_row_1x16_per_row",
            "factory_kwargs": kw,
            "target": tgt,
            "name": export_name,
            "allow_spill": False,
            "mod_file": _MOD_FILE,
            "frontend_next": True,
        }
        if cache_dir is not None:
            sp["cache_dir"] = cache_dir
        specs.append(sp)
    return specs


def list_nvfp4_quant_aot_specs(
    target: str,
    *,
    in_dtypes=("bfloat16",),
    pdl: bool = True,
    include_rht: bool = False,
    include_sr: bool = False,
    include_single_emit: bool = False,
    include_per_row: bool = False,
    cache_dir=None,
) -> list:
    """Return Layer-2 CuTe AOT factory specs covering all 7 NVFP4 quantization & amax kernels."""
    tgt = str(target)
    specs = []

    def _add(qualname: str, fk: dict, export_name: str):
        sp = {
            "mod_name": _MOD_NAME,
            "qualname": qualname,
            "factory_kwargs": fk,
            "target": tgt,
            "name": export_name,
            "allow_spill": False,
            "mod_file": _MOD_FILE,
            "frontend_next": True,
        }
        if cache_dir is not None:
            sp["cache_dir"] = cache_dir
        specs.append(sp)

    kw, nm = nvfp4_amax_finalize_spec(tgt, pdl=pdl)
    _add("make_nvfp4_amax_finalize", kw, nm)
    kw, nm = nvfp4_amax_dual_finalize_spec(tgt, pdl=pdl)
    _add("make_nvfp4_amax_dual_finalize", kw, nm)

    rht_opts = (False, True) if include_rht else (False,)
    sr_opts = (False, True) if include_sr else (False,)
    w2d_modes = ((True, True), (True, False), (False, True)) if include_single_emit else ((True, True),)

    for dt in in_dtypes:
        for mode in NVFP4_VALID_RHT_MODES:
            kw, nm = nvfp4_amax_part_spec(tgt, dt, mode, pdl=pdl)
            _add("make_nvfp4_amax_part", kw, nm)
        for with_cs in (False, True):
            kw, nm = nvfp4_amax_dual_part_spec(tgt, dt, with_colsum=with_cs, pdl=pdl)
            _add("make_nvfp4_amax_dual_part", kw, nm)
        for use_rht in rht_opts:
            for use_sr in sr_opts:
                kw, nm = nvfp4_quant_row_spec(tgt, dt, use_rht=use_rht, use_sr=use_sr, pdl=pdl)
                _add("make_nvfp4_quant_row_1x16", kw, nm)
                kw, nm = nvfp4_quant_col_spec(tgt, dt, use_rht=use_rht, use_sr=use_sr, pdl=pdl)
                _add("make_nvfp4_quant_col_1x16", kw, nm)
        for er, ec in w2d_modes:
            kw, nm = nvfp4_quant_weight_2d_spec(tgt, dt, emit_row=er, emit_col=ec, pdl=pdl)
            _add("make_nvfp4_quant_weight_2d_16x16", kw, nm)
    if include_per_row:
        specs.extend(list_nvfp4_quant_per_row_aot_specs(tgt, in_dtypes=in_dtypes, pdl=pdl, cache_dir=cache_dir))
    return specs


def _ops():
    """Return cached namespace of lazy CuTe DSL ``@dsl_user_op`` Blackwell primitives."""
    global _OPS_CACHE
    if _OPS_CACHE is not None:
        return _OPS_CACHE

    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute
    import cutlass.cute.arch as arch
    from cutlass import dsl_user_op

    from sleek.dsl._device import arch_ops as ao

    # ---- Global memory loads/stores (side-effecting, widths {16, 32, 64}) ----

    @dsl_user_op
    def keep_u64(val, *, loc=None, ip=None):
        arch.inline_ptx(
            "/* keep {$r0} */",
            read_only_args=[cutlass.Uint64(val)],
            has_side_effects=True,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def keep_u32(val, *, loc=None, ip=None):
        arch.inline_ptx(
            "/* keep {$r0} */",
            read_only_args=[cutlass.Uint32(val)],
            has_side_effects=True,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_g_f32(addr, *, loc=None, ip=None):
        return arch.inline_ptx(
            "ld.global.f32 {$w0}, [{$r0}];",
            write_only_types=[cutlass.Float32],
            read_only_args=[cutlass.Uint64(addr)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def st_g_f32(addr, val, *, loc=None, ip=None):
        arch.inline_ptx(
            "st.global.f32 [{$r0}], {$r1};",
            read_only_args=[cutlass.Uint64(addr), cutlass.Float32(val)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_g_u32(addr, *, loc=None, ip=None):
        return arch.inline_ptx(
            "ld.global.u32 {$w0}, [{$r0}];",
            write_only_types=[cutlass.Uint32],
            read_only_args=[cutlass.Uint64(addr)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_g_u16(addr, *, loc=None, ip=None):
        return arch.inline_ptx(
            "ld.global.u16 {$w0}, [{$r0}];",
            write_only_types=[cutlass.Uint16],
            read_only_args=[cutlass.Uint64(addr)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def st_g_v2_u32(addr, v0, v1, *, loc=None, ip=None):
        arch.inline_ptx(
            "st.global.v2.u32 [{$r0}], { {$r1}, {$r2} };",
            read_only_args=[cutlass.Uint64(addr), cutlass.Uint32(v0), cutlass.Uint32(v1)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def st_g_v2_u32_pred(addr, v0, v1, pred_u32, *, loc=None, ip=None):
        arch.inline_ptx(
            "{ .reg .pred p; setp.ne.u32 p, {$r3}, 0; @p st.global.v2.u32 [{$r0}], { {$r1}, {$r2} }; }",
            read_only_args=[cutlass.Uint64(addr), cutlass.Uint32(v0), cutlass.Uint32(v1), cutlass.Uint32(pred_u32)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def st_g_cs_v2_u32_pred(addr, v0, v1, pred_u32, *, loc=None, ip=None):
        arch.inline_ptx(
            "{ .reg .pred p; setp.ne.u32 p, {$r3}, 0; @p st.global.cs.v2.u32 [{$r0}], { {$r1}, {$r2} }; }",
            read_only_args=[cutlass.Uint64(addr), cutlass.Uint32(v0), cutlass.Uint32(v1), cutlass.Uint32(pred_u32)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def st_g_v2_f32(addr, v0, v1, *, loc=None, ip=None):
        arch.inline_ptx(
            "st.global.v2.f32 [{$r0}], { {$r1}, {$r2} };",
            read_only_args=[cutlass.Uint64(addr), cutlass.Float32(v0), cutlass.Float32(v1)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def st_g_u32(addr, val, *, loc=None, ip=None):
        arch.inline_ptx(
            "st.global.u32 [{$r0}], {$r1};",
            read_only_args=[cutlass.Uint64(addr), cutlass.Uint32(val)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def st_g_u32_pred(addr, val, pred_u32, *, loc=None, ip=None):
        arch.inline_ptx(
            "{ .reg .pred p; setp.ne.u32 p, {$r2}, 0; @p st.global.u32 [{$r0}], {$r1}; }",
            read_only_args=[cutlass.Uint64(addr), cutlass.Uint32(val), cutlass.Uint32(pred_u32)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_g_v4_b32(addr, *, loc=None, ip=None):
        return arch.inline_ptx(
            "ld.global.v4.b32 { {$w0}, {$w1}, {$w2}, {$w3} }, [{$r0}];",
            write_only_types=[cutlass.Uint32, cutlass.Uint32, cutlass.Uint32, cutlass.Uint32],
            read_only_args=[cutlass.Uint64(addr)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_g_v4_b32_pred(addr, pred_u32, *, loc=None, ip=None):
        return arch.inline_ptx(
            "{ .reg .pred p; setp.ne.u32 p, {$r1}, 0; "
            "mov.b32 {$w0}, 0; mov.b32 {$w1}, 0; mov.b32 {$w2}, 0; mov.b32 {$w3}, 0; "
            "@p ld.global.nc.L2::256B.v4.b32 { {$w0}, {$w1}, {$w2}, {$w3} }, [{$r0}]; }",
            write_only_types=[cutlass.Uint32, cutlass.Uint32, cutlass.Uint32, cutlass.Uint32],
            read_only_args=[cutlass.Uint64(addr), cutlass.Uint32(pred_u32)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def st_g_v4_u32(addr, v0, v1, v2, v3, *, loc=None, ip=None):
        arch.inline_ptx(
            "st.global.v4.u32 [{$r0}], { {$r1}, {$r2}, {$r3}, {$r4} };",
            read_only_args=[
                cutlass.Uint64(addr),
                cutlass.Uint32(v0),
                cutlass.Uint32(v1),
                cutlass.Uint32(v2),
                cutlass.Uint32(v3),
            ],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_g_v4_f32(addr, *, loc=None, ip=None):
        return arch.inline_ptx(
            "ld.global.v4.f32 { {$w0}, {$w1}, {$w2}, {$w3} }, [{$r0}];",
            write_only_types=[cutlass.Float32, cutlass.Float32, cutlass.Float32, cutlass.Float32],
            read_only_args=[cutlass.Uint64(addr)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_g_v4_f32_pred(addr, pred_u32, *, loc=None, ip=None):
        return arch.inline_ptx(
            "{ .reg .pred p; setp.ne.u32 p, {$r1}, 0; "
            "mov.f32 {$w0}, 0f00000000; mov.f32 {$w1}, 0f00000000; "
            "mov.f32 {$w2}, 0f00000000; mov.f32 {$w3}, 0f00000000; "
            "@p ld.global.nc.L2::256B.v4.f32 { {$w0}, {$w1}, {$w2}, {$w3} }, [{$r0}]; }",
            write_only_types=[cutlass.Float32, cutlass.Float32, cutlass.Float32, cutlass.Float32],
            read_only_args=[cutlass.Uint64(addr), cutlass.Uint32(pred_u32)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_g_nc_v8_amax_bf16x2(addr, cur_bf16x2, *, l2_256b: bool = True, loc=None, ip=None):
        """256-bit ``ld.global.nc[.L2::256B].v8.b32`` + packed ``abs.bf16x2`` / ``max.NaN.bf16x2`` (16 BF16/load)."""
        l2 = ".L2::256B" if l2_256b else ""
        return arch.inline_ptx(
            "{ .reg .b32 u0, u1, u2, u3, u4, u5, u6, u7; "
            f"ld.global.nc{l2}.v8.b32 {{ u0, u1, u2, u3, u4, u5, u6, u7 }}, [{{$r0}}]; "
            "abs.bf16x2 u0, u0; abs.bf16x2 u1, u1; max.NaN.bf16x2 u0, u0, u1; "
            "abs.bf16x2 u2, u2; abs.bf16x2 u3, u3; max.NaN.bf16x2 u2, u2, u3; "
            "max.NaN.bf16x2 u0, u0, u2; "
            "abs.bf16x2 u4, u4; abs.bf16x2 u5, u5; max.NaN.bf16x2 u4, u4, u5; "
            "abs.bf16x2 u6, u6; abs.bf16x2 u7, u7; max.NaN.bf16x2 u6, u6, u7; "
            "max.NaN.bf16x2 u4, u4, u6; "
            "max.NaN.bf16x2 u0, u0, u4; "
            "max.NaN.bf16x2 {$w0}, {$r1}, u0; }",
            write_only_types=[cutlass.Uint32],
            read_only_args=[cutlass.Uint64(addr), cutlass.Uint32(cur_bf16x2)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_g_nc_v8_amax_f16x2(addr, cur_f16x2, *, l2_256b: bool = True, loc=None, ip=None):
        """256-bit ``ld.global.nc[.L2::256B].v8.b32`` + packed ``abs.f16x2`` / ``max.NaN.f16x2`` (16 FP16/load)."""
        l2 = ".L2::256B" if l2_256b else ""
        return arch.inline_ptx(
            "{ .reg .b32 u0, u1, u2, u3, u4, u5, u6, u7; "
            f"ld.global.nc{l2}.v8.b32 {{ u0, u1, u2, u3, u4, u5, u6, u7 }}, [{{$r0}}]; "
            "abs.f16x2 u0, u0; abs.f16x2 u1, u1; max.NaN.f16x2 u0, u0, u1; "
            "abs.f16x2 u2, u2; abs.f16x2 u3, u3; max.NaN.f16x2 u2, u2, u3; "
            "max.NaN.f16x2 u0, u0, u2; "
            "abs.f16x2 u4, u4; abs.f16x2 u5, u5; max.NaN.f16x2 u4, u4, u5; "
            "abs.f16x2 u6, u6; abs.f16x2 u7, u7; max.NaN.f16x2 u6, u6, u7; "
            "max.NaN.f16x2 u4, u4, u6; "
            "max.NaN.f16x2 u0, u0, u4; "
            "max.NaN.f16x2 {$w0}, {$r1}, u0; }",
            write_only_types=[cutlass.Uint32],
            read_only_args=[cutlass.Uint64(addr), cutlass.Uint32(cur_f16x2)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_g_nc_v8_amax_f32(addr, cur_f32, *, l2_256b: bool = True, loc=None, ip=None):
        """256-bit ``ld.global.nc[.L2::256B].v8.f32`` + ``abs.f32`` / ``max.NaN.f32`` (8 FP32/load)."""
        l2 = ".L2::256B" if l2_256b else ""
        return arch.inline_ptx(
            "{ .reg .f32 f0, f1, f2, f3, f4, f5, f6, f7; "
            f"ld.global.nc{l2}.v8.f32 {{ f0, f1, f2, f3, f4, f5, f6, f7 }}, [{{$r0}}]; "
            "abs.f32 f0, f0; abs.f32 f1, f1; max.NaN.f32 f0, f0, f1; "
            "abs.f32 f2, f2; abs.f32 f3, f3; max.NaN.f32 f2, f2, f3; "
            "max.NaN.f32 f0, f0, f2; "
            "abs.f32 f4, f4; abs.f32 f5, f5; max.NaN.f32 f4, f4, f5; "
            "abs.f32 f6, f6; abs.f32 f7, f7; max.NaN.f32 f6, f6, f7; "
            "max.NaN.f32 f4, f4, f6; "
            "max.NaN.f32 f0, f0, f4; "
            "max.NaN.f32 {$w0}, {$r1}, f0; }",
            write_only_types=[cutlass.Float32],
            read_only_args=[cutlass.Uint64(addr), cutlass.Float32(cur_f32)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_g_nc_v8x2_amax_bf16x2(addr0, addr1, cur_bf16x2, *, l2_256b: bool = True, loc=None, ip=None):
        """Dual-issued 2x 256-bit ``ld.global.nc[.L2::256B].v8.b32`` + packed ``abs/max.NaN.bf16x2`` (32 BF16/iter)."""
        l2 = ".L2::256B" if l2_256b else ""
        return arch.inline_ptx(
            "{ .reg .b32 u0, u1, u2, u3, u4, u5, u6, u7, v0, v1, v2, v3, v4, v5, v6, v7; "
            f"ld.global.nc{l2}.v8.b32 {{ u0, u1, u2, u3, u4, u5, u6, u7 }}, [{{$r0}}]; "
            f"ld.global.nc{l2}.v8.b32 {{ v0, v1, v2, v3, v4, v5, v6, v7 }}, [{{$r1}}]; "
            "abs.bf16x2 u0, u0; abs.bf16x2 u1, u1; max.NaN.bf16x2 u0, u0, u1; "
            "abs.bf16x2 u2, u2; abs.bf16x2 u3, u3; max.NaN.bf16x2 u2, u2, u3; "
            "max.NaN.bf16x2 u0, u0, u2; "
            "abs.bf16x2 u4, u4; abs.bf16x2 u5, u5; max.NaN.bf16x2 u4, u4, u5; "
            "abs.bf16x2 u6, u6; abs.bf16x2 u7, u7; max.NaN.bf16x2 u6, u6, u7; "
            "max.NaN.bf16x2 u4, u4, u6; "
            "max.NaN.bf16x2 u0, u0, u4; "
            "abs.bf16x2 v0, v0; abs.bf16x2 v1, v1; max.NaN.bf16x2 v0, v0, v1; "
            "abs.bf16x2 v2, v2; abs.bf16x2 v3, v3; max.NaN.bf16x2 v2, v2, v3; "
            "max.NaN.bf16x2 v0, v0, v2; "
            "abs.bf16x2 v4, v4; abs.bf16x2 v5, v5; max.NaN.bf16x2 v4, v4, v5; "
            "abs.bf16x2 v6, v6; abs.bf16x2 v7, v7; max.NaN.bf16x2 v6, v6, v7; "
            "max.NaN.bf16x2 v4, v4, v6; "
            "max.NaN.bf16x2 v0, v0, v4; "
            "max.NaN.bf16x2 u0, u0, v0; "
            "max.NaN.bf16x2 {$w0}, {$r2}, u0; }",
            write_only_types=[cutlass.Uint32],
            read_only_args=[cutlass.Uint64(addr0), cutlass.Uint64(addr1), cutlass.Uint32(cur_bf16x2)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_g_nc_v8x2_amax_f16x2(addr0, addr1, cur_f16x2, *, l2_256b: bool = True, loc=None, ip=None):
        """Dual-issued 2x 256-bit ``ld.global.nc[.L2::256B].v8.b32`` + packed ``abs/max.NaN.f16x2`` (32 FP16/iter)."""
        l2 = ".L2::256B" if l2_256b else ""
        return arch.inline_ptx(
            "{ .reg .b32 u0, u1, u2, u3, u4, u5, u6, u7, v0, v1, v2, v3, v4, v5, v6, v7; "
            f"ld.global.nc{l2}.v8.b32 {{ u0, u1, u2, u3, u4, u5, u6, u7 }}, [{{$r0}}]; "
            f"ld.global.nc{l2}.v8.b32 {{ v0, v1, v2, v3, v4, v5, v6, v7 }}, [{{$r1}}]; "
            "abs.f16x2 u0, u0; abs.f16x2 u1, u1; max.NaN.f16x2 u0, u0, u1; "
            "abs.f16x2 u2, u2; abs.f16x2 u3, u3; max.NaN.f16x2 u2, u2, u3; "
            "max.NaN.f16x2 u0, u0, u2; "
            "abs.f16x2 u4, u4; abs.f16x2 u5, u5; max.NaN.f16x2 u4, u4, u5; "
            "abs.f16x2 u6, u6; abs.f16x2 u7, u7; max.NaN.f16x2 u6, u6, u7; "
            "max.NaN.f16x2 u4, u4, u6; "
            "max.NaN.f16x2 u0, u0, u4; "
            "abs.f16x2 v0, v0; abs.f16x2 v1, v1; max.NaN.f16x2 v0, v0, v1; "
            "abs.f16x2 v2, v2; abs.f16x2 v3, v3; max.NaN.f16x2 v2, v2, v3; "
            "max.NaN.f16x2 v0, v0, v2; "
            "abs.f16x2 v4, v4; abs.f16x2 v5, v5; max.NaN.f16x2 v4, v4, v5; "
            "abs.f16x2 v6, v6; abs.f16x2 v7, v7; max.NaN.f16x2 v6, v6, v7; "
            "max.NaN.f16x2 v4, v4, v6; "
            "max.NaN.f16x2 v0, v0, v4; "
            "max.NaN.f16x2 u0, u0, v0; "
            "max.NaN.f16x2 {$w0}, {$r2}, u0; }",
            write_only_types=[cutlass.Uint32],
            read_only_args=[cutlass.Uint64(addr0), cutlass.Uint64(addr1), cutlass.Uint32(cur_f16x2)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_g_nc_v8x2_amax_f32(addr0, addr1, cur_f32, *, l2_256b: bool = True, loc=None, ip=None):
        """Dual-issued 2x 256-bit ``ld.global.nc[.L2::256B].v8.f32`` + ``abs/max.NaN.f32`` (16 FP32/iter)."""
        l2 = ".L2::256B" if l2_256b else ""
        return arch.inline_ptx(
            "{ .reg .f32 f0, f1, f2, f3, f4, f5, f6, f7, g0, g1, g2, g3, g4, g5, g6, g7; "
            f"ld.global.nc{l2}.v8.f32 {{ f0, f1, f2, f3, f4, f5, f6, f7 }}, [{{$r0}}]; "
            f"ld.global.nc{l2}.v8.f32 {{ g0, g1, g2, g3, g4, g5, g6, g7 }}, [{{$r1}}]; "
            "abs.f32 f0, f0; abs.f32 f1, f1; max.NaN.f32 f0, f0, f1; "
            "abs.f32 f2, f2; abs.f32 f3, f3; max.NaN.f32 f2, f2, f3; "
            "max.NaN.f32 f0, f0, f2; "
            "abs.f32 f4, f4; abs.f32 f5, f5; max.NaN.f32 f4, f4, f5; "
            "abs.f32 f6, f6; abs.f32 f7, f7; max.NaN.f32 f6, f6, f7; "
            "max.NaN.f32 f4, f4, f6; "
            "max.NaN.f32 f0, f0, f4; "
            "abs.f32 g0, g0; abs.f32 g1, g1; max.NaN.f32 g0, g0, g1; "
            "abs.f32 g2, g2; abs.f32 g3, g3; max.NaN.f32 g2, g2, g3; "
            "max.NaN.f32 g0, g0, g2; "
            "abs.f32 g4, g4; abs.f32 g5, g5; max.NaN.f32 g4, g4, g5; "
            "abs.f32 g6, g6; abs.f32 g7, g7; max.NaN.f32 g6, g6, g7; "
            "max.NaN.f32 g4, g4, g6; "
            "max.NaN.f32 g0, g0, g4; "
            "max.NaN.f32 f0, f0, g0; "
            "max.NaN.f32 {$w0}, {$r2}, f0; }",
            write_only_types=[cutlass.Float32],
            read_only_args=[cutlass.Uint64(addr0), cutlass.Uint64(addr1), cutlass.Float32(cur_f32)],
            loc=loc,
            ip=ip,
        )

    # ---- Shared memory loads/stores (side-effecting, byte-addressed Uint32 ptrs) ----

    @dsl_user_op
    def sm_ld_f32(addr, *, loc=None, ip=None):
        return arch.inline_ptx(
            "ld.shared.f32 {$w0}, [{$r0}];",
            write_only_types=[cutlass.Float32],
            read_only_args=[cutlass.Uint32(addr)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def sm_st_f32(addr, val, *, loc=None, ip=None):
        arch.inline_ptx(
            "st.shared.f32 [{$r0}], {$r1};",
            read_only_args=[cutlass.Uint32(addr), cutlass.Float32(val)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def sm_ld_u32(addr, *, loc=None, ip=None):
        return arch.inline_ptx(
            "ld.shared.u32 {$w0}, [{$r0}];",
            write_only_types=[cutlass.Uint32],
            read_only_args=[cutlass.Uint32(addr)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def sm_st_u32(addr, val, *, loc=None, ip=None):
        arch.inline_ptx(
            "st.shared.u32 [{$r0}], {$r1};",
            read_only_args=[cutlass.Uint32(addr), cutlass.Uint32(val)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def sm_ld_u16(addr, *, loc=None, ip=None):
        return arch.inline_ptx(
            "ld.shared.u16 {$w0}, [{$r0}];",
            write_only_types=[cutlass.Uint16],
            read_only_args=[cutlass.Uint32(addr)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def sm_ld_u8_u32(addr, *, loc=None, ip=None):
        return arch.inline_ptx(
            "{ .reg .b8 b; ld.shared.u8 b, [{$r0}]; cvt.u32.u8 {$w0}, b; }",
            write_only_types=[cutlass.Uint32],
            read_only_args=[cutlass.Uint32(addr)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def sm_st_u8_u32(addr, val, *, loc=None, ip=None):
        arch.inline_ptx(
            "{ .reg .b8 b; cvt.u8.u32 b, {$r1}; st.shared.u8 [{$r0}], b; }",
            read_only_args=[cutlass.Uint32(addr), cutlass.Uint32(val)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def sm_ld_v2_u32(addr, *, loc=None, ip=None):
        return arch.inline_ptx(
            "ld.shared.v2.u32 { {$w0}, {$w1} }, [{$r0}];",
            write_only_types=[cutlass.Uint32, cutlass.Uint32],
            read_only_args=[cutlass.Uint32(addr)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def sm_st_v4_b32(addr, v0, v1, v2, v3, *, loc=None, ip=None):
        arch.inline_ptx(
            "st.shared.v4.b32 [{$r0}], { {$r1}, {$r2}, {$r3}, {$r4} };",
            read_only_args=[
                cutlass.Uint32(addr),
                cutlass.Uint32(v0),
                cutlass.Uint32(v1),
                cutlass.Uint32(v2),
                cutlass.Uint32(v3),
            ],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def sm_ld_v4_u32(addr, *, loc=None, ip=None):
        return arch.inline_ptx(
            "ld.shared.v4.u32 { {$w0}, {$w1}, {$w2}, {$w3} }, [{$r0}];",
            write_only_types=[cutlass.Uint32, cutlass.Uint32, cutlass.Uint32, cutlass.Uint32],
            read_only_args=[cutlass.Uint32(addr)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def sm_st_v4_f32(addr, v0, v1, v2, v3, *, loc=None, ip=None):
        arch.inline_ptx(
            "st.shared.v4.f32 [{$r0}], { {$r1}, {$r2}, {$r3}, {$r4} };",
            read_only_args=[
                cutlass.Uint32(addr),
                cutlass.Float32(v0),
                cutlass.Float32(v1),
                cutlass.Float32(v2),
                cutlass.Float32(v3),
            ],
            loc=loc,
            ip=ip,
        )

    # ---- Pure conversions, arithmetic & quant helpers (ALL has_side_effects=False!) ----

    @dsl_user_op
    def abs_f32(x, *, loc=None, ip=None):
        return arch.inline_ptx(
            "abs.f32 {$w0}, {$r0};",
            write_only_types=[cutlass.Float32],
            read_only_args=[cutlass.Float32(x)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def add_rn_f32(a, b, *, loc=None, ip=None):
        return arch.inline_ptx(
            "add.rn.f32 {$w0}, {$r0}, {$r1};",
            write_only_types=[cutlass.Float32],
            read_only_args=[cutlass.Float32(a), cutlass.Float32(b)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def sub_rn_f32(a, b, *, loc=None, ip=None):
        return arch.inline_ptx(
            "sub.rn.f32 {$w0}, {$r0}, {$r1};",
            write_only_types=[cutlass.Float32],
            read_only_args=[cutlass.Float32(a), cutlass.Float32(b)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def mul_rn_f32(a, b, *, loc=None, ip=None):
        return arch.inline_ptx(
            "mul.rn.f32 {$w0}, {$r0}, {$r1};",
            write_only_types=[cutlass.Float32],
            read_only_args=[cutlass.Float32(a), cutlass.Float32(b)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def div_rn_f32(a, b, *, loc=None, ip=None):
        return arch.inline_ptx(
            "div.rn.f32 {$w0}, {$r0}, {$r1};",
            write_only_types=[cutlass.Float32],
            read_only_args=[cutlass.Float32(a), cutlass.Float32(b)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def add_rn_f32x2(a0, a1, b0, b1, *, loc=None, ip=None):
        return arch.inline_ptx(
            "{ .reg .b64 d, s; mov.b64 d, { {$r0}, {$r1} }; mov.b64 s, { {$r2}, {$r3} }; "
            "add.rn.f32x2 d, d, s; mov.b64 { {$w0}, {$w1} }, d; }",
            write_only_types=[cutlass.Float32, cutlass.Float32],
            read_only_args=[cutlass.Float32(a0), cutlass.Float32(a1), cutlass.Float32(b0), cutlass.Float32(b1)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def mul_rn_f32x2(a0, a1, s0, s1, *, loc=None, ip=None):
        return arch.inline_ptx(
            "{ .reg .b64 d, s; mov.b64 d, { {$r0}, {$r1} }; mov.b64 s, { {$r2}, {$r3} }; "
            "mul.rn.f32x2 d, d, s; mov.b64 { {$w0}, {$w1} }, d; }",
            write_only_types=[cutlass.Float32, cutlass.Float32],
            read_only_args=[cutlass.Float32(a0), cutlass.Float32(a1), cutlass.Float32(s0), cutlass.Float32(s1)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def cond_neg_f32(val, mask_bit, *, loc=None, ip=None):
        return arch.inline_ptx(
            "{ .reg .pred p; .reg .f32 nf; setp.ne.u32 p, {$r1}, 0; neg.f32 nf, {$r0}; selp.f32 {$w0}, nf, {$r0}, p; }",
            write_only_types=[cutlass.Float32],
            read_only_args=[cutlass.Float32(val), cutlass.Uint32(mask_bit)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def unpack_bf16x2(u, *, loc=None, ip=None):
        return arch.inline_ptx(
            "{ .reg .b32 t0, t1; shl.b32 t0, {$r0}, 16; and.b32 t1, {$r0}, 0xFFFF0000; mov.b32 {$w0}, t0; mov.b32 {$w1}, t1; }",
            write_only_types=[cutlass.Float32, cutlass.Float32],
            read_only_args=[cutlass.Uint32(u)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def unpack_f16x2(u, *, loc=None, ip=None):
        return arch.inline_ptx(
            "{ .reg .b16 h0, h1; mov.b32 {h0, h1}, {$r0}; cvt.f32.f16 {$w0}, h0; cvt.f32.f16 {$w1}, h1; }",
            write_only_types=[cutlass.Float32, cutlass.Float32],
            read_only_args=[cutlass.Uint32(u)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def unpack_f16_lo_u32(u, *, loc=None, ip=None):
        return arch.inline_ptx(
            "{ .reg .b16 h0, h1; mov.b32 {h0, h1}, {$r0}; cvt.f32.f16 {$w0}, h0; }",
            write_only_types=[cutlass.Float32],
            read_only_args=[cutlass.Uint32(u)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def cvt_f32_bf16(h, *, loc=None, ip=None):
        return arch.inline_ptx(
            "cvt.f32.bf16 {$w0}, {$r0};",
            write_only_types=[cutlass.Float32],
            read_only_args=[cutlass.Uint16(h)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def cvt_f32_f16(h, *, loc=None, ip=None):
        return arch.inline_ptx(
            "cvt.f32.f16 {$w0}, {$r0};",
            write_only_types=[cutlass.Float32],
            read_only_args=[cutlass.Uint16(h)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def pack_u16x2(lo, hi, *, loc=None, ip=None):
        return arch.inline_ptx(
            "mov.b32 {$w0}, { {$r0}, {$r1} };",
            write_only_types=[cutlass.Uint32],
            read_only_args=[cutlass.Uint16(lo), cutlass.Uint16(hi)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def shfl_down_u32(val, offset, *, loc=None, ip=None):
        return arch.shuffle_sync_down(
            cutlass.Uint32(val),
            cutlass.Int32(offset),
            mask=0xFFFFFFFF,
            mask_and_clamp=31,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def sbuf_from_amax(amax, *, loc=None, ip=None):
        """Exact IEEE conversion ``amax -> (s_tensor, inv_s_tensor)`` with finite check, ``MIN_S`` floor, NaN prop."""
        return arch.inline_ptx(
            "{ .reg .pred p_fin, p_tiny; .reg .f32 s_raw, s_fin, inv_fin; "
            "setp.lt.f32 p_fin, {$r0}, 0f7F800000; "
            f"div.rn.f32 s_raw, {{$r0}}, {_HEX_2688}; "
            f"setp.lt.f32 p_tiny, s_raw, {_HEX_MIN_S}; "
            f"selp.f32 s_fin, {_HEX_ONE}, s_raw, p_tiny; "
            f"div.rn.f32 inv_fin, {_HEX_ONE}, s_fin; "
            "selp.f32 {$w0}, s_fin, 0f7FC00000, p_fin; "
            "selp.f32 {$w1}, inv_fin, 0f7FC00000, p_fin; }",
            write_only_types=[cutlass.Float32, cutlass.Float32],
            read_only_args=[cutlass.Float32(amax)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def sw_e2m1_sr_nibble(val_f32, rand_u32, *, loc=None, ip=None):
        """Branchless exact unbiased software E2M1 SR nibble (0..15) matching ``e2m1_sr_np`` bit-for-bit."""
        return arch.inline_ptx(
            "{ .reg .pred p0, p1, p2; "
            ".reg .u32 t, sg, k, inc; "
            ".reg .f32 a, g0, g1, g2, g, kf, frac, r; "
            "mov.b32 t, {$r0}; "
            "shr.u32 sg, t, 28; "
            "and.b32 sg, sg, 8; "
            "abs.f32 a, {$r0}; "
            "setp.eq.f32 p0, a, a; "
            "selp.f32 a, a, 0f00000000, p0; "
            f"min.f32 a, a, {_HEX_SIX}; "
            f"setp.lt.f32 p1, a, {_HEX_TWO}; "
            f"setp.lt.f32 p2, a, {_HEX_FOUR}; "
            f"mul.rn.f32 g0, a, {_HEX_TWO}; "
            f"add.rn.f32 g1, a, {_HEX_TWO}; "
            f"fma.rn.f32 g2, a, {_HEX_HALF}, {_HEX_FOUR}; "
            "selp.f32 g, g1, g2, p2; "
            "selp.f32 g, g0, g, p1; "
            "cvt.rzi.u32.f32 k, g; "
            "cvt.rn.f32.u32 kf, k; "
            "sub.rn.f32 frac, g, kf; "
            "shr.u32 t, {$r1}, 9; "
            "or.b32 t, t, 0x3F800000; "
            "mov.b32 r, t; "
            f"sub.rn.f32 r, r, {_HEX_ONE}; "
            "setp.lt.f32 p1, r, frac; "
            "selp.u32 inc, 1, 0, p1; "
            "add.u32 k, k, inc; "
            "min.u32 k, k, 7; "
            "or.b32 {$w0}, k, sg; }",
            write_only_types=[cutlass.Uint32],
            read_only_args=[cutlass.Float32(val_f32), cutlass.Uint32(rand_u32)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    # ---- Composed device helpers (called inside @cute.kernel) ----

    def ld_elem_f32(dt: str, addr):
        if dt == "float32":
            return ld_g_f32(addr)
        h = ld_g_u16(addr)
        if dt == "bfloat16":
            return cvt_f32_bf16(h)
        return cvt_f32_f16(h)

    @cute.jit
    def ld_vec8_f32_pred(dt: cutlass.Constexpr[str], addr: cutlass.Uint64, valid: cutlass.Boolean):
        """Branchless predicated coalesced 128-bit load of 8 elements -> ``(f0..f7)`` (zeros when ``not valid``)."""
        p_u32 = cutlass.Uint32(valid)
        if cutlass.const_expr(dt == "float32"):
            f0, f1, f2, f3 = ld_g_v4_f32_pred(addr, p_u32)
            f4, f5, f6, f7 = ld_g_v4_f32_pred(addr + cutlass.Uint64(16), p_u32)
            return f0, f1, f2, f3, f4, f5, f6, f7
        u0, u1, u2, u3 = ld_g_v4_b32_pred(addr, p_u32)
        if cutlass.const_expr(dt == "bfloat16"):
            f0, f1 = unpack_bf16x2(u0)
            f2, f3 = unpack_bf16x2(u1)
            f4, f5 = unpack_bf16x2(u2)
            f6, f7 = unpack_bf16x2(u3)
            return f0, f1, f2, f3, f4, f5, f6, f7
        f0, f1 = unpack_f16x2(u0)
        f2, f3 = unpack_f16x2(u1)
        f4, f5 = unpack_f16x2(u2)
        f6, f7 = unpack_f16x2(u3)
        return f0, f1, f2, f3, f4, f5, f6, f7

    def mul8_f32_scalar(f0, f1, f2, f3, f4, f5, f6, f7, sc, use_f32x2: bool):
        if use_f32x2:
            f0, f1 = mul_rn_f32x2(f0, f1, sc, sc)
            f2, f3 = mul_rn_f32x2(f2, f3, sc, sc)
            f4, f5 = mul_rn_f32x2(f4, f5, sc, sc)
            f6, f7 = mul_rn_f32x2(f6, f7, sc, sc)
            return f0, f1, f2, f3, f4, f5, f6, f7
        return (
            mul_rn_f32(f0, sc),
            mul_rn_f32(f1, sc),
            mul_rn_f32(f2, sc),
            mul_rn_f32(f3, sc),
            mul_rn_f32(f4, sc),
            mul_rn_f32(f5, sc),
            mul_rn_f32(f6, sc),
            mul_rn_f32(f7, sc),
        )

    @cute.jit
    def _h16_bfly8_one(v: cutlass.Float32, is_hi: cutlass.Boolean) -> cutlass.Float32:
        peer = ao.shfl_bfly_mask(v, cutlass.Int32(1))
        s_add = add_rn_f32(v, peer)
        s_sub = sub_rn_f32(peer, v)
        return s_sub if is_hi else s_add

    @cute.jit
    def h16_rht_vec8_pair(
        f0: cutlass.Float32,
        f1: cutlass.Float32,
        f2: cutlass.Float32,
        f3: cutlass.Float32,
        f4: cutlass.Float32,
        f5: cutlass.Float32,
        f6: cutlass.Float32,
        f7: cutlass.Float32,
        is_hi: cutlass.Boolean,
        sign_mask: cutlass.Uint32,
        use_f32x2: cutlass.Constexpr[bool],
    ):
        """Exact 0-ULP bit-identical ``H16``-RHT across a 2-thread pair holding 8 floats each."""
        sm = (sign_mask >> cutlass.Uint32(8)) if is_hi else sign_mask
        f0 = cond_neg_f32(f0, sm & cutlass.Uint32(1))
        f1 = cond_neg_f32(f1, sm & cutlass.Uint32(2))
        f2 = cond_neg_f32(f2, sm & cutlass.Uint32(4))
        f3 = cond_neg_f32(f3, sm & cutlass.Uint32(8))
        f4 = cond_neg_f32(f4, sm & cutlass.Uint32(16))
        f5 = cond_neg_f32(f5, sm & cutlass.Uint32(32))
        f6 = cond_neg_f32(f6, sm & cutlass.Uint32(64))
        f7 = cond_neg_f32(f7, sm & cutlass.Uint32(128))
        # Stride 1: (0,1), (2,3), (4,5), (6,7)
        t0, t1 = add_rn_f32(f0, f1), sub_rn_f32(f0, f1)
        f0, f1 = t0, t1
        t0, t1 = add_rn_f32(f2, f3), sub_rn_f32(f2, f3)
        f2, f3 = t0, t1
        t0, t1 = add_rn_f32(f4, f5), sub_rn_f32(f4, f5)
        f4, f5 = t0, t1
        t0, t1 = add_rn_f32(f6, f7), sub_rn_f32(f6, f7)
        f6, f7 = t0, t1
        # Stride 2: (0,2), (1,3), (4,6), (5,7)
        t0, t1 = add_rn_f32(f0, f2), sub_rn_f32(f0, f2)
        f0, f2 = t0, t1
        t0, t1 = add_rn_f32(f1, f3), sub_rn_f32(f1, f3)
        f1, f3 = t0, t1
        t0, t1 = add_rn_f32(f4, f6), sub_rn_f32(f4, f6)
        f4, f6 = t0, t1
        t0, t1 = add_rn_f32(f5, f7), sub_rn_f32(f5, f7)
        f5, f7 = t0, t1
        # Stride 4: (0,4), (1,5), (2,6), (3,7)
        t0, t1 = add_rn_f32(f0, f4), sub_rn_f32(f0, f4)
        f0, f4 = t0, t1
        t0, t1 = add_rn_f32(f1, f5), sub_rn_f32(f1, f5)
        f1, f5 = t0, t1
        t0, t1 = add_rn_f32(f2, f6), sub_rn_f32(f2, f6)
        f2, f6 = t0, t1
        t0, t1 = add_rn_f32(f3, f7), sub_rn_f32(f3, f7)
        f3, f7 = t0, t1
        # Stride 8: 1 XOR-1 shuffle exchange with partner lane
        f0 = _h16_bfly8_one(f0, is_hi)
        f1 = _h16_bfly8_one(f1, is_hi)
        f2 = _h16_bfly8_one(f2, is_hi)
        f3 = _h16_bfly8_one(f3, is_hi)
        f4 = _h16_bfly8_one(f4, is_hi)
        f5 = _h16_bfly8_one(f5, is_hi)
        f6 = _h16_bfly8_one(f6, is_hi)
        f7 = _h16_bfly8_one(f7, is_hi)
        return mul8_f32_scalar(f0, f1, f2, f3, f4, f5, f6, f7, cutlass.Float32(0.25), use_f32x2)

    def local_amax8(f0, f1, f2, f3, f4, f5, f6, f7):
        m01 = ao.max_nan_f32(abs_f32(f0), abs_f32(f1))
        m23 = ao.max_nan_f32(abs_f32(f2), abs_f32(f3))
        m = ao.max_nan_f32(m01, m23)
        m45 = ao.max_nan_f32(abs_f32(f4), abs_f32(f5))
        m = ao.max_nan_f32(m, m45)
        m67 = ao.max_nan_f32(abs_f32(f6), abs_f32(f7))
        return ao.max_nan_f32(m, m67)

    @cute.jit
    def cta_max_reduce_128(val: cutlass.Float32, tid: cutlass.Uint32, sm_base: cutlass.Uint32) -> cutlass.Float32:
        for off in (16, 8, 4, 2, 1):
            val = ao.max_nan_f32(val, ao.shfl_bfly_mask(val, cutlass.Int32(off)))
        if (tid & cutlass.Uint32(31)) == cutlass.Uint32(0):
            sm_st_f32(sm_base + ((tid >> cutlass.Uint32(5)) << cutlass.Uint32(2)), val)
        arch.sync_threads()
        out = cutlass.Float32(0.0)
        if tid < cutlass.Uint32(4):
            out = sm_ld_f32(sm_base + (tid << cutlass.Uint32(2)))
        for off in (2, 1):
            out = ao.max_nan_f32(out, ao.shfl_bfly_mask(out, cutlass.Int32(off)))
        return out

    @cute.jit
    def cta_max_reduce_256(val: cutlass.Float32, tid: cutlass.Uint32, sm_base: cutlass.Uint32) -> cutlass.Float32:
        for off in (16, 8, 4, 2, 1):
            val = ao.max_nan_f32(val, ao.shfl_bfly_mask(val, cutlass.Int32(off)))
        if (tid & cutlass.Uint32(31)) == cutlass.Uint32(0):
            sm_st_f32(sm_base + ((tid >> cutlass.Uint32(5)) << cutlass.Uint32(2)), val)
        arch.sync_threads()
        out = cutlass.Float32(0.0)
        if tid < cutlass.Uint32(8):
            out = sm_ld_f32(sm_base + (tid << cutlass.Uint32(2)))
        for off in (4, 2, 1):
            out = ao.max_nan_f32(out, ao.shfl_bfly_mask(out, cutlass.Int32(off)))
        return out

    @cute.jit
    def cta_dual_max_reduce_256(
        v0: cutlass.Float32, v1: cutlass.Float32, tid: cutlass.Uint32, sm_base: cutlass.Uint32
    ):
        for off in (16, 8, 4, 2, 1):
            v0 = ao.max_nan_f32(v0, ao.shfl_bfly_mask(v0, cutlass.Int32(off)))
            v1 = ao.max_nan_f32(v1, ao.shfl_bfly_mask(v1, cutlass.Int32(off)))
        if (tid & cutlass.Uint32(31)) == cutlass.Uint32(0):
            w_addr = sm_base + ((tid >> cutlass.Uint32(5)) << cutlass.Uint32(2))
            sm_st_f32(w_addr, v0)
            sm_st_f32(w_addr + cutlass.Uint32(32), v1)
        arch.sync_threads()
        o0 = cutlass.Float32(0.0)
        o1 = cutlass.Float32(0.0)
        if tid < cutlass.Uint32(8):
            r_addr = sm_base + (tid << cutlass.Uint32(2))
            o0 = sm_ld_f32(r_addr)
            o1 = sm_ld_f32(r_addr + cutlass.Uint32(32))
        for off in (4, 2, 1):
            o0 = ao.max_nan_f32(o0, ao.shfl_bfly_mask(o0, cutlass.Int32(off)))
            o1 = ao.max_nan_f32(o1, ao.shfl_bfly_mask(o1, cutlass.Int32(off)))
        return o0, o1

    def nvfp4_sf_half_tile_ptr(base_ptr, row_tile64, gtile, gt, tid32):
        t0 = cutlass.Uint64(row_tile64 >> cutlass.Uint32(1)) * cutlass.Uint64(gt) + cutlass.Uint64(gtile)
        off_lo = (tid32 << cutlass.Uint32(4)) | ((row_tile64 & cutlass.Uint32(1)) << cutlass.Uint32(3))
        return base_ptr + (t0 << cutlass.Uint64(9)) + cutlass.Uint64(off_lo)

    def nvfp4_sf_row_tile_ptr(base_ptr, row, gtile, gt):
        t0 = cutlass.Uint64(row >> cutlass.Uint32(7)) * cutlass.Uint64(gt) + cutlass.Uint64(gtile)
        off_lo = ((row & cutlass.Uint32(31)) << cutlass.Uint32(4)) | (
            ((row >> cutlass.Uint32(5)) & cutlass.Uint32(3)) << cutlass.Uint32(2)
        )
        return base_ptr + (t0 << cutlass.Uint64(9)) + cutlass.Uint64(off_lo)

    @cute.jit
    def quant_pack_vec8_nvfp4(
        f0: cutlass.Float32,
        f1: cutlass.Float32,
        f2: cutlass.Float32,
        f3: cutlass.Float32,
        f4: cutlass.Float32,
        f5: cutlass.Float32,
        f6: cutlass.Float32,
        f7: cutlass.Float32,
        inv_s: cutlass.Float32,
        valid_g: cutlass.Boolean,
        elem_idx0: cutlass.Uint32,
        eff_seed: cutlass.Uint32,
        use_sr: cutlass.Constexpr[bool],
        hw_sr: cutlass.Constexpr[bool],
        use_f32x2: cutlass.Constexpr[bool],
    ):
        """Quantize 2-thread 1x16 block -> ``(q_u32, sf_code)`` matching CPU & PTX bit-for-bit."""
        amax = local_amax8(f0, f1, f2, f3, f4, f5, f6, f7)
        amax = ao.max_nan_f32(amax, ao.shfl_bfly_mask(amax, cutlass.Int32(1)))
        sf_raw = mul_rn_f32(div_rn_f32(amax, cutlass.Float32(6.0)), inv_s)
        h_e4 = ao.cvt_f32x2_e4m3x2_sat(sf_raw, cutlass.Float32(0.0))
        f16x2 = ao.cvt_e4m3x2_f16x2(h_e4)
        sf_dec = unpack_f16_lo_u32(f16x2)
        sf_code = cutlass.Uint32(h_e4) & cutlass.Uint32(127)
        sf_code = sf_code if valid_g else cutlass.Uint32(0)

        p_nz = sf_dec > cutlass.Float32(0.0)
        safe_sf = sf_dec if p_nz else cutlass.Float32(1.0)
        rsc = div_rn_f32(inv_s, safe_sf)
        rsc = rsc if p_nz else cutlass.Float32(0.0)

        f0, f1, f2, f3, f4, f5, f6, f7 = mul8_f32_scalar(f0, f1, f2, f3, f4, f5, f6, f7, rsc, use_f32x2)
        z0 = cutlass.Float32(0.0)
        f0 = f0 if p_nz else z0
        f1 = f1 if p_nz else z0
        f2 = f2 if p_nz else z0
        f3 = f3 if p_nz else z0
        f4 = f4 if p_nz else z0
        f5 = f5 if p_nz else z0
        f6 = f6 if p_nz else z0
        f7 = f7 if p_nz else z0

        if cutlass.const_expr(not use_sr):
            b0 = ao.cvt_rn_e2m1x2(f0, f1)
            b1 = ao.cvt_rn_e2m1x2(f2, f3)
            b2 = ao.cvt_rn_e2m1x2(f4, f5)
            b3 = ao.cvt_rn_e2m1x2(f6, f7)
            q_u32 = (
                b0
                | (b1 << cutlass.Uint32(8))
                | (b2 << cutlass.Uint32(16))
                | (b3 << cutlass.Uint32(24))
            )
            return q_u32, sf_code

        if cutlass.const_expr(hw_sr):
            z_u32 = cutlass.Uint32(0)
            r0 = ao.lowbias32(eff_seed, z_u32, z_u32, elem_idx0)
            q16_0 = ao.cvt_rs_e2m1x4(f0, f1, f2, f3, r0, use_hw=True)
            r1 = ao.lowbias32(eff_seed, z_u32, z_u32, elem_idx0 + cutlass.Uint32(4))
            q16_1 = ao.cvt_rs_e2m1x4(f4, f5, f6, f7, r1, use_hw=True)
            q_u32 = pack_u16x2(q16_0, q16_1)
            return q_u32, sf_code

        z_u32 = cutlass.Uint32(0)
        q_u32 = sw_e2m1_sr_nibble(f0, ao.lowbias32(eff_seed, z_u32, z_u32, elem_idx0))
        q_u32 = q_u32 | (
            sw_e2m1_sr_nibble(f1, ao.lowbias32(eff_seed, z_u32, z_u32, elem_idx0 + cutlass.Uint32(1)))
            << cutlass.Uint32(4)
        )
        q_u32 = q_u32 | (
            sw_e2m1_sr_nibble(f2, ao.lowbias32(eff_seed, z_u32, z_u32, elem_idx0 + cutlass.Uint32(2)))
            << cutlass.Uint32(8)
        )
        q_u32 = q_u32 | (
            sw_e2m1_sr_nibble(f3, ao.lowbias32(eff_seed, z_u32, z_u32, elem_idx0 + cutlass.Uint32(3)))
            << cutlass.Uint32(12)
        )
        q_u32 = q_u32 | (
            sw_e2m1_sr_nibble(f4, ao.lowbias32(eff_seed, z_u32, z_u32, elem_idx0 + cutlass.Uint32(4)))
            << cutlass.Uint32(16)
        )
        q_u32 = q_u32 | (
            sw_e2m1_sr_nibble(f5, ao.lowbias32(eff_seed, z_u32, z_u32, elem_idx0 + cutlass.Uint32(5)))
            << cutlass.Uint32(20)
        )
        q_u32 = q_u32 | (
            sw_e2m1_sr_nibble(f6, ao.lowbias32(eff_seed, z_u32, z_u32, elem_idx0 + cutlass.Uint32(6)))
            << cutlass.Uint32(24)
        )
        q_u32 = q_u32 | (
            sw_e2m1_sr_nibble(f7, ao.lowbias32(eff_seed, z_u32, z_u32, elem_idx0 + cutlass.Uint32(7)))
            << cutlass.Uint32(28)
        )
        return q_u32, sf_code

    def sm_ld_strip8_f32(dt: str, smem_rd, row_stride: int):
        """Read 8 vertical elements from XOR-swizzled SMEM strip (all 8 LDS issued before cvt)."""
        if dt == "float32":
            out = [
                sm_ld_f32(smem_rd if i == 0 else (smem_rd + cutlass.Uint32(i * row_stride)))
                for i in range(8)
            ]
            return out[0], out[1], out[2], out[3], out[4], out[5], out[6], out[7]
        hs = [
            sm_ld_u16(smem_rd if i == 0 else (smem_rd + cutlass.Uint32(i * row_stride)))
            for i in range(8)
        ]
        cvt = cvt_f32_bf16 if dt == "bfloat16" else cvt_f32_f16
        return (
            cvt(hs[0]),
            cvt(hs[1]),
            cvt(hs[2]),
            cvt(hs[3]),
            cvt(hs[4]),
            cvt(hs[5]),
            cvt(hs[6]),
            cvt(hs[7]),
        )

    class _NS:
        pass

    ns = _NS()
    ns.cuda_driver = cuda_driver
    ns.cutlass = cutlass
    ns.cute = cute
    ns.arch = arch
    ns.ao = ao
    ns.ld_g_f32 = ld_g_f32
    ns.st_g_f32 = st_g_f32
    ns.ld_g_u32 = ld_g_u32
    ns.st_g_u32 = st_g_u32
    ns.st_g_u32_pred = st_g_u32_pred
    ns.ld_g_u16 = ld_g_u16
    ns.st_g_v2_u32 = st_g_v2_u32
    ns.st_g_v2_u32_pred = st_g_v2_u32_pred
    ns.st_g_cs_v2_u32_pred = st_g_cs_v2_u32_pred
    ns.st_g_v2_f32 = st_g_v2_f32
    ns.ld_g_v4_b32 = ld_g_v4_b32
    ns.ld_g_v4_b32_pred = ld_g_v4_b32_pred
    ns.st_g_v4_u32 = st_g_v4_u32
    ns.ld_g_v4_f32 = ld_g_v4_f32
    ns.ld_g_v4_f32_pred = ld_g_v4_f32_pred
    ns.ld_g_nc_v8_amax_bf16x2 = ld_g_nc_v8_amax_bf16x2
    ns.ld_g_nc_v8_amax_f16x2 = ld_g_nc_v8_amax_f16x2
    ns.ld_g_nc_v8_amax_f32 = ld_g_nc_v8_amax_f32
    ns.ld_g_nc_v8x2_amax_bf16x2 = ld_g_nc_v8x2_amax_bf16x2
    ns.ld_g_nc_v8x2_amax_f16x2 = ld_g_nc_v8x2_amax_f16x2
    ns.ld_g_nc_v8x2_amax_f32 = ld_g_nc_v8x2_amax_f32
    ns.sm_ld_f32 = sm_ld_f32
    ns.sm_st_f32 = sm_st_f32
    ns.sm_ld_u32 = sm_ld_u32
    ns.sm_st_u32 = sm_st_u32
    ns.sm_ld_u8_u32 = sm_ld_u8_u32
    ns.sm_st_u8_u32 = sm_st_u8_u32
    ns.sm_ld_v2_u32 = sm_ld_v2_u32
    ns.sm_st_v4_b32 = sm_st_v4_b32
    ns.sm_ld_v4_u32 = sm_ld_v4_u32
    ns.sm_st_v4_f32 = sm_st_v4_f32
    ns.abs_f32 = abs_f32
    ns.add_rn_f32 = add_rn_f32
    ns.sub_rn_f32 = sub_rn_f32
    ns.mul_rn_f32 = mul_rn_f32
    ns.div_rn_f32 = div_rn_f32
    ns.add_rn_f32x2 = add_rn_f32x2
    ns.mul_rn_f32x2 = mul_rn_f32x2
    ns.unpack_bf16x2 = unpack_bf16x2
    ns.unpack_f16x2 = unpack_f16x2
    ns.unpack_f16_lo_u32 = unpack_f16_lo_u32
    ns.cvt_f32_bf16 = cvt_f32_bf16
    ns.cvt_f32_f16 = cvt_f32_f16
    ns.shfl_down_u32 = shfl_down_u32
    ns.sbuf_from_amax = sbuf_from_amax
    ns.ld_elem_f32 = ld_elem_f32
    ns.ld_vec8_f32_pred = ld_vec8_f32_pred
    ns.mul8_f32_scalar = mul8_f32_scalar
    ns.h16_rht_vec8_pair = h16_rht_vec8_pair
    ns.local_amax8 = local_amax8
    ns.cta_max_reduce_128 = cta_max_reduce_128
    ns.cta_max_reduce_256 = cta_max_reduce_256
    ns.cta_dual_max_reduce_256 = cta_dual_max_reduce_256
    ns.nvfp4_sf_half_tile_ptr = nvfp4_sf_half_tile_ptr
    ns.nvfp4_sf_row_tile_ptr = nvfp4_sf_row_tile_ptr
    ns.quant_pack_vec8_nvfp4 = quant_pack_vec8_nvfp4
    ns.sm_ld_strip8_f32 = sm_ld_strip8_f32
    ns.keep_u64 = keep_u64
    ns.keep_u32 = keep_u32
    _OPS_CACHE = ns
    return ns


# =============================================================================
# Family 1: Two-Stage Deterministic Per-Tensor Amax (none / row / col + finalize)
# =============================================================================


def make_nvfp4_amax_part(
    in_dtype: str = "bfloat16",
    rht_mode: str = "none",
    use_f32x2: bool = True,
    pdl: bool = True,
    use_l2: bool = False,
    write_sbuf_if_single_cta: bool = False,
):
    """CuTe DSL factory for Stage-1 deterministic per-tensor amax reduction (``none``/``row``/``col``).

    Defaults to ``write_sbuf_if_single_cta=False`` for backwards-compatible 2-stage ABI
    (always writing partial ``f32`` amax to ``p_part[cta]``). When ``write_sbuf_if_single_cta=True``
    and launched with ``grid_x == 1``, CTA 0 converts the reduced amax via ``sbuf_from_amax`` and
    writes ``[s_tensor, inv_s_tensor]`` directly to ``p_part`` (expected to point to the
    8B-aligned 2-float32 ``s_buf``), eliminating the Stage-2 ``nvfp4_amax_finalize`` launch with
    0-bit exact parity and zero extra AOT kernels.
    """
    dt = str(in_dtype).strip().lower()
    mode = str(rht_mode).strip().lower()
    if dt not in _NVFP4_IN_DTYPES:
        raise ValueError(f"nvfp4_amax_part expects in_dtype in {_NVFP4_IN_DTYPES}, got {in_dtype!r}")
    if mode not in _NVFP4_RHT_MODES:
        raise ValueError(f"nvfp4_amax_part expects rht_mode in {_NVFP4_RHT_MODES}, got {rht_mode!r}")

    op = _ops()
    cuda_driver = op.cuda_driver
    cutlass = op.cutlass
    cute = op.cute
    arch = op.arch
    ao = op.ao
    use_pdl = bool(pdl)
    l2 = bool(use_l2)
    f32x2 = bool(use_f32x2)
    single_cta_sbuf = bool(write_sbuf_if_single_cta)
    esh = _elem_shift(dt)

    if mode == "none":
        v8_shift = 3 if dt == "float32" else 4

        @cute.kernel
        def _nvfp4_amax_part_none(
            p_in: cutlass.Uint64,
            p_part: cutlass.Uint64,
            numel: cutlass.Uint64,
        ):
            tidx, _, _ = arch.thread_idx()
            bidx, _, _ = arch.block_idx()
            gdim, _, _ = arch.grid_dim()
            tid = cutlass.Uint32(tidx)
            cta = cutlass.Uint32(bidx)
            grid = cutlass.Uint32(gdim)

            sm_ptr = arch.alloc_smem(cutlass.Float32, 8, alignment=16)
            sm_base = cutlass.Uint32(sm_ptr.toint())
            acc = cutlass.Float32(0.0)
            is_v8 = (p_in & cutlass.Uint64(31)) == cutlass.Uint64(0)
            stride_u = grid << cutlass.Uint32(8)
            stride = cutlass.Uint64(stride_u)
            g_tid_u = (cta << cutlass.Uint32(8)) + tid
            g_tid = cutlass.Uint64(g_tid_u)

            if cutlass.const_expr(use_pdl):
                ao.griddepcontrol_wait()

            use_fast_v8 = is_v8 & (numel < cutlass.Uint64(0x3FFF00000))
            if use_fast_v8:
                nvec_u = cutlass.Uint32(numel >> cutlass.Uint64(v8_shift))
                v_end2 = (nvec_u - stride_u) if (nvec_u > stride_u) else cutlass.Uint32(0)
                stride2_u = stride_u << cutlass.Uint32(1)
                step1_b = cutlass.Uint64(stride_u) << cutlass.Uint64(5)
                step2_b = step1_b << cutlass.Uint64(1)
                v_idx = g_tid_u
                v_ptr = p_in + (cutlass.Uint64(v_idx) << cutlass.Uint64(5))
                if cutlass.const_expr(dt == "float32"):
                    while v_idx < v_end2:
                        acc = op.ld_g_nc_v8x2_amax_f32(v_ptr, v_ptr + step1_b, acc, l2_256b=l2)
                        v_idx = v_idx + stride2_u
                        v_ptr = v_ptr + step2_b
                    if v_idx < nvec_u:
                        acc = op.ld_g_nc_v8_amax_f32(v_ptr, acc, l2_256b=l2)
                elif cutlass.const_expr(dt == "bfloat16"):
                    acc_pk = cutlass.Uint32(0)
                    while v_idx < v_end2:
                        acc_pk = op.ld_g_nc_v8x2_amax_bf16x2(v_ptr, v_ptr + step1_b, acc_pk, l2_256b=l2)
                        v_idx = v_idx + stride2_u
                        v_ptr = v_ptr + step2_b
                    if v_idx < nvec_u:
                        acc_pk = op.ld_g_nc_v8_amax_bf16x2(v_ptr, acc_pk, l2_256b=l2)
                    a0, a1 = op.unpack_bf16x2(acc_pk)
                    acc = ao.max_nan_f32(a0, a1)
                else:
                    acc_pk = cutlass.Uint32(0)
                    while v_idx < v_end2:
                        acc_pk = op.ld_g_nc_v8x2_amax_f16x2(v_ptr, v_ptr + step1_b, acc_pk, l2_256b=l2)
                        v_idx = v_idx + stride2_u
                        v_ptr = v_ptr + step2_b
                    if v_idx < nvec_u:
                        acc_pk = op.ld_g_nc_v8_amax_f16x2(v_ptr, acc_pk, l2_256b=l2)
                    a0, a1 = op.unpack_f16x2(acc_pk)
                    acc = ao.max_nan_f32(a0, a1)
                tail_idx = (cutlass.Uint64(nvec_u) << cutlass.Uint64(v8_shift)) + g_tid
                if tail_idx < numel:
                    ft = op.ld_elem_f32(dt, p_in + (tail_idx << cutlass.Uint64(esh)))
                    acc = ao.max_nan_f32(acc, op.abs_f32(ft))
            else:
                idx = g_tid
                while idx < numel:
                    fs = op.ld_elem_f32(dt, p_in + (idx << cutlass.Uint64(esh)))
                    acc = ao.max_nan_f32(acc, op.abs_f32(fs))
                    idx = idx + stride

            cta_max = op.cta_max_reduce_256(acc, tid, sm_base)
            if tid == cutlass.Uint32(0):
                if cutlass.const_expr(single_cta_sbuf):
                    if grid == cutlass.Uint32(1):
                        s_out, inv_out = op.sbuf_from_amax(cta_max)
                        op.st_g_v2_f32(p_part, s_out, inv_out)
                    else:
                        op.st_g_f32(p_part + (cutlass.Uint64(cta) << cutlass.Uint64(2)), cta_max)
                else:
                    op.st_g_f32(p_part + (cutlass.Uint64(cta) << cutlass.Uint64(2)), cta_max)

            if cutlass.const_expr(use_pdl):
                ao.griddepcontrol_launch_dependents()

        @cute.jit
        def _launch_none(
            p_in: cutlass.Uint64,
            p_part: cutlass.Uint64,
            numel: cutlass.Uint64,
            gx: cutlass.Int32,
            stream: cuda_driver.CUstream,
        ):
            _nvfp4_amax_part_none(p_in, p_part, numel).launch(
                grid=(gx, 1, 1),
                block=(256, 1, 1),
                stream=stream,
                use_pdl=use_pdl,
            )

        fake_args = (
            cutlass.Uint64(0),
            cutlass.Uint64(0),
            cutlass.Uint64(2048),
            cutlass.Int32(1),
            cuda_driver.CUstream(0),
        )
        return _launch_none, fake_args

    if mode == "row":

        @cute.kernel
        def _nvfp4_amax_part_row(
            p_in: cutlass.Uint64,
            p_part: cutlass.Uint64,
            total_blks: cutlass.Uint32,
            sign_mask: cutlass.Uint32,
        ):
            tidx, _, _ = arch.thread_idx()
            bidx, _, _ = arch.block_idx()
            gdim, _, _ = arch.grid_dim()
            tid = cutlass.Uint32(tidx)
            cta = cutlass.Uint32(bidx)
            grid = cutlass.Uint32(gdim)
            blk_loc = tid >> cutlass.Uint32(1)
            is_hi = (tid & cutlass.Uint32(1)) != cutlass.Uint32(0)

            sm_ptr = arch.alloc_smem(cutlass.Float32, 8, alignment=16)
            sm_base = cutlass.Uint32(sm_ptr.toint())
            acc = cutlass.Float32(0.0)
            cta_blk0 = cutlass.Int32(cta << cutlass.Uint32(7))
            cta_step = cutlass.Int32(grid << cutlass.Uint32(7))

            if cutlass.const_expr(use_pdl):
                ao.griddepcontrol_wait()

            for cta_blk_i in cutlass.range(cta_blk0, cutlass.Int32(total_blks), cta_step, unroll=1):
                blk_id = cutlass.Uint32(cta_blk_i) + blk_loc
                valid = blk_id < total_blks
                off = cutlass.Uint64(blk_id) * cutlass.Uint64(16)
                if is_hi:
                    off = off + cutlass.Uint64(8)
                addr = p_in + (off << cutlass.Uint64(esh))
                f0, f1, f2, f3, f4, f5, f6, f7 = op.ld_vec8_f32_pred(dt, addr, valid)
                f0, f1, f2, f3, f4, f5, f6, f7 = op.h16_rht_vec8_pair(
                    f0, f1, f2, f3, f4, f5, f6, f7, is_hi, sign_mask, f32x2
                )
                lmax = op.local_amax8(f0, f1, f2, f3, f4, f5, f6, f7)
                lmax = lmax if valid else cutlass.Float32(0.0)
                acc = ao.max_nan_f32(acc, lmax)

            cta_max = op.cta_max_reduce_256(acc, tid, sm_base)
            if tid == cutlass.Uint32(0):
                if cutlass.const_expr(single_cta_sbuf):
                    if grid == cutlass.Uint32(1):
                        s_out, inv_out = op.sbuf_from_amax(cta_max)
                        op.st_g_v2_f32(p_part, s_out, inv_out)
                    else:
                        op.st_g_f32(p_part + (cutlass.Uint64(cta) << cutlass.Uint64(2)), cta_max)
                else:
                    op.st_g_f32(p_part + (cutlass.Uint64(cta) << cutlass.Uint64(2)), cta_max)

            if cutlass.const_expr(use_pdl):
                ao.griddepcontrol_launch_dependents()

        @cute.jit
        def _launch_row(
            p_in: cutlass.Uint64,
            p_part: cutlass.Uint64,
            total_blks: cutlass.Uint32,
            sign_mask: cutlass.Uint32,
            gx: cutlass.Int32,
            stream: cuda_driver.CUstream,
        ):
            _nvfp4_amax_part_row(p_in, p_part, total_blks, sign_mask).launch(
                grid=(gx, 1, 1),
                block=(256, 1, 1),
                stream=stream,
                use_pdl=use_pdl,
            )

        fake_args = (
            cutlass.Uint64(0),
            cutlass.Uint64(0),
            cutlass.Uint32(128),
            cutlass.Uint32(0x5A3C),
            cutlass.Int32(1),
            cuda_driver.CUstream(0),
        )
        return _launch_row, fake_args

    # mode == "col": Software-pipelined 128-bit LDG.128 16x128 strip engine with XOR-swizzled SMEM
    smem_words = 2048 if dt == "float32" else 1024
    row_stride_smem = 512 if dt == "float32" else 256

    @cute.kernel
    def _nvfp4_amax_part_col(
        p_in: cutlass.Uint64,
        p_part: cutlass.Uint64,
        M: cutlass.Uint32,
        K: cutlass.Uint32,
        sign_mask: cutlass.Uint32,
    ):
        tidx, _, _ = arch.thread_idx()
        bidx, _, _ = arch.block_idx()
        gdim, _, _ = arch.grid_dim()
        tid = cutlass.Uint32(tidx)
        cta = cutlass.Uint32(bidx)
        grid = cutlass.Uint32(gdim)

        r_ld = tid >> cutlass.Uint32(4)
        c8_ld = tid & cutlass.Uint32(15)
        c_col = tid >> cutlass.Uint32(1)
        half_b = tid & cutlass.Uint32(1)
        is_hi = half_b != cutlass.Uint32(0)

        strip_ptr = arch.alloc_smem(cutlass.Uint32, smem_words, alignment=16)
        sbase = cutlass.Uint32(strip_ptr.toint())
        smax_ptr = arch.alloc_smem(cutlass.Float32, 8, alignment=16)
        smax_base = cutlass.Uint32(smax_ptr.toint())

        sw_ld = (r_ld >> cutlass.Uint32(3)) << cutlass.Uint32(2)
        if cutlass.const_expr(dt == "float32"):
            c4_0 = c8_ld << cutlass.Uint32(1)
            smem_st = sbase + ((r_ld << cutlass.Uint32(9)) | ((c4_0 ^ sw_ld) << cutlass.Uint32(4)))
            smem_st2 = sbase + (
                (r_ld << cutlass.Uint32(9)) | (((c4_0 + cutlass.Uint32(1)) ^ sw_ld) << cutlass.Uint32(4))
            )
            smem_rd = sbase + (
                (half_b << cutlass.Uint32(12))
                | (((c_col >> cutlass.Uint32(2)) ^ (half_b << cutlass.Uint32(2))) << cutlass.Uint32(4))
                | ((c_col & cutlass.Uint32(3)) << cutlass.Uint32(2))
            )
        else:
            smem_st = sbase + ((r_ld << cutlass.Uint32(8)) | ((c8_ld ^ sw_ld) << cutlass.Uint32(4)))
            smem_st2 = cutlass.Uint32(0)
            smem_rd = sbase + (
                (half_b << cutlass.Uint32(11))
                | (((c_col >> cutlass.Uint32(3)) ^ (half_b << cutlass.Uint32(2))) << cutlass.Uint32(4))
                | ((c_col & cutlass.Uint32(7)) << cutlass.Uint32(1))
            )

        n_mblks = M >> cutlass.Uint32(4)
        n_kstrips = (K + cutlass.Uint32(127)) >> cutlass.Uint32(7)
        # One-time startup div/rem -> ZERO integer division inside the strip loop
        m_blk = cta // n_kstrips
        k_strip = cta % n_kstrips
        m_step = grid // n_kstrips
        k_step = grid % n_kstrips
        acc = cutlass.Float32(0.0)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_wait()

        if m_blk < n_mblks:
            col_rd = (k_strip << cutlass.Uint32(7)) + c_col
            p_col = col_rd < K
            row0 = (m_blk << cutlass.Uint32(4)) + r_ld
            col_ld0 = (k_strip << cutlass.Uint32(7)) + (c8_ld << cutlass.Uint32(3))
            p_in0 = col_ld0 < K
            addr0 = p_in + ((cutlass.Uint64(row0) * cutlass.Uint64(K) + cutlass.Uint64(col_ld0)) << cutlass.Uint64(esh))

            if cutlass.const_expr(dt == "float32"):
                n0 = cutlass.Float32(0.0)
                n1 = cutlass.Float32(0.0)
                n2 = cutlass.Float32(0.0)
                n3 = cutlass.Float32(0.0)
                n4 = cutlass.Float32(0.0)
                n5 = cutlass.Float32(0.0)
                n6 = cutlass.Float32(0.0)
                n7 = cutlass.Float32(0.0)
                if p_in0:
                    n0, n1, n2, n3 = op.ld_g_v4_f32(addr0)
                    n4, n5, n6, n7 = op.ld_g_v4_f32(addr0 + cutlass.Uint64(16))
                keep = cutlass.Boolean(True)
                while keep:
                    op.sm_st_v4_f32(smem_st, n0, n1, n2, n3)
                    op.sm_st_v4_f32(smem_st2, n4, n5, n6, n7)
                    k_strip = k_strip + k_step
                    m_blk = m_blk + m_step
                    if k_strip >= n_kstrips:
                        k_strip = k_strip - n_kstrips
                        m_blk = m_blk + cutlass.Uint32(1)
                    more = m_blk < n_mblks
                    row_n = (m_blk << cutlass.Uint32(4)) + r_ld
                    col_ldn = (k_strip << cutlass.Uint32(7)) + (c8_ld << cutlass.Uint32(3))
                    p_inn = more & (col_ldn < K)
                    addr_n = p_in + (
                        (cutlass.Uint64(row_n) * cutlass.Uint64(K) + cutlass.Uint64(col_ldn)) << cutlass.Uint64(2)
                    )
                    n0 = cutlass.Float32(0.0)
                    n1 = cutlass.Float32(0.0)
                    n2 = cutlass.Float32(0.0)
                    n3 = cutlass.Float32(0.0)
                    n4 = cutlass.Float32(0.0)
                    n5 = cutlass.Float32(0.0)
                    n6 = cutlass.Float32(0.0)
                    n7 = cutlass.Float32(0.0)
                    if p_inn:
                        n0, n1, n2, n3 = op.ld_g_v4_f32(addr_n)
                        n4, n5, n6, n7 = op.ld_g_v4_f32(addr_n + cutlass.Uint64(16))
                    arch.sync_threads()
                    f0, f1, f2, f3, f4, f5, f6, f7 = op.sm_ld_strip8_f32(dt, smem_rd, row_stride_smem)
                    arch.sync_threads()
                    f0, f1, f2, f3, f4, f5, f6, f7 = op.h16_rht_vec8_pair(
                        f0, f1, f2, f3, f4, f5, f6, f7, is_hi, sign_mask, f32x2
                    )
                    lmax = op.local_amax8(f0, f1, f2, f3, f4, f5, f6, f7)
                    lmax = lmax if p_col else cutlass.Float32(0.0)
                    acc = ao.max_nan_f32(acc, lmax)
                    p_col = ((k_strip << cutlass.Uint32(7)) + c_col) < K
                    keep = more
            else:
                u0 = cutlass.Uint32(0)
                u1 = cutlass.Uint32(0)
                u2 = cutlass.Uint32(0)
                u3 = cutlass.Uint32(0)
                if p_in0:
                    u0, u1, u2, u3 = op.ld_g_v4_b32(addr0)
                keep = cutlass.Boolean(True)
                while keep:
                    op.sm_st_v4_b32(smem_st, u0, u1, u2, u3)
                    k_strip = k_strip + k_step
                    m_blk = m_blk + m_step
                    if k_strip >= n_kstrips:
                        k_strip = k_strip - n_kstrips
                        m_blk = m_blk + cutlass.Uint32(1)
                    more = m_blk < n_mblks
                    row_n = (m_blk << cutlass.Uint32(4)) + r_ld
                    col_ldn = (k_strip << cutlass.Uint32(7)) + (c8_ld << cutlass.Uint32(3))
                    p_inn = more & (col_ldn < K)
                    addr_n = p_in + (
                        (cutlass.Uint64(row_n) * cutlass.Uint64(K) + cutlass.Uint64(col_ldn)) << cutlass.Uint64(1)
                    )
                    u0 = cutlass.Uint32(0)
                    u1 = cutlass.Uint32(0)
                    u2 = cutlass.Uint32(0)
                    u3 = cutlass.Uint32(0)
                    if p_inn:
                        u0, u1, u2, u3 = op.ld_g_v4_b32(addr_n)
                    arch.sync_threads()
                    f0, f1, f2, f3, f4, f5, f6, f7 = op.sm_ld_strip8_f32(dt, smem_rd, row_stride_smem)
                    arch.sync_threads()
                    f0, f1, f2, f3, f4, f5, f6, f7 = op.h16_rht_vec8_pair(
                        f0, f1, f2, f3, f4, f5, f6, f7, is_hi, sign_mask, f32x2
                    )
                    lmax = op.local_amax8(f0, f1, f2, f3, f4, f5, f6, f7)
                    lmax = lmax if p_col else cutlass.Float32(0.0)
                    acc = ao.max_nan_f32(acc, lmax)
                    p_col = ((k_strip << cutlass.Uint32(7)) + c_col) < K
                    keep = more

        cta_max = op.cta_max_reduce_256(acc, tid, smax_base)
        if tid == cutlass.Uint32(0):
            if cutlass.const_expr(single_cta_sbuf):
                if grid == cutlass.Uint32(1):
                    s_out, inv_out = op.sbuf_from_amax(cta_max)
                    op.st_g_v2_f32(p_part, s_out, inv_out)
                else:
                    op.st_g_f32(p_part + (cutlass.Uint64(cta) << cutlass.Uint64(2)), cta_max)
            else:
                op.st_g_f32(p_part + (cutlass.Uint64(cta) << cutlass.Uint64(2)), cta_max)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch_col(
        p_in: cutlass.Uint64,
        p_part: cutlass.Uint64,
        M: cutlass.Uint32,
        K: cutlass.Uint32,
        sign_mask: cutlass.Uint32,
        gx: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        _nvfp4_amax_part_col(p_in, p_part, M, K, sign_mask).launch(
            grid=(gx, 1, 1),
            block=(256, 1, 1),
            stream=stream,
            use_pdl=use_pdl,
        )

    fake_args = (
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint32(64),
        cutlass.Uint32(128),
        cutlass.Uint32(0x5A3C),
        cutlass.Int32(1),
        cuda_driver.CUstream(0),
    )
    return _launch_col, fake_args


def make_nvfp4_amax_finalize(pdl: bool = True):
    """CuTe DSL factory for Stage-2 1-CTA deterministic amax finalizer writing ``s_buf[2]``."""
    op = _ops()
    cuda_driver = op.cuda_driver
    cutlass = op.cutlass
    cute = op.cute
    arch = op.arch
    ao = op.ao
    use_pdl = bool(pdl)

    @cute.kernel
    def _nvfp4_amax_finalize(
        p_part: cutlass.Uint64,
        p_sbuf: cutlass.Uint64,
        n_parts: cutlass.Uint32,
    ):
        tidx, _, _ = arch.thread_idx()
        tid = cutlass.Uint32(tidx)
        sm_ptr = arch.alloc_smem(cutlass.Float32, 8, alignment=16)
        sm_base = cutlass.Uint32(sm_ptr.toint())
        acc = cutlass.Float32(0.0)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_wait()

        for idx_i in cutlass.range(cutlass.Int64(tid), cutlass.Int64(n_parts), cutlass.Int64(256), unroll=1):
            v = op.ld_g_f32(p_part + (cutlass.Uint64(idx_i) << cutlass.Uint64(2)))
            acc = ao.max_nan_f32(acc, v)

        amax = op.cta_max_reduce_256(acc, tid, sm_base)
        if tid == cutlass.Uint32(0):
            s_out, inv_out = op.sbuf_from_amax(amax)
            op.st_g_v2_f32(p_sbuf, s_out, inv_out)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        p_part: cutlass.Uint64,
        p_sbuf: cutlass.Uint64,
        n_parts: cutlass.Uint32,
        stream: cuda_driver.CUstream,
    ):
        _nvfp4_amax_finalize(p_part, p_sbuf, n_parts).launch(
            grid=(1, 1, 1),
            block=(256, 1, 1),
            stream=stream,
            use_pdl=use_pdl,
        )

    fake_args = (
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint32(1),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args


def make_nvfp4_amax_dual_part(
    in_dtype: str = "bfloat16",
    with_colsum: bool = False,
    use_f32x2: bool = True,
    pdl: bool = True,
):
    """CuTe DSL factory for division-free single-read dual amax (raw + col-H16-RHT) + optional zero-atomic colsum."""
    dt = str(in_dtype).strip().lower()
    if dt not in _NVFP4_IN_DTYPES:
        raise ValueError(f"nvfp4_amax_dual_part expects in_dtype in {_NVFP4_IN_DTYPES}, got {in_dtype!r}")
    cs = bool(with_colsum)
    use_pdl = bool(pdl)
    f32x2 = bool(use_f32x2)
    esh = _elem_shift(dt)
    smem_words = 2048 if dt == "float32" else 1024
    row_stride_smem = 512 if dt == "float32" else 256

    op = _ops()
    cuda_driver = op.cuda_driver
    cutlass = op.cutlass
    cute = op.cute
    arch = op.arch
    ao = op.ao

    @cute.jit
    def _dual_body(
        p_in: cutlass.Uint64,
        p_part_none: cutlass.Uint64,
        p_part_col: cutlass.Uint64,
        p_cs_part: cutlass.Uint64,
        M: cutlass.Uint32,
        K: cutlass.Uint32,
        sign_mask: cutlass.Uint32,
    ):
        tidx, _, _ = arch.thread_idx()
        bm_i, bk_i, _ = arch.block_idx()
        gxm_i, gyk_i, _ = arch.grid_dim()
        tid = cutlass.Uint32(tidx)
        bm = cutlass.Uint32(bm_i)
        bk = cutlass.Uint32(bk_i)
        gxm = cutlass.Uint32(gxm_i)
        gyk = cutlass.Uint32(gyk_i)

        r_ld = tid >> cutlass.Uint32(4)
        c8_ld = tid & cutlass.Uint32(15)
        c_col = tid >> cutlass.Uint32(1)
        half_b = tid & cutlass.Uint32(1)
        is_hi = half_b != cutlass.Uint32(0)

        strip_ptr = arch.alloc_smem(cutlass.Uint32, smem_words, alignment=16)
        sbase = cutlass.Uint32(strip_ptr.toint())
        smax_ptr = arch.alloc_smem(cutlass.Float32, 16, alignment=16)
        smax_base = cutlass.Uint32(smax_ptr.toint())

        sw_ld = (r_ld >> cutlass.Uint32(3)) << cutlass.Uint32(2)
        if cutlass.const_expr(dt == "float32"):
            c4_0 = c8_ld << cutlass.Uint32(1)
            smem_st = sbase + ((r_ld << cutlass.Uint32(9)) | ((c4_0 ^ sw_ld) << cutlass.Uint32(4)))
            smem_st2 = sbase + (
                (r_ld << cutlass.Uint32(9)) | (((c4_0 + cutlass.Uint32(1)) ^ sw_ld) << cutlass.Uint32(4))
            )
            smem_rd = sbase + (
                (half_b << cutlass.Uint32(12))
                | (((c_col >> cutlass.Uint32(2)) ^ (half_b << cutlass.Uint32(2))) << cutlass.Uint32(4))
                | ((c_col & cutlass.Uint32(3)) << cutlass.Uint32(2))
            )
        else:
            smem_st = sbase + ((r_ld << cutlass.Uint32(8)) | ((c8_ld ^ sw_ld) << cutlass.Uint32(4)))
            smem_st2 = cutlass.Uint32(0)
            smem_rd = sbase + (
                (half_b << cutlass.Uint32(11))
                | (((c_col >> cutlass.Uint32(3)) ^ (half_b << cutlass.Uint32(2))) << cutlass.Uint32(4))
                | ((c_col & cutlass.Uint32(7)) << cutlass.Uint32(1))
            )

        n_mblks = M >> cutlass.Uint32(4)
        col_ld = (bk << cutlass.Uint32(7)) + (c8_ld << cutlass.Uint32(3))
        p_col_ld = col_ld < K
        col_rd = (bk << cutlass.Uint32(7)) + c_col
        p_col = col_rd < K

        row0 = (bm << cutlass.Uint32(4)) + r_ld
        rd_addr = p_in + ((cutlass.Uint64(row0) * cutlass.Uint64(K) + cutlass.Uint64(col_ld)) << cutlass.Uint64(esh))
        rd_row_step = (cutlass.Uint64(gxm) * cutlass.Uint64(K)) << cutlass.Uint64(4 + esh)

        acc_none = cutlass.Float32(0.0)
        acc_col = cutlass.Float32(0.0)
        cs_acc = cutlass.Float32(0.0)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_wait()

        if bm < n_mblks:
            if cutlass.const_expr(dt == "float32"):
                n0 = cutlass.Float32(0.0)
                n1 = cutlass.Float32(0.0)
                n2 = cutlass.Float32(0.0)
                n3 = cutlass.Float32(0.0)
                n4 = cutlass.Float32(0.0)
                n5 = cutlass.Float32(0.0)
                n6 = cutlass.Float32(0.0)
                n7 = cutlass.Float32(0.0)
                if p_col_ld:
                    n0, n1, n2, n3 = op.ld_g_v4_f32(rd_addr)
                    n4, n5, n6, n7 = op.ld_g_v4_f32(rd_addr + cutlass.Uint64(16))
                for m_cur in cutlass.range(cutlass.Int32(bm), cutlass.Int32(n_mblks), cutlass.Int32(gxm), unroll=1):
                    op.sm_st_v4_f32(smem_st, n0, n1, n2, n3)
                    op.sm_st_v4_f32(smem_st2, n4, n5, n6, n7)
                    m_next = cutlass.Uint32(m_cur) + gxm
                    rd_addr = rd_addr + rd_row_step
                    p_in_n = p_col_ld & (m_next < n_mblks)
                    n0 = cutlass.Float32(0.0)
                    n1 = cutlass.Float32(0.0)
                    n2 = cutlass.Float32(0.0)
                    n3 = cutlass.Float32(0.0)
                    n4 = cutlass.Float32(0.0)
                    n5 = cutlass.Float32(0.0)
                    n6 = cutlass.Float32(0.0)
                    n7 = cutlass.Float32(0.0)
                    if p_in_n:
                        n0, n1, n2, n3 = op.ld_g_v4_f32(rd_addr)
                        n4, n5, n6, n7 = op.ld_g_v4_f32(rd_addr + cutlass.Uint64(16))
                    arch.sync_threads()
                    f0, f1, f2, f3, f4, f5, f6, f7 = op.sm_ld_strip8_f32(dt, smem_rd, row_stride_smem)
                    arch.sync_threads()
                    lmax_n = op.local_amax8(f0, f1, f2, f3, f4, f5, f6, f7)
                    lmax_n = lmax_n if p_col else cutlass.Float32(0.0)
                    acc_none = ao.max_nan_f32(acc_none, lmax_n)
                    if cutlass.const_expr(cs):
                        if cutlass.const_expr(f32x2):
                            s0, s1 = op.add_rn_f32x2(f0, f1, f2, f3)
                            s0, s1 = op.add_rn_f32x2(s0, s1, f4, f5)
                            s0, s1 = op.add_rn_f32x2(s0, s1, f6, f7)
                            cs_acc = op.add_rn_f32(cs_acc, op.add_rn_f32(s0, s1))
                        else:
                            t0 = op.add_rn_f32(op.add_rn_f32(f0, f1), op.add_rn_f32(f2, f3))
                            t0 = op.add_rn_f32(t0, op.add_rn_f32(f4, f5))
                            t0 = op.add_rn_f32(t0, op.add_rn_f32(f6, f7))
                            cs_acc = op.add_rn_f32(cs_acc, t0)
                    f0, f1, f2, f3, f4, f5, f6, f7 = op.h16_rht_vec8_pair(
                        f0, f1, f2, f3, f4, f5, f6, f7, is_hi, sign_mask, f32x2
                    )
                    lmax_c = op.local_amax8(f0, f1, f2, f3, f4, f5, f6, f7)
                    lmax_c = lmax_c if p_col else cutlass.Float32(0.0)
                    acc_col = ao.max_nan_f32(acc_col, lmax_c)
            else:
                u0 = cutlass.Uint32(0)
                u1 = cutlass.Uint32(0)
                u2 = cutlass.Uint32(0)
                u3 = cutlass.Uint32(0)
                if p_col_ld:
                    u0, u1, u2, u3 = op.ld_g_v4_b32(rd_addr)
                for m_cur in cutlass.range(cutlass.Int32(bm), cutlass.Int32(n_mblks), cutlass.Int32(gxm), unroll=1):
                    op.sm_st_v4_b32(smem_st, u0, u1, u2, u3)
                    m_next = cutlass.Uint32(m_cur) + gxm
                    rd_addr = rd_addr + rd_row_step
                    p_in_n = p_col_ld & (m_next < n_mblks)
                    u0 = cutlass.Uint32(0)
                    u1 = cutlass.Uint32(0)
                    u2 = cutlass.Uint32(0)
                    u3 = cutlass.Uint32(0)
                    if p_in_n:
                        u0, u1, u2, u3 = op.ld_g_v4_b32(rd_addr)
                    arch.sync_threads()
                    f0, f1, f2, f3, f4, f5, f6, f7 = op.sm_ld_strip8_f32(dt, smem_rd, row_stride_smem)
                    arch.sync_threads()
                    lmax_n = op.local_amax8(f0, f1, f2, f3, f4, f5, f6, f7)
                    lmax_n = lmax_n if p_col else cutlass.Float32(0.0)
                    acc_none = ao.max_nan_f32(acc_none, lmax_n)
                    if cutlass.const_expr(cs):
                        if cutlass.const_expr(f32x2):
                            s0, s1 = op.add_rn_f32x2(f0, f1, f2, f3)
                            s0, s1 = op.add_rn_f32x2(s0, s1, f4, f5)
                            s0, s1 = op.add_rn_f32x2(s0, s1, f6, f7)
                            cs_acc = op.add_rn_f32(cs_acc, op.add_rn_f32(s0, s1))
                        else:
                            t0 = op.add_rn_f32(op.add_rn_f32(f0, f1), op.add_rn_f32(f2, f3))
                            t0 = op.add_rn_f32(t0, op.add_rn_f32(f4, f5))
                            t0 = op.add_rn_f32(t0, op.add_rn_f32(f6, f7))
                            cs_acc = op.add_rn_f32(cs_acc, t0)
                    f0, f1, f2, f3, f4, f5, f6, f7 = op.h16_rht_vec8_pair(
                        f0, f1, f2, f3, f4, f5, f6, f7, is_hi, sign_mask, f32x2
                    )
                    lmax_c = op.local_amax8(f0, f1, f2, f3, f4, f5, f6, f7)
                    lmax_c = lmax_c if p_col else cutlass.Float32(0.0)
                    acc_col = ao.max_nan_f32(acc_col, lmax_c)

        if cutlass.const_expr(cs):
            peer_cs = ao.shfl_bfly_mask(cs_acc, cutlass.Int32(1))
            cs_tot = op.add_rn_f32(cs_acc, peer_cs)
            if (half_b == cutlass.Uint32(0)) & p_col:
                cs_off = (cutlass.Uint64(bm) * cutlass.Uint64(K) + cutlass.Uint64(col_rd)) << cutlass.Uint64(2)
                op.st_g_f32(p_cs_part + cs_off, cs_tot)

        cta_none, cta_col = op.cta_dual_max_reduce_256(acc_none, acc_col, tid, smax_base)
        if tid == cutlass.Uint32(0):
            p_off = cutlass.Uint64(bm * gyk + bk) << cutlass.Uint64(2)
            op.st_g_f32(p_part_none + p_off, cta_none)
            op.st_g_f32(p_part_col + p_off, cta_col)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_launch_dependents()

    if cs:

        @cute.kernel
        def _nvfp4_amax_dual_colsum_part(
            p_in: cutlass.Uint64,
            p_part_none: cutlass.Uint64,
            p_part_col: cutlass.Uint64,
            p_cs_part: cutlass.Uint64,
            M: cutlass.Uint32,
            K: cutlass.Uint32,
            sign_mask: cutlass.Uint32,
        ):
            _dual_body(p_in, p_part_none, p_part_col, p_cs_part, M, K, sign_mask)

        @cute.jit
        def _launch_cs(
            p_in: cutlass.Uint64,
            p_part_none: cutlass.Uint64,
            p_part_col: cutlass.Uint64,
            p_cs_part: cutlass.Uint64,
            M: cutlass.Uint32,
            K: cutlass.Uint32,
            sign_mask: cutlass.Uint32,
            gx_m: cutlass.Int32,
            gy_k: cutlass.Int32,
            stream: cuda_driver.CUstream,
        ):
            _nvfp4_amax_dual_colsum_part(p_in, p_part_none, p_part_col, p_cs_part, M, K, sign_mask).launch(
                grid=(gx_m, gy_k, 1),
                block=(256, 1, 1),
                stream=stream,
                use_pdl=use_pdl,
            )

        fake_args = (
            cutlass.Uint64(0),
            cutlass.Uint64(0),
            cutlass.Uint64(0),
            cutlass.Uint64(0),
            cutlass.Uint32(64),
            cutlass.Uint32(128),
            cutlass.Uint32(0x5A3C),
            cutlass.Int32(1),
            cutlass.Int32(1),
            cuda_driver.CUstream(0),
        )
        return _launch_cs, fake_args

    @cute.kernel
    def _nvfp4_amax_dual_part(
        p_in: cutlass.Uint64,
        p_part_none: cutlass.Uint64,
        p_part_col: cutlass.Uint64,
        M: cutlass.Uint32,
        K: cutlass.Uint32,
        sign_mask: cutlass.Uint32,
    ):
        _dual_body(p_in, p_part_none, p_part_col, cutlass.Uint64(0), M, K, sign_mask)

    @cute.jit
    def _launch_nocs(
        p_in: cutlass.Uint64,
        p_part_none: cutlass.Uint64,
        p_part_col: cutlass.Uint64,
        M: cutlass.Uint32,
        K: cutlass.Uint32,
        sign_mask: cutlass.Uint32,
        gx_m: cutlass.Int32,
        gy_k: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        _nvfp4_amax_dual_part(p_in, p_part_none, p_part_col, M, K, sign_mask).launch(
            grid=(gx_m, gy_k, 1),
            block=(256, 1, 1),
            stream=stream,
            use_pdl=use_pdl,
        )

    fake_args = (
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint32(64),
        cutlass.Uint32(128),
        cutlass.Uint32(0x5A3C),
        cutlass.Int32(1),
        cutlass.Int32(1),
        cuda_driver.CUstream(0),
    )
    return _launch_nocs, fake_args


def make_nvfp4_amax_dual_finalize(pdl: bool = True):
    """CuTe DSL factory for Stage-2 1-CTA deterministic dual finalizer writing ``sbuf_none[2]`` & ``sbuf_col[2]``."""
    op = _ops()
    cuda_driver = op.cuda_driver
    cutlass = op.cutlass
    cute = op.cute
    arch = op.arch
    ao = op.ao
    use_pdl = bool(pdl)

    @cute.kernel
    def _nvfp4_amax_dual_finalize(
        p_part_none: cutlass.Uint64,
        p_part_col: cutlass.Uint64,
        p_sbuf_none: cutlass.Uint64,
        p_sbuf_col: cutlass.Uint64,
        n_parts: cutlass.Uint32,
    ):
        tidx, _, _ = arch.thread_idx()
        tid = cutlass.Uint32(tidx)
        sm_ptr = arch.alloc_smem(cutlass.Float32, 16, alignment=16)
        sm_base = cutlass.Uint32(sm_ptr.toint())
        acc_none = cutlass.Float32(0.0)
        acc_col = cutlass.Float32(0.0)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_wait()

        for idx_i in cutlass.range(cutlass.Int64(tid), cutlass.Int64(n_parts), cutlass.Int64(256), unroll=1):
            off = cutlass.Uint64(idx_i) << cutlass.Uint64(2)
            acc_none = ao.max_nan_f32(acc_none, op.ld_g_f32(p_part_none + off))
            acc_col = ao.max_nan_f32(acc_col, op.ld_g_f32(p_part_col + off))

        amax_none, amax_col = op.cta_dual_max_reduce_256(acc_none, acc_col, tid, sm_base)
        if tid == cutlass.Uint32(0):
            s0, inv0 = op.sbuf_from_amax(amax_none)
            op.st_g_v2_f32(p_sbuf_none, s0, inv0)
            s1, inv1 = op.sbuf_from_amax(amax_col)
            op.st_g_v2_f32(p_sbuf_col, s1, inv1)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        p_part_none: cutlass.Uint64,
        p_part_col: cutlass.Uint64,
        p_sbuf_none: cutlass.Uint64,
        p_sbuf_col: cutlass.Uint64,
        n_parts: cutlass.Uint32,
        stream: cuda_driver.CUstream,
    ):
        _nvfp4_amax_dual_finalize(p_part_none, p_part_col, p_sbuf_none, p_sbuf_col, n_parts).launch(
            grid=(1, 1, 1),
            block=(256, 1, 1),
            stream=stream,
            use_pdl=use_pdl,
        )

    fake_args = (
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint32(1),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args


# =============================================================================
# Family 2: Row-Wise 1x16 NVFP4 Quantizer (128x64 CTA, 128-bit LDG, 32B/512B STG)
# =============================================================================


def make_nvfp4_quant_row_1x16(
    in_dtype: str = "bfloat16",
    use_rht: bool = False,
    use_sr: bool = False,
    hw_sr: bool = False,
    use_f32x2: bool = True,
    pdl: bool = True,
):
    """CuTe DSL factory for row-wise 1x16 NVFP4 quantizer (128x64 CTA, full-warp 512B ``v4.u32`` scale STG)."""
    dt = str(in_dtype).strip().lower()
    if dt not in _NVFP4_IN_DTYPES:
        raise ValueError(f"nvfp4_quant_row_1x16 expects in_dtype in {_NVFP4_IN_DTYPES}, got {in_dtype!r}")
    rht = bool(use_rht)
    sr = bool(use_sr)
    eff_hw_sr = bool(hw_sr) if sr else False
    use_pdl = bool(pdl)
    f32x2 = bool(use_f32x2)
    esh = _elem_shift(dt)

    op = _ops()
    cuda_driver = op.cuda_driver
    cutlass = op.cutlass
    cute = op.cute
    arch = op.arch
    ao = op.ao

    @cute.kernel
    def _nvfp4_quant_row_1x16(
        p_in: cutlass.Uint64,
        p_q: cutlass.Uint64,
        p_sf: cutlass.Uint64,
        p_sbuf: cutlass.Uint64,
        M: cutlass.Uint32,
        K: cutlass.Uint32,
        sign_mask: cutlass.Uint32,
        seed: cutlass.Uint32,
        seed_ptr: cutlass.Uint64,
    ):
        tidx, _, _ = arch.thread_idx()
        bx_i, gy_i, _ = arch.block_idx()
        tid = cutlass.Uint32(tidx)
        bx = cutlass.Uint32(bx_i)
        gtile = cutlass.Uint32(gy_i)

        row_loc = tid >> cutlass.Uint32(3)
        c8 = tid & cutlass.Uint32(7)
        grp_loc = c8 >> cutlass.Uint32(1)
        is_hi = (c8 & cutlass.Uint32(1)) != cutlass.Uint32(0)
        is_sfst = c8 == cutlass.Uint32(0)

        sm_sf_ptr = arch.alloc_smem(cutlass.Uint32, 128, alignment=16)
        sbase = cutlass.Uint32(sm_sf_ptr.toint())

        cta_row0 = bx << cutlass.Uint32(7)
        G = K >> cutlass.Uint32(4)
        half_K = K >> cutlass.Uint32(1)
        gt = (K + cutlass.Uint32(63)) >> cutlass.Uint32(6)
        grp = (gtile << cutlass.Uint32(2)) + grp_loc
        p_g_ok = grp < G
        col0 = (gtile << cutlass.Uint32(6)) + (c8 << cutlass.Uint32(3))

        if cutlass.const_expr(not rht):
            op.keep_u32(sign_mask)
        if cutlass.const_expr(not sr):
            op.keep_u32(seed)
            op.keep_u64(seed_ptr)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_wait()

        inv_s = op.ld_g_f32(p_sbuf + cutlass.Uint64(4))
        eff_seed = seed
        if cutlass.const_expr(sr):
            if seed_ptr != cutlass.Uint64(0):
                eff_seed = seed ^ op.ld_g_u32(seed_ptr)

        for pass_i_i in cutlass.range(0, 4, unroll=1):
            pass_i = cutlass.Uint32(pass_i_i)
            pass_row0 = cta_row0 + (pass_i << cutlass.Uint32(5))
            sf_st_ptr = sbase + (row_loc << cutlass.Uint32(4)) + (pass_i << cutlass.Uint32(2))
            if pass_row0 >= M:
                if is_sfst:
                    op.sm_st_u32(sf_st_ptr, cutlass.Uint32(0))
            else:
                row = pass_row0 + row_loc
                p_vg = p_g_ok & (row < M)
                addr_in = p_in + ((cutlass.Uint64(row) * cutlass.Uint64(K) + cutlass.Uint64(col0)) << cutlass.Uint64(esh))
                f0, f1, f2, f3, f4, f5, f6, f7 = op.ld_vec8_f32_pred(dt, addr_in, p_vg)
                if cutlass.const_expr(rht):
                    f0, f1, f2, f3, f4, f5, f6, f7 = op.h16_rht_vec8_pair(
                        f0, f1, f2, f3, f4, f5, f6, f7, is_hi, sign_mask, f32x2
                    )
                elem_idx0 = (row * K + col0) if cutlass.const_expr(sr) else cutlass.Uint32(0)
                q_u32, sf_code = op.quant_pack_vec8_nvfp4(
                    f0,
                    f1,
                    f2,
                    f3,
                    f4,
                    f5,
                    f6,
                    f7,
                    inv_s,
                    p_vg,
                    elem_idx0,
                    eff_seed,
                    sr,
                    eff_hw_sr,
                    f32x2,
                )
                addr_q = (
                    p_q
                    + cutlass.Uint64(row) * cutlass.Uint64(half_K)
                    + cutlass.Uint64((gtile << cutlass.Uint32(5)) + (c8 << cutlass.Uint32(2)))
                )
                op.st_g_u32_pred(addr_q, q_u32, cutlass.Uint32(p_vg))

                sf1 = op.shfl_down_u32(sf_code, 2)
                sf01 = sf_code | (sf1 << cutlass.Uint32(8))
                sf23 = op.shfl_down_u32(sf01, 4)
                sf0123 = sf01 | (sf23 << cutlass.Uint32(16))
                if is_sfst:
                    op.sm_st_u32(sf_st_ptr, sf0123)

        # Full-warp 128-bit coalesced 512 B CUTLASS 128x4 scale tile write
        arch.sync_threads()
        if tid < cutlass.Uint32(32):
            off_t = tid << cutlass.Uint32(4)
            u0, u1, u2, u3 = op.sm_ld_v4_u32(sbase + off_t)
            t0 = cutlass.Uint64(bx) * cutlass.Uint64(gt) + cutlass.Uint64(gtile)
            sf_ptr = p_sf + (t0 << cutlass.Uint64(9)) + cutlass.Uint64(off_t)
            op.st_g_v4_u32(sf_ptr, u0, u1, u2, u3)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        p_in: cutlass.Uint64,
        p_q: cutlass.Uint64,
        p_sf: cutlass.Uint64,
        p_sbuf: cutlass.Uint64,
        M: cutlass.Uint32,
        K: cutlass.Uint32,
        sign_mask: cutlass.Uint32,
        seed: cutlass.Uint32,
        seed_ptr: cutlass.Uint64,
        gx: cutlass.Int32,
        gy: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        _nvfp4_quant_row_1x16(p_in, p_q, p_sf, p_sbuf, M, K, sign_mask, seed, seed_ptr).launch(
            grid=(gx, gy, 1),
            block=(256, 1, 1),
            stream=stream,
            use_pdl=use_pdl,
        )

    fake_args = (
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint32(128),
        cutlass.Uint32(64),
        cutlass.Uint32(0x5A3C),
        cutlass.Uint32(0),
        cutlass.Uint64(0),
        cutlass.Int32(1),
        cutlass.Int32(1),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args


def make_nvfp4_quant_row_1x16_per_row(
    in_dtype: str = "bfloat16",
    use_f32x2: bool = True,
    pdl: bool = True,
    use_l2: bool = False,
):
    """CuTe DSL factory for fused single-pass per-row 1x16 NVFP4 quantizer (``block=(128,1,1)``, 1 CTA = 1 row).

    Writes quantized codes ``q[M, K//2]``, blocked ``cutlass_128x4`` / ``sm103_8x4x4`` scales ``sf``,
    and per-row scales ``sa[M]`` in a single launch with zero global workspace and padding-CTA scale
    zeroing for ``row in [M, M_pad)`` (``M_pad = ceil(M / 128) * 128``).
    """
    dt = _check_in_dtype(in_dtype, "nvfp4_quant_row_1x16_per_row")
    use_pdl = bool(pdl)
    f32x2 = bool(use_f32x2)
    l2 = bool(use_l2)
    esh_is_f32 = dt == "float32"

    op = _ops()
    cuda_driver = op.cuda_driver
    cutlass = op.cutlass
    cute = op.cute
    arch = op.arch
    ao = op.ao

    def _byte_off_u64(elem_idx):
        if cutlass.const_expr(esh_is_f32):
            return cutlass.Uint64(elem_idx) << cutlass.Uint64(2)
        return cutlass.Uint64(elem_idx) << cutlass.Uint64(1)

    @cute.kernel
    def _nvfp4_quant_row_1x16_per_row(
        p_in: cutlass.Uint64,
        p_q: cutlass.Uint64,
        p_sf: cutlass.Uint64,
        p_sa: cutlass.Uint64,
        M: cutlass.Uint32,
        K: cutlass.Uint32,
    ):
        tidx, _, _ = arch.thread_idx()
        bidx, _, _ = arch.block_idx()
        tid = cutlass.Uint32(tidx)
        row = cutlass.Uint32(bidx)

        sm_warp_ptr = arch.alloc_smem(cutlass.Float32, 4, alignment=16)
        sm_warp = cutlass.Uint32(sm_warp_ptr.toint())
        sm_inv_ptr = arch.alloc_smem(cutlass.Float32, 1, alignment=4)
        sm_inv = cutlass.Uint32(sm_inv_ptr.toint())

        G = K >> cutlass.Uint32(4)
        half_K = K >> cutlass.Uint32(1)
        gt = (K + cutlass.Uint32(63)) >> cutlass.Uint32(6)
        K_pad64 = gt << cutlass.Uint32(6)
        c8 = tid & cutlass.Uint32(7)
        is_sfst = c8 == cutlass.Uint32(0)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_wait()

        if row >= M:
            for gtile_i in cutlass.range(cutlass.Int32(tid), cutlass.Int32(gt), cutlass.Int32(128), unroll=1):
                sf_gptr = op.nvfp4_sf_row_tile_ptr(p_sf, row, cutlass.Uint32(gtile_i), gt)
                op.st_g_u32(sf_gptr, cutlass.Uint32(0))
        else:
            row_base = p_in + _byte_off_u64(cutlass.Uint64(row) * cutlass.Uint64(K))
            q_row_base = p_q + cutlass.Uint64(row) * cutlass.Uint64(half_K)
            if K <= cutlass.Uint32(1024):
                col0 = tid << cutlass.Uint32(3)
                gtile = tid >> cutlass.Uint32(3)
                grp = tid >> cutlass.Uint32(1)
                p_vg = grp < G
                f0, f1, f2, f3, f4, f5, f6, f7 = op.ld_vec8_f32_pred(
                    dt, row_base + _byte_off_u64(col0), p_vg
                )
                lmax = op.local_amax8(f0, f1, f2, f3, f4, f5, f6, f7)
                cta_max = op.cta_max_reduce_128(lmax, tid, sm_warp)
                if tid == cutlass.Uint32(0):
                    s_out, inv_out = op.sbuf_from_amax(cta_max)
                    op.st_g_f32(p_sa + (cutlass.Uint64(row) << cutlass.Uint64(2)), s_out)
                    op.sm_st_f32(sm_inv, inv_out)
                arch.sync_threads()
                inv_s = op.sm_ld_f32(sm_inv)

                q_u32, sf_code = op.quant_pack_vec8_nvfp4(
                    f0,
                    f1,
                    f2,
                    f3,
                    f4,
                    f5,
                    f6,
                    f7,
                    inv_s,
                    p_vg,
                    cutlass.Uint32(0),
                    cutlass.Uint32(0),
                    False,
                    False,
                    f32x2,
                )
                op.st_g_u32_pred(
                    q_row_base + cutlass.Uint64(col0 >> cutlass.Uint32(1)),
                    q_u32,
                    cutlass.Uint32(p_vg),
                )
                sf1 = op.shfl_down_u32(sf_code, 2)
                sf01 = sf_code | (sf1 << cutlass.Uint32(8))
                sf23 = op.shfl_down_u32(sf01, 4)
                sf0123 = sf01 | (sf23 << cutlass.Uint32(16))
                if is_sfst & (gtile < gt):
                    op.st_g_u32(op.nvfp4_sf_row_tile_ptr(p_sf, row, gtile, gt), sf0123)
            else:
                use_v8 = ((p_in & cutlass.Uint64(31)) == cutlass.Uint64(0)) & (
                    (K & cutlass.Uint32(15)) == cutlass.Uint32(0)
                )
                acc = cutlass.Float32(0.0)
                if use_v8:
                    nvec = (
                        (K >> cutlass.Uint32(3))
                        if cutlass.const_expr(esh_is_f32)
                        else (K >> cutlass.Uint32(4))
                    )
                    v_idx = tid
                    v_ptr = row_base + (cutlass.Uint64(tid) << cutlass.Uint64(5))
                    step_b = cutlass.Uint64(4096)
                    if cutlass.const_expr(dt == "float32"):
                        while v_idx < nvec:
                            acc = op.ld_g_nc_v8_amax_f32(v_ptr, acc, l2_256b=l2)
                            v_idx = v_idx + cutlass.Uint32(128)
                            v_ptr = v_ptr + step_b
                    elif cutlass.const_expr(dt == "bfloat16"):
                        acc_pk = cutlass.Uint32(0)
                        while v_idx < nvec:
                            acc_pk = op.ld_g_nc_v8_amax_bf16x2(v_ptr, acc_pk, l2_256b=l2)
                            v_idx = v_idx + cutlass.Uint32(128)
                            v_ptr = v_ptr + step_b
                        a0, a1 = op.unpack_bf16x2(acc_pk)
                        acc = ao.max_nan_f32(a0, a1)
                    else:
                        acc_pk = cutlass.Uint32(0)
                        while v_idx < nvec:
                            acc_pk = op.ld_g_nc_v8_amax_f16x2(v_ptr, acc_pk, l2_256b=l2)
                            v_idx = v_idx + cutlass.Uint32(128)
                            v_ptr = v_ptr + step_b
                        a0, a1 = op.unpack_f16x2(acc_pk)
                        acc = ao.max_nan_f32(a0, a1)
                else:
                    k0 = cutlass.Uint32(0)
                    while k0 < K_pad64:
                        col0 = k0 + (tid << cutlass.Uint32(3))
                        valid = col0 < K
                        f0, f1, f2, f3, f4, f5, f6, f7 = op.ld_vec8_f32_pred(
                            dt, row_base + _byte_off_u64(col0), valid
                        )
                        acc = ao.max_nan_f32(acc, op.local_amax8(f0, f1, f2, f3, f4, f5, f6, f7))
                        k0 = k0 + cutlass.Uint32(1024)

                cta_max = op.cta_max_reduce_128(acc, tid, sm_warp)
                if tid == cutlass.Uint32(0):
                    s_out, inv_out = op.sbuf_from_amax(cta_max)
                    op.st_g_f32(p_sa + (cutlass.Uint64(row) << cutlass.Uint64(2)), s_out)
                    op.sm_st_f32(sm_inv, inv_out)
                arch.sync_threads()
                inv_s = op.sm_ld_f32(sm_inv)

                k0 = cutlass.Uint32(0)
                while k0 < K_pad64:
                    col0 = k0 + (tid << cutlass.Uint32(3))
                    gtile = (k0 >> cutlass.Uint32(6)) + (tid >> cutlass.Uint32(3))
                    grp = col0 >> cutlass.Uint32(4)
                    p_vg = grp < G
                    f0, f1, f2, f3, f4, f5, f6, f7 = op.ld_vec8_f32_pred(
                        dt, row_base + _byte_off_u64(col0), p_vg
                    )
                    q_u32, sf_code = op.quant_pack_vec8_nvfp4(
                        f0,
                        f1,
                        f2,
                        f3,
                        f4,
                        f5,
                        f6,
                        f7,
                        inv_s,
                        p_vg,
                        cutlass.Uint32(0),
                        cutlass.Uint32(0),
                        False,
                        False,
                        f32x2,
                    )
                    op.st_g_u32_pred(
                        q_row_base + cutlass.Uint64(col0 >> cutlass.Uint32(1)),
                        q_u32,
                        cutlass.Uint32(p_vg),
                    )
                    sf1 = op.shfl_down_u32(sf_code, 2)
                    sf01 = sf_code | (sf1 << cutlass.Uint32(8))
                    sf23 = op.shfl_down_u32(sf01, 4)
                    sf0123 = sf01 | (sf23 << cutlass.Uint32(16))
                    if is_sfst & (gtile < gt):
                        op.st_g_u32(op.nvfp4_sf_row_tile_ptr(p_sf, row, gtile, gt), sf0123)
                    k0 = k0 + cutlass.Uint32(1024)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        p_in: cutlass.Uint64,
        p_q: cutlass.Uint64,
        p_sf: cutlass.Uint64,
        p_sa: cutlass.Uint64,
        M: cutlass.Uint32,
        K: cutlass.Uint32,
        gx: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        _nvfp4_quant_row_1x16_per_row(p_in, p_q, p_sf, p_sa, M, K).launch(
            grid=(gx, 1, 1),
            block=(128, 1, 1),
            stream=stream,
            use_pdl=use_pdl,
        )

    fake_args = (
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint32(128),
        cutlass.Uint32(64),
        cutlass.Int32(128),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args


# =============================================================================
# Family 3: Column-Wise 1x16 Transpose Quantizer (64x64 XOR-Swizzled SMEM)
# =============================================================================


def make_nvfp4_quant_col_1x16(
    in_dtype: str = "bfloat16",
    use_rht: bool = False,
    use_sr: bool = False,
    hw_sr: bool = False,
    use_f32x2: bool = True,
    pdl: bool = True,
):
    """CuTe DSL factory for ``64x64`` XOR-swizzled SMEM transpose-quantizer ``[M, K] -> qt[K, M//2], sft``."""
    dt = str(in_dtype).strip().lower()
    if dt not in _NVFP4_IN_DTYPES:
        raise ValueError(f"nvfp4_quant_col_1x16 expects in_dtype in {_NVFP4_IN_DTYPES}, got {in_dtype!r}")
    rht = bool(use_rht)
    sr = bool(use_sr)
    eff_hw_sr = bool(hw_sr) if sr else False
    use_pdl = bool(pdl)
    f32x2 = bool(use_f32x2)
    esh = _elem_shift(dt)
    smem_words = 4096 if dt == "float32" else 2048
    row_stride_smem = 256 if dt == "float32" else 128

    op = _ops()
    cuda_driver = op.cuda_driver
    cutlass = op.cutlass
    cute = op.cute
    arch = op.arch
    ao = op.ao

    @cute.kernel
    def _nvfp4_quant_col_1x16(
        p_in: cutlass.Uint64,
        p_qt: cutlass.Uint64,
        p_sft: cutlass.Uint64,
        p_sbuf: cutlass.Uint64,
        M: cutlass.Uint32,
        K: cutlass.Uint32,
        sign_mask: cutlass.Uint32,
        seed: cutlass.Uint32,
        seed_ptr: cutlass.Uint64,
    ):
        tidx, _, _ = arch.thread_idx()
        bx_i, by_i, _ = arch.block_idx()
        tid = cutlass.Uint32(tidx)
        k_tile = cutlass.Uint32(bx_i)
        m_tile = cutlass.Uint32(by_i)

        r_loc = tid >> cutlass.Uint32(3)
        c8 = tid & cutlass.Uint32(7)
        grp_loc = c8 >> cutlass.Uint32(1)
        is_hi = (c8 & cutlass.Uint32(1)) != cutlass.Uint32(0)
        is_sfst = c8 == cutlass.Uint32(0)

        tile_ptr = arch.alloc_smem(cutlass.Uint32, smem_words, alignment=16)
        sbase = cutlass.Uint32(tile_ptr.toint())
        sf_ptr_sm = arch.alloc_smem(cutlass.Uint32, 64, alignment=16)
        sf_sbase = cutlass.Uint32(sf_ptr_sm.toint())

        k_base = k_tile << cutlass.Uint32(6)
        m_base = m_tile << cutlass.Uint32(6)
        Gm = M >> cutlass.Uint32(4)
        gtm = (M + cutlass.Uint32(63)) >> cutlass.Uint32(6)

        if cutlass.const_expr(not rht):
            op.keep_u32(sign_mask)
        if cutlass.const_expr(not sr):
            op.keep_u32(seed)
            op.keep_u64(seed_ptr)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_wait()

        if k_base >= K:
            if tid < cutlass.Uint32(32):
                sf_gptr = op.nvfp4_sf_half_tile_ptr(p_sft, k_tile, m_tile, gtm, tid)
                op.st_g_v2_u32(sf_gptr, cutlass.Uint32(0), cutlass.Uint32(0))
        else:
            inv_s = op.ld_g_f32(p_sbuf + cutlass.Uint64(4))
            eff_seed = seed
            if cutlass.const_expr(sr):
                if seed_ptr != cutlass.Uint64(0):
                    eff_seed = seed ^ op.ld_g_u32(seed_ptr)

            # Phase 1: 128-bit coalesced load of 64x64 tile in 2x (32x64) passes into XOR-swizzled SMEM
            col_in = k_base + (c8 << cutlass.Uint32(3))
            p_k_in = col_in < K
            if cutlass.const_expr(dt == "float32"):
                for lp in (0, 1):
                    row_local = r_loc if lp == 0 else (r_loc + cutlass.Uint32(32))
                    row_in = m_base + row_local
                    p_in_ok = (row_in < M) & p_k_in
                    addr_in = p_in + (
                        (cutlass.Uint64(row_in) * cutlass.Uint64(K) + cutlass.Uint64(col_in)) << cutlass.Uint64(esh)
                    )
                    sw = row_local >> cutlass.Uint32(3)
                    c4_0 = c8 << cutlass.Uint32(1)
                    sm_off = sbase + ((row_local << cutlass.Uint32(8)) | ((c4_0 ^ sw) << cutlass.Uint32(4)))
                    sm_off2 = sbase + (
                        (row_local << cutlass.Uint32(8)) | (((c4_0 + cutlass.Uint32(1)) ^ sw) << cutlass.Uint32(4))
                    )
                    p_in_u32 = cutlass.Uint32(p_in_ok)
                    f0, f1, f2, f3 = op.ld_g_v4_f32_pred(addr_in, p_in_u32)
                    f4, f5, f6, f7 = op.ld_g_v4_f32_pred(addr_in + cutlass.Uint64(16), p_in_u32)
                    op.sm_st_v4_f32(sm_off, f0, f1, f2, f3)
                    op.sm_st_v4_f32(sm_off2, f4, f5, f6, f7)
            else:
                row_in0 = m_base + r_loc
                row_in1 = row_in0 + cutlass.Uint32(32)
                addr_in0 = p_in + (
                    (cutlass.Uint64(row_in0) * cutlass.Uint64(K) + cutlass.Uint64(col_in)) << cutlass.Uint64(1)
                )
                addr_in1 = addr_in0 + (cutlass.Uint64(K) << cutlass.Uint64(6))
                u0, u1, u2, u3 = op.ld_g_v4_b32_pred(addr_in0, cutlass.Uint32((row_in0 < M) & p_k_in))
                v0, v1, v2, v3 = op.ld_g_v4_b32_pred(addr_in1, cutlass.Uint32((row_in1 < M) & p_k_in))
                sw0 = r_loc >> cutlass.Uint32(3)
                sw1 = sw0 + cutlass.Uint32(4)
                sm_off0 = sbase + ((r_loc << cutlass.Uint32(7)) | ((c8 ^ sw0) << cutlass.Uint32(4)))
                sm_off1 = sbase + (((r_loc + cutlass.Uint32(32)) << cutlass.Uint32(7)) | ((c8 ^ sw1) << cutlass.Uint32(4)))
                op.sm_st_v4_b32(sm_off0, u0, u1, u2, u3)
                op.sm_st_v4_b32(sm_off1, v0, v1, v2, v3)

            arch.sync_threads()

            # Phase 2: 2-pass runtime loop of 32x64 vertical reads -> H16 -> quant -> 32B STG
            grp = (m_tile << cutlass.Uint32(2)) + grp_loc
            p_g_ok = grp < Gm
            half_M = M >> cutlass.Uint32(1)
            m_out0 = m_base + (c8 << cutlass.Uint32(3))

            for qp_i in cutlass.range(0, 2, unroll=1):
                qp = cutlass.Uint32(qp_i)
                k_loc = r_loc + (qp << cutlass.Uint32(5))
                k_out = k_base + k_loc
                p_vg = p_g_ok & (k_out < K)
                if cutlass.const_expr(dt == "float32"):
                    smem_rd = sbase + (
                        (c8 << cutlass.Uint32(11))
                        | (((k_loc >> cutlass.Uint32(2)) ^ c8) << cutlass.Uint32(4))
                        | ((k_loc & cutlass.Uint32(3)) << cutlass.Uint32(2))
                    )
                else:
                    smem_rd = sbase + (
                        (c8 << cutlass.Uint32(10))
                        | (((k_loc >> cutlass.Uint32(3)) ^ c8) << cutlass.Uint32(4))
                        | ((k_loc & cutlass.Uint32(7)) << cutlass.Uint32(1))
                    )
                f0, f1, f2, f3, f4, f5, f6, f7 = op.sm_ld_strip8_f32(dt, smem_rd, row_stride_smem)
                if cutlass.const_expr(rht):
                    f0, f1, f2, f3, f4, f5, f6, f7 = op.h16_rht_vec8_pair(
                        f0, f1, f2, f3, f4, f5, f6, f7, is_hi, sign_mask, f32x2
                    )
                elem_idx0 = (k_out * M + m_out0) if cutlass.const_expr(sr) else cutlass.Uint32(0)
                q_u32, sf_code = op.quant_pack_vec8_nvfp4(
                    f0,
                    f1,
                    f2,
                    f3,
                    f4,
                    f5,
                    f6,
                    f7,
                    inv_s,
                    p_vg,
                    elem_idx0,
                    eff_seed,
                    sr,
                    eff_hw_sr,
                    f32x2,
                )
                addr_qt = (
                    p_qt
                    + cutlass.Uint64(k_out) * cutlass.Uint64(half_M)
                    + cutlass.Uint64((m_tile << cutlass.Uint32(5)) + (c8 << cutlass.Uint32(2)))
                )
                op.st_g_u32_pred(addr_qt, q_u32, cutlass.Uint32(p_vg))

                sf1 = op.shfl_down_u32(sf_code, 2)
                sf01 = sf_code | (sf1 << cutlass.Uint32(8))
                sf23 = op.shfl_down_u32(sf01, 4)
                sf0123 = sf01 | (sf23 << cutlass.Uint32(16))
                if is_sfst:
                    op.sm_st_u32(sf_sbase + (r_loc << cutlass.Uint32(3)) + (qp << cutlass.Uint32(2)), sf0123)

            # Full-warp 64-bit coalesced scale write (32 threads x 8B = 256B half-tile)
            arch.sync_threads()
            if tid < cutlass.Uint32(32):
                u0, u1 = op.sm_ld_v2_u32(sf_sbase + (tid << cutlass.Uint32(3)))
                sf_gptr = op.nvfp4_sf_half_tile_ptr(p_sft, k_tile, m_tile, gtm, tid)
                op.st_g_v2_u32(sf_gptr, u0, u1)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        p_in: cutlass.Uint64,
        p_qt: cutlass.Uint64,
        p_sft: cutlass.Uint64,
        p_sbuf: cutlass.Uint64,
        M: cutlass.Uint32,
        K: cutlass.Uint32,
        sign_mask: cutlass.Uint32,
        seed: cutlass.Uint32,
        seed_ptr: cutlass.Uint64,
        gx: cutlass.Int32,
        gy: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        _nvfp4_quant_col_1x16(p_in, p_qt, p_sft, p_sbuf, M, K, sign_mask, seed, seed_ptr).launch(
            grid=(gx, gy, 1),
            block=(256, 1, 1),
            stream=stream,
            use_pdl=use_pdl,
        )

    fake_args = (
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint32(64),
        cutlass.Uint32(64),
        cutlass.Uint32(0x5A3C),
        cutlass.Uint32(0),
        cutlass.Uint64(0),
        cutlass.Int32(2),
        cutlass.Int32(1),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args


# =============================================================================
# Family 4: 2D 16x16 Block-Scaled Weight Quantizer (64x64 CTA, Bit-Exact W==W^T)
# =============================================================================


def make_nvfp4_quant_weight_2d_16x16(
    in_dtype: str = "bfloat16",
    emit_row: bool = True,
    emit_col: bool = True,
    use_f32x2: bool = True,
    pdl: bool = True,
):
    """CuTe DSL factory for ``64x64`` 2D ``16x16`` weight quantizer (1 warp = 1 ``16x16`` block, 1 CTA barrier)."""
    dt = str(in_dtype).strip().lower()
    if dt not in _NVFP4_IN_DTYPES:
        raise ValueError(f"nvfp4_quant_weight_2d_16x16 expects in_dtype in {_NVFP4_IN_DTYPES}, got {in_dtype!r}")
    er, ec = bool(emit_row), bool(emit_col)
    if not (er or ec):
        raise ValueError("nvfp4_quant_weight_2d_16x16 requires emit_row=True or emit_col=True")
    use_pdl = bool(pdl)
    f32x2 = bool(use_f32x2)
    esh = _elem_shift(dt)

    op = _ops()
    cuda_driver = op.cuda_driver
    cutlass = op.cutlass
    cute = op.cute
    arch = op.arch
    ao = op.ao

    @cute.kernel
    def _nvfp4_quant_weight_2d_16x16(
        p_w: cutlass.Uint64,
        p_wq: cutlass.Uint64,
        p_wsf: cutlass.Uint64,
        p_wqt: cutlass.Uint64,
        p_wsft: cutlass.Uint64,
        p_sbuf: cutlass.Uint64,
        N: cutlass.Uint32,
        K: cutlass.Uint32,
    ):
        tidx, _, _ = arch.thread_idx()
        bx_i, by_i, _ = arch.block_idx()
        tid = cutlass.Uint32(tidx)
        k_tile = cutlass.Uint32(bx_i)
        n_tile = cutlass.Uint32(by_i)

        warp = tid >> cutlass.Uint32(5)
        lane = tid & cutlass.Uint32(31)
        bn_loc = warp >> cutlass.Uint32(2)
        bk_loc = warp & cutlass.Uint32(3)
        r16 = lane >> cutlass.Uint32(1)
        h16 = lane & cutlass.Uint32(1)

        qrow_ptr = arch.alloc_smem(cutlass.Uint32, 512, alignment=16)
        qrow_base = cutlass.Uint32(qrow_ptr.toint())
        sf_ptr_sm = arch.alloc_smem(cutlass.Uint32, 4, alignment=16)
        sf_base = cutlass.Uint32(sf_ptr_sm.toint())

        Gn = N >> cutlass.Uint32(4)
        Gk = K >> cutlass.Uint32(4)
        gtn = (N + cutlass.Uint32(63)) >> cutlass.Uint32(6)
        gtk = (K + cutlass.Uint32(63)) >> cutlass.Uint32(6)
        n_base = n_tile << cutlass.Uint32(6)
        k_base = k_tile << cutlass.Uint32(6)
        pad_cta = (n_base >= N) | (k_base >= K)

        if cutlass.const_expr(not er):
            op.keep_u64(p_wq)
            op.keep_u64(p_wsf)
        if cutlass.const_expr(not ec):
            op.keep_u64(p_wqt)
            op.keep_u64(p_wsft)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_wait()

        if pad_cta:
            if tid < cutlass.Uint32(32):
                if cutlass.const_expr(er):
                    if k_tile < gtk:
                        sf_gptr = op.nvfp4_sf_half_tile_ptr(p_wsf, n_tile, k_tile, gtk, tid)
                        op.st_g_v2_u32(sf_gptr, cutlass.Uint32(0), cutlass.Uint32(0))
                if cutlass.const_expr(ec):
                    if n_tile < gtn:
                        sf_gptr = op.nvfp4_sf_half_tile_ptr(p_wsft, k_tile, n_tile, gtn, tid)
                        op.st_g_v2_u32(sf_gptr, cutlass.Uint32(0), cutlass.Uint32(0))
        else:
            inv_s = op.ld_g_f32(p_sbuf + cutlass.Uint64(4))

            # Phase 1: 2-pass 32x64 (8 warps = 8 independent 16x16 blocks/pass, 0 barriers)
            gk_idx = (k_tile << cutlass.Uint32(2)) + bk_loc
            p_gk_blk = gk_idx < Gk
            k_idx = (gk_idx << cutlass.Uint32(4)) + (h16 << cutlass.Uint32(3))
            col8 = (bk_loc << cutlass.Uint32(1)) | h16

            if cutlass.const_expr(dt != "float32"):
                bn0 = bn_loc
                bn1 = bn_loc + cutlass.Uint32(2)
                gn0 = (n_tile << cutlass.Uint32(2)) + bn0
                gn1 = (n_tile << cutlass.Uint32(2)) + bn1
                p_blk0 = (gn0 < Gn) & p_gk_blk
                p_blk1 = (gn1 < Gn) & p_gk_blk
                n_idx0 = (gn0 << cutlass.Uint32(4)) + r16
                n_idx1 = (gn1 << cutlass.Uint32(4)) + r16
                addr_w0 = p_w + (
                    (cutlass.Uint64(n_idx0) * cutlass.Uint64(K) + cutlass.Uint64(k_idx)) << cutlass.Uint64(1)
                )
                addr_w1 = p_w + (
                    (cutlass.Uint64(n_idx1) * cutlass.Uint64(K) + cutlass.Uint64(k_idx)) << cutlass.Uint64(1)
                )
                # Dual back-to-back LDG.128 (2x MLP across Pass 0 and Pass 1)
                u0_0, u0_1, u0_2, u0_3 = op.ld_g_v4_b32_pred(addr_w0, cutlass.Uint32(p_blk0))
                u1_0, u1_1, u1_2, u1_3 = op.ld_g_v4_b32_pred(addr_w1, cutlass.Uint32(p_blk1))

                for pass_i_i in cutlass.range(0, 2, unroll=1):
                    is_p1 = pass_i_i != 0
                    bn = bn1 if is_p1 else bn0
                    p_blk = p_blk1 if is_p1 else p_blk0
                    u0 = u1_0 if is_p1 else u0_0
                    u1 = u1_1 if is_p1 else u0_1
                    u2 = u1_2 if is_p1 else u0_2
                    u3 = u1_3 if is_p1 else u0_3
                    if cutlass.const_expr(dt == "bfloat16"):
                        f0, f1 = op.unpack_bf16x2(u0)
                        f2, f3 = op.unpack_bf16x2(u1)
                        f4, f5 = op.unpack_bf16x2(u2)
                        f6, f7 = op.unpack_bf16x2(u3)
                    else:
                        f0, f1 = op.unpack_f16x2(u0)
                        f2, f3 = op.unpack_f16x2(u1)
                        f4, f5 = op.unpack_f16x2(u2)
                        f6, f7 = op.unpack_f16x2(u3)
                    amax = op.local_amax8(f0, f1, f2, f3, f4, f5, f6, f7)
                    for sh in (16, 8, 4, 2, 1):
                        amax = ao.max_nan_f32(amax, ao.shfl_bfly_mask(amax, cutlass.Int32(sh)))

                    sf_raw = op.mul_rn_f32(op.div_rn_f32(amax, cutlass.Float32(6.0)), inv_s)
                    h_e4 = ao.cvt_f32x2_e4m3x2_sat(sf_raw, cutlass.Float32(0.0))
                    f16x2 = ao.cvt_e4m3x2_f16x2(h_e4)
                    sf_dec = op.unpack_f16_lo_u32(f16x2)
                    sf_code = (cutlass.Uint32(h_e4) & cutlass.Uint32(127)) if p_blk else cutlass.Uint32(0)
                    if lane == cutlass.Uint32(0):
                        op.sm_st_u8_u32(sf_base + (bn << cutlass.Uint32(2)) + bk_loc, sf_code)

                    p_nz = (sf_dec > cutlass.Float32(0.0)) & p_blk
                    safe_sf = sf_dec if p_nz else cutlass.Float32(1.0)
                    rsc = op.div_rn_f32(inv_s, safe_sf)
                    rsc = rsc if p_nz else cutlass.Float32(0.0)

                    f0, f1, f2, f3, f4, f5, f6, f7 = op.mul8_f32_scalar(
                        f0, f1, f2, f3, f4, f5, f6, f7, rsc, f32x2
                    )
                    z0 = cutlass.Float32(0.0)
                    f0 = f0 if p_nz else z0
                    f1 = f1 if p_nz else z0
                    f2 = f2 if p_nz else z0
                    f3 = f3 if p_nz else z0
                    f4 = f4 if p_nz else z0
                    f5 = f5 if p_nz else z0
                    f6 = f6 if p_nz else z0
                    f7 = f7 if p_nz else z0

                    b0 = ao.cvt_rn_e2m1x2(f0, f1)
                    b1 = ao.cvt_rn_e2m1x2(f2, f3)
                    b2 = ao.cvt_rn_e2m1x2(f4, f5)
                    b3 = ao.cvt_rn_e2m1x2(f6, f7)
                    row64 = (bn << cutlass.Uint32(4)) + r16
                    q_u32 = (
                        b0
                        | (b1 << cutlass.Uint32(8))
                        | (b2 << cutlass.Uint32(16))
                        | (b3 << cutlass.Uint32(24))
                    )
                    sw_q = col8 ^ (
                        (((row64 >> cutlass.Uint32(2)) ^ (row64 >> cutlass.Uint32(4))) & cutlass.Uint32(3))
                        << cutlass.Uint32(1)
                    )
                    op.sm_st_u32(qrow_base + (((row64 << cutlass.Uint32(3)) | sw_q) << cutlass.Uint32(2)), q_u32)
            else:
                for pass_i_i in cutlass.range(0, 2, unroll=1):
                    pass_i = cutlass.Uint32(pass_i_i)
                    bn = bn_loc + (pass_i << cutlass.Uint32(1))
                    gn_idx = (n_tile << cutlass.Uint32(2)) + bn
                    p_blk = (gn_idx < Gn) & p_gk_blk
                    n_idx = (gn_idx << cutlass.Uint32(4)) + r16
                    addr_w = p_w + (
                        (cutlass.Uint64(n_idx) * cutlass.Uint64(K) + cutlass.Uint64(k_idx)) << cutlass.Uint64(esh)
                    )
                    f0, f1, f2, f3, f4, f5, f6, f7 = op.ld_vec8_f32_pred(dt, addr_w, p_blk)
                    amax = op.local_amax8(f0, f1, f2, f3, f4, f5, f6, f7)
                    for sh in (16, 8, 4, 2, 1):
                        amax = ao.max_nan_f32(amax, ao.shfl_bfly_mask(amax, cutlass.Int32(sh)))

                    sf_raw = op.mul_rn_f32(op.div_rn_f32(amax, cutlass.Float32(6.0)), inv_s)
                    h_e4 = ao.cvt_f32x2_e4m3x2_sat(sf_raw, cutlass.Float32(0.0))
                    f16x2 = ao.cvt_e4m3x2_f16x2(h_e4)
                    sf_dec = op.unpack_f16_lo_u32(f16x2)
                    sf_code = (cutlass.Uint32(h_e4) & cutlass.Uint32(127)) if p_blk else cutlass.Uint32(0)
                    if lane == cutlass.Uint32(0):
                        op.sm_st_u8_u32(sf_base + (bn << cutlass.Uint32(2)) + bk_loc, sf_code)

                    p_nz = (sf_dec > cutlass.Float32(0.0)) & p_blk
                    safe_sf = sf_dec if p_nz else cutlass.Float32(1.0)
                    rsc = op.div_rn_f32(inv_s, safe_sf)
                    rsc = rsc if p_nz else cutlass.Float32(0.0)

                    f0, f1, f2, f3, f4, f5, f6, f7 = op.mul8_f32_scalar(
                        f0, f1, f2, f3, f4, f5, f6, f7, rsc, f32x2
                    )
                    z0 = cutlass.Float32(0.0)
                    f0 = f0 if p_nz else z0
                    f1 = f1 if p_nz else z0
                    f2 = f2 if p_nz else z0
                    f3 = f3 if p_nz else z0
                    f4 = f4 if p_nz else z0
                    f5 = f5 if p_nz else z0
                    f6 = f6 if p_nz else z0
                    f7 = f7 if p_nz else z0

                    b0 = ao.cvt_rn_e2m1x2(f0, f1)
                    b1 = ao.cvt_rn_e2m1x2(f2, f3)
                    b2 = ao.cvt_rn_e2m1x2(f4, f5)
                    b3 = ao.cvt_rn_e2m1x2(f6, f7)
                    row64 = (bn << cutlass.Uint32(4)) + r16
                    q_u32 = (
                        b0
                        | (b1 << cutlass.Uint32(8))
                        | (b2 << cutlass.Uint32(16))
                        | (b3 << cutlass.Uint32(24))
                    )
                    sw_q = col8 ^ (
                        (((row64 >> cutlass.Uint32(2)) ^ (row64 >> cutlass.Uint32(4))) & cutlass.Uint32(3))
                        << cutlass.Uint32(1)
                    )
                    op.sm_st_u32(qrow_base + (((row64 << cutlass.Uint32(3)) | sw_q) << cutlass.Uint32(2)), q_u32)

            # Single CTA barrier before coalesced row/col code & scale stores
            arch.sync_threads()

            # 1-pass 64-bit coalesced code stores from single 2048 B XOR-swizzled tile (0 bank conflicts)
            r64 = tid >> cutlass.Uint32(2)
            c4 = tid & cutlass.Uint32(3)

            # Phase 2a: Coalesced 64-bit w_q stores
            if cutlass.const_expr(er):
                half_K = K >> cutlass.Uint32(1)
                n_row = n_base + r64
                p_gk = ((k_tile << cutlass.Uint32(2)) + c4) < Gk
                sw_q0 = (c4 << cutlass.Uint32(1)) ^ (
                    (((r64 >> cutlass.Uint32(2)) ^ (r64 >> cutlass.Uint32(4))) & cutlass.Uint32(3))
                    << cutlass.Uint32(1)
                )
                q0, q1 = op.sm_ld_v2_u32(qrow_base + (((r64 << cutlass.Uint32(3)) | sw_q0) << cutlass.Uint32(2)))
                addr_wq = (
                    p_wq
                    + cutlass.Uint64(n_row) * cutlass.Uint64(half_K)
                    + cutlass.Uint64((k_tile << cutlass.Uint32(5)) + (c4 << cutlass.Uint32(3)))
                )
                op.st_g_v2_u32_pred(addr_wq, q0, q1, cutlass.Uint32((n_row < N) & p_gk))

            # Phase 2b: Coalesced 64-bit w_qt stores (0-bank-conflict 32-bit broadcast transpose from qrow_base)
            if cutlass.const_expr(ec):
                half_N = N >> cutlass.Uint32(1)
                k_row = k_base + r64
                p_gn = ((n_tile << cutlass.Uint32(2)) + c4) < Gn
                k_col8 = r64 >> cutlass.Uint32(3)
                nib_sh = (r64 & cutlass.Uint32(7)) << cutlass.Uint32(2)
                qt0 = cutlass.Uint32(0)
                qt1 = cutlass.Uint32(0)
                for g in (0, 1, 2, 3):
                    sw_g = k_col8 ^ (((cutlass.Uint32(g) ^ c4) & cutlass.Uint32(3)) << cutlass.Uint32(1))
                    base_g = (
                        qrow_base
                        + ((((c4 << cutlass.Uint32(4)) | cutlass.Uint32(g << 2)) << cutlass.Uint32(3)) | sw_g)
                        * cutlass.Uint32(4)
                    )
                    w0 = (op.sm_ld_u32(base_g) >> nib_sh) & cutlass.Uint32(15)
                    w1 = (op.sm_ld_u32(base_g + cutlass.Uint32(32)) >> nib_sh) & cutlass.Uint32(15)
                    w2 = (op.sm_ld_u32(base_g + cutlass.Uint32(64)) >> nib_sh) & cutlass.Uint32(15)
                    w3 = (op.sm_ld_u32(base_g + cutlass.Uint32(96)) >> nib_sh) & cutlass.Uint32(15)
                    n4 = w0 | (w1 << cutlass.Uint32(4)) | (w2 << cutlass.Uint32(8)) | (w3 << cutlass.Uint32(12))
                    if g == 0:
                        qt0 = n4
                    elif g == 1:
                        qt0 = qt0 | (n4 << cutlass.Uint32(16))
                    elif g == 2:
                        qt1 = n4
                    else:
                        qt1 = qt1 | (n4 << cutlass.Uint32(16))
                addr_wqt = (
                    p_wqt
                    + cutlass.Uint64(k_row) * cutlass.Uint64(half_N)
                    + cutlass.Uint64((n_tile << cutlass.Uint32(5)) + (c4 << cutlass.Uint32(3)))
                )
                if cutlass.const_expr(er):
                    op.st_g_cs_v2_u32_pred(addr_wqt, qt0, qt1, cutlass.Uint32((k_row < K) & p_gn))
                else:
                    op.st_g_v2_u32_pred(addr_wqt, qt0, qt1, cutlass.Uint32((k_row < K) & p_gn))

            # Phase 2c: Full-warp 64-bit coalesced scale stores for w_sf and w_sft
            if tid < cutlass.Uint32(32):
                if cutlass.const_expr(er):
                    if k_tile < gtk:
                        sf_row_ptr = sf_base + ((tid >> cutlass.Uint32(4)) << cutlass.Uint32(2))
                        u0 = op.sm_ld_u32(sf_row_ptr)
                        u1 = op.sm_ld_u32(sf_row_ptr + cutlass.Uint32(8))
                        sf_gptr = op.nvfp4_sf_half_tile_ptr(p_wsf, n_tile, k_tile, gtk, tid)
                        op.st_g_v2_u32(sf_gptr, u0, u1)
                if cutlass.const_expr(ec):
                    if n_tile < gtn:
                        bk_s = sf_base + (tid >> cutlass.Uint32(4))
                        u0 = (
                            op.sm_ld_u8_u32(bk_s)
                            | (op.sm_ld_u8_u32(bk_s + cutlass.Uint32(4)) << cutlass.Uint32(8))
                            | (op.sm_ld_u8_u32(bk_s + cutlass.Uint32(8)) << cutlass.Uint32(16))
                            | (op.sm_ld_u8_u32(bk_s + cutlass.Uint32(12)) << cutlass.Uint32(24))
                        )
                        u1 = (
                            op.sm_ld_u8_u32(bk_s + cutlass.Uint32(2))
                            | (op.sm_ld_u8_u32(bk_s + cutlass.Uint32(6)) << cutlass.Uint32(8))
                            | (op.sm_ld_u8_u32(bk_s + cutlass.Uint32(10)) << cutlass.Uint32(16))
                            | (op.sm_ld_u8_u32(bk_s + cutlass.Uint32(14)) << cutlass.Uint32(24))
                        )
                        sf_gptr = op.nvfp4_sf_half_tile_ptr(p_wsft, k_tile, n_tile, gtn, tid)
                        op.st_g_v2_u32(sf_gptr, u0, u1)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        p_w: cutlass.Uint64,
        p_wq: cutlass.Uint64,
        p_wsf: cutlass.Uint64,
        p_wqt: cutlass.Uint64,
        p_wsft: cutlass.Uint64,
        p_sbuf: cutlass.Uint64,
        N: cutlass.Uint32,
        K: cutlass.Uint32,
        gx: cutlass.Int32,
        gy: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        _nvfp4_quant_weight_2d_16x16(p_w, p_wq, p_wsf, p_wqt, p_wsft, p_sbuf, N, K).launch(
            grid=(gx, gy, 1),
            block=(256, 1, 1),
            stream=stream,
            use_pdl=use_pdl,
        )

    fake_args = (
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint32(64),
        cutlass.Uint32(64),
        cutlass.Int32(2),
        cutlass.Int32(2),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args


__all__ = [
    "NVFP4_DEFAULT_SIGN_MASK",
    "NVFP4_E2M1_MAX",
    "NVFP4_MIN_S_TENSOR",
    "NVFP4_SF_VEC",
    "NVFP4_TENSOR_AMAX",
    "NVFP4_UE4M3_MAX",
    "NVFP4_VALID_IN_DTYPES",
    "NVFP4_VALID_RHT_MODES",
    "list_nvfp4_quant_aot_specs",
    "list_nvfp4_quant_per_row_aot_specs",
    "make_nvfp4_amax_dual_finalize",
    "make_nvfp4_amax_dual_part",
    "make_nvfp4_amax_finalize",
    "make_nvfp4_amax_part",
    "make_nvfp4_quant_col_1x16",
    "make_nvfp4_quant_row_1x16",
    "make_nvfp4_quant_row_1x16_per_row",
    "make_nvfp4_quant_weight_2d_16x16",
    "nvfp4_amax_dual_finalize_spec",
    "nvfp4_amax_dual_grid",
    "nvfp4_amax_dual_part_spec",
    "nvfp4_amax_finalize_spec",
    "nvfp4_amax_grid_x",
    "nvfp4_amax_part_spec",
    "nvfp4_amax_use_single_cta",
    "nvfp4_quant_col_spec",
    "nvfp4_quant_row_per_row_spec",
    "nvfp4_quant_row_spec",
    "nvfp4_quant_weight_2d_spec",
    "nvfp4_scale_buffer_bytes",
    "supports_hw_e2m1_sr",
]
