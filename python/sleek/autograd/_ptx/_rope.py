# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Unified CuTe DSL (Layer-2 AOT) vectorized PDL RoPE and fused ``qk_norm_rope`` fwd/bwd kernels."""
from __future__ import annotations

import math
from typing import Any

from ..._tensor_checks import _allocation_stream, _pick_stream_ref, _record_foreign_stream
from .._cute_w1a_rt import (
    _CuteAotKernel,
    compile_cute_w1a_cubin,
    generate_cute_w1a_ptx,
    load_cute_w1a_kernel,
)
from ._common import (
    cached_cubin,
    dtype_name,
    fast_norm_max_ctas,
    load_native_kernel,
    resolve_stream,
    resolve_target,
    supports_pdl,
    supports_v8_256b,
)
from ._gated_act import _u32_div_magic
from ._reduce import compile_partial_dw_reduce_cubin

_ROPE_DTYPES = ("float32", "bfloat16", "float16")
_ROPE_LOWP = ("bfloat16", "float16")
_QK_NORMS = ("rms", "l2")

# Short dtype tags that never contain the literal "bf16" unless dtype == "bfloat16"
_DT_TAG = {"float32": "f32", "bfloat16": "bf16", "float16": "f16"}


def _check_rope_dt(dt: str, label: str) -> str:
    s = str(dt)
    if s not in _ROPE_DTYPES:
        raise ValueError(f"{label} must be in {_ROPE_DTYPES}, got {dt!r}")
    return s


def qk_norm_rope_max_k(d: int) -> int:
    """Return register pair-iteration count ``ceil(D / 64) in {1, 2, 3, 4}`` for ``2 <= D <= 256``."""
    di = int(d)
    if di < 2 or di > 256:
        raise ValueError(f"qk_norm_rope kernel supports 2 <= D <= 256, got D={d}")
    return (di + 63) // 64


def qk_norm_rope_bwd_gx(
    m_rows: int,
    *,
    need_dw: bool = True,
    target: str | None = None,
    num_sms: int | None = None,
) -> int:
    """Return CTA grid count for one Q or K branch of ``qk_norm_rope`` backward."""
    mi = int(m_rows)
    if mi <= 0:
        return 0
    n_full = (mi + 3) // 4
    if not need_dw:
        return n_full
    cap = fast_norm_max_ctas(target=target, num_sms=num_sms)
    return min(n_full, cap)


# ---------------------------------------------------------------------------
# 1. RoPE (fwd & bwd via runtime sign = +1 / -1)
# ---------------------------------------------------------------------------


def _rope_spec(target: str, dt_in: str, dt_out: str, interleaved: bool, pdl: bool) -> tuple[dict[str, Any], str]:
    di = _check_rope_dt(dt_in, "dt_in")
    do = _check_rope_dt(dt_out, "dt_out")
    ilv = bool(interleaved)
    use_pdl = bool(pdl) and supports_pdl(target)
    use_l2 = supports_v8_256b(target)
    name = f"w1a_rope_{'ilv' if ilv else 'half'}_{_DT_TAG[di]}_{_DT_TAG[do]}_l2{int(use_l2)}_pdl{int(use_pdl)}"
    return {"dt_in": di, "dt_out": do, "interleaved": ilv, "pdl": use_pdl, "use_l2": use_l2}, name


def generate_rope_ptx(
    target: str,
    dt_in: str,
    dt_out: str,
    *,
    interleaved: bool = True,
    pdl: bool = True,
) -> tuple[str, str]:
    """Generate CuTe-DSL-compiled PTX for vectorized PDL RoPE."""
    kw, name = _rope_spec(str(target), dt_in, dt_out, interleaved, pdl)
    return generate_cute_w1a_ptx("make_rope", factory_kwargs=kw, target=str(target), name=name)


@cached_cubin(maxsize=128)
def compile_rope_cubin(
    target: str,
    dt_in: str,
    dt_out: str,
    *,
    interleaved: bool = True,
    pdl: bool = True,
    allow_spill: bool = False,
    lint: bool = True,
):
    kw, name = _rope_spec(str(target), dt_in, dt_out, interleaved, pdl)
    return compile_cute_w1a_cubin(
        "make_rope", factory_kwargs=kw, target=str(target), name=name, allow_spill=bool(allow_spill), lint=bool(lint)
    )


@cached_cubin(maxsize=128)
def _get_rope_cached(target: str, dt_in: str, dt_out: str, interleaved: bool, pdl: bool, allow_spill: bool) -> _CuteAotKernel:
    kw, name = _rope_spec(target, dt_in, dt_out, interleaved, pdl)
    return load_cute_w1a_kernel(
        "make_rope", factory_kwargs=kw, target=target, name=name, pdl=kw["pdl"], allow_spill=allow_spill
    )


def get_rope_kernel(
    target: str | None,
    dt_in: str,
    dt_out: str,
    *,
    interleaved: bool = True,
    pdl: bool = True,
    allow_spill: bool = False,
) -> _CuteAotKernel:
    tgt = str(resolve_target(target))
    use_pdl = bool(pdl) and supports_pdl(tgt)
    return _get_rope_cached(tgt, str(dt_in), str(dt_out), bool(interleaved), use_pdl, bool(allow_spill))


def launch_rope(
    x: Any,
    cos: Any,
    sin: Any,
    out: Any,
    *,
    interleaved: bool = True,
    rotary_dim: int | None = None,
    backward: bool = False,
    nk: Any | None = None,
    dt_in: str | None = None,
    dt_out: str | None = None,
    target: str | None = None,
    stream: Any = None,
    pdl: bool = True,
) -> None:
    """Launch CuTe-AOT vectorized PDL RoPE forward (``backward=False``) or backward (``backward=True``)."""
    m_rows = int(math.prod(int(d) for d in x.shape[:-1]))
    c_cols = int(x.shape[-1])
    t_len, h_cos = int(cos.shape[0]), int(cos.shape[1])
    if m_rows <= 0 or c_cols <= 0:
        return
    if (m_rows % t_len) != 0:
        raise ValueError(f"launch_rope: prod(x.shape[:-1])={m_rows} must be a multiple of T={t_len}")
    d_rot = 2 * h_cos
    if rotary_dim is None:
        if (c_cols % d_rot) != 0:
            raise ValueError(f"launch_rope: C={c_cols} must be a multiple of 2*H_cos={d_rot}")
        rot_total = c_cols
    else:
        rot_total = int(rotary_dim)
        if rot_total != d_rot or rot_total > c_cols:
            raise ValueError(
                f"launch_rope: rotary_dim ({rot_total}) must equal 2*H_cos ({d_rot}) and be <= C ({c_cols})"
            )

    eff_di = dtype_name(x) if dt_in is None else str(dt_in)
    eff_do = dtype_name(out) if dt_out is None else str(dt_out)
    ilv = bool(interleaved)
    tgt = str(resolve_target(target))
    use_pdl = bool(pdl) and supports_pdl(tgt)
    if nk is None:
        nk = get_rope_kernel(tgt, eff_di, eff_do, interleaved=ilv, pdl=use_pdl)

    x_ptr = int(x.data_ptr())
    cos_ptr = int(cos.data_ptr())
    sin_ptr = int(sin.data_ptr())
    out_ptr = int(out.data_ptr())
    ptr_or = x_ptr | out_ptr | cos_ptr | sin_ptr
    if ilv:
        use_v4 = 1 if ((h_cos % 4) == 0 and (c_cols % 8) == 0 and (ptr_or & 15) == 0) else 0
        work = (c_cols // 8) if use_v4 else max(rot_total // 2, c_cols - rot_total, 1)
    else:
        use_v4 = 1 if ((h_cos % 4) == 0 and (c_cols % 4) == 0 and (ptr_or & 15) == 0) else 0
        work = max(rot_total // 8, (c_cols - rot_total) // 4, 1) if use_v4 else max(rot_total // 2, c_cols - rot_total, 1)

    bx = max(1, min(work, 256))
    by = max(1, min(m_rows, 256 // bx))
    if (
        use_v4 == 1
        and rot_total == c_cols
        and rot_total == d_rot
        and work <= bx
        and ((m_rows // t_len) & 1) == 0
        and (m_rows // t_len) >= 2
    ):
        use_v4 = 2
        half_m = m_rows >> 1
        by = max(1, min(half_m, 256 // bx))
        gx = (half_m + by - 1) // by
    else:
        gx = (m_rows + by - 1) // by
    sign = -1.0 if backward else 1.0
    t_mag, t_sh1, t_sh2 = _u32_div_magic(t_len)
    h_mag, h_sh1, h_sh2 = _u32_div_magic(h_cos)

    stream_ref = _pick_stream_ref([("x", x), ("cos", cos), ("sin", sin), ("out", out)])
    eff_stream = resolve_stream(ref=stream_ref, stream=stream)
    if isinstance(nk, _CuteAotKernel):
        nk.call(
            x_ptr,
            cos_ptr,
            sin_ptr,
            out_ptr,
            m_rows,
            c_cols,
            t_len,
            h_cos,
            rot_total,
            float(sign),
            use_v4,
            t_mag,
            t_sh1,
            t_sh2,
            h_mag,
            h_sh1,
            h_sh2,
            int(gx),
            int(bx),
            int(by),
            stream=eff_stream,
            ref=stream_ref,
            keep_tensors=(x, cos, sin, out),
        )
        return
    with _allocation_stream(stream_ref, eff_stream) as foreign_ext:
        nk.call(
            x_ptr,
            cos_ptr,
            sin_ptr,
            out_ptr,
            m_rows,
            c_cols,
            t_len,
            h_cos,
            rot_total,
            float(sign),
            use_v4,
            t_mag,
            t_sh1,
            t_sh2,
            h_mag,
            h_sh1,
            h_sh2,
            int(gx),
            int(bx),
            int(by),
            stream=eff_stream,
            ref=stream_ref,
            keep_tensors=(x, cos, sin, out),
        )
        if foreign_ext is not None:
            for buf in (x, cos, sin, out):
                _record_foreign_stream(buf, foreign_ext)


# ---------------------------------------------------------------------------
# 2. Fused QK-Norm+RoPE Forward & Analytic Backward (D <= 256)
# ---------------------------------------------------------------------------


def _qknr_fwd_spec(
    target: str,
    dt_io: str,
    dt_w: str,
    norm: str,
    unit_offset: bool,
    interleaved: bool,
    max_k: int,
    vec2: bool,
    pdl: bool,
) -> tuple[dict[str, Any], str]:
    dio = _check_rope_dt(dt_io, "dt_io")
    dw = _check_rope_dt(dt_w, "dt_w")
    norm_s = str(norm).strip().lower()
    if norm_s not in _QK_NORMS:
        raise ValueError(f"norm must be one of {_QK_NORMS}, got {norm!r}")
    mk = int(max_k)
    if mk not in (1, 2, 3, 4):
        raise ValueError(f"max_k must be in (1, 2, 3, 4), got {max_k}")
    ilv = bool(interleaved)
    use_v2 = bool(vec2) and ilv
    u_off = bool(unit_offset) and (norm_s == "rms")
    eff_dw = dw if norm_s == "rms" else "float32"
    use_pdl = bool(pdl) and supports_pdl(target)
    w_tag = f"_{_DT_TAG[eff_dw]}" if norm_s == "rms" else ""
    uo_tag = "_uo" if u_off else ""
    v2_tag = "" if (use_v2 or not ilv) else "_sc"
    name = f"w1a_qknr_fwd_{norm_s}{uo_tag}_{'ilv' if ilv else 'half'}_{_DT_TAG[dio]}{w_tag}_k{mk}{v2_tag}_pdl{int(use_pdl)}"
    return {
        "dt_io": dio,
        "dt_w": eff_dw,
        "norm": norm_s,
        "unit_offset": u_off,
        "interleaved": ilv,
        "max_k": mk,
        "vec2": use_v2,
        "pdl": use_pdl,
    }, name


def _qknr_bwd_spec(
    target: str,
    dt_x: str,
    dt_dy: str,
    dt_dx: str,
    dt_w: str,
    norm: str,
    unit_offset: bool,
    interleaved: bool,
    max_k: int,
    need_dw: bool,
    vec2: bool,
    pdl: bool,
) -> tuple[dict[str, Any], str]:
    dx_t = _check_rope_dt(dt_x, "dt_x")
    dy_t = _check_rope_dt(dt_dy, "dt_dy")
    ddx_t = _check_rope_dt(dt_dx, "dt_dx")
    dw_t = _check_rope_dt(dt_w, "dt_w")
    norm_s = str(norm).strip().lower()
    if norm_s not in _QK_NORMS:
        raise ValueError(f"norm must be one of {_QK_NORMS}, got {norm!r}")
    mk = int(max_k)
    if mk not in (1, 2, 3, 4):
        raise ValueError(f"max_k must be in (1, 2, 3, 4), got {max_k}")
    ilv = bool(interleaved)
    use_v2 = bool(vec2) and ilv
    u_off = bool(unit_offset) and (norm_s == "rms")
    eff_need_dw = bool(need_dw) and (norm_s == "rms")
    eff_dw = dw_t if norm_s == "rms" else "float32"
    use_pdl = bool(pdl) and supports_pdl(target)
    w_tag = f"_{_DT_TAG[eff_dw]}" if norm_s == "rms" else ""
    uo_tag = "_uo" if u_off else ""
    dw_tag = "_dw" if eff_need_dw else ""
    v2_tag = "" if (use_v2 or not ilv) else "_sc"
    name = (
        f"w1a_qknr_bwd_{norm_s}{uo_tag}{dw_tag}_{'ilv' if ilv else 'half'}_"
        f"{_DT_TAG[dx_t]}_{_DT_TAG[dy_t]}_{_DT_TAG[ddx_t]}{w_tag}_k{mk}{v2_tag}_pdl{int(use_pdl)}"
    )
    return {
        "dt_x": dx_t,
        "dt_dy": dy_t,
        "dt_dx": ddx_t,
        "dt_w": eff_dw,
        "norm": norm_s,
        "unit_offset": u_off,
        "interleaved": ilv,
        "max_k": mk,
        "need_dw": eff_need_dw,
        "vec2": use_v2,
        "pdl": use_pdl,
    }, name


def generate_qk_norm_rope_fwd_ptx(
    target: str,
    dt_io: str,
    *,
    dt_w: str = "float32",
    norm: str = "rms",
    unit_offset: bool = False,
    interleaved: bool = True,
    max_k: int = 2,
    vec2: bool = True,
    pdl: bool = True,
) -> tuple[str, str]:
    kw, name = _qknr_fwd_spec(str(target), dt_io, dt_w, norm, unit_offset, interleaved, max_k, vec2, pdl)
    return generate_cute_w1a_ptx("make_qk_norm_rope_fwd", factory_kwargs=kw, target=str(target), name=name)


def generate_qk_norm_rope_bwd_ptx(
    target: str,
    dt_x: str,
    dt_dy: str,
    dt_dx: str,
    *,
    dt_w: str = "float32",
    norm: str = "rms",
    unit_offset: bool = False,
    interleaved: bool = True,
    max_k: int = 2,
    need_dw: bool = True,
    vec2: bool = True,
    pdl: bool = True,
) -> tuple[str, str]:
    kw, name = _qknr_bwd_spec(
        str(target), dt_x, dt_dy, dt_dx, dt_w, norm, unit_offset, interleaved, max_k, need_dw, vec2, pdl
    )
    return generate_cute_w1a_ptx("make_qk_norm_rope_bwd", factory_kwargs=kw, target=str(target), name=name)


@cached_cubin(maxsize=128)
def compile_qk_norm_rope_fwd_cubin(
    target: str,
    dt_io: str,
    *,
    dt_w: str = "float32",
    norm: str = "rms",
    unit_offset: bool = False,
    interleaved: bool = True,
    max_k: int = 2,
    vec2: bool = True,
    pdl: bool = True,
    allow_spill: bool = False,
    lint: bool = True,
):
    kw, name = _qknr_fwd_spec(str(target), dt_io, dt_w, norm, unit_offset, interleaved, max_k, vec2, pdl)
    return compile_cute_w1a_cubin(
        "make_qk_norm_rope_fwd",
        factory_kwargs=kw,
        target=str(target),
        name=name,
        allow_spill=bool(allow_spill),
        lint=bool(lint),
    )


@cached_cubin(maxsize=128)
def compile_qk_norm_rope_bwd_cubin(
    target: str,
    dt_x: str,
    dt_dy: str,
    dt_dx: str,
    *,
    dt_w: str = "float32",
    norm: str = "rms",
    unit_offset: bool = False,
    interleaved: bool = True,
    max_k: int = 2,
    need_dw: bool = True,
    vec2: bool = True,
    pdl: bool = True,
    allow_spill: bool = False,
    lint: bool = True,
):
    kw, name = _qknr_bwd_spec(
        str(target), dt_x, dt_dy, dt_dx, dt_w, norm, unit_offset, interleaved, max_k, need_dw, vec2, pdl
    )
    return compile_cute_w1a_cubin(
        "make_qk_norm_rope_bwd",
        factory_kwargs=kw,
        target=str(target),
        name=name,
        allow_spill=bool(allow_spill),
        lint=bool(lint),
    )


@cached_cubin(maxsize=128)
def _get_qknr_fwd_cached(
    target: str,
    dt_io: str,
    dt_w: str,
    norm: str,
    unit_offset: bool,
    interleaved: bool,
    max_k: int,
    vec2: bool,
    pdl: bool,
    allow_spill: bool,
) -> tuple[_CuteAotKernel, bool]:
    kw, name = _qknr_fwd_spec(target, dt_io, dt_w, norm, unit_offset, interleaved, max_k, vec2, pdl)
    kern = load_cute_w1a_kernel(
        "make_qk_norm_rope_fwd", factory_kwargs=kw, target=target, name=name, pdl=kw["pdl"], allow_spill=allow_spill
    )
    return kern, bool(kw["vec2"])


@cached_cubin(maxsize=128)
def _get_qknr_bwd_cached(
    target: str,
    dt_x: str,
    dt_dy: str,
    dt_dx: str,
    dt_w: str,
    norm: str,
    unit_offset: bool,
    interleaved: bool,
    max_k: int,
    need_dw: bool,
    vec2: bool,
    pdl: bool,
    allow_spill: bool,
) -> tuple[_CuteAotKernel, bool]:
    kw, name = _qknr_bwd_spec(target, dt_x, dt_dy, dt_dx, dt_w, norm, unit_offset, interleaved, max_k, need_dw, vec2, pdl)
    kern = load_cute_w1a_kernel(
        "make_qk_norm_rope_bwd", factory_kwargs=kw, target=target, name=name, pdl=kw["pdl"], allow_spill=allow_spill
    )
    return kern, bool(kw["vec2"])


class _Vec2TaggedKernel:
    """Thin attribute wrapper exposing ``_sleek_vec2`` on cached QK-Norm+RoPE kernels."""

    __slots__ = ("_k", "_sleek_vec2", "artifact", "name", "target", "pdl")

    def __init__(self, k: _CuteAotKernel, vec2: bool) -> None:
        self._k = k
        self._sleek_vec2 = bool(vec2)
        self.artifact = k.artifact
        self.name = k.name
        self.target = k.target
        self.pdl = k.pdl

    def call(
        self,
        *args: Any,
        stream: Any = None,
        ref: Any = None,
        keep_tensors: tuple[Any, ...] = (),
    ) -> None:
        self._k.call(*args, stream=stream, ref=ref, keep_tensors=keep_tensors)


def get_qk_norm_rope_fwd_kernel(
    target: str | None,
    dt_io: str,
    *,
    dt_w: str = "float32",
    norm: str = "rms",
    unit_offset: bool = False,
    interleaved: bool = True,
    max_k: int = 2,
    vec2: bool = True,
    pdl: bool = True,
    allow_spill: bool = False,
) -> _Vec2TaggedKernel:
    tgt = str(resolve_target(target))
    norm_s = str(norm).strip().lower()
    use_pdl = bool(pdl) and supports_pdl(tgt)
    eff_dw = str(dt_w) if norm_s == "rms" else "float32"
    eff_uo = bool(unit_offset) and (norm_s == "rms")
    eff_v2 = bool(vec2) and bool(interleaved)
    kern, v2 = _get_qknr_fwd_cached(
        tgt, str(dt_io), eff_dw, norm_s, eff_uo, bool(interleaved), int(max_k), eff_v2, use_pdl, bool(allow_spill)
    )
    return _Vec2TaggedKernel(kern, v2)


def get_qk_norm_rope_bwd_kernels(
    target: str | None,
    dt_x: str,
    dt_dy: str,
    dt_dx: str,
    *,
    dt_w: str = "float32",
    dt_dw: str | None = None,
    norm: str = "rms",
    unit_offset: bool = False,
    interleaved: bool = True,
    max_k: int = 2,
    need_dw: bool = True,
    vec2: bool = True,
    pdl: bool = True,
    allow_spill: bool = False,
) -> tuple[_Vec2TaggedKernel, Any | None]:
    tgt = str(resolve_target(target))
    norm_s = str(norm).strip().lower()
    use_pdl = bool(pdl) and supports_pdl(tgt)
    eff_dw = str(dt_w) if norm_s == "rms" else "float32"
    eff_uo = bool(unit_offset) and (norm_s == "rms")
    eff_need_dw = bool(need_dw) and (norm_s == "rms")
    eff_v2 = bool(vec2) and bool(interleaved)
    kern, v2 = _get_qknr_bwd_cached(
        tgt,
        str(dt_x),
        str(dt_dy),
        str(dt_dx),
        eff_dw,
        norm_s,
        eff_uo,
        bool(interleaved),
        int(max_k),
        eff_need_dw,
        eff_v2,
        use_pdl,
        bool(allow_spill),
    )
    nk_bwd = _Vec2TaggedKernel(kern, v2)
    if not eff_need_dw:
        return nk_bwd, None
    eff_dt_dw = str(eff_dw if dt_dw is None else dt_dw)
    nk_red = load_native_kernel(
        ("partial_dw_reduce", tgt, eff_dt_dw),
        compile_partial_dw_reduce_cubin,
        tgt,
        eff_dt_dw,
        bool(allow_spill),
    )
    return nk_bwd, nk_red


def launch_qk_norm_rope_fwd(
    q: Any,
    k: Any,
    cos: Any,
    sin: Any,
    q_out: Any,
    k_out: Any,
    *,
    q_weight: Any | None = None,
    k_weight: Any | None = None,
    norm: str = "rms",
    eps: float = 1e-6,
    unit_offset: bool = False,
    interleaved: bool = True,
    rotary_dim: int | None = None,
    nk: Any | None = None,
    target: str | None = None,
    stream: Any = None,
    pdl: bool = True,
) -> None:
    """Launch single-kernel fused CuTe-AOT PDL ``qk_norm_rope`` forward for Q and K."""
    b_dim, hq_dim, t_dim, d_dim = (int(v) for v in q.shape)
    hk_dim = int(k.shape[1])
    h_cos = int(cos.shape[1])
    mq = b_dim * hq_dim * t_dim
    mk = b_dim * hk_dim * t_dim
    if mq + mk <= 0 or d_dim <= 0:
        return
    d_rot = d_dim if rotary_dim is None else int(rotary_dim)
    if d_rot != 2 * h_cos or d_rot > d_dim:
        raise ValueError(f"launch_qk_norm_rope_fwd: rotary_dim={d_rot} incompatible with H_cos={h_cos}, D={d_dim}")

    norm_s = str(norm).strip().lower()
    if norm_s == "l2" and (q_weight is not None or k_weight is not None):
        raise ValueError("launch_qk_norm_rope_fwd: q_weight/k_weight not supported when norm='l2'")
    dt_q = dtype_name(q)
    dt_k = dtype_name(k)
    dt_qw = dtype_name(q_weight) if q_weight is not None else None
    dt_kw = dtype_name(k_weight) if k_weight is not None else None
    ilv = bool(interleaved)
    max_k_v = qk_norm_rope_max_k(d_dim)
    tgt = str(resolve_target(target))
    use_pdl = bool(pdl) and supports_pdl(tgt)
    norm_scale = (1.0 / float(d_dim)) if norm_s == "rms" else 1.0

    q_ptr = int(q.data_ptr())
    k_ptr = int(k.data_ptr())
    cos_ptr = int(cos.data_ptr())
    sin_ptr = int(sin.data_ptr())
    qo_ptr = int(q_out.data_ptr())
    ko_ptr = int(k_out.data_ptr())
    qw_ptr = int(q_weight.data_ptr()) if q_weight is not None else 0
    kw_ptr = int(k_weight.data_ptr()) if k_weight is not None else 0
    ptr_or = q_ptr | k_ptr | qo_ptr | ko_ptr | qw_ptr | kw_ptr
    use_vec2 = ilv and ((d_dim % 2) == 0) and ((ptr_or & 7) == 0)

    live_tensors: list[tuple[str, Any]] = [
        ("q", q),
        ("k", k),
        ("cos", cos),
        ("sin", sin),
        ("q_weight", q_weight),
        ("k_weight", k_weight),
        ("q_out", q_out),
        ("k_out", k_out),
    ]
    stream_ref = _pick_stream_ref(live_tensors)
    eff_stream = resolve_stream(ref=stream_ref, stream=stream)

    same_w_dt = (dt_qw is None) or (dt_kw is None) or (dt_qw == dt_kw)
    if dt_q == dt_k and same_w_dt:
        eff_dw = dt_qw or dt_kw or "float32"
        nk_ok = nk is not None and (not bool(getattr(nk, "_sleek_vec2", False)) or use_vec2)
        eff_nk = (
            nk
            if nk_ok
            else get_qk_norm_rope_fwd_kernel(
                tgt,
                dt_q,
                dt_w=eff_dw,
                norm=norm_s,
                unit_offset=unit_offset,
                interleaved=ilv,
                max_k=max_k_v,
                vec2=use_vec2,
                pdl=use_pdl,
            )
        )
        gx = (mq + mk + 3) // 4
        if isinstance(eff_nk, (_CuteAotKernel, _Vec2TaggedKernel)):
            eff_nk.call(
                q_ptr,
                k_ptr,
                cos_ptr,
                sin_ptr,
                qw_ptr,
                kw_ptr,
                qo_ptr,
                ko_ptr,
                mq,
                mk,
                t_dim,
                d_dim,
                h_cos,
                float(eps),
                float(norm_scale),
                int(gx),
                stream=eff_stream,
                ref=stream_ref,
                keep_tensors=(q, k, cos, sin, q_weight, k_weight, q_out, k_out),
            )
            return
        with _allocation_stream(stream_ref, eff_stream) as foreign_ext:
            eff_nk.call(
                q_ptr,
                k_ptr,
                cos_ptr,
                sin_ptr,
                qw_ptr,
                kw_ptr,
                qo_ptr,
                ko_ptr,
                mq,
                mk,
                t_dim,
                d_dim,
                h_cos,
                float(eps),
                float(norm_scale),
                int(gx),
                stream=eff_stream,
                ref=stream_ref,
                keep_tensors=(q, k, cos, sin, q_weight, k_weight, q_out, k_out),
            )
            if foreign_ext is not None:
                for _, buf in live_tensors:
                    _record_foreign_stream(buf, foreign_ext)
        return

    for is_k, xp, op_p, wp, m_rows, dt_x, dt_wt, x_t, o_t, w_t in (
        (False, q_ptr, qo_ptr, qw_ptr, mq, dt_q, dt_qw or "float32", q, q_out, q_weight),
        (True, k_ptr, ko_ptr, kw_ptr, mk, dt_k, dt_kw or "float32", k, k_out, k_weight),
    ):
        if m_rows <= 0:
            continue
        nk_b = get_qk_norm_rope_fwd_kernel(
            tgt,
            dt_x,
            dt_w=dt_wt,
            norm=norm_s,
            unit_offset=unit_offset,
            interleaved=ilv,
            max_k=max_k_v,
            vec2=use_vec2,
            pdl=use_pdl,
        )
        gx = (m_rows + 3) // 4
        nk_b.call(
            0 if is_k else xp,
            xp if is_k else 0,
            cos_ptr,
            sin_ptr,
            0 if is_k else wp,
            wp if is_k else 0,
            0 if is_k else op_p,
            op_p if is_k else 0,
            0 if is_k else m_rows,
            m_rows if is_k else 0,
            t_dim,
            d_dim,
            h_cos,
            float(eps),
            float(norm_scale),
            int(gx),
            stream=eff_stream,
            ref=stream_ref,
            keep_tensors=(x_t, cos, sin, w_t, o_t),
        )


def launch_qk_norm_rope_bwd(
    q: Any,
    k: Any,
    cos: Any,
    sin: Any,
    *,
    q_weight: Any | None = None,
    k_weight: Any | None = None,
    d_q_out: Any | None = None,
    d_k_out: Any | None = None,
    d_q: Any | None = None,
    d_k: Any | None = None,
    d_q_weight: Any | None = None,
    d_k_weight: Any | None = None,
    dwq_part: Any | None = None,
    dwk_part: Any | None = None,
    gx_q: int | None = None,
    gx_k: int | None = None,
    norm: str = "rms",
    eps: float = 1e-6,
    unit_offset: bool = False,
    interleaved: bool = True,
    rotary_dim: int | None = None,
    nk_bwd: Any | None = None,
    nk_red_q: Any | None = None,
    nk_red_k: Any | None = None,
    target: str | None = None,
    num_sms: int | None = None,
    stream: Any = None,
    pdl: bool = True,
) -> None:
    """Launch fused CuTe-AOT PDL ``qk_norm_rope`` backward + deterministic 2-stage ``d_weight`` reduction."""
    b_dim, hq_dim, t_dim, d_dim = (int(v) for v in q.shape)
    hk_dim = int(k.shape[1])
    h_cos = int(cos.shape[1])
    mq = b_dim * hq_dim * t_dim
    mk = b_dim * hk_dim * t_dim
    d_rot = d_dim if rotary_dim is None else int(rotary_dim)
    if d_rot != 2 * h_cos or d_rot > d_dim:
        raise ValueError(f"launch_qk_norm_rope_bwd: rotary_dim={d_rot} incompatible with H_cos={h_cos}, D={d_dim}")

    norm_s = str(norm).strip().lower()
    if norm_s == "l2" and (q_weight is not None or k_weight is not None or d_q_weight is not None or d_k_weight is not None):
        raise ValueError("launch_qk_norm_rope_bwd: weights/d_weights not supported when norm='l2'")

    all_live: list[tuple[str, Any]] = [
        ("q", q),
        ("k", k),
        ("cos", cos),
        ("sin", sin),
        ("q_weight", q_weight),
        ("k_weight", k_weight),
        ("d_q_out", d_q_out),
        ("d_k_out", d_k_out),
        ("d_q", d_q),
        ("d_k", d_k),
        ("d_q_weight", d_q_weight),
        ("d_k_weight", d_k_weight),
        ("dwq_part", dwq_part),
        ("dwk_part", dwk_part),
    ]
    stream_ref = _pick_stream_ref(all_live)
    eff_stream = resolve_stream(ref=stream_ref, stream=stream)

    active_q = d_q_out is not None and (d_q is not None or d_q_weight is not None) and mq > 0
    active_k = d_k_out is not None and (d_k is not None or d_k_weight is not None) and mk > 0
    if d_q_out is None or d_k_out is None:
        zero_targets: list[Any] = []
        if d_q_out is None:
            if d_q is not None:
                zero_targets.append(d_q)
            if d_q_weight is not None:
                zero_targets.append(d_q_weight)
        if d_k_out is None:
            if d_k is not None:
                zero_targets.append(d_k)
            if d_k_weight is not None:
                zero_targets.append(d_k_weight)
        for zt in zero_targets:
            with _allocation_stream(zt, eff_stream) as foreign_ext:
                zt.fill_(0.0)
                _record_foreign_stream(zt, foreign_ext)
    if not active_q and not active_k:
        return

    ilv = bool(interleaved)
    max_k_v = qk_norm_rope_max_k(d_dim)
    tgt = str(resolve_target(target))
    use_pdl = bool(pdl) and supports_pdl(tgt)
    norm_scale = (1.0 / float(d_dim)) if norm_s == "rms" else 1.0

    need_dwq = active_q and (d_q_weight is not None)
    need_dwk = active_k and (d_k_weight is not None)
    if need_dwq and dwq_part is None:
        raise ValueError("launch_qk_norm_rope_bwd requires pre-allocated dwq_part scratch when d_q_weight is provided")
    if need_dwk and dwk_part is None:
        raise ValueError("launch_qk_norm_rope_bwd requires pre-allocated dwk_part scratch when d_k_weight is provided")

    eff_gx_q = (
        0
        if not active_q
        else (
            int(gx_q)
            if gx_q is not None
            else (int(dwq_part.shape[0]) if need_dwq else qk_norm_rope_bwd_gx(mq, need_dw=False, target=tgt, num_sms=num_sms))
        )
    )
    eff_gx_k = (
        0
        if not active_k
        else (
            int(gx_k)
            if gx_k is not None
            else (int(dwk_part.shape[0]) if need_dwk else qk_norm_rope_bwd_gx(mk, need_dw=False, target=tgt, num_sms=num_sms))
        )
    )

    q_ptr = int(q.data_ptr())
    k_ptr = int(k.data_ptr())
    cos_ptr = int(cos.data_ptr())
    sin_ptr = int(sin.data_ptr())
    qw_ptr = int(q_weight.data_ptr()) if q_weight is not None else 0
    kw_ptr = int(k_weight.data_ptr()) if k_weight is not None else 0
    dqo_ptr = int(d_q_out.data_ptr()) if d_q_out is not None else 0
    dko_ptr = int(d_k_out.data_ptr()) if d_k_out is not None else 0
    dq_ptr = int(d_q.data_ptr()) if d_q is not None else 0
    dk_ptr = int(d_k.data_ptr()) if d_k is not None else 0
    dwqp_ptr = int(dwq_part.data_ptr()) if dwq_part is not None else 0
    dwkp_ptr = int(dwk_part.data_ptr()) if dwk_part is not None else 0

    ptr_or = q_ptr | k_ptr | qw_ptr | kw_ptr | dqo_ptr | dko_ptr | dq_ptr | dk_ptr | dwqp_ptr | dwkp_ptr
    use_vec2 = ilv and ((d_dim % 2) == 0) and ((ptr_or & 7) == 0)

    def _branch_dts(is_k: bool) -> tuple[str, str, str, str]:
        x_t = k if is_k else q
        dy_t = d_k_out if is_k else d_q_out
        dx_t = d_k if is_k else d_q
        w_t = k_weight if is_k else q_weight
        dtx = dtype_name(x_t)
        dtdy = dtype_name(dy_t) if dy_t is not None else dtx
        dtdx = dtype_name(dx_t) if dx_t is not None else dtdy
        dtw = dtype_name(w_t) if w_t is not None else "float32"
        return dtx, dtdy, dtdx, dtw

    q_dts = _branch_dts(False) if active_q else None
    k_dts = _branch_dts(True) if active_k else None
    can_fuse = (not active_q) or (not active_k) or (q_dts == k_dts)

    with _allocation_stream(stream_ref, eff_stream) as foreign_ext:
        stage1_self_recorded = False
        if can_fuse:
            dtx, dtdy, dtdx, dtw = q_dts if q_dts is not None else k_dts  # type: ignore[misc]
            any_dw = need_dwq or need_dwk
            nk_ok = nk_bwd is not None and (not bool(getattr(nk_bwd, "_sleek_vec2", False)) or use_vec2)
            if not nk_ok:
                nk_bwd, _ = get_qk_norm_rope_bwd_kernels(
                    tgt,
                    dtx,
                    dtdy,
                    dtdx,
                    dt_w=dtw,
                    norm=norm_s,
                    unit_offset=unit_offset,
                    interleaved=ilv,
                    max_k=max_k_v,
                    need_dw=any_dw,
                    vec2=use_vec2,
                    pdl=use_pdl,
                )
            stage1_self_recorded = isinstance(nk_bwd, (_CuteAotKernel, _Vec2TaggedKernel))
            nk_bwd.call(
                q_ptr if active_q else 0,
                k_ptr if active_k else 0,
                cos_ptr,
                sin_ptr,
                qw_ptr if active_q else 0,
                kw_ptr if active_k else 0,
                dqo_ptr if active_q else 0,
                dko_ptr if active_k else 0,
                dq_ptr if active_q else 0,
                dk_ptr if active_k else 0,
                dwqp_ptr if need_dwq else 0,
                dwkp_ptr if need_dwk else 0,
                mq if active_q else 0,
                mk if active_k else 0,
                eff_gx_q,
                eff_gx_k,
                t_dim,
                d_dim,
                h_cos,
                float(eps),
                float(norm_scale),
                int(eff_gx_q + eff_gx_k),
                stream=eff_stream,
                ref=stream_ref,
                keep_tensors=(
                    q if active_q else None,
                    k if active_k else None,
                    cos,
                    sin,
                    q_weight if active_q else None,
                    k_weight if active_k else None,
                    d_q_out if active_q else None,
                    d_k_out if active_k else None,
                    d_q if active_q else None,
                    d_k if active_k else None,
                    dwq_part if need_dwq else None,
                    dwk_part if need_dwk else None,
                ),
            )
        else:
            assert q_dts is not None and k_dts is not None
            stage1_self_recorded = True
            for is_k, b_dts, b_gx, b_m, b_ndw in (
                (False, q_dts, eff_gx_q, mq, need_dwq),
                (True, k_dts, eff_gx_k, mk, need_dwk),
            ):
                dtx, dtdy, dtdx, dtw = b_dts
                nk_b, _ = get_qk_norm_rope_bwd_kernels(
                    tgt,
                    dtx,
                    dtdy,
                    dtdx,
                    dt_w=dtw,
                    norm=norm_s,
                    unit_offset=unit_offset,
                    interleaved=ilv,
                    max_k=max_k_v,
                    need_dw=b_ndw,
                    vec2=use_vec2,
                    pdl=use_pdl,
                )
                nk_b.call(
                    0 if is_k else q_ptr,
                    k_ptr if is_k else 0,
                    cos_ptr,
                    sin_ptr,
                    0 if is_k else qw_ptr,
                    kw_ptr if is_k else 0,
                    0 if is_k else dqo_ptr,
                    dko_ptr if is_k else 0,
                    0 if is_k else dq_ptr,
                    dk_ptr if is_k else 0,
                    dwqp_ptr if (not is_k and need_dwq) else 0,
                    dwkp_ptr if (is_k and need_dwk) else 0,
                    0 if is_k else b_m,
                    b_m if is_k else 0,
                    0 if is_k else b_gx,
                    b_gx if is_k else 0,
                    t_dim,
                    d_dim,
                    h_cos,
                    float(eps),
                    float(norm_scale),
                    int(b_gx),
                    stream=eff_stream,
                    ref=stream_ref,
                    keep_tensors=(
                        k if is_k else q,
                        cos,
                        sin,
                        k_weight if is_k else q_weight,
                        d_k_out if is_k else d_q_out,
                        d_k if is_k else d_q,
                        dwk_part if (is_k and need_dwk) else (dwq_part if (not is_k and need_dwq) else None),
                    ),
                )

        # Stage 2: deterministic ascending CTA-partial reduction -> d_q_weight / d_k_weight
        red_gx = (d_dim + 255) // 256
        if need_dwq:
            assert dwq_part is not None and d_q_weight is not None
            eff_rq = nk_red_q
            if eff_rq is None:
                dt_dqw = dtype_name(d_q_weight)
                eff_rq = load_native_kernel(
                    ("partial_dw_reduce", tgt, dt_dqw), compile_partial_dw_reduce_cubin, tgt, dt_dqw, False
                )
            eff_rq.launch(
                (red_gx, 1, 1),
                (256, 1, 1),
                [dwq_part, d_q_weight, ("u32", eff_gx_q), ("u32", d_dim)],
                stream=eff_stream,
                pdl=use_pdl,
            )
        if need_dwk:
            assert dwk_part is not None and d_k_weight is not None
            eff_rk = nk_red_k
            if eff_rk is None:
                dt_dkw = dtype_name(d_k_weight)
                eff_rk = load_native_kernel(
                    ("partial_dw_reduce", tgt, dt_dkw), compile_partial_dw_reduce_cubin, tgt, dt_dkw, False
                )
            eff_rk.launch(
                (red_gx, 1, 1),
                (256, 1, 1),
                [dwk_part, d_k_weight, ("u32", eff_gx_k), ("u32", d_dim)],
                stream=eff_stream,
                pdl=use_pdl,
            )

        if foreign_ext is not None:
            if stage1_self_recorded:
                for buf in (
                    d_q_weight if need_dwq else None,
                    d_k_weight if need_dwk else None,
                ):
                    _record_foreign_stream(buf, foreign_ext)
            else:
                for buf in (
                    q if active_q else None,
                    k if active_k else None,
                    cos,
                    sin,
                    q_weight if active_q else None,
                    k_weight if active_k else None,
                    d_q_out if active_q else None,
                    d_k_out if active_k else None,
                    d_q if active_q else None,
                    d_k if active_k else None,
                    d_q_weight if need_dwq else None,
                    d_k_weight if need_dwk else None,
                    dwq_part if need_dwq else None,
                    dwk_part if need_dwk else None,
                ):
                    _record_foreign_stream(buf, foreign_ext)


__all__ = [
    "compile_qk_norm_rope_bwd_cubin",
    "compile_qk_norm_rope_fwd_cubin",
    "compile_rope_cubin",
    "generate_qk_norm_rope_bwd_ptx",
    "generate_qk_norm_rope_fwd_ptx",
    "generate_rope_ptx",
    "get_qk_norm_rope_bwd_kernels",
    "get_qk_norm_rope_fwd_kernel",
    "get_rope_kernel",
    "launch_qk_norm_rope_bwd",
    "launch_qk_norm_rope_fwd",
    "launch_rope",
    "qk_norm_rope_bwd_gx",
    "qk_norm_rope_max_k",
]
