# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""The low-precision attention variants: one table of their parameters, read when the graph is built."""

from __future__ import annotations

from ..base import dt

# Hosted catalog ops supported by the `attention` family (2-D strided hosted ABI, zero JIT on l6-1800).
LOWP_SPECS: dict[str, dict] = {
    "lowp_fwd": dict(
        mode="forward", acc_s=True, acc_o=True, br=64,
        q_dt=dt.f16, k_dt=dt.f16, v_dt=dt.f16, out_dt=dt.bf16,
        has_mx_row=False, has_bounds=False, has_window_scalar=True,
        desc="causal D=64 FP16-MMA forward with optional sliding window (BF16 O + FP32 LSE)",
    ),
    "lowp_fwd_train": dict(
        mode="forward", acc_s=True, acc_o=True, br=64,
        q_dt=dt.f16, k_dt=dt.f16, v_dt=dt.f16, out_dt=dt.bf16,
        has_mx_row=True, has_bounds=True, has_window_scalar=False,
        fixed_t=1024, fixed_h=12, fixed_qkv_stride=2304, fixed_o_stride=768,
        fixed_scale=0.125,
        desc="l6-1800 training forward: packed FP16 Q/K/V, BF16 O + FP32 LSE + E4M3 row image + doc bounds (T=1024, H=12)",
    ),
    "lowp_fwd_eval": dict(
        mode="forward", acc_s=True, acc_o=True, br=64,
        q_dt=dt.f16, k_dt=dt.f16, v_dt=dt.bf16, out_dt=dt.bf16,
        has_mx_row=False, has_bounds=True, has_window_scalar=False,
        fixed_t=1024, fixed_h=12, fixed_qkv_stride=2304, fixed_o_stride=768,
        fixed_scale=0.125,
        desc="l6-1800 eval forward: packed FP16 Q/K + BF16 V, BF16 O + FP32 LSE + doc bounds (T=1024, H=12)",
    ),
    "lowp_dq": dict(
        mode="dq_saved", acc_s=True, acc_o=True, br=64,
        q_dt=dt.f16, k_dt=dt.f16, v_dt=dt.f16, out_dt=dt.bf16, do_dt=dt.bf16, dq_dt=dt.bf16,
        has_dq=True, has_rope=False, has_mx=False, has_o_col=False, has_qk_rstd=False,
        has_bounds=False, has_window_scalar=True,
        desc="causal D=64 FP16-MMA backward dQ + delta with 2-group V/K cp.async overlap",
    ),
    "lowp_dq_train": dict(
        mode="dq_saved", acc_s=True, acc_o=True, br=64,
        q_dt=dt.f16, k_dt=dt.f16, v_dt=dt.f16, out_dt=dt.bf16, do_dt=dt.bf16, dq_dt=None,
        has_dq=False, has_rope=True, has_mx=True, has_o_col=True, has_qk_rstd=True,
        has_bounds=True, has_window_scalar=False,
        fixed_t=1024, fixed_h=12, fixed_qkv_stride=2304, fixed_o_stride=768,
        fixed_rstd_stride=36, fixed_scale=0.125, fixed_grad_factor=2.0 ** -15,
        desc="l6-1800 training dQ: QK-norm VJP + RoPE transpose + dQKV MX images + O col MX image + doc bounds (T=1024, H=12)",
    ),
    "lowp_dkdv": dict(
        mode="dkdv", acc_s=True, acc_o=True, br=64,
        q_dt=dt.f16, k_dt=dt.f16, v_dt=dt.f16, out_dt=dt.bf16, do_dt=dt.bf16, dk_dt=dt.bf16, dv_dt=dt.bf16,
        has_dkdv=True, has_rope=False, has_mx=False, has_dv_gain=False, has_qk_rstd=False,
        has_bounds=False, has_window_scalar=True,
        desc="causal D=64 FP16-MMA backward dK/dV",
    ),
    "lowp_dkdv_train": dict(
        mode="dkdv", acc_s=True, acc_o=True, br=64,
        q_dt=dt.f16, k_dt=dt.f16, v_dt=dt.f16, out_dt=dt.bf16, do_dt=dt.bf16, dk_dt=None, dv_dt=None,
        has_dkdv=False, has_rope=True, has_mx=True, has_dv_gain=False, has_qk_rstd=True,
        has_bounds=True, has_window_scalar=False,
        fixed_t=1024, fixed_h=12, fixed_qkv_stride=2304, fixed_o_stride=768,
        fixed_rstd_stride=36, fixed_scale=0.125, fixed_grad_factor=2.0 ** -15,
        desc="l6-1800 training dK/dV (non-VE layers): QK-norm VJP + RoPE transpose + dQKV MX images + doc bounds (T=1024, H=12)",
    ),
    "lowp_dkdv_train_ve": dict(
        mode="dkdv", acc_s=True, acc_o=True, br=64,
        q_dt=dt.f16, k_dt=dt.f16, v_dt=dt.f16, out_dt=dt.bf16, do_dt=dt.bf16, dk_dt=dt.bf16, dv_dt=dt.bf16,
        has_dkdv=True, has_rope=True, has_mx=True, has_dv_gain=True, has_qk_rstd=True,
        has_bounds=True, has_window_scalar=False,
        fixed_t=1024, fixed_h=12, fixed_qkv_stride=2304, fixed_o_stride=768,
        fixed_rstd_stride=36, fixed_scale=0.125, fixed_grad_factor=2.0 ** -15,
        desc="l6-1800 training dK/dV (VE layers): BF16 dK/dV + dv_gain + QK-norm VJP + RoPE + MX images + doc bounds (T=1024, H=12)",
    ),
}

_DT_TO_TAG = {dt.f16: "f16", dt.bf16: "bf16", None: "none"}
_TAG_TO_DT = {v: k for k, v in _DT_TO_TAG.items()}


def encode_lowp_spec(
    *,
    mode: str,
    q_dt=dt.f16,
    k_dt=dt.f16,
    v_dt=dt.f16,
    out_dt=dt.bf16,
    do_dt=dt.bf16,
    dq_dt=None,
    dk_dt=None,
    dv_dt=None,
    has_mx_row: bool = False,
    has_dq: bool = False,
    has_dkdv: bool = False,
    has_rope: bool = False,
    has_mx: bool = False,
    has_o_col: bool = False,
    has_dv_gain: bool = False,
    has_qk_rstd: bool = False,
    has_bounds: bool = False,
    has_window_scalar: bool = True,
    acc_s: bool = True,
    acc_o: bool = True,
    br: int = 64,
) -> str:
    """Encode an arbitrary D=64 low-precision attention specialization into a canonical pure-Python op string."""
    parts = [
        f"q={_DT_TO_TAG[q_dt]}",
        f"k={_DT_TO_TAG[k_dt]}",
        f"v={_DT_TO_TAG[v_dt]}",
        f"o={_DT_TO_TAG[out_dt]}",
        f"do={_DT_TO_TAG[do_dt]}",
        f"dq={_DT_TO_TAG[dq_dt]}",
        f"dk={_DT_TO_TAG[dk_dt]}",
        f"dv={_DT_TO_TAG[dv_dt]}",
        f"mxr={int(bool(has_mx_row))}",
        f"hdq={int(bool(has_dq))}",
        f"hdk={int(bool(has_dkdv))}",
        f"rp={int(bool(has_rope))}",
        f"mx={int(bool(has_mx))}",
        f"oc={int(bool(has_o_col))}",
        f"dvg={int(bool(has_dv_gain))}",
        f"qr={int(bool(has_qk_rstd))}",
        f"b={int(bool(has_bounds))}",
        f"w={int(bool(has_window_scalar))}",
        f"as={int(bool(acc_s))}",
        f"ao={int(bool(acc_o))}",
        f"br={int(br)}",
    ]
    return f"lowp_dyn:{mode}:" + ",".join(parts)


def parse_lowp_spec(op: str) -> dict:
    """Resolve either a static ``LOWP_SPECS`` key or a ``lowp_dyn:...`` specialization into a spec dict."""
    if op in LOWP_SPECS:
        return LOWP_SPECS[op]
    if not op.startswith("lowp_dyn:"):
        raise KeyError(f"unknown lowp attention op {op!r}")
    _, mode, body = op.split(":", 2)
    kv = dict(item.split("=", 1) for item in body.split(",") if item)
    return dict(
        mode=mode,
        acc_s=bool(int(kv["as"])),
        acc_o=bool(int(kv["ao"])),
        br=int(kv["br"]),
        q_dt=_TAG_TO_DT[kv["q"]],
        k_dt=_TAG_TO_DT[kv["k"]],
        v_dt=_TAG_TO_DT[kv["v"]],
        out_dt=_TAG_TO_DT[kv["o"]],
        do_dt=_TAG_TO_DT[kv["do"]],
        dq_dt=_TAG_TO_DT[kv["dq"]],
        dk_dt=_TAG_TO_DT[kv["dk"]],
        dv_dt=_TAG_TO_DT[kv["dv"]],
        has_mx_row=bool(int(kv["mxr"])),
        has_dq=bool(int(kv["hdq"])),
        has_dkdv=bool(int(kv["hdk"])),
        has_rope=bool(int(kv["rp"])),
        has_mx=bool(int(kv["mx"])),
        has_o_col=bool(int(kv["oc"])),
        has_dv_gain=bool(int(kv["dvg"])),
        has_qk_rstd=bool(int(kv["qr"])),
        has_bounds=bool(int(kv["b"])),
        has_window_scalar=bool(int(kv["w"])),
        desc=f"general D=64 low-precision attention ({mode})",
    )


def lowp_attention_program(name: str, op_name: str):
    """Build a typed opaque D=64 low-precision FlashAttention ``@kernel`` with real inputs/outputs."""
    import inspect
    from ..expr import ex
    from ..lang import BF16, E4M3, F16, F32, I32, U8
    from ..mathform import dims, kernel

    spec = parse_lowp_spec(op_name)
    mode = spec["mode"]
    dt_map = {dt.bf16: BF16, dt.f16: F16, dt.f32: F32, dt.i32: I32, dt.u8: U8, dt.e4m3: E4M3}

    BT, HD, BH, T, SFR, HD3, SFC, OSC, H2, C2, D32, K1 = dims(
        BT=None, HD=None, BH=None, T=None, SFR=None, HD3=None,
        SFC=None, OSC=None, H2=None, C2=2, D32=32, K1=1,
    )

    in_params: list[tuple[str, object]] = [
        ("q", dt_map[spec["q_dt"]][BT, HD]),
        ("k", dt_map[spec["k_dt"]][BT, HD]),
        ("v", dt_map[spec["v_dt"]][BT, HD]),
    ]
    out_specs: list[tuple[str, object]] = []

    if mode == "forward":
        out_specs.append(("out", dt_map[spec["out_dt"]][BT, HD]))
        out_specs.append(("lse", F32[BH, T]))
        if spec.get("has_mx_row"):
            out_specs.append(("mx_qr", E4M3[BT, HD]))
            out_specs.append(("mx_sfr", U8[SFR]))
    elif mode == "dq_saved":
        in_params.append(("out", dt_map[spec["out_dt"]][BT, HD]))
        in_params.append(("lse", F32[BH, T]))
        in_params.append(("do", dt_map[spec["do_dt"]][BT, HD]))
        out_specs.append(("delta", F32[BH, T]))
        if spec.get("has_dq"):
            out_specs.append(("dq", dt_map[spec["dq_dt"]][BT, HD]))
        if spec.get("has_rope"):
            in_params.append(("cos", F32[T, D32]))
            in_params.append(("sin", F32[T, D32]))
        if spec.get("has_mx"):
            out_specs.append(("mx_qr", E4M3[BT, HD3]))
            out_specs.append(("mx_sfr", U8[SFR]))
            out_specs.append(("mx_qc", E4M3[BT, HD3]))
            out_specs.append(("mx_sfc", U8[SFC]))
        if spec.get("has_o_col"):
            out_specs.append(("o_qc", E4M3[BT, HD]))
            out_specs.append(("o_sc", U8[OSC]))
        if spec.get("has_qk_rstd"):
            in_params.append(("qk_rstd", F32[BT, H2]))
    elif mode == "dkdv":
        in_params.append(("lse", F32[BH, T]))
        in_params.append(("do", dt_map[spec["do_dt"]][BT, HD]))
        in_params.append(("delta", F32[BH, T]))
        if spec.get("has_dkdv"):
            out_specs.append(("dk", dt_map[spec["dk_dt"]][BT, HD]))
            out_specs.append(("dv", dt_map[spec["dv_dt"]][BT, HD]))
        if spec.get("has_rope"):
            in_params.append(("cos", F32[T, D32]))
            in_params.append(("sin", F32[T, D32]))
        if spec.get("has_mx"):
            out_specs.append(("mx_qr", E4M3[BT, HD3]))
            out_specs.append(("mx_sfr", U8[SFR]))
            out_specs.append(("mx_qc", E4M3[BT, HD3]))
            out_specs.append(("mx_sfc", U8[SFC]))
        if spec.get("has_dv_gain"):
            in_params.append(("dv_gain", F32[K1]))
        if spec.get("has_qk_rstd"):
            in_params.append(("qk_rstd", F32[BT, H2]))
    else:
        raise ValueError(f"unknown lowp attention mode {mode!r}")

    if spec.get("has_bounds"):
        in_params.append(("bounds", I32[BT, C2]))

    in_params.extend([
        ("batch_size", I32.scalar),
        ("t_len", I32.scalar),
        ("h_q", I32.scalar),
        ("scale", F32.scalar),
    ])
    if mode in ("dq_saved", "dkdv"):
        in_params.append(("grad_factor", F32.scalar))
    if spec.get("has_window_scalar", False):
        in_params.append(("window", I32.scalar))

    def _lowp_kernel(*args):
        return ex.lowp_attention(
            mode,
            op_name=op_name,
            spec=spec,
            inputs=args,
            out_specs=tuple(out_specs),
        )

    _lowp_kernel.__signature__ = inspect.Signature([
        inspect.Parameter(pn, inspect.Parameter.POSITIONAL_OR_KEYWORD, annotation=ann)
        for pn, ann in in_params
    ])
    return kernel(name=name)(_lowp_kernel)
