# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Single shared pure-NumPy probe generator & Sleek CUDA execution helper.

Used identically by:
  - ``scripts/digest_ledger.py``
  - ``sleek.remote.bundle`` (desk-vs-B200/B300 digest comparison)
  - ``sleek.dsl._verify`` (torch-free local GPU verification)

Zero PyTorch imports. Every program gets one canonical deterministic seed derived from its name
(unless overridden), valid domain-compliant inputs, and SHA-256 input & output digests.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .._core.base import dt
from .._core.plan.core import make_plan
from .._device.manifest import program_abi
from .._oracle import formats as F
from .._oracle.interp import fmt_of


def default_probe_seed(program_name: str) -> int:
    """Deterministic canonical probe seed derived from ``program_name``."""
    return int(hashlib.sha256(f"sleek-probe-v1:{program_name}".encode("utf-8")).hexdigest()[:8], 16) % (2**31 - 1)


def bf16_bits_u16(f32_arr: np.ndarray) -> np.ndarray:
    a = np.ascontiguousarray(f32_arr, dtype=np.float32)
    u32 = a.view(np.uint32)
    return ((u32 + np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)).astype(np.uint16)


def bf16_u16_to_f32(u16_arr: np.ndarray) -> np.ndarray:
    return (np.ascontiguousarray(u16_arr, dtype=np.uint16).astype(np.uint32) << np.uint32(16)).view(np.float32)


def compute_input_digest(inputs: dict[str, np.ndarray], scalars: dict[str, int | float]) -> str:
    h = hashlib.sha256()
    for k in sorted(inputs):
        arr = np.ascontiguousarray(inputs[k])
        h.update(k.encode("utf-8"))
        h.update(b"\0")
        h.update(str(arr.dtype).encode("utf-8"))
        h.update(str(arr.shape).encode("utf-8"))
        h.update(arr.tobytes())
    h.update(json.dumps({k: scalars[k] for k in sorted(scalars)}, sort_keys=True).encode("utf-8"))
    return h.hexdigest()[:24]


def compute_output_digest(outputs: dict[str, np.ndarray]) -> tuple[str, dict[str, str]]:
    h = hashlib.sha256()
    per: dict[str, str] = {}
    for k in sorted(outputs):
        arr = np.ascontiguousarray(outputs[k])
        raw = arr.tobytes()
        per[k] = hashlib.sha256(raw).hexdigest()[:16]
        h.update(k.encode("utf-8"))
        h.update(b"\0")
        h.update(str(arr.dtype).encode("utf-8"))
        h.update(str(arr.shape).encode("utf-8"))
        h.update(raw)
    return h.hexdigest()[:24], per


@dataclass
class ProbeSpec:
    program: str
    family: str
    seed: int
    dims: dict[str, int]
    inputs: dict[str, np.ndarray]           # host numpy arrays (bf16 stored as uint16 bits)
    input_dtypes: dict[str, str]            # canonical Sleek dtype name per input tensor
    scalars: dict[str, int | float]         # scalar-by-value arguments
    output_shapes: dict[str, tuple[int, ...]]
    output_dtypes: dict[str, str]
    output_zero_init: set[str] = field(default_factory=set)
    output_init: dict[str, np.ndarray] = field(default_factory=dict)       # seeded in-place output buffers
    device_ptr_bufs: dict[str, list[np.ndarray]] = field(default_factory=dict)  # device buffers whose ptrs fill an int64 ptr table (health_scan)
    compare_outputs: tuple[str, ...] = ()   # outputs included in output_digest (excludes scratch workspaces)
    transposed_inputs: set[str] = field(default_factory=set)   # inputs whose leading stride is mode 0 (M-major)
    transposed_outputs: set[str] = field(default_factory=set)  # outputs whose leading stride is mode 0
    slice_inputs: dict[str, tuple[slice, ...]] = field(default_factory=dict)  # view slices (e.g. packed qkv / rstd)
    input_digest: str = ""

    def finalize(self) -> "ProbeSpec":
        extra = dict(self.inputs)
        for k, arr in self.output_init.items():
            extra[f"__out_init__{k}"] = arr
        for k, bufs in self.device_ptr_bufs.items():
            for idx, arr in enumerate(bufs):
                extra[f"__dev_buf__{k}_{idx}"] = arr
        self.input_digest = compute_input_digest(extra, self.scalars)
        return self


def _extent_rules(plan) -> dict[str, dict[str, Any]]:
    """Parse plan['extents'] into {dim_name: {'multiple': m, 'equal': eq_or_None}}."""
    out: dict[str, dict[str, Any]] = {}
    for r in plan.get("extents") or ():
        if len(r) >= 3:
            d = str(r[0])
            mult = int(r[2]) if r[2] else 1
            eq = int(r[4]) if len(r) > 4 and r[4] is not None else None
            out[d] = {"multiple": mult, "equal": eq}
    return out


def _round_up(v: int, m: int) -> int:
    return ((max(v, 1) + m - 1) // m) * m if m > 1 else max(v, 1)


def _blocked_scale_bytes(rows: int, groups: int) -> int:
    return ((rows + 127) // 128) * ((groups + 3) // 4) * 512


def _make_gemm_probe(prog, plan, seed: int, dims_override: dict[str, int] | None) -> ProbeSpec:
    rng = np.random.default_rng(seed)
    gr = prog.graph
    dnames = dict(gr.dim_names)
    ex = _extent_rules(plan)
    m_name, n_name, k_name = dnames["M"], dnames["N"], dnames["K"]
    l_name = dnames.get("L") if gr.batch else None
    ov = dict(dims_override or {})

    def _pick_dim(dname: str, default: int) -> int:
        if dname in ov:
            return int(ov[dname])
        rule = ex.get(dname, {})
        if rule.get("equal"):
            return int(rule["equal"])
        return _round_up(default, rule.get("multiple", 1))

    M = _pick_dim(m_name, 256)
    N = _pick_dim(n_name, 256)
    K = _pick_dim(k_name, 256)
    L = _pick_dim(l_name, 2) if l_name else 1
    dims = {m_name: M, n_name: N, k_name: K}
    if l_name:
        dims[l_name] = L

    core = {td.name: td for td in gr.decls}
    doms = dict(prog.graph.domains)
    inputs: dict[str, np.ndarray] = {}
    in_dts: dict[str, str] = {}
    scalars: dict[str, int | float] = {}
    out_shapes: dict[str, tuple[int, ...]] = {}
    out_dts: dict[str, str] = {}
    zero_init: set[str] = set()
    t_in: set[str] = set()
    t_out: set[str] = set()
    compare_outs: list[str] = []

    for g in program_abi(prog).args:
        if g.role == "scalar_in":
            td = core[g.name]
            if td.dtype.is_int:
                scalars[g.name] = int(doms.get(g.name, 1))
            else:
                scalars[g.name] = float(doms.get(g.name, 0.5))
            continue
        if g.kind == "scale":
            continue
        td = core[g.name]
        if g.role == "input":
            base_sh = tuple(dims[dn] for dn in td.dims)
            if td.pair_mode == "expand" and len(base_sh) >= 1:
                base_sh = base_sh[:-1] + (base_sh[-1] * 2,)
            elif td.pair_mode == "compact" and len(base_sh) >= 1:
                base_sh = base_sh[:-1] + (base_sh[-1] // 2,)
            has_l = l_name is not None and l_name in td.dims
            full_sh = base_sh if (has_l or not l_name) else ((L,) + base_sh if len(base_sh) in (1, 2) else base_sh)
            if td.kind == "block":
                fmt = fmt_of(td)
                if has_l:
                    mat_dims = [dn for dn in td.dims if dn != l_name]
                    mat_sh = tuple(dims[dn] for dn in mat_dims)
                    axis = mat_dims.index(td.along)
                else:
                    mat_sh = base_sh
                    axis = td.dims.index(td.along)
                if l_name:
                    codes_list, sf_list = [], []
                    for _ in range(L):
                        v = (rng.standard_normal(mat_sh) * 0.5).astype(np.float32)
                        c_i, s_i = fmt.quantise(F.round_bf16(v), axis)
                        if fmt.elem == "e2m1":
                            buf = np.zeros(mat_sh, dtype=np.uint8)
                            pk = F.e2m1_pack(c_i).reshape(-1)
                            buf.reshape(-1)[: pk.size] = pk
                            codes_list.append(buf)
                        else:
                            codes_list.append(np.ascontiguousarray(c_i))
                        sf_list.append(F.block_scales(s_i))
                    inputs[g.name] = np.stack(codes_list, axis=0)
                    inputs[g.name + "_sf"] = np.concatenate(sf_list, axis=0)
                else:
                    v = (rng.standard_normal(mat_sh) * 0.5).astype(np.float32)
                    c_i, s_i = fmt.quantise(F.round_bf16(v), axis)
                    if fmt.elem == "e2m1":
                        buf = np.zeros(mat_sh, dtype=np.uint8)
                        pk = F.e2m1_pack(c_i).reshape(-1)
                        buf.reshape(-1)[: pk.size] = pk
                        inputs[g.name] = buf
                    else:
                        inputs[g.name] = np.ascontiguousarray(c_i)
                    inputs[g.name + "_sf"] = F.block_scales(s_i)
                in_dts[g.name] = td.bs_elem.name if fmt.elem != "e2m1" else "uint8"
                in_dts[g.name + "_sf"] = "uint8"
                if fmt.elem != "e2m1" and td.contiguous != td.dims[-1]:
                    t_in.add(g.name)
            elif len(base_sh) == 1 and td.dtype in (dt.i32, dt.i64):
                v = rng.integers(0, N, size=full_sh, dtype=np.int64 if td.dtype == dt.i64 else np.int32)
                inputs[g.name] = v
                in_dts[g.name] = td.dtype.name
            else:
                v = (rng.standard_normal(full_sh) * 0.5).astype(np.float32)
                if td.dtype == dt.f32:
                    inputs[g.name] = v
                elif td.dtype == dt.f16:
                    inputs[g.name] = v.astype(np.float16)
                else:
                    inputs[g.name] = bf16_bits_u16(F.round_bf16(v))
                in_dts[g.name] = td.dtype.name
                mat_nd = len(base_sh) - (1 if has_l else 0)
                if mat_nd == 2 and td.contiguous != td.dims[-1]:
                    t_in.add(g.name)
        else:
            if td.kind == "scalar":
                out_shapes[g.name] = (1,)
                out_dts[g.name] = td.dtype.name
                zero_init.add(g.name)
                compare_outs.append(g.name)
                continue
            if td.kind == "blocks":
                per = int(td.per)
                bsh = (dims[td.dims[0]], dims[td.dims[1]] // per)
                full_sh = (L,) + bsh if l_name else bsh
                out_shapes[g.name] = full_sh
                out_dts[g.name] = td.dtype.name
                compare_outs.append(g.name)
                continue
            if td.kind == "col_blocks":
                per = int(td.per)
                bsh = (dims[td.dims[0]] // per, dims[td.dims[1]])
                full_sh = (L,) + bsh if l_name else bsh
                out_shapes[g.name] = full_sh
                out_dts[g.name] = td.dtype.name
                compare_outs.append(g.name)
                continue
            base_sh = tuple(dims[dn] for dn in td.dims)
            if td.pair_mode == "expand" and len(base_sh) >= 1:
                base_sh = base_sh[:-1] + (base_sh[-1] * 2,)
            elif td.pair_mode == "compact" and len(base_sh) >= 1:
                base_sh = base_sh[:-1] + (base_sh[-1] // 2,)
            has_l = l_name is not None and l_name in td.dims
            full_sh = base_sh if (has_l or not l_name) else (L,) + base_sh
            if td.kind == "block":
                fmt = fmt_of(td)
                mat_dims = [dn for dn in td.dims if dn != l_name] if has_l else list(td.dims)
                mat_sh = tuple(dims[dn] for dn in mat_dims)
                if td.pair_mode == "compact" and len(mat_sh) >= 1:
                    mat_sh = mat_sh[:-1] + (mat_sh[-1] // 2,)
                elif td.pair_mode == "expand" and len(mat_sh) >= 1:
                    mat_sh = mat_sh[:-1] + (mat_sh[-1] * 2,)
                axis = mat_dims.index(td.along)
                rows_s = mat_sh[1 - axis]
                groups_s = mat_sh[axis] // fmt.block
                if fmt.elem == "e2m1":
                    c_sh = full_sh
                    out_dts[g.name] = "uint8"
                else:
                    c_sh = full_sh
                    out_dts[g.name] = td.bs_elem.name
                out_shapes[g.name] = c_sh
                out_shapes[g.name + "_sf"] = (L * _blocked_scale_bytes(rows_s, groups_s),)
                out_dts[g.name + "_sf"] = "uint8"
                compare_outs.extend([g.name, g.name + "_sf"])
                if fmt.elem != "e2m1" and td.contiguous != td.dims[-1]:
                    t_out.add(g.name)
            else:
                out_shapes[g.name] = full_sh
                out_dts[g.name] = td.dtype.name
                compare_outs.append(g.name)
                mat_nd = len(base_sh) - (1 if has_l else 0)
                if mat_nd == 2 and td.contiguous != td.dims[-1]:
                    t_out.add(g.name)

    is_sym = bool(gr.symmetric or plan.get("tile_domain") == "symmetric")
    if is_sym and "a" in inputs and "b" in inputs and inputs["a"].shape == inputs["b"].shape:
        inputs["b"] = inputs["a"].copy()
        if "a_sf" in inputs and "b_sf" in inputs and inputs["a_sf"].shape == inputs["b_sf"].shape:
            inputs["b_sf"] = inputs["a_sf"].copy()
        for nm, arr in list(inputs.items()):
            if nm in ("a", "b"):
                continue
            if arr.ndim in (2, 3) and arr.shape[-1] == arr.shape[-2]:
                dtn = in_dts.get(nm, "")
                if dtn in ("bfloat16", "bf16"):
                    f = (arr.astype(np.uint32) << np.uint32(16)).view(np.float32)
                    sym_f = np.float32(0.5) * (f + np.swapaxes(f, -1, -2))
                    inputs[nm] = bf16_bits_u16(F.round_bf16(sym_f))
                elif arr.dtype in (np.float32, np.float16):
                    inputs[nm] = (0.5 * (arr + np.swapaxes(arr, -1, -2))).astype(arr.dtype)

    return ProbeSpec(
        program=prog.name,
        family="gemm",
        seed=seed,
        dims=dims,
        inputs=inputs,
        input_dtypes=in_dts,
        scalars=scalars,
        output_shapes=out_shapes,
        output_dtypes=out_dts,
        output_zero_init=zero_init,
        compare_outputs=tuple(compare_outs),
        transposed_inputs=t_in,
        transposed_outputs=t_out,
    ).finalize()


def _make_model_ops_probe(prog, plan, seed: int, dims_override: dict[str, int] | None) -> ProbeSpec:
    rng = np.random.default_rng(seed)
    raw_op = str(plan.get("model_op") or prog.name)
    op = raw_op.removesuffix("_nopdl").removesuffix("_pdl").removesuffix("_bf16")
    if op == "bf16_gemv":
        op = "bf16_gemv"
    inputs: dict[str, np.ndarray] = {}
    in_dts: dict[str, str] = {}
    scalars: dict[str, int | float] = {}
    out_shapes: dict[str, tuple[int, ...]] = {}
    out_dts: dict[str, str] = {}
    zero_init: set[str] = set()
    ov = dict(dims_override or {})

    if op == "embed_gather":
        V, T, C = ov.get("V", 256), ov.get("R", 32), ov.get("C", 128)
        dims = {"V": V, "R": T, "C": C}
        inputs["tokens"] = rng.integers(0, V, size=(T,), dtype=np.int32)
        inputs["table"] = bf16_bits_u16((rng.standard_normal((V, C)) * 0.25).astype(np.float32))
        in_dts = {"tokens": "int32", "table": "bfloat16"}
        scalars = {"t_len": T, "cols": C}
        out_shapes = {"out": (T, C)}
        out_dts = {"out": "bfloat16"}
    elif op == "rms_norm":
        T, C = ov.get("R", 32), ov.get("C", 256)
        dims = {"R": T, "C": C}
        inputs["x"] = bf16_bits_u16((rng.standard_normal((T, C)) * 0.5).astype(np.float32))
        inputs["weight"] = bf16_bits_u16((rng.standard_normal((C,)) * 0.25 + 1.0).astype(np.float32))
        in_dts = {"x": "bfloat16", "weight": "bfloat16"}
        scalars = {"t_len": T, "cols": C, "eps": 1e-5}
        out_shapes = {"out": (T, C)}
        out_dts = {"out": "bfloat16"}
    elif op == "swiglu":
        T, C = ov.get("R", 32), ov.get("C", 256)
        dims = {"R": T, "C": C}
        inputs["gate"] = bf16_bits_u16((rng.standard_normal((T, C)) * 0.5).astype(np.float32))
        inputs["up"] = bf16_bits_u16((rng.standard_normal((T, C)) * 0.5).astype(np.float32))
        in_dts = {"gate": "bfloat16", "up": "bfloat16"}
        scalars = {"t_len": T, "cols": C}
        out_shapes = {"out": (T, C)}
        out_dts = {"out": "bfloat16"}
    elif op == "residual_add":
        T, C = ov.get("R", 32), ov.get("C", 256)
        dims = {"R": T, "C": C}
        inputs["a"] = bf16_bits_u16((rng.standard_normal((T, C)) * 0.5).astype(np.float32))
        inputs["b"] = bf16_bits_u16((rng.standard_normal((T, C)) * 0.5).astype(np.float32))
        in_dts = {"a": "bfloat16", "b": "bfloat16"}
        scalars = {"t_len": T, "cols": C}
        out_shapes = {"out": (T, C)}
        out_dts = {"out": "bfloat16"}
    elif op == "rope_kv_write":
        T, H_q, H_kv, D, MS = ov.get("R", 8), 4, 2, 64, 64
        dims = {"R": T, "CQ": H_q * D, "CK": H_kv * D, "MS": MS, "D": D}
        inputs["q_in"] = bf16_bits_u16((rng.standard_normal((T, H_q * D)) * 0.25).astype(np.float32))
        inputs["k_in"] = bf16_bits_u16((rng.standard_normal((T, H_kv * D)) * 0.25).astype(np.float32))
        inputs["v_in"] = bf16_bits_u16((rng.standard_normal((T, H_kv * D)) * 0.25).astype(np.float32))
        inv_f = 1.0 / (100000.0 ** (np.arange(0, D, 2, dtype=np.float64) / D))
        ang = np.arange(MS, dtype=np.float64)[:, None] * inv_f[None, :]
        inputs["cos_sin"] = np.concatenate([np.cos(ang), np.sin(ang)], axis=-1).astype(np.float32)
        inputs["pos_dev"] = np.array([2], dtype=np.int32)
        in_dts = {"q_in": "bfloat16", "k_in": "bfloat16", "v_in": "bfloat16", "cos_sin": "float32", "pos_dev": "int32"}
        scalars = {"t_len": T, "h_q": H_q, "h_kv": H_kv, "head_dim": D, "interleaved": 0}
        out_shapes = {"q_out": (T, H_q * D), "k_cache": (MS, H_kv * D), "v_cache": (MS, H_kv * D)}
        out_dts = {"q_out": "bfloat16", "k_cache": "bfloat16", "v_cache": "bfloat16"}
        zero_init = {"k_cache", "v_cache"}
    elif op in ("bf16_gemv", "bf16_gemv_pdl"):
        N, K = ov.get("N", 256), ov.get("K", 256)
        dims = {"N": N, "K": K}
        inputs["x"] = bf16_bits_u16((rng.standard_normal((1, K)) * 0.25).astype(np.float32))
        inputs["w"] = bf16_bits_u16((rng.standard_normal((N, K)) * 0.25).astype(np.float32))
        in_dts = {"x": "bfloat16", "w": "bfloat16"}
        scalars = {"n_dim": N, "k_dim": K}
        out_shapes = {"y": (1, N)}
        out_dts = {"y": "bfloat16"}
    elif op in ("rms_gemv", "rms_gemv_pdl"):
        N, K = ov.get("N", 256), ov.get("K", 256)
        dims = {"N": N, "K": K}
        inputs["x"] = bf16_bits_u16((rng.standard_normal((1, K)) * 0.25).astype(np.float32))
        inputs["rms_w"] = bf16_bits_u16((rng.standard_normal((K,)) * 0.25 + 1.0).astype(np.float32))
        inputs["w"] = bf16_bits_u16((rng.standard_normal((N, K)) * 0.25).astype(np.float32))
        in_dts = {"x": "bfloat16", "rms_w": "bfloat16", "w": "bfloat16"}
        scalars = {"n_dim": N, "k_dim": K, "eps": 1e-5}
        out_shapes = {"y": (1, N)}
        out_dts = {"y": "bfloat16"}
    elif op in ("rms_swiglu_gemv", "rms_swiglu_gemv_pdl"):
        N, K = ov.get("N", 256), ov.get("K", 256)
        dims = {"N": N, "K": K}
        inputs["x"] = bf16_bits_u16((rng.standard_normal((1, K)) * 0.25).astype(np.float32))
        inputs["rms_w"] = bf16_bits_u16((rng.standard_normal((K,)) * 0.25 + 1.0).astype(np.float32))
        inputs["w_gu"] = bf16_bits_u16((rng.standard_normal((2 * N, K)) * 0.25).astype(np.float32))
        in_dts = {"x": "bfloat16", "rms_w": "bfloat16", "w_gu": "bfloat16"}
        scalars = {"inter_dim": N, "k_dim": K, "eps": 1e-5}
        out_shapes = {"y": (1, N)}
        out_dts = {"y": "bfloat16"}
    elif op in ("gemv_residual", "gemv_residual_pdl"):
        N, K = ov.get("N", 256), ov.get("K", 256)
        dims = {"N": N, "K": K}
        inputs["x"] = bf16_bits_u16((rng.standard_normal((1, K)) * 0.25).astype(np.float32))
        inputs["w"] = bf16_bits_u16((rng.standard_normal((N, K)) * 0.25).astype(np.float32))
        inputs["residual"] = bf16_bits_u16((rng.standard_normal((1, N)) * 0.25).astype(np.float32))
        in_dts = {"x": "bfloat16", "w": "bfloat16", "residual": "bfloat16"}
        scalars = {"n_dim": N, "k_dim": K}
        out_shapes = {"y": (1, N)}
        out_dts = {"y": "bfloat16"}
    elif op == "argmax_step":
        V, MO = ov.get("V", 512), 16
        dims = {"V": V, "MO": MO}
        lg = F.round_bf16((rng.standard_normal((1, V)) * 0.5).astype(np.float32))
        peak_idx = int(rng.integers(0, V))
        lg[0, peak_idx] = np.float32(12.0)
        inputs["logits"] = bf16_bits_u16(lg)
        in_dts = {"logits": "bfloat16"}
        scalars = {"vocab_size": V, "max_out": MO}
        out_shapes = {"cur_tok": (1,), "pos_dev": (1,), "out_tokens": (MO,)}
        out_dts = {"cur_tok": "int32", "pos_dev": "int32", "out_tokens": "int32"}
        zero_init = {"cur_tok", "pos_dev", "out_tokens"}
    elif op in ("bf16_gemv_splitk", "bf16_gemv_splitk_pdl"):
        N, K, SP = ov.get("N", 256), ov.get("K", 512), 4
        dims = {"N": N, "K": K, "SP": SP}
        inputs["x"] = bf16_bits_u16((rng.standard_normal((1, K)) * 0.25).astype(np.float32))
        inputs["w"] = bf16_bits_u16((rng.standard_normal((N, K)) * 0.25).astype(np.float32))
        in_dts = {"x": "bfloat16", "w": "bfloat16"}
        scalars = {"n_splits": SP}
        out_shapes = {"partials": (SP, N)}
        out_dts = {"partials": "float32"}
        zero_init = {"partials"}
    elif op in ("gemv_splitk_reduce", "gemv_splitk_reduce_pdl"):
        N, SP = ov.get("N", 256), 4
        dims = {"N": N, "SP": SP}
        inputs["partials"] = (rng.standard_normal((SP, N)) * 0.25).astype(np.float32)
        in_dts = {"partials": "float32"}
        scalars = {"n_splits": SP}
        out_shapes = {"y": (1, N)}
        out_dts = {"y": "bfloat16"}
    else:
        raise ValueError(f"probes.py: unhandled model_op {op!r} for {prog.name}")

    # Filter scalars to only those declared in program host args
    arg_names = {g.name for g in program_abi(prog).args}
    scalars = {k: v for k, v in scalars.items() if k in arg_names}
    return ProbeSpec(
        program=prog.name,
        family="model_ops",
        seed=seed,
        dims=dims,
        inputs=inputs,
        input_dtypes=in_dts,
        scalars=scalars,
        output_shapes=out_shapes,
        output_dtypes=out_dts,
        output_zero_init=zero_init,
        compare_outputs=tuple(sorted(out_shapes)),
    ).finalize()


def _make_attention_probe(prog, plan, seed: int, dims_override: dict[str, int] | None) -> ProbeSpec:
    rng = np.random.default_rng(seed)
    aop = str(plan.get("attn.op") or "")
    ov = dict(dims_override or {})
    arg_map = {g.name: g for g in program_abi(prog).args}

    from .._core.graph.program import opaque_lowp_spec as _opaque_lowp_spec
    spec = _opaque_lowp_spec(prog)
    if spec is not None:
        from .._oracle.graph_interp import eval_graph
        mode = spec["mode"]
        B = 1
        T = int(ov.get("T") or spec.get("fixed_t") or 64)
        H = int(ov.get("H") or spec.get("fixed_h") or 2)
        D = 64
        m_tot, c_tot = B * T, H * D
        scale = float(spec.get("fixed_scale") or (1.0 / math.sqrt(D)))
        gf = float(spec.get("fixed_grad_factor") or 1.0)
        win = int(spec.get("fixed_window") or 0)
        q_f = F.round_bf16((rng.standard_normal((B, T, H, D)) * 0.25).astype(np.float32))
        k_f = F.round_bf16((rng.standard_normal((B, T, H, D)) * 0.25).astype(np.float32))
        v_f = F.round_bf16((rng.standard_normal((B, T, H, D)) * 0.25).astype(np.float32))
        do_f = F.round_bf16((rng.standard_normal((B, T, H, D)) * 0.25).astype(np.float32))
        qk_rstd_ref = np.ones((B, T, 2 * H), dtype=np.float32) if "qk_rstd" in arg_map else None
        attn_in = {"q": q_f, "k": k_f, "v": v_f}
        if mode != "forward":
            attn_in["do"] = do_f
        ref = eval_graph(prog.graph, attn_in, mode="bound", attn_params={"scale": scale, "window": win, "qk_rstd": qk_rstd_ref})

        def _enc(arr_f32: np.ndarray, dt_n: str) -> np.ndarray:
            if dt_n == "bfloat16":
                return bf16_bits_u16(arr_f32)
            if dt_n == "float16":
                return arr_f32.astype(np.float16)
            return arr_f32.astype(np.float32)

        inputs: dict[str, np.ndarray] = {}
        in_dts: dict[str, str] = {}
        out_shapes: dict[str, tuple[int, ...]] = {}
        out_dts: dict[str, str] = {}
        slice_in: dict[str, tuple[slice, ...]] = {}
        q_dt, k_dt, v_dt = spec["q_dt"].name, spec["k_dt"].name, spec["v_dt"].name
        if spec.get("fixed_qkv_stride") == 3 * c_tot:
            packed = np.stack([q_f, k_f, v_f], axis=2).reshape(m_tot, 3 * c_tot)
            # Store 3 distinct slices (upload helper handles stride when packed)
            inputs["q"] = _enc(packed, q_dt)
            in_dts["q"] = q_dt
            slice_in["q"] = (slice(None), slice(0, c_tot))
            inputs["k"] = _enc(packed, k_dt)
            in_dts["k"] = k_dt
            slice_in["k"] = (slice(None), slice(c_tot, 2 * c_tot))
            inputs["v"] = _enc(packed, v_dt)
            in_dts["v"] = v_dt
            slice_in["v"] = (slice(None), slice(2 * c_tot, 3 * c_tot))
        else:
            inputs["q"] = _enc(q_f.reshape(m_tot, c_tot), q_dt); in_dts["q"] = q_dt
            inputs["k"] = _enc(k_f.reshape(m_tot, c_tot), k_dt); in_dts["k"] = k_dt
            inputs["v"] = _enc(v_f.reshape(m_tot, c_tot), v_dt); in_dts["v"] = v_dt
        if "do" in arg_map:
            inputs["do"] = _enc((do_f * gf).reshape(m_tot, c_tot), arg_map["do"].dtype.name)
            in_dts["do"] = arg_map["do"].dtype.name
        if "out" in arg_map:
            if mode != "forward":
                inputs["out"] = _enc(ref["o"].reshape(m_tot, c_tot).astype(np.float32), arg_map["out"].dtype.name)
                in_dts["out"] = arg_map["out"].dtype.name
            else:
                out_shapes["out"] = (m_tot, c_tot); out_dts["out"] = arg_map["out"].dtype.name
        if "lse" in arg_map:
            if mode != "forward":
                inputs["lse"] = ref["lse"].reshape(B * H, T).astype(np.float32)
                in_dts["lse"] = "float32"
            else:
                out_shapes["lse"] = (B * H, T); out_dts["lse"] = "float32"
        if "delta" in arg_map:
            if mode == "dkdv":
                inputs["delta"] = ref["delta"].reshape(B * H, T).astype(np.float32)
                in_dts["delta"] = "float32"
            else:
                out_shapes["delta"] = (B * H, T); out_dts["delta"] = "float32"
        for onm in ("dq", "dk", "dv"):
            if onm in arg_map:
                out_shapes[onm] = (m_tot, c_tot); out_dts[onm] = arg_map[onm].dtype.name
        if "cos" in arg_map:
            inputs["cos"] = np.ones((T, D // 2), dtype=np.float32); in_dts["cos"] = "float32"
        if "sin" in arg_map:
            inputs["sin"] = np.zeros((T, D // 2), dtype=np.float32); in_dts["sin"] = "float32"
        if "bounds" in arg_map:
            bnd = np.zeros((m_tot, 2), dtype=np.int32); bnd[:, 1] = T - 1
            inputs["bounds"] = bnd; in_dts["bounds"] = "int32"
        if "qk_rstd" in arg_map:
            rs = int(spec.get("fixed_rstd_stride") or (2 * H))
            inputs["qk_rstd"] = np.ones((m_tot, rs), dtype=np.float32); in_dts["qk_rstd"] = "float32"
            if rs > 2 * H:
                slice_in["qk_rstd"] = (slice(None), slice(0, 2 * H))
        if "dv_gain" in arg_map:
            inputs["dv_gain"] = np.ones((1,), dtype=np.float32); in_dts["dv_gain"] = "float32"
        mx_c = (3 * c_tot) if spec.get("has_mx") else c_tot
        sf_r_n = max(512, _blocked_scale_bytes(m_tot, mx_c // 32))
        sf_c_n = max(512, _blocked_scale_bytes(mx_c, m_tot // 32))
        o_sc_n = max(512, _blocked_scale_bytes(c_tot, m_tot // 32))
        for nm, sh in (("mx_qr", (m_tot, mx_c)), ("mx_qc", (m_tot, mx_c)), ("o_qc", (m_tot, c_tot)),
                       ("mx_sfr", (sf_r_n,)), ("mx_sfc", (sf_c_n,)), ("o_sc", (o_sc_n,))):
            if nm in arg_map:
                out_shapes[nm] = sh; out_dts[nm] = arg_map[nm].dtype.name
        all_sc = {"batch_size": B, "t_len": T, "h_q": H, "scale": scale, "grad_factor": gf, "window": win}
        scalars = {k: v for k, v in all_sc.items() if k in arg_map}
        return ProbeSpec(
            program=prog.name, family="attention", seed=seed, dims={"B": B, "T": T, "H": H, "D": D},
            inputs=inputs, input_dtypes=in_dts, scalars=scalars,
            output_shapes=out_shapes, output_dtypes=out_dts,
            output_zero_init=set(out_shapes), compare_outputs=tuple(sorted(out_shapes)),
            slice_inputs=slice_in,
        ).finalize()

    if aop in ("prefill_gqa", "prefill_tc"):
        D = int(plan.get("attn.head_dim") or 64)
        T = ov.get("T", 64)
        H_q, H_kv = 4, 2
        dims = {"R": T, "TKV": T, "HQD": H_q * D, "HKVD": H_kv * D, "HQ": H_q}
        inputs = {
            "q": bf16_bits_u16((rng.standard_normal((T, H_q * D)) * 0.25).astype(np.float32)),
            "k": bf16_bits_u16((rng.standard_normal((T, H_kv * D)) * 0.25).astype(np.float32)),
            "v": bf16_bits_u16((rng.standard_normal((T, H_kv * D)) * 0.25).astype(np.float32)),
        }
        in_dts = {"q": "bfloat16", "k": "bfloat16", "v": "bfloat16"}
        out_shapes: dict[str, tuple[int, ...]] = {"o": (T, H_q * D)}
        out_dts: dict[str, str] = {"o": "bfloat16"}
        if "lse" in arg_map:
            out_shapes["lse"] = (T, H_q)
            out_dts["lse"] = "float32"
        all_sc = {"t_len": T, "tkv": T, "h_q": H_q, "h_kv": H_kv, "head_dim": D,
                  "scale": 1.0 / math.sqrt(D), "q_offset": 0, "window": 0}
        scalars = {k: v for k, v in all_sc.items() if k in arg_map}
        return ProbeSpec(
            program=prog.name, family="attention", seed=seed, dims=dims,
            inputs=inputs, input_dtypes=in_dts, scalars=scalars,
            output_shapes=out_shapes, output_dtypes=out_dts,
            output_zero_init=set(out_shapes), compare_outputs=tuple(sorted(out_shapes)),
        ).finalize()

    if aop == "decode_gqa_split":
        H_q, H_kv, D, MS, SP, KV = 4, 2, 64, 64, 4, 32
        dims = {"R1": 1, "HQD": H_q * D, "HKVD": H_kv * D, "MS": MS, "HQS": H_q * SP, "HD": D, "C2": 2}
        inputs = {
            "q": bf16_bits_u16((rng.standard_normal((1, H_q * D)) * 0.25).astype(np.float32)),
            "k_cache": bf16_bits_u16((rng.standard_normal((MS, H_kv * D)) * 0.25).astype(np.float32)),
            "v_cache": bf16_bits_u16((rng.standard_normal((MS, H_kv * D)) * 0.25).astype(np.float32)),
            "pos_dev": np.array([KV], dtype=np.int32),
        }
        in_dts = {"q": "bfloat16", "k_cache": "bfloat16", "v_cache": "bfloat16", "pos_dev": "int32"}
        out_shapes = {"part_o": (H_q * SP, D), "part_ml": (H_q * SP, 2)}
        out_dts = {"part_o": "float32", "part_ml": "float32"}
        all_sc = {"h_q": H_q, "h_kv": H_kv, "head_dim": D, "n_splits": SP, "scale": 1.0 / math.sqrt(D)}
        scalars = {k: v for k, v in all_sc.items() if k in arg_map}
        return ProbeSpec(
            program=prog.name, family="attention", seed=seed, dims=dims,
            inputs=inputs, input_dtypes=in_dts, scalars=scalars,
            output_shapes=out_shapes, output_dtypes=out_dts,
            output_zero_init=set(out_shapes), compare_outputs=tuple(sorted(out_shapes)),
        ).finalize()

    if aop == "decode_gqa_merge":
        H_q, D, SP = 4, 64, 4
        dims = {"R1": 1, "HQS": H_q * SP, "HD": D, "C2": 2, "HQD": H_q * D}
        part_ml = np.stack([
            (rng.standard_normal((H_q * SP,)) * 0.5).astype(np.float32),
            (rng.uniform(0.5, 2.0, size=(H_q * SP,))).astype(np.float32),
        ], axis=-1)
        inputs = {
            "part_o": (rng.standard_normal((H_q * SP, D)) * 0.25).astype(np.float32),
            "part_ml": np.ascontiguousarray(part_ml),
        }
        in_dts = {"part_o": "float32", "part_ml": "float32"}
        out_shapes = {"o": (1, H_q * D)}
        out_dts = {"o": "bfloat16"}
        all_sc = {"h_q": H_q, "head_dim": D, "n_splits": SP}
        scalars = {k: v for k, v in all_sc.items() if k in arg_map}
        return ProbeSpec(
            program=prog.name, family="attention", seed=seed, dims=dims,
            inputs=inputs, input_dtypes=in_dts, scalars=scalars,
            output_shapes=out_shapes, output_dtypes=out_dts,
            output_zero_init={"o"}, compare_outputs=("o",),
        ).finalize()

    raise ValueError(f"probes.py: unhandled attention op {aop!r} for {prog.name}")


def _make_windowed_pointer_probe(prog, plan, seed: int) -> ProbeSpec:
    rng = np.random.default_rng(seed)
    abi_args = program_abi(prog).args
    arg_map = {g.name: g for g in abi_args}
    T, W, D = 64, 32, 128
    eos = 7
    inputs: dict[str, np.ndarray] = {}
    in_dts: dict[str, str] = {}
    out_shapes: dict[str, tuple[int, ...]] = {}
    out_dts: dict[str, str] = {}
    ids = rng.integers(0, 16, size=(T,), dtype=np.int64)
    targets = rng.integers(0, 16, size=(T,), dtype=np.int64)
    ids[0] = eos
    segs = np.zeros((T,), dtype=np.int32)
    for g in abi_args:
        if g.role == "scalar_in":
            continue
        if g.role == "input":
            if g.name == "qk":
                inputs[g.name] = bf16_bits_u16((rng.standard_normal((T, 2 * D)) * 0.25).astype(np.float32))
            elif g.name == "sink":
                inputs[g.name] = (rng.standard_normal((D,)) * 0.25).astype(np.float32)
            elif g.name == "ids":
                inputs[g.name] = ids
            elif g.name == "targets":
                inputs[g.name] = targets
            elif g.name == "segments":
                inputs[g.name] = segs
            elif g.name == "stats":
                st = np.zeros((T, 4), dtype=np.float32)
                st[:, 0] = 1.0; st[:, 1] = 0.5; st[:, 3] = 1.0
                inputs[g.name] = st
            elif g.name in ("dlse", "dmlse", "dlog_p", "dgrad", "d_lse", "d_mlse", "grad_lse", "grad_mlse", "grad_sink_score", "d_sink_score"):
                inputs[g.name] = (rng.standard_normal((T,)) * 0.1).astype(np.float32)
            elif g.name == "dstats":
                inputs[g.name] = (rng.standard_normal((T, 4)) * 0.1).astype(np.float32)
            else:
                sh = (T, 2 * D) if "256" in str(g.dims) else ((T, D) if "128" in str(g.dims) else ((T, 4) if "K4" in str(g.dims) else ((T, 2) if "K2" in str(g.dims) else (T,))))
                if g.dtype.name == "bfloat16":
                    inputs[g.name] = bf16_bits_u16((rng.standard_normal(sh) * 0.25).astype(np.float32))
                elif g.dtype.name in ("int32", "int64"):
                    inputs[g.name] = np.zeros(sh, dtype=np.int64 if g.dtype.name == "int64" else np.int32)
                else:
                    inputs[g.name] = (rng.standard_normal(sh) * 0.25).astype(np.float32)
            in_dts[g.name] = g.dtype.name
        else:
            if g.name == "stats":
                sh = (T, 4)
            elif g.name in ("dqk", "dk_part"):
                sh = (T, 2 * D) if "256" in str(g.dims) else (T, D)
            elif g.name == "dsink_part":
                sh = (max(1, (T + 31) // 32), D)
            elif g.name == "dsink":
                sh = (D,)
            else:
                sh = (T, 2 * D) if "256" in str(g.dims) else ((T, D) if "128" in str(g.dims) else ((T, 4) if "K4" in str(g.dims) else ((T, 2) if "K2" in str(g.dims) else (T,))))
            out_shapes[g.name] = sh
            out_dts[g.name] = g.dtype.name
    all_sc = {"seq_len": T, "window": W, "eos": eos, "scale": 1.0 / math.sqrt(D), "t_len": T, "inv_m": 1.0 / T}
    scalars = {k: v for k, v in all_sc.items() if k in arg_map}
    return ProbeSpec(
        program=prog.name, family="windowed_pointer", seed=seed, dims={"R": T, "W": W},
        inputs=inputs, input_dtypes=in_dts, scalars=scalars,
        output_shapes=out_shapes, output_dtypes=out_dts,
        output_zero_init=set(out_shapes), compare_outputs=tuple(sorted(out_shapes)),
    ).finalize()


def _make_bank_or_special_probe(prog, plan, seed: int) -> ProbeSpec:
    """Deterministic small probe for muon_arena, anvil_bank, dion_bank, batched_dual_quantize,
    grouped_gemm, rope, batched_transpose, health_scan, health_merge."""
    rng = np.random.default_rng(seed)
    fam = str(plan.get("family"))
    abi_args = program_abi(prog).args
    arg_map = {g.name: g for g in abi_args}
    inputs: dict[str, np.ndarray] = {}
    in_dts: dict[str, str] = {}
    scalars: dict[str, int | float] = {}
    out_shapes: dict[str, tuple[int, ...]] = {}
    out_dts: dict[str, str] = {}
    zero_init: set[str] = set()
    dims: dict[str, int] = {}

    out_init: dict[str, np.ndarray] = {}
    dev_ptr_bufs: dict[str, list[np.ndarray]] = {}
    if fam == "grouped_gemm":
        mode = str(plan.get("grouped_gemm.mode", "var_k" if "wgrad" in prog.name else ("var_m_nn" if "dgrad" in prog.name else "var_m")))
        E, M_e, K, N = 2, 64, 128, 128
        R = E * M_e
        is_wgrad = (mode == "var_k")
        is_dgrad = (mode == "var_m_nn")
        dims = {"R": R, "C": K, "N": N, "E1": E + 1}
        if is_wgrad:
            dims["EM"] = E * K
            dims["RS"] = R // 32
        elif is_dgrad:
            dims["EK"] = E * K
        else:
            dims["EN"] = E * N
            dims["KS"] = K // 32
        offsets = np.array([0, M_e, R], dtype=np.int32)
        inputs["offsets"] = offsets; in_dts["offsets"] = "int32"
        b_sh = (R, N) if is_wgrad else ((E * K, N) if is_dgrad else (E * N, K))
        if arg_map["a"].dtype.name == "bfloat16":
            inputs["a"] = bf16_bits_u16((rng.standard_normal((R, K)) * 0.25).astype(np.float32))
            inputs["b"] = bf16_bits_u16((rng.standard_normal(b_sh) * 0.25).astype(np.float32))
            in_dts["a"] = "bfloat16"; in_dts["b"] = "bfloat16"
        else:
            fmt = F.FORMATS["mxfp8"]
            if is_wgrad:
                ac, asf = fmt.quantise(F.round_bf16((rng.standard_normal((R, K)) * 0.25).astype(np.float32)), axis=0)
                bc, bsf = fmt.quantise(F.round_bf16((rng.standard_normal((R, N)) * 0.25).astype(np.float32)), axis=0)
            else:
                ac, asf = fmt.quantise(F.round_bf16((rng.standard_normal((R, K)) * 0.25).astype(np.float32)), axis=1)
                bc, bsf = fmt.quantise(F.round_bf16((rng.standard_normal((E * N, K)) * 0.25).astype(np.float32)), axis=1)
            inputs["a"] = np.ascontiguousarray(ac); in_dts["a"] = arg_map["a"].dtype.name
            inputs["b"] = np.ascontiguousarray(bc); in_dts["b"] = arg_map["b"].dtype.name
            if "a_sf" in arg_map:
                inputs["a_sf"] = np.ascontiguousarray(asf.T if is_wgrad else asf); in_dts["a_sf"] = "uint8"
            if "b_sf" in arg_map:
                inputs["b_sf"] = np.ascontiguousarray(bsf.T if is_wgrad else bsf); in_dts["b_sf"] = "uint8"
        if "y" in arg_map:
            out_shapes["y"] = (E * K, N) if is_wgrad else (R, N); out_dts["y"] = arg_map["y"].dtype.name
        if "gate" in arg_map and arg_map["gate"].role == "input":
            inputs["gate"] = bf16_bits_u16((rng.standard_normal((R, N)) * 0.25).astype(np.float32)); in_dts["gate"] = "bfloat16"
        for onm, g in arg_map.items():
            if g.role == "output" and onm not in out_shapes:
                out_shapes[onm] = (R, N) if g.dims == ("R", "N") else (E * K, N)
                out_dts[onm] = g.dtype.name
        zero_init = set(out_shapes)
    elif fam == "rope":
        T, H, C = 32, 32, 128
        dims = {"R": T, "C": C, "T": T, "H": H}
        inputs["x"] = bf16_bits_u16((rng.standard_normal((T, C)) * 0.25).astype(np.float32)); in_dts["x"] = "bfloat16"
        inputs["cos"] = np.ones((T, H), dtype=np.float32); in_dts["cos"] = "float32"
        inputs["sin"] = np.zeros((T, H), dtype=np.float32); in_dts["sin"] = "float32"
        out_shapes["out"] = (T, C); out_dts["out"] = arg_map["out"].dtype.name
    elif fam == "batched_dual_quantize":
        # 1 region of 64 x 128 -> 2 tiles of 32 x 128
        rr, cc = 64, 128
        N = rr * cc
        sr = _blocked_scale_bytes(rr, cc // 32)
        sc = _blocked_scale_bytes(cc, rr // 32)
        dims = {"R": 1, "C": N, "D": 8, "T": 2, "S": sr + sc}
        inputs["x"] = bf16_bits_u16((rng.standard_normal((1, N)) * 0.5).astype(np.float32)); in_dts["x"] = "bfloat16"
        inputs["meta"] = np.array([0, rr, cc, 0, sr, 0, 0, 1], dtype=np.int32); in_dts["meta"] = "int32"
        inputs["tile_map"] = np.array([0, 0], dtype=np.int32); in_dts["tile_map"] = "int32"
        q_dt = arg_map["qr"].dtype.name
        out_shapes = {"qr": (1, N), "qc": (1, N), "sf": (sr + sc,)}
        out_dts = {"qr": q_dt, "qc": q_dt, "sf": "uint8"}
        zero_init = {"sf"}
    elif fam == "batched_transpose":
        B, R0, C0 = 2, 16, 32
        dims = {"R": B, "C": R0 * C0}
        for inm, g in arg_map.items():
            if g.role == "input":
                if inm == "norm":
                    inputs[inm] = np.ones((B,), dtype=np.float32); in_dts[inm] = "float32"
                elif g.dtype.name == "bfloat16":
                    inputs[inm] = bf16_bits_u16((rng.standard_normal((B, R0 * C0)) * 0.25).astype(np.float32)); in_dts[inm] = "bfloat16"
                elif g.dtype.name == "float16":
                    inputs[inm] = (rng.standard_normal((B, R0 * C0)) * 0.25).astype(np.float16); in_dts[inm] = "float16"
                else:
                    inputs[inm] = (rng.standard_normal((B, R0 * C0)) * 0.25).astype(np.float32); in_dts[inm] = "float32"
        for onm, g in arg_map.items():
            if g.role == "output":
                out_shapes[onm] = (B, R0 * C0); out_dts[onm] = g.dtype.name
        scalars = {k: v for k, v in {"rows": R0, "cols": C0}.items() if k in arg_map}
    elif fam == "health_merge":
        R, P, Q = 2, 4, 4
        dims = {"R": R, "C": 2, "P": P, "Q": Q}
        inputs["block_ranges"] = np.array([[0, 2], [2, 4]], dtype=np.int32); in_dts["block_ranges"] = "int32"
        inputs["partials"] = rng.integers(0, 10, size=(P, Q), dtype=np.int32); in_dts["partials"] = "int32"
        out_shapes = {"output": (R, Q)}; out_dts = {"output": "int32"}; zero_init = {"output"}
    elif fam == "health_scan":
        R, Q = 1, 4
        dims = {"R": R, "C": 2, "P": 1, "RM": 8, "ST": 8, "Q": Q}
        inputs["block_meta"] = np.array([[0, 0]], dtype=np.int32); in_dts["block_meta"] = "int32"
        inputs["ptrs"] = np.zeros((1,), dtype=np.int64); in_dts["ptrs"] = "int64"
        # sp_beg=0, sp_end=1, is_bf16=0 (float32), check_neg=1
        inputs["region_meta"] = np.array([0, 1, 0, 1, 0, 0, 0, 0], dtype=np.int32); in_dts["region_meta"] = "int32"
        # span 0: lo=0, hi=256, start=0
        inputs["span_table"] = np.array([0, 256, 0, 0, 0, 0, 0, 0], dtype=np.int32); in_dts["span_table"] = "int32"
        # Seeded device buffer with seeded negative & non-finite positions so partials are non-zero & seed-dependent
        scan_buf = rng.uniform(0.5, 2.0, size=(256,)).astype(np.float32)
        neg_i = int(rng.integers(1, 120))
        bad_i = int(rng.integers(128, 250))
        scan_buf[neg_i] = np.float32(-1.5)
        scan_buf[bad_i] = np.float32("nan")
        dev_ptr_bufs["ptrs"] = [scan_buf]
        out_shapes = {"partials": (R, Q)}; out_dts = {"partials": "int32"}; zero_init = {"partials"}
    elif fam == "muon_arena":
        # Valid descriptor & buffer geometry matching family_checks._custom_check_muon_arena
        op = str(plan.get("muon.op", ""))
        B = 2
        if op == "diagonal_add":
            small, large = 32, 32
        elif op.startswith("tiled_"):
            small, large = 256, 64
        else:
            small, large = 32, 64
        n_el = small * large
        npart = (n_el + 255) // 256
        pad = 13
        desc = np.zeros((B, 4), dtype=np.int64)
        off = 0
        for b in range(B):
            tr = b % 2
            rows_p, cols_p = (large, small) if tr else (small, large)
            stride = cols_p + (b % 3) * 4
            desc[b] = [off, stride, b % 2, tr]
            off += rows_p * stride + pad
        total = max(off, 16)
        dims = {
            "R": B, "T": total, "N": n_el, "P": npart,
            "K3": 3, "NR": 3, "RB": B, "LB": large, "L": large, "D4": 4,
        }
        sc_map = {
            "small": small, "large": large, "n": small,
            "beta": 0.9, "omb": 0.1, "nesterov": 0, "use_neuron": 1,
            "multiplier": 10.0, "spectral": float(math.sqrt(large)),
            "index": 0, "alpha": float(rng.uniform(0.1, 0.5)),
        }
        for g in abi_args:
            if g.role == "scalar_in":
                scalars[g.name] = sc_map.get(g.name, 1 if g.dtype.is_int else 0.5)
                continue
            if g.name == "desc":
                inputs["desc"] = desc; in_dts["desc"] = "int64"
                continue
            sh = tuple(dims[dn] for dn in g.dims) if g.dims else (1,)
            if g.role == "input":
                if g.name == "radii":
                    inputs[g.name] = np.array([1.25, 0.75, 1.5], dtype=np.float32)
                elif g.name == "scalars":
                    inputs[g.name] = np.array([0.002, 1.0, 1.0], dtype=np.float32)
                elif op == "neuron_norm_last" and g.name == "neuron":
                    # Mix zeros and positive values so neuron / (neuron + NEURON_EPS) does not saturate to all-1.0
                    mask = rng.integers(0, 2, size=sh).astype(np.float32)
                    inputs[g.name] = (mask * rng.uniform(1e-7, 1.5, size=sh)).astype(np.float32)
                elif g.dtype.name == "bfloat16":
                    inputs[g.name] = bf16_bits_u16((rng.standard_normal(sh) * 0.25).astype(np.float32))
                elif g.dtype.name in ("int32", "int64"):
                    inputs[g.name] = np.zeros(sh, dtype=np.int64 if g.dtype.name == "int64" else np.int32)
                else:
                    inputs[g.name] = rng.uniform(0.5, 1.5, size=sh).astype(np.float32)
                in_dts[g.name] = g.dtype.name
            else:
                out_shapes[g.name] = sh; out_dts[g.name] = g.dtype.name
                if op == "diagonal_add" and g.name == "x":
                    out_init[g.name] = bf16_bits_u16((rng.standard_normal(sh) * 0.25).astype(np.float32))
                else:
                    zero_init.add(g.name)
    elif fam == "anvil_bank":
        # Valid descriptor & buffer geometry matching family_checks._custom_check_anvil_bank
        op = str(plan.get("anvil.op", ""))
        B = 2
        m0, n0 = (16, 16) if op in ("mirror", "trace") else (16, 24)
        mn = m0 * n0
        L = max(m0, n0)
        desc = np.zeros((B, 5), dtype=np.int64)
        p_off = s_off = 0
        for b in range(B):
            tr = b % 2
            rp, cp = (n0, m0) if tr else (m0, n0)
            st = cp + 2
            desc[b] = [p_off, st, tr, s_off, b * L]
            p_off += rp * st + 5
            s_off += mn
        cfg = np.array([0.9, 0.85, 0.5, 0.01, 0.05] + [0.001 * (b + 1) for b in range(B)], dtype=np.float32)
        dims = {
            "R": B, "TG": p_off, "TW": p_off, "TS": s_off,
            "MN": mn, "DD": m0 * m0, "L": L, "CFG": int(cfg.size), "D5": 5,
        }
        sc_map = {
            "m": m0, "n": n0, "d": m0, "lane_length": L,
            "squared": 0, "alpha": 0.25, "highword": 0, "physical_walk": 0,
        }
        for g in abi_args:
            if g.role == "scalar_in":
                scalars[g.name] = sc_map.get(g.name, 1 if g.dtype.is_int else 0.5)
                continue
            if g.name == "desc":
                inputs["desc"] = desc; in_dts["desc"] = "int64"
                continue
            if g.name == "cfg":
                inputs["cfg"] = cfg; in_dts["cfg"] = "float32"
                continue
            sh = tuple(dims[dn] for dn in g.dims) if g.dims else (1,)
            if g.role == "input":
                if g.dtype.name == "bfloat16":
                    inputs[g.name] = bf16_bits_u16((rng.standard_normal(sh) * 0.25).astype(np.float32))
                elif g.dtype.name in ("int32", "int64"):
                    inputs[g.name] = np.zeros(sh, dtype=np.int64 if g.dtype.name == "int64" else np.int32)
                else:
                    inputs[g.name] = rng.uniform(0.5, 1.5, size=sh).astype(np.float32)
                in_dts[g.name] = g.dtype.name
            else:
                out_shapes[g.name] = sh; out_dts[g.name] = g.dtype.name
                if op in ("mirror", "normalize") and g.dtype.name == "bfloat16":
                    # In-place output buffers: seed non-zero values so mirror/normalize outputs are non-vacuous
                    out_init[g.name] = bf16_bits_u16((rng.standard_normal(sh) * 0.5).astype(np.float32))
                else:
                    zero_init.add(g.name)
    elif fam == "dion_bank":
        # Valid descriptor & buffer geometry matching family_checks._custom_check_dion_bank
        op = str(plan.get("dion.op", ""))
        B, rows, cols, k0 = 2, 256, 64, 64
        parts = cols // 64
        levels = int(math.log2(rows))
        cr = cols * rows
        kc = k0 * cols
        blocks = (cr + 255) // 256
        rg = 2
        desc = np.zeros((B, 4), dtype=np.int64)
        po = ro = eo = 0
        for b in range(B):
            st = rows + 4
            desc[b] = [po, st, ro, eo]
            po += cols * st + 8
            ro += cr
            eo += rows
        tw_sz = max(po, 128)
        dims = {
            "R": B, "TG": po, "TW": tw_sz, "TM": ro, "TV": eo,
            "CR": cr, "KC": kc, "RP": rows * parts, "MR": rows, "MK": k0,
            "K2": k0 * 2, "DB4": blocks * 4, "S1": 3, "RG": rg,
            "C2": 4, "C4": 4, "F1": 1, "FN": 56, "SP": 2, "S2": 2, "D4": 4,
        }
        sc_map = {
            "rows": rows, "cols": cols, "k": k0, "parts": parts, "levels": levels,
            "regions": rg, "total_n": 56, "num_spans": 2, "commit": 1 if op == "fallback_copy" else 0,
            "multiplier": 10.0, "factor": float(math.sqrt(rows / cols)), "direction_scale": 1.0,
        }
        for g in abi_args:
            if g.role == "scalar_in":
                scalars[g.name] = sc_map.get(g.name, 1 if g.dtype.is_int else 0.5)
                continue
            if g.name == "desc":
                inputs["desc"] = desc; in_dts["desc"] = "int64"
                continue
            sh = tuple(dims[dn] for dn in g.dims) if g.dims else (1,)
            if g.role == "input":
                if g.name == "indices":
                    inputs[g.name] = np.stack([rng.permutation(rows)[:k0].astype(np.int32) for _ in range(B)])
                elif g.name == "rank":
                    rk = np.full((B, rows), -1, dtype=np.int32)
                    for b in range(B):
                        rk[b, :k0] = np.arange(k0, dtype=np.int32)
                    inputs[g.name] = rk
                elif g.name == "spans":
                    inputs[g.name] = np.array([[4, 20], [50, 90]], dtype=np.int32)
                elif g.name == "checks":
                    chk = np.zeros(sh, dtype=np.int32)
                    if op == "latch" and (seed % 2 == 0):
                        chk[0, 0] = 1
                    inputs[g.name] = chk
                elif g.name == "fault":
                    inputs[g.name] = np.array([0.0], dtype=np.float32)
                elif g.name == "s":
                    inputs[g.name] = np.array([0.001, 1.0, 1.0], dtype=np.float32)
                elif g.dtype.name == "bfloat16":
                    inputs[g.name] = bf16_bits_u16((rng.standard_normal(sh) * 0.25).astype(np.float32))
                elif g.dtype.name in ("int32", "int64"):
                    inputs[g.name] = np.zeros(sh, dtype=np.int64 if g.dtype.name == "int64" else np.int32)
                else:
                    inputs[g.name] = rng.uniform(0.5, 1.5, size=sh).astype(np.float32)
                in_dts[g.name] = g.dtype.name
            else:
                out_shapes[g.name] = sh; out_dts[g.name] = g.dtype.name
                if op == "latch" and g.name == "fault":
                    # Non-zero seeded initial fault value: clean seeds keep it, faulting seeds overwrite with NaN
                    out_init[g.name] = np.array([float(rng.uniform(1.0, 2.0))], dtype=np.float32)
                elif op == "fallback_copy" and g.name in ("fw", "fm", "fv"):
                    # Seeded source buffers read when commit == 1 and copied into w, m, v
                    out_init[g.name] = rng.uniform(0.25, 1.75, size=sh).astype(np.float32)
                else:
                    zero_init.add(g.name)
    else:
        raise ValueError(f"probes.py: unhandled special family {fam!r}")

    return ProbeSpec(
        program=prog.name, family=fam, seed=seed, dims=dims,
        inputs=inputs, input_dtypes=in_dts, scalars=scalars,
        output_shapes=out_shapes, output_dtypes=out_dts,
        output_zero_init=zero_init, output_init=out_init,
        device_ptr_bufs=dev_ptr_bufs, compare_outputs=tuple(sorted(out_shapes)),
    ).finalize()


def _make_free_probe(prog, plan, seed: int, dims_override: dict[str, int] | None) -> ProbeSpec:
    """Pure-NumPy probe for map, row, reduction, scan, select, rle, ntr, rbk, sbk, ubk, three_way,
    histogram, radix_sort, batched_topk, segmented_radix_sort, doc_bounds, eos_segments."""
    rng = np.random.default_rng(seed)
    fam = str(plan.get("family", "map"))
    ex = _extent_rules(plan)
    ov = dict(dims_override or {})

    eq_r = ex.get("R", {}).get("equal")
    eq_c = ex.get("C", {}).get("equal")
    mult_r = ex.get("R", {}).get("multiple", 1)
    mult_c = ex.get("C", {}).get("multiple", 1)

    is_1d_cub = fam in ("scan", "select", "rle", "ntr", "rbk", "sbk", "ubk", "three_way", "histogram", "radix_sort")
    if eq_r is not None:
        rows0 = int(eq_r)
    elif "R" in ov:
        rows0 = int(ov["R"])
    elif fam in ("batched_topk", "segmented_radix_sort"):
        rows0 = _round_up(4, mult_r)
    elif is_1d_cub:
        rows0 = 1
    else:
        rows0 = _round_up(64, mult_r)

    if eq_c is not None:
        cols = int(eq_c)
    elif "C" in ov:
        cols = int(ov["C"])
    elif is_1d_cub:
        cols = _round_up(2048, mult_c)
    elif fam in ("batched_topk", "segmented_radix_sort"):
        cols = _round_up(256, mult_c)
    else:
        cols = _round_up(256, mult_c)

    gr = prog.graph
    dnames = dict(gr.dim_names)
    dim_typ = {dnames.get(k, k): v for k, v in gr.dims}
    for dn, typ in gr.dim_decls:
        if typ is not None and (dn not in dim_typ or dim_typ[dn] is None):
            dim_typ[dn] = typ
    doms = dict(prog.graph.domains)
    batch = 0 if not gr.batch_dim_name else (dim_typ.get(gr.batch_dim_name) or 3)
    rows = rows0 * batch if batch else rows0
    rdim, cdim = gr.shape_dims
    dims = {"R": rows0, "C": cols}
    if batch:
        dims["L"] = batch

    tables = {td.gather: td for td in gr.decls if td.role == "input" and td.kind == "data" and td.gather}
    nv = max(rows // 3 + 7, 5)
    segs = {td.name: td for td in gr.decls if td.role == "input" and td.kind == "data" and td.seg}
    segidx = {nm: s for s in segs.values() for nm in s.seg[:2]}
    ns = 2 * rows + 5
    if segs:
        owner = np.minimum(rng.geometric(0.35, size=ns) - 1, rows - 1) if rows > 1 else np.zeros(ns, np.int64)
        owner = rng.permutation(rows)[owner % rows] if rows > 1 else owner
        pos = np.argsort(owner, kind="stable").astype(np.int32)
        off = np.concatenate([[0], np.cumsum(np.bincount(owner, minlength=rows))]).astype(np.int32)

    inputs: dict[str, np.ndarray] = {}
    in_dts: dict[str, str] = {}
    scalars: dict[str, int | float] = {}
    topk_k = min(cols, 16)

    for td in gr.decls:
        if td.role != "input":
            continue
        if td.name in segidx:
            arr = off if td.name == segidx[td.name].seg[0] else pos
            inputs[td.name] = arr; in_dts[td.name] = "int32"
            continue
        if td.name in tables:
            ix = rng.integers(0, nv, size=rows)
            ix[: min(nv, rows)] = rng.permutation(nv)[: min(nv, rows)]
            dt_n = "int32" if td.dtype.name == "int32" else "int64"
            inputs[td.name] = ix.astype(np.int32 if dt_n == "int32" else np.int64)
            in_dts[td.name] = dt_n
            continue
        if td.kind == "data" and td.dtype.name in ("int32", "int64") and len(td.dims) == 1:
            dt_n = "int32" if td.dtype.name == "int32" else "int64"
            inputs[td.name] = rng.integers(0, cols, size=rows).astype(np.int32 if dt_n == "int32" else np.int64)
            in_dts[td.name] = dt_n
            continue
        if td.kind == "scalar":
            if td.dtype.is_int:
                if td.name == "k" and fam == "batched_topk":
                    val = int(doms.get(td.name, topk_k))
                    topk_k = val
                elif td.name == "begin_bit":
                    val = int(doms.get(td.name, 0))
                elif td.name == "end_bit":
                    val = int(doms.get(td.name, 32))
                elif td.name == "num_levels":
                    val = int(doms.get(td.name, 17))
                elif td.name == "lower":
                    val = int(doms.get(td.name, -500))
                elif td.name == "upper":
                    val = int(doms.get(td.name, 500))
                elif td.name == "init" and "min" in prog.name and td.dtype.name == "uint32":
                    val = int(doms.get(td.name, 0xFFFFFFFF))
                else:
                    val = int(doms.get(td.name, 7))
                if td.device:
                    inputs[td.name] = np.array([val], dtype=np.int32); in_dts[td.name] = "int32"
                else:
                    scalars[td.name] = val
            else:
                if td.name == "lower":
                    fval = float(doms.get(td.name, -1.0))
                elif td.name == "upper":
                    fval = float(doms.get(td.name, 1.0))
                else:
                    fval = float(doms.get(td.name, 1e-6 if td.name == "eps" else 0.5))
                if td.device:
                    inputs[td.name] = np.array([fval], dtype=np.float32); in_dts[td.name] = "float32"
                else:
                    scalars[td.name] = fval
            continue

        # 2D / 1D tensor inputs
        dtn = td.dtype.name
        is_run_keys = fam in ("rle", "ntr", "rbk", "sbk", "ubk") and td.name == "keys"
        if len(td.dims) == 2 and dtn == "int64":
            eos_val = int(doms.get("eos", 7))
            x = rng.integers(0, 64, size=(rows, cols), dtype=np.int64)
            x[rng.random((rows, cols)) < 0.08] = eos_val
            inputs[td.name] = x; in_dts[td.name] = "int64"
            continue
        if len(td.dims) == 2 and dtn == "uint8":
            if fam == "histogram":
                x = rng.integers(0, 256, size=(rows, cols), dtype=np.uint8)
            else:
                x = rng.choice(np.array([0, 0, 1, 255], dtype=np.uint8), size=(rows, cols))
            inputs[td.name] = x; in_dts[td.name] = "uint8"
            continue
        if len(td.dims) == 2 and dtn == "uint16":
            inputs[td.name] = rng.integers(0, 65536, size=(rows, cols), dtype=np.uint16); in_dts[td.name] = "uint16"
            continue
        if len(td.dims) == 2 and fam == "histogram" and dtn in ("int32", "float32"):
            if dtn == "int32":
                lo_h, hi_h = int(scalars.get("lower", -500)), int(scalars.get("upper", 500))
                x = rng.integers(lo_h - 50, hi_h + 50, size=(rows, cols), dtype=np.int64).astype(np.int32)
            else:
                lo_h, hi_h = float(scalars.get("lower", -1.0)), float(scalars.get("upper", 1.0))
                x = rng.uniform(lo_h - 0.25, hi_h + 0.25, size=(rows, cols)).astype(np.float32)
            inputs[td.name] = x; in_dts[td.name] = dtn
            continue
        if len(td.dims) == 2 and dtn in ("int32", "uint32"):
            if is_run_keys:
                x = np.empty((rows, cols), dtype=np.int32 if dtn == "int32" else np.uint32)
                for r in range(rows):
                    pos_c, k_cur = 0, int(rng.integers(-50, 50)) if dtn == "int32" else int(rng.integers(0, 100))
                    while pos_c < cols:
                        rlen = int(rng.choice([1, 2, 3, 5, 11, 29]))
                        end_c = min(cols, pos_c + rlen)
                        x[r, pos_c:end_c] = k_cur
                        pos_c = end_c
                        k_cur = int(rng.integers(-500, 500)) if dtn == "int32" else int(rng.integers(0, 1000))
            elif dtn == "int32":
                d1_typ = dim_typ.get(td.dims[1])
                small_i = td.dims[1] != cdim and d1_typ is not None and not td.gather and not td.seg
                if small_i:
                    x = rng.integers(0, max(1, cols), size=(rows, d1_typ), dtype=np.int64).astype(np.int32)
                else:
                    nr = nv if td.gather else rows
                    x = rng.integers(-1000, 1000, size=(nr, cols), dtype=np.int64).astype(np.int32)
            else:
                nr = nv if td.gather else rows
                lo_u, hi_u = (1000, 1000000) if fam == "reduction" else (0, 2000)
                x = rng.integers(lo_u, hi_u, size=(nr, cols), dtype=np.uint64).astype(np.uint32)
            inputs[td.name] = x; in_dts[td.name] = dtn
            continue
        if len(td.dims) == 2 and is_run_keys:
            x = np.empty((rows, cols), dtype=np.float32)
            for r in range(rows):
                pos_c = 0
                while pos_c < cols:
                    rlen = int(rng.choice([1, 2, 3, 5, 11, 29]))
                    end_c = min(cols, pos_c + rlen)
                    x[r, pos_c:end_c] = np.float32(rng.integers(-64, 64)) * np.float32(0.25)
                    pos_c = end_c
            inputs[td.name] = x; in_dts[td.name] = "float32"
            continue
        if dtn in ("float8_e4m3fn", "float8_e5m2"):
            x = (rng.standard_normal((rows, cols)) * 0.5).astype(np.float32)
            fmt_k = "mxfp8_e5m2" if dtn == "float8_e5m2" else "mxfp8"
            codes, _ = F.FORMATS[fmt_k].quantise(x, axis=1)
            inputs[td.name] = np.ascontiguousarray(codes); in_dts[td.name] = dtn
            continue

        if len(td.dims) == 2:
            d1_typ = dim_typ.get(td.dims[1])
            small = td.dims[1] != cdim and d1_typ is not None and not td.gather and not td.seg
            x = (rng.standard_normal((nv if td.gather else ns if td.seg else rows,
                                      d1_typ if small else cols)) * 0.5).astype(np.float32)
        else:
            x = (rng.standard_normal(rows if td.dims[0] == rdim else cols) * 0.5).astype(np.float32)
        if doms.get(td.name) == "nonneg":
            x = np.abs(x)
        elif doms.get(td.name) == "pos":
            x = np.abs(x) + np.float32(0.5)
        if dtn == "bfloat16":
            arr = bf16_bits_u16(F.round_bf16(x))
        elif dtn == "float16":
            arr = x.astype(np.float16)
        else:
            arr = x
        if batch and td.batch:
            arr = arr.reshape((batch, rows0, -1) if arr.ndim == 2 else (batch, rows0))
        inputs[td.name] = arr; in_dts[td.name] = dtn

    # Outputs & workspaces from program graph ABI
    abi = program_abi(prog)
    if fam == "segmented_radix_sort":
        seg_len = max(1, cols // max(1, rows0))
        inputs["seg_beg"] = np.array([i * seg_len for i in range(rows0)], dtype=np.int32)
        inputs["seg_end"] = np.array([min(cols, (i + 1) * seg_len) for i in range(rows0)], dtype=np.int32)
        in_dts["seg_beg"] = "int32"
        in_dts["seg_end"] = "int32"
    if plan.get("colred.rows_per_warp"):
        _n = plan["colred.rows_per_warp"] if plan.get("colred.partial") in ("warp", "cols") else plan["rows_per_cta"] * plan["colred.rows_per_warp"]
        parts = max(1, -(-rows // _n))
    else:
        parts = max(64, (rows + 7) // 8)
    if fam in ("scan", "select", "rle", "ntr", "rbk", "sbk", "ubk", "three_way"):
        parts = max(parts, (cols + 255) // 256 + 16)
    elif fam == "histogram":
        parts = max(parts, 480 * max(1, int(scalars.get("num_levels", 17)) - 1))
    elif fam == "radix_sort":
        parts = max(parts, ((cols + 2047) // 2048 + 8) * 256)
    elif fam == "segmented_radix_sort":
        parts = max(parts, rows * 512)
    bins = max(1, int(scalars.get("num_levels", 17)) - 1) if fam == "histogram" else 16

    core_names = {td.name for td in gr.decls}
    out_shapes: dict[str, tuple[int, ...]] = {}
    out_dts: dict[str, str] = {}
    zero_init: set[str] = set()
    compare_outs: list[str] = []
    t_out: set[str] = set()
    in_place_outs = {o_nm for o_nm, _ in gr.inplace}

    for g in abi.args:
        if g.role != "output":
            continue
        if g.name in in_place_outs:
            compare_outs.append(g.name)
            continue
        if g.kind == "scale":
            if getattr(g, "sf_layout", "cutlass_128x4") == "flat_2d":
                sh = (rows * (cols // g.vec),)
            else:
                sh = (_blocked_scale_bytes(rows, cols // g.vec),)
            out_shapes[g.name] = sh; out_dts[g.name] = "uint8"
            compare_outs.append(g.name)
            continue
        if g.name == "state_hdr":
            out_shapes[g.name] = (4,); out_dts[g.name] = "int32"; zero_init.add(g.name); continue
        if g.name == "state_tiles":
            out_shapes[g.name] = (max(1, parts),); out_dts[g.name] = "int64"; zero_init.add(g.name); continue
        if g.name == "state_err":
            out_shapes[g.name] = (8,); out_dts[g.name] = "int32"; zero_init.add(g.name); continue
        if g.name == "priv":
            out_shapes[g.name] = (max(1, parts),); out_dts[g.name] = "int32"; zero_init.add(g.name); continue
        if g.name == "rs_ws":
            out_shapes[g.name] = (1664,); out_dts[g.name] = "int32"; zero_init.add(g.name); continue
        if g.name in ("rs_lb0", "rs_lb1"):
            out_shapes[g.name] = (max(256, parts),); out_dts[g.name] = "int32"; zero_init.add(g.name); continue
        if g.name == "seg_ws":
            out_shapes[g.name] = (max(4096, parts),); out_dts[g.name] = "int32"; zero_init.add(g.name); continue

        if g.dims == ("R", "C"):
            sh = (rows0, cols)
        elif g.dims == ("R", "K"):
            sh = (rows0, topk_k)
        elif g.dims == ("G", "C"):
            sh = (parts, cols)
        elif g.dims == ("C",):
            sh = (cols,)
        elif len(g.dims) == 2 and g.dims[1].startswith(("Q", "K")):
            sh = (rows0, abi.size_hints[g.dims[1]])
        elif g.dims == ("H",):
            sh = ((rows0 + 1) // 2,)
        elif g.dims == ("T",):
            sh = (1,)
        elif g.dims == ("G",):
            sh = (parts,)
        elif g.dims == ("B",):
            sh = (bins,)
        else:
            sh = (rows0,)
        if g.batch:
            sh = (batch,) + sh
            if len(sh) == 2:
                t_out.add(g.name)
        out_shapes[g.name] = sh
        out_dts[g.name] = g.dtype.name
        zero_init.add(g.name)
        if g.name in core_names:
            compare_outs.append(g.name)

    return ProbeSpec(
        program=prog.name, family=fam, seed=seed, dims=dims,
        inputs=inputs, input_dtypes=in_dts, scalars=scalars,
        output_shapes=out_shapes, output_dtypes=out_dts,
        output_zero_init=zero_init, compare_outputs=tuple(sorted(set(compare_outs))),
        transposed_outputs=t_out,
    ).finalize()


def make_probe(prog, plan=None, *, seed: int | None = None, dims: dict[str, int] | None = None) -> ProbeSpec:
    """Build one canonical torch-free pure-NumPy ``ProbeSpec`` for any Sleek or user-catalog DSL program."""
    pl = plan if plan is not None else make_plan(prog)
    sd = default_probe_seed(prog.name) if seed is None else int(seed)
    is_gemm = program_abi(prog).is_gemm
    fam = str(pl.get("family") or ("gemm" if is_gemm else "map"))
    if is_gemm:
        return _make_gemm_probe(prog, pl, sd, dims)
    if fam == "model_ops":
        return _make_model_ops_probe(prog, pl, sd, dims)
    if fam == "attention":
        return _make_attention_probe(prog, pl, sd, dims)
    if fam == "windowed_pointer":
        return _make_windowed_pointer_probe(prog, pl, sd)
    if fam in ("grouped_gemm", "rope", "batched_dual_quantize", "batched_transpose",
               "health_scan", "health_merge", "muon_arena", "anvil_bank", "dion_bank"):
        return _make_bank_or_special_probe(prog, pl, sd)
    return _make_free_probe(prog, pl, sd, dims)

