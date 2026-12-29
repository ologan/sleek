# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Local CPU-only cross-compilation and content-addressed ``Bundle`` builder for ``sleek.remote``.

Key guarantees:
  - Computes expected outputs locally using the exact same shared pure-NumPy float64/exact oracles
    as local verification (``sleek.dsl._oracle.model_oracles`` and ``sleek.dsl._oracle.cub_ops``).
  - Ships BOTH seeded inputs (``inputs.npz``) and expected outputs (``expected.npz``) plus an input
    SHA-256 digest inside the bundle so remote verdicts verify correctness and detect input drift.
  - Marks per-kernel ``deterministic`` flag so exact-digest goldens apply only to deterministic ops.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import os
import shutil
import subprocess
import tarfile
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from sleek import _cpu_budget
from sleek._aot import (
    _AOT_WORKER_POOL as _AOT_WORKER_POOL,
    _DYNAMIC_WORKER_ENV_KEYS as _DYNAMIC_WORKER_ENV_KEYS,
    _AotWorkerPool as _AotWorkerPool,
    _compile_catalog_via_worker as _compile_catalog_via_worker,
    _compile_one_subprocess as _compile_one_subprocess,
    _compile_program_via_worker as _compile_program_via_worker,
    _extract_prog_pins as _extract_prog_pins,
    _unwrap_pins as _unwrap_pins,
    _WorkerHandle as _WorkerHandle,
    check_glibc_max as check_glibc_max,
    shutdown_aot_worker_pool as shutdown_aot_worker_pool,
)
from sleek._dtype import bf16_u16_to_f32 as _bf16_u16_to_f32
from sleek.dsl._core.base import default_card_for
from sleek.dsl._core.paths import source_hash
from sleek.dsl._core.plan.core import make_plan

from ..dsl._oracle.formats import round_bf16
from ..dsl._oracle.model_oracles import (
    attention_decode_merge_oracle,
    attention_decode_split_oracle,
    attention_prefill_oracle,
    bf16_bits_u16,
    bf16_gemv_oracle,
    gemv_residual_oracle,
    rms_gemv_oracle,
    rms_norm_oracle,
    rms_swiglu_gemv_oracle,
    rope_kv_write_oracle,
    swiglu_oracle,
)


@dataclass(frozen=True)
class PipelineStageSpec:
    """One compiled C-ABI ``.so`` stage inside a multi-stage ``PipelineSpec``."""

    name: str
    so_rel: str
    header_rel: str
    scalars: dict[str, int | float] | None = None
    regs: int | None = None
    stack_bytes: int | None = None
    arg_map: dict[str, str] | None = None
    phase: str = ""


@dataclass(frozen=True)
class PipelineSpec:
    """Ordered sequence of C-ABI ``.so`` stages sharing device buffers and timed in one CUDA Graph."""

    stages: tuple[PipelineStageSpec, ...]
    buffers: list[dict[str, Any]]
    outputs: list[str]
    bench_buffers: list[dict[str, Any]] | None = None
    bench_scalars: dict[str, int | float] | None = None


@dataclass(frozen=True)
class KernelSpec:
    name: str
    target: str
    card: str
    plan_hash: str
    program_hash: str
    dims: dict[str, int]
    so_rel: str
    header_rel: str
    manifest_rel: str
    scalars: dict[str, int | float] | None = None
    seed: int = 17401
    reps: int = 20
    warmup: int = 5
    measure_noise: bool = False
    max_glibc: str = ""
    inputs_rel: str = ""
    input_digest: str = ""
    expected_rel: str = ""
    oracle_checks: dict[str, dict[str, Any]] | None = None
    deterministic: bool = True
    watchdog_s: float | None = None
    ptx_norm: str = ""
    ptx_bag: str = ""
    lint: dict[str, Any] | None = None
    cuda_graph: bool = True
    graph_iters: int = 5
    interleave_group: str = ""
    kind: str = "kernel"
    pipeline: dict[str, Any] | None = None


@dataclass(frozen=True)
class Bundle:
    bundle_id: str
    target: str
    card: str
    dsl_version: str
    source_hash: str
    kernels: tuple[KernelSpec, ...]
    archive_bytes: bytes
    compile_s: float

    def write(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(self.archive_bytes)
        return p


def _compute_input_digest(inputs: dict[str, np.ndarray], scalars: dict[str, int | float]) -> str:
    h = hashlib.sha256()
    for k in sorted(inputs):
        if k.startswith("__bench_"):
            continue
        arr = np.ascontiguousarray(inputs[k])
        h.update(k.encode())
        h.update(str(arr.dtype).encode())
        h.update(str(arr.shape).encode())
        h.update(arr.tobytes())
    h.update(json.dumps({k: scalars[k] for k in sorted(scalars)}, sort_keys=True).encode())
    return h.hexdigest()[:24]


def _default_input_array(arg: dict[str, Any], dims: dict[str, int], rng: np.random.Generator) -> np.ndarray:
    kind = arg["kind"]
    dt = arg["dtype"]
    if kind in ("scalar", "device_scalar"):
        shape = (1,)
    elif kind == "scales":
        is_b = (arg.get("scales") == "b") or str(arg.get("name", "")).startswith("b_")
        m = dims.get("N" if is_b else "M", dims.get("R", 128))
        k = dims.get("K", dims.get("C", 128))
        vec = int(arg.get("vec", 32) or 32)
        k_blk = max(4, (k + vec - 1) // vec)
        k_pad = ((k_blk + 3) // 4) * 4
        shape = (((m + 127) // 128) * 128 * k_pad,)
    else:
        shape = tuple(int(dims[d]) for d in arg["dims"])
        if arg.get("batch"):
            shape = (int(dims[arg["batch"]]),) + shape
        if dt == "float4_e2m1fn" and shape:
            shape = (*shape[:-1], shape[-1] // 2)
    is_in = arg.get("role") == "input"
    if dt == "bfloat16":
        if is_in:
            return bf16_bits_u16(round_bf16((rng.standard_normal(shape) * 0.25).astype(np.float32)))
        return np.zeros(shape, dtype=np.uint16)
    np_dt = {
        "float32": np.float32, "float16": np.float16, "int32": np.int32, "uint32": np.uint32,
        "int64": np.int64, "uint16": np.uint16, "uint8": np.uint8,
        "float4_e2m1fn": np.uint8, "float8_e4m3fn": np.uint8, "float8_e5m2": np.uint8, "float8_e8m0fnu": np.uint8,
    }[dt]
    if not is_in:
        return np.zeros(shape, dtype=np_dt)
    if np_dt in (np.float32, np.float16):
        return (rng.standard_normal(shape) * 0.25).astype(np_dt)
    if arg.get("name") == "offsets" and np_dt in (np.int32, np.int64) and len(shape) == 1 and shape[0] >= 2:
        total = int(dims.get("TK", dims.get("R", dims.get("M", shape[0] - 1))))
        return np.linspace(0, total, shape[0], dtype=np_dt)
    if np_dt == np.uint8:
        return rng.integers(0, 64, size=shape, dtype=np.uint8)
    return rng.integers(0, 64, size=shape, dtype=np_dt)


def _is_prefill_attention_manifest(prog_name: str, manifest: dict[str, Any]) -> bool:
    if prog_name in (
        "attn_prefill_gqa",
        "attn_prefill_tc_gqa_d64",
        "attn_prefill_tc_gqa_d128",
        "attn_prefill_tc_gqa_b128_d64",
        "attn_prefill_tc_gqa_b128_d128",
    ):
        return True
    names = {str(a["name"]) for a in manifest.get("arguments", [])}
    return {"q", "k", "v", "o", "h_q", "h_kv", "scale"}.issubset(names) and "q_offset" in names


def _extract_attn_variant_params(program: Any) -> dict[str, Any]:
    """Read Tier-1 attention variant parameters from a ``Program`` or ``AttentionVariant``."""
    out: dict[str, Any] = {
        "causal": True,
        "softcap": 0.0,
        "alibi": False,
        "alibi_scale": 1.0,
        "sink_logit": None,
        "score_mod": None,
        "mask_mod": None,
        "batched_4d": False,
        "block_mask": False,
        "doc_mask": False,
        "key_mask": False,
        "head_bias": False,
        "score_bias": False,
    }
    if program is None:
        return out
    pins = _extract_prog_pins(program, getattr(program, "target", "sm_100f"))
    if "attn.causal" in pins:
        out["causal"] = bool(pins["attn.causal"])
    if "attn.softcap" in pins:
        out["softcap"] = float(pins["attn.softcap"] or 0.0)
    if "attn.alibi" in pins:
        out["alibi"] = bool(pins["attn.alibi"])
    if "attn.alibi_scale" in pins:
        out["alibi_scale"] = float(pins["attn.alibi_scale"])
    if "attn.sink_logit" in pins:
        v = pins["attn.sink_logit"]
        out["sink_logit"] = float(v) if v is not None else None
    if "attn.score_mod" in pins and pins["attn.score_mod"] is not None:
        out["score_mod"] = pins["attn.score_mod"]
    if "attn.mask_mod" in pins and pins["attn.mask_mod"] is not None:
        out["mask_mod"] = pins["attn.mask_mod"]
    if "attn.batched_4d" in pins:
        out["batched_4d"] = bool(pins["attn.batched_4d"])
    if "attn.block_mask" in pins:
        out["block_mask"] = bool(pins["attn.block_mask"])
    if "attn.doc_mask" in pins:
        out["doc_mask"] = bool(pins["attn.doc_mask"])
    if "attn.key_mask" in pins:
        out["key_mask"] = bool(pins["attn.key_mask"])
    if "attn.head_bias" in pins:
        out["head_bias"] = bool(pins["attn.head_bias"])
    if "attn.score_bias" in pins:
        out["score_bias"] = bool(pins["attn.score_bias"])
    return out


def build_inputs_and_oracle(
    prog_name: str,
    manifest: dict[str, Any],
    dims: dict[str, int],
    scalars: dict[str, int | float] | None,
    seed: int,
    *,
    program: Any = None,
    inputs_fn: Any = None,
    oracle_fn: Any = None,
    custom_checks: dict[str, dict[str, Any]] | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, dict[str, Any]], bool]:
    """Generate seeded host inputs and local float64/exact oracle outputs + comparison specs.

    Supports built-in catalog programs, Tier-1 ``AttentionVariant`` programs, generic `@kernel`
    Programs, AND custom ``inputs_fn`` / ``oracle_fn`` callbacks for ``ExternalKernel``s.
    Returns ``(inputs_dict, expected_dict, oracle_checks, deterministic)``.
    """
    rng = np.random.default_rng(int(seed))
    sc = dict(scalars or {})
    inputs: dict[str, np.ndarray] = {}
    if inputs_fn is not None:
        inputs = dict(inputs_fn(dims, sc, int(seed)))
        for a in manifest["arguments"]:
            if a["kind"] != "number" and a["name"] not in inputs:
                inputs[a["name"]] = _default_input_array(a, dims, rng)
    else:
        for a in manifest["arguments"]:
            if a["kind"] == "number":
                continue
            inputs[a["name"]] = _default_input_array(a, dims, rng)

    expected: dict[str, np.ndarray] = {}
    checks: dict[str, dict[str, Any]] = {}
    from ..dsl._verify.records import default_deterministic
    deterministic = default_deterministic(prog_name)

    if oracle_fn is not None:
        ores = oracle_fn(inputs, dims, sc)
        if isinstance(ores, tuple) and len(ores) == 2:
            exp_map, chk_map = ores
            expected.update({str(k): np.ascontiguousarray(v) for k, v in exp_map.items()})
            checks.update(chk_map)
        elif isinstance(ores, dict):
            expected.update({str(k): np.ascontiguousarray(v) for k, v in ores.items()})
            for k in expected:
                checks[k] = dict((custom_checks or {}).get(k, {"mode": "tol", "rtol": 2e-2, "atol": 2e-2}))
        else:
            raise TypeError(
                f"oracle_fn for {prog_name!r} must return dict[name, ndarray] or (expected_dict, checks_dict)"
            )
        if custom_checks:
            checks.update(custom_checks)
        return inputs, expected, checks, deterministic

    if prog_name == "embed_gather_bf16":
        V = int(dims["V"])
        T = int(dims["R"])
        toks = rng.integers(0, V, size=(T,), dtype=np.int32)
        inputs["tokens"] = toks
        tbl = inputs["table"]  # uint16 raw BF16 bits
        expected["out"] = np.ascontiguousarray(tbl[toks])
        checks["out"] = {"mode": "exact"}
    elif prog_name == "rms_norm_bf16":
        x_f32 = _bf16_u16_to_f32(inputs["x"])
        w_f32 = _bf16_u16_to_f32(inputs["weight"])
        eps = float(sc.get("eps", 1e-5))
        expected["out"] = rms_norm_oracle(x_f32, w_f32, eps).astype(np.float32)
        checks["out"] = {"mode": "tol", "rtol": 2e-2, "atol": 2e-2}
    elif prog_name == "swiglu_bf16":
        expected["out"] = swiglu_oracle(_bf16_u16_to_f32(inputs["gate"]), _bf16_u16_to_f32(inputs["up"])).astype(np.float32)
        checks["out"] = {"mode": "tol", "rtol": 2e-2, "atol": 2e-2}
    elif prog_name == "residual_add_bf16":
        a_f32 = _bf16_u16_to_f32(inputs["a"])
        b_f32 = _bf16_u16_to_f32(inputs["b"])
        expected["out"] = bf16_bits_u16(round_bf16((a_f32 + b_f32).astype(np.float32)))
        checks["out"] = {"mode": "exact"}
    elif prog_name == "rope_kv_write_bf16":
        H_q = int(sc["h_q"])
        H_kv = int(sc["h_kv"])
        D = int(sc["head_dim"])
        MS = int(dims["MS"])
        inter = int(sc.get("interleaved", 0))
        inv_f = 1.0 / (100000.0 ** (np.arange(0, D, 2, dtype=np.float64) / D))
        ang = np.arange(MS, dtype=np.float64)[:, None] * inv_f[None, :]
        cs = np.concatenate([np.cos(ang), np.sin(ang)], axis=-1).astype(np.float32)
        inputs["cos_sin"] = cs
        pos0 = 2
        inputs["pos_dev"] = np.array([pos0], dtype=np.int32)
        qref, kref, vref_u16 = rope_kv_write_oracle(
            _bf16_u16_to_f32(inputs["q_in"]), _bf16_u16_to_f32(inputs["k_in"]), _bf16_u16_to_f32(inputs["v_in"]),
            cs, pos0, h_q=H_q, h_kv=H_kv, head_dim=D, interleaved=inter,
        )
        T = int(dims["R"])
        k_exp = np.zeros((MS, H_kv * D), dtype=np.float32)
        k_exp[pos0:pos0 + T] = kref.astype(np.float32)
        v_exp = np.zeros((MS, H_kv * D), dtype=np.uint16)
        v_exp[pos0:pos0 + T] = vref_u16
        expected["q_out"] = qref.astype(np.float32)
        expected["k_cache"] = k_exp
        expected["v_cache"] = v_exp
        checks["q_out"] = {"mode": "tol", "rtol": 2e-2, "atol": 2e-2}
        checks["k_cache"] = {"mode": "tol", "rtol": 2e-2, "atol": 2e-2}
        checks["v_cache"] = {"mode": "exact"}
    elif prog_name == "bf16_gemv":
        expected["y"] = bf16_gemv_oracle(_bf16_u16_to_f32(inputs["x"]), _bf16_u16_to_f32(inputs["w"])).astype(np.float32)
        checks["y"] = {"mode": "tol", "rtol": 2e-2, "atol": 2e-2}
    elif prog_name == "rms_gemv_bf16":
        eps = float(sc.get("eps", 1e-5))
        expected["y"] = rms_gemv_oracle(
            _bf16_u16_to_f32(inputs["x"]), _bf16_u16_to_f32(inputs["rms_w"]), _bf16_u16_to_f32(inputs["w"]), eps,
        ).astype(np.float32)
        checks["y"] = {"mode": "tol", "rtol": 2e-2, "atol": 2e-2}
    elif prog_name == "rms_swiglu_gemv_bf16":
        eps = float(sc.get("eps", 1e-5))
        expected["y"] = rms_swiglu_gemv_oracle(
            _bf16_u16_to_f32(inputs["x"]), _bf16_u16_to_f32(inputs["rms_w"]), _bf16_u16_to_f32(inputs["w_gu"]), eps,
        ).astype(np.float32)
        checks["y"] = {"mode": "tol", "rtol": 2e-2, "atol": 2e-2}
    elif prog_name == "gemv_residual_bf16":
        expected["y"] = gemv_residual_oracle(
            _bf16_u16_to_f32(inputs["x"]), _bf16_u16_to_f32(inputs["w"]), _bf16_u16_to_f32(inputs["residual"]),
        ).astype(np.float32)
        checks["y"] = {"mode": "tol", "rtol": 2e-2, "atol": 2e-2}
    elif prog_name == "argmax_step_bf16":
        V = int(dims["V"])
        MO = int(dims["MO"])
        lg_f32 = round_bf16(rng.standard_normal((1, V)).astype(np.float32))
        want = min(V - 1, 1234)
        lg_f32[0, want] = np.float32(99.5)
        inputs["logits"] = bf16_bits_u16(lg_f32)
        inputs["cur_tok"] = np.array([0], dtype=np.int32)
        inputs["pos_dev"] = np.array([5], dtype=np.int32)
        inputs["out_tokens"] = np.zeros((MO,), dtype=np.int32)
        # Note: argmax_step mutates cur_tok/pos_dev/out_tokens across warmup+reps, so verify on the first correctness pass!
        expected["cur_tok"] = np.array([want], dtype=np.int32)
        expected["pos_dev"] = np.array([6], dtype=np.int32)
        ot_exp = np.zeros((MO,), dtype=np.int32)
        ot_exp[5] = want
        expected["out_tokens"] = ot_exp
        checks["cur_tok"] = {"mode": "exact"}
        checks["pos_dev"] = {"mode": "exact"}
        checks["out_tokens"] = {"mode": "exact"}
    elif _is_prefill_attention_manifest(prog_name, manifest):
        H_q = int(sc["h_q"])
        H_kv = int(sc["h_kv"])
        if prog_name.endswith("_d64"):
            D = 64
        elif prog_name.endswith("_d128"):
            D = 128
        elif "head_dim" in sc:
            D = int(sc["head_dim"])
        elif "D" in dims:
            D = int(dims["D"])
        elif "HQD" in dims and H_q > 0:
            D = int(dims["HQD"]) // H_q
        else:
            D = 128
        q_off = int(sc.get("q_offset", 0))
        win = int(sc.get("window", 0))
        scale = float(sc.get("scale", 1.0 / math.sqrt(D)))
        vparams = _extract_attn_variant_params(program)
        if vparams["batched_4d"] or "batch_size" in sc:
            B = int(sc.get("batch_size", 1))
            T_q = int(sc["t_len"])
            T_kv = int(sc["tkv"])
            qf = _bf16_u16_to_f32(inputs["q"]).reshape(B, H_q, T_q, D)
            kf = _bf16_u16_to_f32(inputs["k"]).reshape(B, H_kv, T_kv, D)
            vf = _bf16_u16_to_f32(inputs["v"]).reshape(B, H_kv, T_kv, D)
            bm_obj = getattr(inputs_fn, "block_mask", None)
            ref_o4, ref_lse3 = attention_prefill_oracle(
                qf, kf, vf,
                q_offset=q_off, window=win, scale=scale,
                causal=vparams["causal"],
                softcap=vparams["softcap"],
                alibi=vparams["alibi"],
                alibi_scale=vparams["alibi_scale"],
                sink_logit=vparams["sink_logit"],
                score_mod=vparams["score_mod"],
                block_mask=bm_obj,
                mask_mod=vparams["mask_mod"],
                doc_id=inputs.get("doc_id"),
                key_mask=inputs.get("key_mask"),
                head_bias=inputs.get("head_bias"),
                score_bias=inputs.get("score_bias"),
            )
            ref_o = ref_o4.reshape(B * H_q * T_q, D)
            ref_lse = ref_lse3.reshape(B * H_q, T_q)
        else:
            ref_o, ref_lse = attention_prefill_oracle(
                _bf16_u16_to_f32(inputs["q"]), _bf16_u16_to_f32(inputs["k"]), _bf16_u16_to_f32(inputs["v"]),
                h_q=H_q, h_kv=H_kv, head_dim=D, q_offset=q_off, window=win, scale=scale,
                causal=vparams["causal"],
                softcap=vparams["softcap"],
                alibi=vparams["alibi"],
                alibi_scale=vparams["alibi_scale"],
                sink_logit=vparams["sink_logit"],
                score_mod=vparams["score_mod"],
                mask_mod=vparams["mask_mod"],
                doc_id=inputs.get("doc_id"),
                key_mask=inputs.get("key_mask"),
                head_bias=inputs.get("head_bias"),
                score_bias=inputs.get("score_bias"),
            )
        expected["o"] = ref_o.astype(np.float32)
        tol = 5e-3
        checks["o"] = {"mode": "tol", "rtol": tol, "atol": tol}
        if "lse" in inputs:
            expected["lse"] = ref_lse.astype(np.float32)
            lse_tol = 5e-4 if (vparams["softcap"] > 0.0 or vparams["alibi"] or vparams["score_mod"] is not None) else 1e-5
            checks["lse"] = {"mode": "tol", "rtol": lse_tol, "atol": lse_tol}
    elif prog_name == "attn_decode_gqa_split":
        H_q = int(sc["h_q"])
        H_kv = int(sc["h_kv"])
        D = int(sc["head_dim"])
        n_splits = int(sc["n_splits"])
        scale = float(sc.get("scale", 1.0 / math.sqrt(D)))
        pos = min(int(dims["MS"]) - 1, 31)
        inputs["pos_dev"] = np.array([pos], dtype=np.int32)
        ref_po, ref_pml = attention_decode_split_oracle(
            _bf16_u16_to_f32(inputs["q"]), _bf16_u16_to_f32(inputs["k_cache"]), _bf16_u16_to_f32(inputs["v_cache"]),
            pos, h_q=H_q, h_kv=H_kv, head_dim=D, n_splits=n_splits, scale=scale,
        )
        expected["part_o"] = ref_po.astype(np.float32)
        expected["part_ml"] = ref_pml.astype(np.float32)
        checks["part_o"] = {"mode": "tol", "rtol": 2e-3, "atol": 2e-3}
        checks["part_ml"] = {"mode": "tol", "rtol": 2e-3, "atol": 2e-3}
    elif prog_name == "attn_decode_gqa_merge":
        H_q = int(sc["h_q"])
        D = int(sc["head_dim"])
        n_splits = int(sc["n_splits"])
        inputs["part_ml"] = np.stack([
            rng.standard_normal(H_q * n_splits).astype(np.float32),
            rng.uniform(0.5, 2.0, size=H_q * n_splits).astype(np.float32),
        ], axis=1)
        ref = attention_decode_merge_oracle(inputs["part_o"], inputs["part_ml"], h_q=H_q, head_dim=D, n_splits=n_splits)
        expected["o"] = ref.astype(np.float32)
        checks["o"] = {"mode": "tol", "rtol": 2e-2, "atol": 2e-2}
    elif prog_name == "bf16_gemm":
        a_f32 = _bf16_u16_to_f32(inputs["a"])
        b_f32 = _bf16_u16_to_f32(inputs["b"])
        expected["c"] = (a_f32.astype(np.float64) @ b_f32.astype(np.float64).T).astype(np.float32)
        checks["c"] = {"mode": "tol", "rtol": 3e-2, "atol": 3e-2}
    elif prog_name == "reduce_f32_cub":
        # Non-deterministic float reduction across CTAs/SMs (Proposal 1.6)
        deterministic = False
        init_v = float(sc.get("init", 0.0))
        ref = np.array([init_v + float(inputs["x"].astype(np.float64).sum())], dtype=np.float32)
        expected["out"] = ref
        checks["out"] = {"mode": "tol", "rtol": 1e-4, "atol": 1e-3}
    elif prog_name == "scan_f32_add_inc_cub":
        from ..dsl._oracle.cub_ops import _scan_f32_exact
        # Decoupled look-back FP32 scan sum order depends on CTA look-back chain length (timing-dependent bits)
        deterministic = False
        init_v = float(sc.get("init", 0.0))
        inputs["state_hdr"] = np.zeros_like(inputs["state_hdr"])
        inputs["state_tiles"] = np.zeros_like(inputs["state_tiles"])
        ref = _scan_f32_exact(inputs["x"], "add", init_v, True)
        expected["y"] = ref.astype(np.float32)
        checks["y"] = {"mode": "tol", "rtol": 2e-3, "atol": 2e-3}
    elif prog_name == "hist_i32_priv_cub":
        n_bins = int(dims["B"])
        lo = int(sc.get("lower", 0))
        hi = int(sc.get("upper", n_bins))
        inputs["x"] = rng.integers(lo, hi, size=inputs["x"].shape, dtype=np.int32)
        inputs["counts"] = np.zeros((n_bins,), dtype=np.int32)
        edges = np.linspace(float(lo), float(hi), n_bins + 1)
        cnts, _ = np.histogram(inputs["x"].ravel(), bins=edges)
        expected["counts"] = cnts.astype(np.int32)
        checks["counts"] = {"mode": "exact"}
    elif program is not None:
        # Generic pure-NumPy interpreter fallback for arbitrary user @kernel and catalog Programs
        try:
            from ..dsl._oracle import interp as _interp
            from ..dsl._oracle.graph_interp import eval_graph

            given: dict[str, Any] = {}
            out_specs: dict[str, str] = {}
            for a in manifest.get("arguments", []):
                nm = str(a["name"])
                role = a.get("role", "")
                if a.get("kind") == "number":
                    if nm in sc:
                        given[nm] = np.float32(sc[nm]) if a.get("dtype") == "float32" else int(sc[nm])
                    continue
                if role == "output":
                    out_specs[nm] = str(a.get("dtype", "float32"))
                elif nm in inputs:
                    arr = inputs[nm]
                    given[nm] = _bf16_u16_to_f32(arr) if a.get("dtype") == "bfloat16" else arr

            exact_ok, _ = _interp.exact_reproducible(program)
            mode = "exact" if exact_ok else "bound"
            eval_out = eval_graph(program, given, mode=mode)
            for out_nm, out_dt in out_specs.items():
                if out_nm not in eval_out:
                    continue
                val = eval_out[out_nm]
                if mode == "exact" and not isinstance(val, dict):
                    expected[out_nm] = np.ascontiguousarray(val)
                    checks[out_nm] = {"mode": "exact"}
                elif isinstance(val, dict) and "value" in val and "allow" in val:
                    ref_f32 = np.ascontiguousarray(np.asarray(val["value"], dtype=np.float32))
                    allow_max = float(np.max(np.abs(val["allow"]))) if np.size(val["allow"]) else 0.0
                    base_tol = 2e-2 if out_dt in ("bfloat16", "float16") else 1e-4
                    expected[out_nm] = ref_f32
                    checks[out_nm] = {
                        "mode": "tol",
                        "rtol": base_tol,
                        "atol": max(base_tol, allow_max * 2.0),
                    }
        except Exception:
            pass

    return inputs, expected, checks, deterministic


def _serialize_npz_bytes(arrays: dict[str, np.ndarray]) -> bytes:
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    return buf.getvalue()


def _add_raw_bytes(tf: tarfile.TarFile, arcname: str, raw: bytes) -> None:
    ti = tarfile.TarInfo(arcname)
    ti.size = len(raw)
    tf.addfile(ti, io.BytesIO(raw))


def _add_npz_bytes(tf: tarfile.TarFile, arcname: str, arrays: dict[str, np.ndarray]) -> None:
    _add_raw_bytes(tf, arcname, _serialize_npz_bytes(arrays))


def build_bundle(
    items: list[tuple[Any, ...]],
    *,
    target: str = "sm_100a",
    catalog: str | None = None,
    seed: int = 17401,
    reps: int = 20,
    warmup: int = 5,
    measure_noise: bool = False,
    max_glibc: tuple[int, int] = (2, 39),
    include_oracle: bool = True,
    ref_kernel: str = "",
    watchdog_s: float | dict[str, float] | None = None,
) -> Bundle:
    """Cross-compile Sleek programs locally on CPU for ``target`` and pack into a content-addressed ``Bundle``."""
    from importlib.metadata import version

    t0 = time.perf_counter()
    dsl_ver = version("nvidia-cutlass-dsl")
    sh = source_hash()
    card = default_card_for(target)
    cc = shutil.which(os.environ.get("CC") or "cc") or "cc"

    work = Path(tempfile.mkdtemp(prefix=f"sleek-bundle-{target}-"))
    try:
        prepared = []
        for idx, item in enumerate(items):
            item_watchdog: float | None = None
            if len(item) == 4:
                prog_or_fn, dims, scalars, item_watchdog = item
            elif len(item) == 3:
                prog_or_fn, dims, scalars = item
            else:
                prog_or_fn, dims = item
                scalars = None
            if isinstance(prog_or_fn, str):
                from sleek.dsl._core.catalog import load_catalog
                prog = load_catalog(catalog).program(prog_or_fn)
                pname = prog_or_fn
                prog.target = target
                pins = None
            else:
                prog = prog_or_fn() if callable(prog_or_fn) else prog_or_fn
                pname = prog.name
                prog.target = target
                pins = _extract_prog_pins(prog, target)
            if item_watchdog is None and watchdog_s is not None:
                if isinstance(watchdog_s, dict):
                    item_watchdog = watchdog_s.get(pname)
                else:
                    item_watchdog = float(watchdog_s)
            plan = make_plan(prog)
            kdir = work / f"k{idx}_{pname}"
            kdir.mkdir(parents=True, exist_ok=True)
            prepared.append((idx, pname, plan, kdir, dims, pins, scalars, item_watchdog))

        workers = min(_cpu_budget.max_workers(), max(1, len(prepared)))
        if len(prepared) <= 1 or workers <= 1:
            manifests = [
                _compile_catalog_via_worker(pname, catalog, target, kdir, pins)
                for _, pname, _, kdir, _, pins, _, _ in prepared
            ]
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futs = [
                    pool.submit(_compile_catalog_via_worker, pname, catalog, target, kdir, pins)
                    for _, pname, _, kdir, _, pins, _, _ in prepared
                ]
                manifests = [f.result() for f in futs]

        from ..dsl._verify.records import default_deterministic

        def _prep_entry(entry_and_manifest: tuple[tuple[Any, ...], dict[str, Any]]) -> dict[str, Any]:
            (idx, pname, plan, kdir, dims, _, scalars, item_watchdog), manifest = entry_and_manifest
            obj_file = kdir / manifest["object"]["file"]
            hdr_file = kdir / manifest["object"]["header"]
            man_file = kdir / f"{pname}.manifest.json"
            so_file = kdir / f"{pname}.so"
            subprocess.run([cc, "-shared", "-o", str(so_file), str(obj_file)], check=True, capture_output=True)
            glibc_str = check_glibc_max(so_file, max_ver=max_glibc)

            in_bytes: bytes | None = None
            input_digest = ""
            exp_bytes: bytes | None = None
            oracle_checks: dict[str, dict[str, Any]] | None = None
            deterministic = default_deterministic(pname)
            if include_oracle:
                in_arrs, exp_arrs, checks, deterministic = build_inputs_and_oracle(
                    pname, manifest, dims, scalars, seed + idx,
                )
                in_bytes = _serialize_npz_bytes(in_arrs)
                input_digest = _compute_input_digest(in_arrs, dict(scalars or {}))
                if exp_arrs and checks:
                    exp_bytes = _serialize_npz_bytes(exp_arrs)
                    oracle_checks = checks
            return {
                "idx": idx,
                "pname": pname,
                "plan": plan,
                "dims": dims,
                "scalars": scalars,
                "item_watchdog": item_watchdog,
                "manifest": manifest,
                "so_file": so_file,
                "hdr_file": hdr_file,
                "man_file": man_file,
                "glibc_str": glibc_str,
                "in_bytes": in_bytes,
                "input_digest": input_digest,
                "exp_bytes": exp_bytes,
                "oracle_checks": oracle_checks,
                "deterministic": deterministic,
            }

        pairs = list(zip(prepared, manifests, strict=True))
        if len(pairs) <= 1 or workers <= 1:
            prepped = [_prep_entry(p) for p in pairs]
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                prepped = list(pool.map(_prep_entry, pairs))

        specs: list[KernelSpec] = []
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as tf:
            for item_d in prepped:
                idx = item_d["idx"]
                pname = item_d["pname"]
                plan = item_d["plan"]
                dims = item_d["dims"]
                scalars = item_d["scalars"]
                item_watchdog = item_d["item_watchdog"]
                manifest = item_d["manifest"]
                so_file = item_d["so_file"]
                hdr_file = item_d["hdr_file"]
                man_file = item_d["man_file"]
                glibc_str = item_d["glibc_str"]

                rel_prefix = f"kernels/{idx:02d}_{pname}"
                so_rel = f"{rel_prefix}/{so_file.name}"
                hdr_rel = f"{rel_prefix}/{hdr_file.name}"
                man_rel = f"{rel_prefix}/{man_file.name}"
                tf.add(so_file, arcname=so_rel)
                tf.add(hdr_file, arcname=hdr_rel)
                tf.add(man_file, arcname=man_rel)

                inputs_rel = ""
                expected_rel = ""
                if item_d["in_bytes"] is not None:
                    inputs_rel = f"{rel_prefix}/inputs.npz"
                    _add_raw_bytes(tf, inputs_rel, item_d["in_bytes"])
                if item_d["exp_bytes"] is not None:
                    expected_rel = f"{rel_prefix}/expected.npz"
                    _add_raw_bytes(tf, expected_rel, item_d["exp_bytes"])

                input_digest = item_d["input_digest"]
                oracle_checks = item_d["oracle_checks"]
                deterministic = item_d["deterministic"]

                ptx_m = manifest.get("ptx") or {}
                ptx_norm = str(ptx_m.get("norm") or "")
                ptx_bag = str(ptx_m.get("bag") or "")
                lm = manifest.get("lint") or {}
                lint_info = {
                    "lint": lm.get("kernel", lm.get("lint", "")),
                    "control_lint": lm.get("unfenced_control", lm.get("control_lint", "not built")),
                    "releases": lm.get("releases", 0),
                    "fenced": lm.get("fenced", 0),
                    "async_free": lm.get("async_free", False),
                } if lm else None

                specs.append(KernelSpec(
                    name=pname,
                    target=target,
                    card=manifest.get("card", card),
                    plan_hash=plan.hash(),
                    program_hash=plan["program.core"],
                    dims={k: int(v) for k, v in dims.items()},
                    so_rel=so_rel,
                    header_rel=hdr_rel,
                    manifest_rel=man_rel,
                    scalars=dict(scalars) if scalars else None,
                    seed=seed + idx,
                    reps=reps,
                    warmup=warmup,
                    measure_noise=measure_noise,
                    max_glibc=glibc_str,
                    inputs_rel=inputs_rel,
                    input_digest=input_digest,
                    expected_rel=expected_rel,
                    oracle_checks=oracle_checks,
                    deterministic=deterministic,
                    watchdog_s=float(item_watchdog) if item_watchdog is not None else None,
                    ptx_norm=ptx_norm,
                    ptx_bag=ptx_bag,
                    lint=lint_info,
                ))

            meta = {
                "schema": "sleek.remote.bundle.v2",
                "target": target,
                "card": card,
                "dsl_version": dsl_ver,
                "source_hash": sh,
                "ref_kernel": ref_kernel,
                "interleaved": False,
                "kernels": [asdict(s) for s in specs],
            }
            meta_bytes = json.dumps(meta, indent=2, sort_keys=True).encode("utf-8")
            ti = tarfile.TarInfo("bundle.json")
            ti.size = len(meta_bytes)
            tf.addfile(ti, io.BytesIO(meta_bytes))

        archive = buf.getvalue()
        bid = hashlib.sha256(archive).hexdigest()
        return Bundle(
            bundle_id=bid,
            target=target,
            card=card,
            dsl_version=dsl_ver,
            source_hash=sh,
            kernels=tuple(specs),
            archive_bytes=archive,
            compile_s=round(time.perf_counter() - t0, 3),
        )
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _is_safe_rel_path(member_name: str) -> bool:
    """Reject absolute paths, NUL bytes, drive prefixes, and ``..`` traversal segments in tar archives."""
    if not member_name or "\x00" in member_name or member_name.startswith(("/", "\\")):
        return False
    norm = member_name.replace("\\", "/")
    if len(norm) >= 2 and norm[1] == ":" and norm[0].isalpha():
        return False
    parts = norm.split("/")
    return all(p not in ("", "..") for p in parts)


def verify_bundle_closure(bundle_or_path: Bundle | str | Path | bytes) -> dict[str, Any]:
    """Validate ``bundle.json`` manifest closure and safe member paths inside a bundle archive."""
    if isinstance(bundle_or_path, Bundle):
        raw = bundle_or_path.archive_bytes
        expected_id = bundle_or_path.bundle_id
    elif isinstance(bundle_or_path, (bytes, bytearray)):
        raw = bytes(bundle_or_path)
        expected_id = hashlib.sha256(raw).hexdigest()
    else:
        p = Path(bundle_or_path)
        raw = p.read_bytes()
        expected_id = hashlib.sha256(raw).hexdigest()

    errors: list[str] = []
    warnings: list[str] = []
    unsafe_members: list[str] = []
    missing_refs: list[str] = []
    meta: dict[str, Any] = {}

    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:*") as tf:
        members = tf.getmembers()
        names: set[str] = set()
        for m in members:
            nm = m.name.lstrip("./") if m.name.startswith("./") else m.name
            if not _is_safe_rel_path(nm):
                unsafe_members.append(m.name)
            if m.issym() or m.islnk():
                errors.append(f"Bundle contains forbidden link member: {m.name}")
            names.add(nm)

        if unsafe_members:
            errors.append(f"Bundle contains unsafe tar member path(s): {unsafe_members}")

        if "bundle.json" not in names:
            errors.append("Bundle missing bundle.json")
        else:
            bj_member = next(m for m in members if (m.name.lstrip("./") if m.name.startswith("./") else m.name) == "bundle.json")
            bj_fh = tf.extractfile(bj_member)
            if bj_fh is None:
                errors.append("bundle.json is unreadable")
            else:
                meta = json.loads(bj_fh.read().decode("utf-8"))

    kernels = meta.get("kernels") if isinstance(meta, dict) else None
    if meta and not isinstance(kernels, list):
        errors.append("bundle.json 'kernels' field must be a list")
        kernels = []
    for k in (kernels or []):
        kname = str(k.get("name", "<unknown>"))
        if k.get("kind") == "pipeline" and isinstance(k.get("pipeline"), dict):
            for st in k["pipeline"].get("stages", []):
                for field_nm in ("so_rel", "header_rel"):
                    rel = str(st.get(field_nm) or "")
                    if not rel or rel not in names:
                        missing_refs.append(f"{kname}:{st.get('name', '?')}:{field_nm}={rel}")
        else:
            for field_nm in ("so_rel", "header_rel", "manifest_rel"):
                rel = str(k.get(field_nm) or "")
                if not rel or rel not in names:
                    missing_refs.append(f"{kname}:{field_nm}={rel}")
            for opt_nm in ("inputs_rel", "expected_rel"):
                rel = str(k.get(opt_nm) or "")
                if rel and rel not in names:
                    missing_refs.append(f"{kname}:{opt_nm}={rel}")

    if missing_refs:
        errors.append(f"Bundle manifest closure broken; missing archive members: {missing_refs}")

    return {
        "ok": len(errors) == 0,
        "bundle_id": expected_id,
        "schema": str(meta.get("schema", "")) if isinstance(meta, dict) else "",
        "target": str(meta.get("target", "")) if isinstance(meta, dict) else "",
        "kernel_count": len(kernels or []),
        "member_count": len(names),
        "unsafe_members": unsafe_members,
        "missing_refs": missing_refs,
        "errors": errors,
        "warnings": warnings,
    }
