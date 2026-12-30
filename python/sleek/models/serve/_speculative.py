# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Device-only speculative draft->verify preparation kernel and CuTe AOT serving inventory."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from sleek._aot import AotArtifact, precompile_cute_factories
from sleek._tensor_checks import (
    _allocation_stream,
    _bump_version,
    _check_cuda_tensor,
    _check_primary_cuda_device,
    _check_same_cuda_device,
    _check_writable,
    _pick_stream_ref,
    _record_foreign_stream,
)
from sleek.ptx import resolve_stream, resolve_target, supports_pdl

from ._sampler import _CUTE_KERNELS_MOD, _get_serving_runner, _pdl_tag

SERVING_AOT_TARGETS: tuple[str, ...] = ("sm_120a", "sm_100f", "sm_100a", "sm_103f", "sm_103a")


def _get_spec_prepare_verify_runner(target: str, *, pdl: bool = True):
    use_pdl = bool(pdl) and supports_pdl(target)
    return _get_serving_runner(
        "spec_prepare_verify",
        "make_spec_prepare_verify_kernel",
        {"pdl": use_pdl},
        f"sleek_serving_spec_prepare_verify{_pdl_tag(use_pdl)}",
        target,
        use_pdl,
    )


def spec_prepare_verify(
    out_tokens: Any,
    pos_dev: Any,
    prompt_buf: Any,
    *,
    cur_gamma: int,
    verify_len: int,
    max_out: int,
    target: str | None = None,
    stream: Any = None,
    pdl: bool = True,
) -> None:
    """Device-only draft->verify transfer (zero host syncs, CUDAGraph-safe).

    Copies ``cur_gamma`` drafted tokens from ``out_tokens[pos_end - cur_gamma .. pos_end - 1]`` into
    ``prompt_buf[1 .. cur_gamma]``, zero-pads ``prompt_buf[cur_gamma + 1 .. verify_len - 1]``,
    leaves ``prompt_buf[0]`` untouched, and rewinds ``pos_dev[0] -= cur_gamma``.
    """
    fn = "spec_prepare_verify"
    _check_cuda_tensor("out_tokens", out_tokens, ("int32",), fn)
    _check_cuda_tensor("pos_dev", pos_dev, ("int32", "uint32"), fn)
    _check_cuda_tensor("prompt_buf", prompt_buf, ("int32",), fn)
    tensors = [("out_tokens", out_tokens), ("pos_dev", pos_dev), ("prompt_buf", prompt_buf)]
    dev_idx = _check_same_cuda_device(tensors, fn)
    _check_primary_cuda_device(dev_idx, fn)
    _check_writable("pos_dev", pos_dev, fn)
    _check_writable("prompt_buf", prompt_buf, fn)

    for nm, val in (("cur_gamma", cur_gamma), ("verify_len", verify_len), ("max_out", max_out)):
        if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
            raise TypeError(f"{fn}: {nm} must be an int, got {type(val).__name__}")
    vl = int(verify_len)
    cg = int(cur_gamma)
    mo = int(max_out)
    if vl < 1 or cg < 0 or cg >= vl:
        raise ValueError(f"{fn}: requires 0 <= cur_gamma({cg}) < verify_len({vl})")
    if vl > 0x7FFFFFFF:
        raise ValueError(f"{fn}: verify_len={vl} exceeds int32 limit ({0x7FFFFFFF})")
    if mo < 0 or mo > 0x7FFFFFFF:
        raise ValueError(f"{fn}: max_out={mo} must be in [0, {0x7FFFFFFF}]")
    if int(pos_dev.numel()) < 1:
        raise ValueError(f"{fn}: pos_dev must have numel >= 1, got {int(pos_dev.numel())}")
    if int(prompt_buf.numel()) < vl:
        raise ValueError(f"{fn}: prompt_buf numel {int(prompt_buf.numel())} < verify_len={vl}")
    if int(out_tokens.numel()) < mo:
        raise ValueError(f"{fn}: out_tokens numel {int(out_tokens.numel())} < max_out={mo}")

    eff_target = str(resolve_target(target))
    stream_ref = _pick_stream_ref(tensors)
    eff_stream = resolve_stream(ref=stream_ref, stream=stream)
    use_pdl = bool(pdl) and supports_pdl(eff_target)
    runner = _get_spec_prepare_verify_runner(eff_target, pdl=use_pdl)
    with _allocation_stream(stream_ref, eff_stream) as foreign_ext:
        runner.launch((out_tokens, pos_dev, prompt_buf, cg, vl, mo), stream=eff_stream)
        _bump_version(prompt_buf)
        _bump_version(pos_dev)
        if foreign_ext is not None:
            for _, buf in tensors:
                _record_foreign_stream(buf, foreign_ext)


def list_serving_aot_specs(
    target: str,
    *,
    pdl: bool = True,
    cache_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Return Layer-2 CuTe AOT factory specs for every serving/argmax/speculative kernel.

    Each returned spec dict can be passed directly to ``sleek._aot.precompile_cute_factories`` or
    unpacked into ``sleek._aot.compile_cute_factory_aot`` for air-gapped bundling and CI audits.
    """
    eff_pdl = bool(pdl) and supports_pdl(target)
    tag = _pdl_tag(eff_pdl)
    raw = (
        ("make_gpu_sample_greedy_kernel", {"pdl": eff_pdl}, f"sleek_serving_gpu_sample_greedy{tag}"),
        ("make_gpu_sample_top_k_p_kernel", {"pdl": eff_pdl}, f"sleek_serving_gpu_sample_top_k_p{tag}"),
        ("make_gpu_sample_step_top_kp_kernel", {"pdl": eff_pdl}, f"sleek_serving_gpu_sample_step_top_kp{tag}"),
        ("make_argmax_stage1_kernel", {"pdl": eff_pdl}, f"sleek_serving_argmax_stage1{tag}"),
        (
            "make_argmax_stage2_kernel",
            {"step_mode": True, "pdl": eff_pdl},
            f"sleek_serving_argmax_stage2_step{tag}",
        ),
        (
            "make_argmax_stage2_kernel",
            {"step_mode": False, "pdl": eff_pdl},
            f"sleek_serving_argmax_stage2_batch{tag}",
        ),
        ("make_pos_add_i32_kernel", {"pdl": eff_pdl}, f"sleek_serving_pos_add_i32{tag}"),
        ("make_spec_prepare_verify_kernel", {"pdl": eff_pdl}, f"sleek_serving_spec_prepare_verify{tag}"),
    )
    specs: list[dict[str, Any]] = []
    for qualname, fkwargs, name in raw:
        spec: dict[str, Any] = {
            "mod_name": _CUTE_KERNELS_MOD,
            "qualname": qualname,
            "factory_kwargs": fkwargs,
            "target": str(target),
            "name": name,
            "allow_spill": False,
        }
        if cache_dir is not None:
            spec["cache_dir"] = cache_dir
        specs.append(spec)
    return specs


def precompile_serving_kernels(
    target: str | None = None,
    *,
    pdl: bool = True,
    cache_dir: str | Path | None = None,
    max_workers: int | None = None,
) -> list[AotArtifact]:
    """Compile (or warm from disk cache) all 8 CuTe DSL serving kernels on CPU in parallel."""
    eff_target = str(resolve_target(target, fallback="sm_120a") or "sm_120a")
    specs = list_serving_aot_specs(eff_target, pdl=pdl, cache_dir=cache_dir)
    return precompile_cute_factories(specs, max_workers=max_workers)


__all__ = [
    "SERVING_AOT_TARGETS",
    "list_serving_aot_specs",
    "precompile_serving_kernels",
    "spec_prepare_verify",
]
