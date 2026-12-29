# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Typed Blackwell kernel DSL: programs, provenance planning, Peled-POR schedule verification, and emitters.

The public surface is exactly ``__all__``; every other name lives in an underscored layer package and is
private.  ``sleek.dsl`` is a placeholder name: the directory name is the one place it is set (all imports
inside the package are relative; generated text reads it from there).

    the language     kernel, dims, absmax, Program (graph-backed); the types BF16,
                     F16, F32, E4M3, I32, I64, MX8, MXFP4, NVFP4, BlockScaled; round_to, f32, cast, ex, dt; the
                     standard library relu, relu2, gelu, drelu_sq; EmitError
    pure artefacts   make_plan(p) -> Plan; artefacts(p) -> Artefacts (plan, plan text, module text,
                     lock); explain(p); diff(a, b)
    device           build(p, out_dir) -> the exported object, its PTX fingerprint and its manifest
                     (imports cutlass)
    oracle           interpret(p, given, mode) (imports NumPy)
    verify           verify(names) (GPU; through the runner hook)
    registered       the module: arg, extent, kernel (declaring a hand-written kernel), and the
                     check of its declarations, PTX and baselines

Importing ``sleek.dsl`` imports nothing outside the standard library.
"""
import importlib as _importlib
import os as _os

_LAZY: dict[str, tuple[str, str | None]] = {
    # the language (layer 3)
    "EmitError": ("._core.base", "EmitError"),
    "dt": ("._core.base", "dt"),
    "Catalog": ("._core.catalog", "Catalog"),
    "encode_lowp_spec": ("._core.lfam.attention_lowp", "encode_lowp_spec"),
    "lowp_attention_program": ("._core.lfam.attention_lowp", "lowp_attention_program"),
    "encode_tiled_op": ("._core.lfam.windowed_pointer", "encode_tiled_op"),
    "Block": ("._core.graph.slabs", "Block"),
    "BufferPlacement": ("._core.graph.slabs", "BufferPlacement"),
    "ScheduledOp": ("._core.graph.slabs", "ScheduledOp"),
    "BF16": ("._core.lang", "BF16"),
    "E4M3": ("._core.lang", "E4M3"),
    "E5M2": ("._core.lang", "E5M2"),
    "E2M1": ("._core.lang", "E2M1"),
    "F16": ("._core.lang", "F16"),
    "F32": ("._core.lang", "F32"),
    "I32": ("._core.lang", "I32"),
    "U32": ("._core.lang", "U32"),
    "U16": ("._core.lang", "U16"),
    "U8": ("._core.lang", "U8"),
    "I64": ("._core.lang", "I64"),
    "MX8": ("._core.blockscaled", "MX8"),
    "MXFP8_E4M3": ("._core.blockscaled", "MXFP8_E4M3"),
    "MX8_E5M2": ("._core.blockscaled", "MX8_E5M2"),
    "MXFP8_E5M2": ("._core.blockscaled", "MXFP8_E5M2"),
    "MXFP8_FLAT": ("._core.blockscaled", "MXFP8_FLAT"),
    "MXFP4": ("._core.blockscaled", "MXFP4"),
    "NVFP4": ("._core.blockscaled", "NVFP4"),
    "NVFP4_SM103": ("._core.blockscaled", "NVFP4_SM103"),
    "NVFP4_RNE": ("._core.blockscaled", "NVFP4_RNE"),
    "NVFP4_MODELOPT": ("._core.blockscaled", "NVFP4_MODELOPT"),
    "FP8_BLOCK_1X128": ("._core.blockscaled", "FP8_BLOCK_1X128"),
    "FP8_BLOCK_128X128": ("._core.blockscaled", "FP8_BLOCK_128X128"),
    "BlockScaled": ("._core.blockscaled", "BlockScaled"),
    "QuantPolicy": ("._core.blockscaled", "QuantPolicy"),
    "Program": ("._core.lang", "Program"),
    "cast": ("._core.lang", "cast"),
    "ex": ("._core.lang", "ex"),
    "f32": ("._core.lang", "f32"),
    "round_to": ("._core.lang", "round_to"),
    "absmax": ("._core.mathform", "absmax"),
    "dims": ("._core.mathform", "dims"),
    "dgelu": ("._core.stdlib", "dgelu"),
    "drelu_sq": ("._core.stdlib", "drelu_sq"),
    "dsilu": ("._core.stdlib", "dsilu"),
    "dswiglu": ("._core.stdlib", "dswiglu"),
    "dtanh": ("._core.stdlib", "dtanh"),
    "gelu": ("._core.stdlib", "gelu"),
    "relu": ("._core.stdlib", "relu"),
    "relu2": ("._core.stdlib", "relu2"),
    "sigmoid": ("._core.stdlib", "sigmoid"),
    "silu": ("._core.stdlib", "silu"),
    "softplus": ("._core.stdlib", "softplus"),
    "stdlib": ("._core.stdlib", None),
    "swiglu": ("._core.stdlib", "swiglu"),
    # pure artefacts & plan/emit (layer 4, loaded lazily on access)
    "Artefacts": ("._core.artefacts", "Artefacts"),
    "artefacts": ("._core.artefacts", "artefacts"),
    "diff": ("._core.explain", "diff"),
    "explain": ("._core.explain", "explain"),
    "Plan": ("._core.plan.core", "Plan"),
    "make_plan": ("._core.plan.core", "make_plan"),
    "Instance": ("._core.spec", "Instance"),
    "OrderSpec": ("._core.spec", "OrderSpec"),
    "Spec": ("._core.spec", "Spec"),
    "instance_of": ("._core.spec", "instance_of"),
    "order_of": ("._core.spec", "order_of"),
    # external hand-written CuTe DSL kernels & researcher toolkits (loaded lazily on access)
    "arch": (".arch", None),
    "attention": (".attention", None),
    "AttentionVariant": (".attention", "AttentionVariant"),
    "block_mask": (".block_mask", None),
    "BlockMask": (".block_mask", "BlockMask"),
    "create_block_mask": (".block_mask", "create_block_mask"),
    "causal_block_mask": (".block_mask", "causal_block_mask"),
    "sliding_window_block_mask": (".block_mask", "sliding_window_block_mask"),
    "prefix_lm_block_mask": (".block_mask", "prefix_lm_block_mask"),
    "document_block_mask": (".block_mask", "document_block_mask"),
    "strided_block_mask": (".block_mask", "strided_block_mask"),
    "external": (".external", None),
    "inspect": (".inspect", None),
    "schedule": (".schedule", None),
    "emit_schedule_skeleton": (".schedule", "emit_schedule_skeleton"),
    "TmemAuxRequest": ("._core.ws.tmem_plan", "TmemAuxRequest"),
    "TmemBufferPlan": ("._core.ws.tmem_plan", "TmemBufferPlan"),
    "plan_tmem_layout": ("._core.ws.tmem_plan", "plan_tmem_layout"),
    # Tier-2 Peled-POR offline schedule synthesizer (loaded lazily on access)
    "synthesize": (".synthesize", None),
    "ScheduleCandidate": ("._core.ws.synthesize", "ScheduleCandidate"),
    "PrunedCandidate": ("._core.ws.synthesize", "PrunedCandidate"),
    "ScheduleSpace": ("._core.ws.synthesize", "ScheduleSpace"),
    "SynthesisFilterStats": ("._core.ws.synthesize", "SynthesisFilterStats"),
    "SynthesizedResult": (".synthesize", "SynthesizedResult"),
    "SynthesisReport": (".synthesize", "SynthesisReport"),
    "enumerate_reg_splits": ("._core.ws.synthesize", "enumerate_reg_splits"),
    "prune_and_verify_space": ("._core.ws.synthesize", "prune_and_verify_space"),
    "gemm_schedule_space": ("._core.ws.synthesize", "gemm_schedule_space"),
    "attention_fwd_schedule_space": ("._core.ws.synthesize", "attention_fwd_schedule_space"),
    "attention_bwd_schedule_space": ("._core.ws.synthesize", "attention_bwd_schedule_space"),
    "blockwise_fp8_schedule_space": ("._core.ws.synthesize", "blockwise_fp8_schedule_space"),
    "fp8_attn_schedule_space": ("._core.ws.synthesize", "fp8_attn_schedule_space"),
    "synthesize_schedules": (".synthesize", "synthesize_schedules"),
    "synthesize_blockwise_fp8_schedules": (".synthesize", "synthesize_blockwise_fp8_schedules"),
    "synthesize_fp8_attn_schedules": (".synthesize", "synthesize_fp8_attn_schedules"),
    "synthesize_attn_bwd_reg_splits": (".synthesize", "synthesize_attn_bwd_reg_splits"),
    "synthesize_program_schedules": (".synthesize", "synthesize_program_schedules"),
    # FP8 attention & tcgen05 blockwise FP8 AOT precompile helpers (loaded lazily on access)
    "list_fp8_attention_aot_specs": ("._device.fp8_cute", "list_fp8_attention_aot_specs"),
    "precompile_fp8_attention_kernels": ("._device.fp8_cute", "precompile_fp8_attention_kernels"),
    "list_tcgen05_blockwise_fp8_aot_specs": ("._device.fp8_cute", "list_tcgen05_blockwise_fp8_aot_specs"),
    "precompile_tcgen05_blockwise_fp8_kernels": ("._device.fp8_cute", "precompile_tcgen05_blockwise_fp8_kernels"),
    "tcgen05_blockwise_fp8_smem_bytes": ("._core.emit.sm10x.blockwise_fp8", "tcgen05_blockwise_fp8_smem_bytes"),
}

__all__ = [
    # the language
    "Program", "kernel", "dims", "absmax", "BF16", "F16", "F32", "E4M3", "E5M2", "E2M1", "I32", "U32", "U16", "U8", "I64",
    "MX8", "MXFP8_E4M3", "MX8_E5M2", "MXFP8_E5M2", "MXFP8_FLAT", "MXFP4",
    "NVFP4", "NVFP4_SM103", "NVFP4_RNE", "NVFP4_MODELOPT", "FP8_BLOCK_1X128", "FP8_BLOCK_128X128",
    "BlockScaled", "QuantPolicy", "round_to", "f32", "cast", "ex", "dt", "stdlib",
    "relu", "relu2", "gelu", "dgelu", "drelu_sq", "sigmoid", "silu", "dsilu", "swiglu", "dswiglu", "softplus", "dtanh", "EmitError",
    # pure artefacts
    "Catalog", "Plan", "make_plan", "Artefacts", "artefacts", "explain", "diff",
    # kernel model (Spec, Instance, declared FP reduction order)
    "OrderSpec", "Spec", "Instance", "order_of", "instance_of",
    # step-graph IR & static slab coloring
    "Block", "ScheduledOp", "BufferPlacement",
    # public family spec helpers
    "encode_lowp_spec", "encode_tiled_op", "lowp_attention_program",
    # upper layers (imported when called)
    "build", "interpret", "verify",
    # external hand-written CuTe DSL kernels & researcher toolkits
    "arch", "attention", "AttentionVariant", "block_mask", "BlockMask",
    "create_block_mask", "causal_block_mask", "sliding_window_block_mask",
    "prefix_lm_block_mask", "document_block_mask", "strided_block_mask",
    "external", "inspect", "schedule", "emit_schedule_skeleton",
    "TmemAuxRequest", "TmemBufferPlan", "plan_tmem_layout",
    # Tier-2 Peled-POR offline schedule synthesizer
    "synthesize", "ScheduleCandidate", "PrunedCandidate", "ScheduleSpace",
    "SynthesisFilterStats", "SynthesizedResult", "SynthesisReport",
    "enumerate_reg_splits", "prune_and_verify_space",
    "gemm_schedule_space", "attention_fwd_schedule_space", "attention_bwd_schedule_space",
    "blockwise_fp8_schedule_space", "fp8_attn_schedule_space",
    "synthesize_schedules", "synthesize_blockwise_fp8_schedules",
    "synthesize_fp8_attn_schedules", "synthesize_attn_bwd_reg_splits",
    "synthesize_program_schedules",
    # FP8 attention & tcgen05 blockwise FP8 AOT precompile helpers
    "list_fp8_attention_aot_specs", "precompile_fp8_attention_kernels",
    "list_tcgen05_blockwise_fp8_aot_specs", "precompile_tcgen05_blockwise_fp8_kernels",
    "tcgen05_blockwise_fp8_smem_bytes",
]


def __getattr__(name: str):
    spec = _LAZY.get(name)
    if spec is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr = spec
    mod = _importlib.import_module(mod_name, __name__)
    val = mod if attr is None else getattr(mod, attr)
    globals()[name] = val
    return val


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


def kernel(fn=None, *, lint=None, **kwargs):
    """Define a typed Sleek DSL kernel (outer L2 wrapper adding opt-in ``lint=`` / ``SLEEK_LINT`` hook)."""
    from ._core.mathform import kernel as _core_kernel

    mode = lint if lint is not None else _os.environ.get("SLEEK_LINT", "")
    if mode and str(mode).strip().lower() not in {"0", "false", "off", "none"}:
        mode_s = str(mode).strip().lower()

        def _check_target(target_fn):
            import inspect as _inspect
            import textwrap as _textwrap
            import warnings as _warnings

            from ..lint import check_source as _check_source

            try:
                src = _textwrap.dedent(_inspect.getsource(target_fn))
                src_file = _inspect.getsourcefile(target_fn) or "<kernel>"
            except (OSError, TypeError):
                return
            findings = _check_source(src, filename=src_file, profile="user")
            if not findings:
                return
            msgs = "; ".join(f"{f['rule_id']}:{f.get('line_number')}: {f['message']}" for f in findings)
            if mode_s == "error":
                raise ValueError(f"@kernel lint failed for {getattr(target_fn, '__name__', target_fn)}: {msgs}")
            _warnings.warn(f"@kernel lint: {msgs}", UserWarning, stacklevel=3)

        if fn is not None:
            _check_target(fn)
            return _core_kernel(fn, **kwargs)
        inner = _core_kernel(**kwargs)

        def _wrap(target_fn):
            _check_target(target_fn)
            return inner(target_fn)

        return _wrap

    return _core_kernel(fn, **kwargs) if fn is not None else _core_kernel(**kwargs)


def build(program, out_dir=None, *, catalog=None, check_lock=True):
    """Build ``program`` into its artefacts on the CPU: module text, plan, lock check, the compiled and
    exported object, its PTX fingerprint and fence lint, and the manifest beside the object
    (docs/MANIFEST.md).  Returns the manifest (a dict).  Imports ``cutlass``; needs no GPU."""
    from ._device.compile import build as _build
    return _build(program, out_dir, catalog=catalog, check_lock=check_lock)


def interpret(program, given, mode="exact", acc=None, **kw):
    """What ``program`` computes, in NumPy via the single ``ProgramGraph`` interpreter ``eval_graph``:
    ``mode="exact"`` on a given FP32 accumulator (bit for bit where the device's arithmetic is IEEE),
    ``mode="bound"`` in float64 with a per-element bound (docs/DESIGN.md, the oracle)."""
    from ._core.base import EmitError, Where
    from ._core.graph.nodes import AttentionOp, ModelMacroOp
    from ._core.plan.core import make_plan
    from ._oracle.graph_interp import eval_graph
    from ._oracle.interp import apply_rewrites, plan_order, run_chunked

    plan = make_plan(program)
    exec_prog = apply_rewrites(program, plan)
    model = plan_order(plan) if mode == "exact" else None
    g = exec_prog.graph
    # Public interpret() requires outputs to conform strictly to mode (output dtype in exact,
    # {value, allow} in bound). Opaque float64-reference macros without a per-element allowance
    # refuse with E-INTERP.
    for op in g.ops:
        if isinstance(op, AttentionOp):
            raise EmitError(
                "E-INTERP",
                f"opaque attention operator {op.op_name!r} has no public {mode!r} interpreter (float64 reference only)",
                Where.here(),
                "verify via sleek.dsl.verify",
            )
        if isinstance(op, ModelMacroOp) and op.op_name != "argmax_step":
            raise EmitError(
                "E-INTERP",
                f"opaque model operator {op.op_name!r} has no public {mode!r} interpreter (float64 reference only)",
                Where.here(),
                "verify via sleek.dsl.verify",
            )
    if not g.has_product or any(op.chain_v is not None for op in g.ops if hasattr(op, "chain_v")):
        return eval_graph(g, given, mode=mode, acc=acc, model=model, **kw)
    return run_chunked(g, given, mode=mode, acc=acc, model=model, **kw)


def verify(names=None, *, catalog=None, adapter=None):
    """Verify catalog programs on the GPU with the check each one's baseline records (docs/DESIGN.md);
    runs the GPU work through the runner hook.  Returns {name: result}."""
    from ._verify.harness import verify_programs
    return verify_programs(names, catalog=catalog, adapter=adapter)
