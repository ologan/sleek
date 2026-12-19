# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Local-compile, local-or-remote execute GPU verification & benchmarking engine (``sleek.remote``).

Architecture:
  - Compile locally on CPU (``CUDA_VISIBLE_DEVICES=""``) to a content-addressed ``.so`` cache
    (``$SLEEK_HOME/cache/aot/``) with ``GLIBC <= 2.39`` and ``sleek-ptx`` fence-lint checks.
  - Pack compact ``Bundle`` archives (``.so``, ``.h``, manifest, optional seeded inputs & NumPy oracle).
  - Execute identically on a local GPU (``LocalBackend``, ``$0.00``) or Modal cloud GPUs
    (``ModalBackend``, e.g. ``B200`` / ``B300``) with ZERO remote compilation, ZERO PyTorch,
    and ZERO CuTe DSL via standalone ``runner.py``, guarded by per-kernel watchdog and hard
    ``BudgetLedger`` spend caps.
"""
from __future__ import annotations

from .aot_cache import (
    AotArtifact,
    build_bundle_from_artifacts,
    build_program_bundle,
    compile_program_aot,
    default_aot_cache_dir,
    default_dims_for,
    list_aot_cache,
    parse_program_spec,
    prune_aot_cache,
)
from .attn_bwd import (
    AttnBwdArtifact,
    compile_attention_bwd_aot,
    preflight_attention_bwd,
    prepare_attention_fwd_bwd_bundle_item,
    resolve_attention_variant,
)
from .budget import PRICES, BudgetExceededError, BudgetLedger, default_ledger_path, estimate_cost_usd
from .bundle import Bundle, KernelSpec, PipelineSpec, PipelineStageSpec, build_bundle, check_glibc_max
from .executor import (
    DEFAULT_MODAL_MAX_USD,
    Executor,
    Session,
    default_target_for_backend,
    parse_backend_spec,
)
from .local import LocalBackend
from .modal_backend import ModalBackend, find_runtime_lib
from .preflight import (
    PreflightError,
    PreflightResult,
    VerdictCache,
    default_verdict_cache_dir,
    preflight_artifact,
)
from .runner import HardwareInfo, KernelVerdict, Verdict, run_bundle_watched
from .templates import scaffold_kernel_file
from .tune import (
    AutotuneCandidate,
    AutotuneReport,
    TuneCache,
    autotune_attention_bwd,
    autotune_program,
    default_schedule_candidates,
    default_tune_cache_dir,
    resolve_tuned_pins,
)

__all__ = [
    "PRICES",
    "DEFAULT_MODAL_MAX_USD",
    "AotArtifact",
    "AttnBwdArtifact",
    "AutotuneCandidate",
    "AutotuneReport",
    "BudgetExceededError",
    "BudgetLedger",
    "Bundle",
    "Executor",
    "HardwareInfo",
    "KernelSpec",
    "KernelVerdict",
    "LocalBackend",
    "ModalBackend",
    "PipelineSpec",
    "PipelineStageSpec",
    "PreflightError",
    "PreflightResult",
    "Session",
    "TuneCache",
    "Verdict",
    "VerdictCache",
    "autotune_attention_bwd",
    "autotune_program",
    "build_bundle",
    "build_bundle_from_artifacts",
    "build_program_bundle",
    "check_glibc_max",
    "compile_attention_bwd_aot",
    "compile_program_aot",
    "default_aot_cache_dir",
    "default_dims_for",
    "default_ledger_path",
    "default_schedule_candidates",
    "default_target_for_backend",
    "default_tune_cache_dir",
    "default_verdict_cache_dir",
    "estimate_cost_usd",
    "find_runtime_lib",
    "list_aot_cache",
    "parse_backend_spec",
    "parse_program_spec",
    "preflight_artifact",
    "preflight_attention_bwd",
    "prepare_attention_fwd_bwd_bundle_item",
    "prune_aot_cache",
    "resolve_attention_variant",
    "resolve_tuned_pins",
    "run_bundle_watched",
    "scaffold_kernel_file",
]
