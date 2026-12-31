# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Unified rule catalog for ``sleek lint`` (Python/DSL, PTX usage, AOT, internal, meta, plus ``sleek-ptx``)."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from sleek_ptx import RULES as PTX_RULES

PROFILES = ("user", "strict", "internal")
_UNSET: Any = object()


@dataclass(frozen=True)
class LintRule:
    """Metadata and per-profile severities for a single ``sleek lint`` rule."""

    rule_id: str
    title: str
    summary: str
    default_severity: str
    category: str
    fix: str
    tags: tuple[str, ...] = ("python", "sleek")
    fixable: bool = False
    user_severity: str | None = "warning"
    strict_severity: str | None = _UNSET
    internal_severity: str | None = _UNSET
    hardware_contract: str = ""
    help_uri: str = ""

    @property
    def id(self) -> str:
        return self.rule_id

    def severity_for(self, profile: str = "user") -> str | None:
        prof = str(profile).strip().lower()
        if prof == "user":
            return self.user_severity
        if prof == "strict":
            if self.strict_severity is not _UNSET:
                return self.strict_severity
            if self.user_severity == "advice":
                return "warning"
            return self.user_severity
        if prof == "internal":
            if self.internal_severity is not _UNSET:
                return self.internal_severity
            if self.strict_severity is not _UNSET:
                return self.strict_severity
            return self.user_severity
        raise ValueError(f"unknown lint profile: {profile!r} (expected one of {PROFILES})")

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        for k in ("strict_severity", "internal_severity"):
            if d.get(k) is _UNSET:
                d[k] = None
        d["profiles"] = {
            "user": self.severity_for("user"),
            "strict": self.severity_for("strict"),
            "internal": self.severity_for("internal"),
        }
        return d


_LINT_RULE_LIST: tuple[LintRule, ...] = (
    # --- PTX-usage rules (DSL-first policy) ---
    LintRule(
        rule_id="SLK-PTX-001",
        title="Raw standalone PTX kernel or compilation API used",
        summary=(
            "Detects standalone `.entry`/`.version` PTX kernel strings or raw-PTX compilation/loading "
            "calls (`compile_ptx_to_cubin`, `compile_ptx_batch`, `CompilePtxSpec`, `ptx_header_lines`, "
            "`get_native_kernel`, `NativeKernel`, `typed_ptx`)."
        ),
        default_severity="warning",
        category="ptx-usage",
        fix=(
            "Prefer Sleek DSL (`@sleek.dsl.kernel`) or CuTe DSL (`@cute.jit`/`@cute.kernel`). "
            "If raw PTX is required at a hardware/ABI boundary, suppress with "
            "`# sleek: ignore[SLK-PTX-001] -- <hardware/ABI reason>` and verify via `sleek-ptx`."
        ),
        tags=("ptx", "dsl-first"),
        user_severity="warning",
        strict_severity="warning",
        internal_severity="error",
    ),
    LintRule(
        rule_id="SLK-PTX-002",
        title="Inline PTX intrinsic outside allowlisted intrinsic modules",
        summary="Detects `inline_ptx`/`inline_asm`/`llvm_inline_asm` calls outside configured allowlisted modules.",
        default_severity="warning",
        category="ptx-usage",
        fix=(
            "Prefer a Sleek/CuTe DSL primitive if available; otherwise suppress with "
            "`# sleek: ignore[SLK-PTX-002] -- <hardware reason>`."
        ),
        tags=("ptx", "inline-ptx"),
        user_severity=None,
        strict_severity="advice",
        internal_severity="warning",
    ),
    LintRule(
        rule_id="SLK-PTX-003",
        title="Unjustified SLK-PTX-001 ignore or stale 'pure-PTX' label",
        summary=(
            "Flags `# sleek: ignore[SLK-PTX-001]` directives missing a `-- <hardware/ABI reason>` tail, "
            "or module docstrings claiming 'pure-PTX' when the file contains zero raw PTX."
        ),
        default_severity="advice",
        category="ptx-usage",
        fix="Add `-- <hardware/ABI reason>` (>= 6 chars) to the ignore comment, or update the stale docstring label.",
        tags=("ptx", "hygiene"),
        user_severity=None,
        strict_severity="advice",
        internal_severity="warning",
    ),
    LintRule(
        rule_id="SLK-PTX-004",
        title="Hand-authored PTX fragment string outside inline_ptx arguments",
        summary=(
            "Detects string literals containing PTX opcodes paired with PTX virtual registers (`%rN`, `%fN`, "
            "`%rdN`) or `.reg .` declarations outside `inline_ptx`/`inline_asm` calls."
        ),
        default_severity="warning",
        category="ptx-usage",
        fix=(
            "Author device math in Sleek DSL or CuTe DSL instead of assembling PTX instruction strings; "
            "or justify with `# sleek: ignore[SLK-PTX-004] -- <hardware reason>`."
        ),
        tags=("ptx", "dsl-first"),
        user_severity="warning",
        strict_severity="warning",
        internal_severity="error",
    ),
    # --- Python / DSL & inline-PTX rules ---
    LintRule(
        rule_id="SLK-PY-001",
        title="PEP 563 future annotations combined with DSL/CuTe kernel decorator",
        summary=(
            "`from __future__ import annotations` stringifies annotations and breaks `@cute.jit`, "
            "`@cute.kernel`, and `@sleek.dsl.kernel` inspection."
        ),
        default_severity="error",
        category="dsl",
        fix="Remove `from __future__ import annotations` from modules defining `@cute.jit`/`@cute.kernel`/`@kernel`.",
        tags=("python", "dsl", "cute"),
        user_severity="error",
        strict_severity="error",
        internal_severity="error",
    ),
    LintRule(
        rule_id="SLK-PY-002",
        title="Stateful/memory/sync PTX inside inline_ptx(..., has_side_effects=False)",
        summary="Marking loads, stores, barriers, shuffles, atomics, mbarrier, or tcgen05 pure allows dead-code/reordering bugs.",
        default_severity="error",
        category="dsl",
        fix="Set `has_side_effects=True` (or omit the keyword) for any memory, sync, warp-collective, or stateful PTX.",
        tags=("python", "ptx", "correctness"),
        user_severity="error",
        strict_severity="error",
        internal_severity="error",
    ),
    LintRule(
        rule_id="SLK-PY-003",
        title="Dynamic bit-shift inside @cute.jit/@cute.kernel",
        summary="A dynamic shift >= bitwidth is undefined behavior under MLIR/LLVM/PTX lowering.",
        default_severity="warning",
        category="dsl",
        fix="Use a compile-time constant `< 64`, mask with `& 31`/`& 63`, or guard with `select_(sh < 32, ..., 0)`.",
        tags=("python", "cute", "ub"),
        user_severity="warning",
        strict_severity="warning",
        internal_severity="warning",
    ),
    LintRule(
        rule_id="SLK-PY-004",
        title="Inline PTX NaN-swallowing min/max.f32 or missing early-clobber constraint",
        summary=(
            "PTX `min.f32`/`max.f32` drop NaN inputs (use `.NaN.f32` to propagate NaN), and output constraints "
            "without `=&` risk early-clobbering shared input registers inside multi-instruction blocks."
        ),
        default_severity="advice",
        category="dsl",
        fix="Use `min.NaN.f32`/`max.NaN.f32` when NaNs must propagate, and `=&` when writing outputs before reading all inputs.",
        tags=("python", "ptx", "numerics"),
        user_severity="advice",
        strict_severity="warning",
        internal_severity="advice",
    ),
    LintRule(
        rule_id="SLK-PY-005",
        title="Unguarded .L2::256B cache-hint literal",
        summary="`.L2::256B` cache-hint emission must be Blackwell capability-gated.",
        default_severity="warning",
        category="dsl",
        fix=(
            "Gate `.L2::256B` with `sleek.target.supports_l2_256b_hint(target)` or "
            "`sleek.target.supports_v8_256b(target)` (also re-exported from `sleek.ptx`)."
        ),
        tags=("python", "blackwell", "ptx"),
        user_severity="warning",
        strict_severity="warning",
        internal_severity="warning",
    ),
    # --- Streams, CUDA Graphs & interop ---
    LintRule(
        rule_id="SLK-PY-010",
        title="Stream-zero collapse drops ambient Sleek stream",
        summary="`stream or 0` or `0 if stream is None` silently collapses ambient `None` to default stream `0`.",
        default_severity="error",
        category="streams",
        fix="Keep explicit `0` distinct from `None` and normalize with `sleek.ptx.resolve_stream(stream=stream)`.",
        tags=("python", "streams", "cuda"),
        fixable=True,
        user_severity="error",
        strict_severity="error",
        internal_severity="error",
    ),
    LintRule(
        rule_id="SLK-PY-011",
        title="Unwrapped mutating tensor op inside stream= function",
        summary="`.copy_()`, `.zero_()`, `.fill_()`, or `.contiguous()` outside `with ...stream(...):` can run on the wrong stream.",
        default_severity="warning",
        category="streams",
        fix="Wrap host-side tensor ops in `with sleek.cuda.stream(eff_stream):` (or `_allocation_stream(eff_stream)`).",
        tags=("python", "streams", "cuda"),
        user_severity="warning",
        strict_severity="warning",
        internal_severity="warning",
    ),
    LintRule(
        rule_id="SLK-PY-012",
        title="Direct .dtype.name access fails on torch.Tensor",
        summary="`torch.dtype` has no `.name` attribute; accessing `.dtype.name` breaks zero-copy PyTorch interop.",
        default_severity="warning",
        category="interop",
        fix="Use `sleek.ptx.dtype_name(tensor)` instead of `tensor.dtype.name`.",
        tags=("python", "interop", "torch"),
        fixable=True,
        user_severity="warning",
        strict_severity="warning",
        internal_severity="warning",
    ),
    LintRule(
        rule_id="SLK-PY-013",
        title="Custom AOT launcher call missing keep_tensors=",
        summary="Custom AOT launchers do not automatically retain live CUDA tensors during CUDA Graph capture.",
        default_severity="warning",
        category="graphs",
        fix="Pass `keep_tensors=(...)` listing every live input, output, scale, bias, and workspace tensor.",
        tags=("python", "graphs", "lifetime"),
        user_severity="warning",
        strict_severity="warning",
        internal_severity="warning",
    ),
    LintRule(
        rule_id="SLK-PY-014",
        title="Host sync or compile inside CUDA Graph capture context",
        summary="`.item()`, `.cpu()`, `.tolist()`, `.numpy(force=True)`, `bool(t)`, or `compile()` raises `CaptureError` during capture.",
        default_severity="error",
        category="graphs",
        fix="Move host syncs, allocations, and compilation outside `with sleek.cuda.graph(...):` / `ParameterizedGraph` bodies.",
        tags=("python", "graphs", "capture"),
        user_severity="error",
        strict_severity="error",
        internal_severity="error",
    ),
    LintRule(
        rule_id="SLK-PY-015",
        title="Unverified upgrade_pdl_edges() call",
        summary="Upgrading graph edges to programmatic dependencies on mixed graphs without PDL entry waits causes silent races.",
        default_severity="warning",
        category="graphs",
        fix=(
            "Pass `verify='auto'` or `verify='strict'` to `upgrade_pdl_edges(verify='auto')`, use "
            "`ParameterizedGraph(..., upgrade_pdl='auto')`, or verify every captured kernel passes `sleek-ptx` `pdl_lint`."
        ),
        tags=("python", "graphs", "pdl"),
        user_severity="warning",
        strict_severity="warning",
        internal_severity="warning",
    ),
    LintRule(
        rule_id="SLK-PY-016",
        title="Driver query reachable without _capture.depth guard",
        summary="Calling `active_device_arch()` or `device_attribute()` during CUDA Graph capture triggers driver errors.",
        default_severity="warning",
        category="graphs",
        fix="Guard driver attribute queries behind `_capture.depth == 0` or use cached device metadata.",
        tags=("python", "graphs", "capture"),
        user_severity="warning",
        strict_severity="warning",
        internal_severity="warning",
    ),
    LintRule(
        rule_id="SLK-PY-017",
        title="Double stream resolution forwarding stream=None",
        summary="Resolving `eff_stream` and then passing `stream=None` to a nested call discards explicit stream routing.",
        default_severity="warning",
        category="streams",
        fix="Forward `stream=eff_stream` explicitly to nested launches and helpers.",
        tags=("python", "streams"),
        user_severity="warning",
        strict_severity="warning",
        internal_severity="warning",
    ),
    LintRule(
        rule_id="SLK-PY-018",
        title="Persisting L2 cache carve-out set without cleanup",
        summary=(
            "Calling `set_persisting_l2_cache_size(<nonzero>)` or `l2_persist_window(...)` without "
            "`restore_limit=True` raises the process-wide `CU_LIMIT_PERSISTING_L2_CACHE_SIZE` carve-out "
            "without a matching `reset_persisting_l2_cache_size()` or `set_persisting_l2_cache_size(0)` in the module."
        ),
        default_severity="warning",
        category="cuda",
        fix=(
            "Pass `restore_limit=True` to `l2_persist_window(...)` or call "
            "`sleek.cuda.reset_persisting_l2_cache_size()` / `set_persisting_l2_cache_size(0)` on teardown."
        ),
        tags=("python", "cuda", "l2"),
        user_severity="warning",
        strict_severity="warning",
        internal_severity="warning",
    ),
    LintRule(
        rule_id="SLK-PY-019",
        title="offload_blocks(..., allocator=...) called inside a loop",
        summary=(
            "Passing a non-`None` `allocator=` to `offload_blocks(...)` inside a `for`/`while` loop "
            "triggers duplicate `begin_offload` errors across layers sharing a `BlockAllocator`."
        ),
        default_severity="warning",
        category="paged_kv",
        fix=(
            "Use `sleek.paged_kv.offload_layer_blocks(...)` for multi-layer offload, or pass "
            "`allocator=None` per layer and manage allocator state once outside the loop."
        ),
        tags=("python", "paged_kv", "offload"),
        user_severity="warning",
        strict_severity="warning",
        internal_severity="warning",
    ),
    # --- Public API & compile traps ---
    LintRule(
        rule_id="SLK-PY-020",
        title="Private sleek.*._* or sleek_ptx.*._* import",
        summary="Importing private underscored Sleek modules or symbols couples callers to unstable internals.",
        default_severity="error",
        category="api",
        fix="Import only public `sleek.*` / `sleek_ptx.*` APIs.",
        tags=("python", "api"),
        user_severity="error",
        strict_severity="error",
        internal_severity=None,
    ),
    LintRule(
        rule_id="SLK-PY-021",
        title="Potential dynamic-shape recompile trap",
        summary="Calling `compile*()` inside a loop or constructing `ParameterizedGraph` without `dynamic_dims` causes repeated compiles.",
        default_severity="advice",
        category="performance",
        fix="Hoist kernel compilation outside loops and pass `dynamic_dims=...` when shapes vary across calls.",
        tags=("python", "compile", "performance"),
        user_severity="advice",
        strict_severity="warning",
        internal_severity="advice",
    ),
    LintRule(
        rule_id="SLK-PY-022",
        title="Unguarded stack_bytes/local_bytes == 0 comparison",
        summary="In Python `False == 0` is True, so a boolean value could silently pass a zero-spill check.",
        default_severity="warning",
        category="correctness",
        fix="Guard with `not isinstance(stack_bytes, bool) and stack_bytes == 0`.",
        tags=("python", "correctness", "spill"),
        fixable=True,
        user_severity="warning",
        strict_severity="warning",
        internal_severity="warning",
    ),
    LintRule(
        rule_id="SLK-PY-023",
        title="Coarse sm10_family=True target collapse in arch-preserving path",
        summary="Collapsing live `sm_103a`/`sm_100a` to `sm_100f` hides native kernels and can fall back to slow paths.",
        default_severity="warning",
        category="targets",
        fix="Preserve exact arch (`prefer_arch_specific=True`) when selecting native `sm_100a`/`sm_103a` kernels.",
        tags=("python", "blackwell", "targets"),
        user_severity=None,
        strict_severity="warning",
        internal_severity="warning",
    ),
    LintRule(
        rule_id="SLK-PY-024",
        title="Mutable n_splits omitted from CUDA graph cache key",
        summary=(
            "A `capture_*graph` method reads `*.n_splits` or caches into `*_graph_cache[...]` while "
            "`n_splits` appears neither in the cache key nor in a `dispatch_key()` method on the same class."
        ),
        default_severity="advice",
        category="graphs",
        fix=(
            "Include `int(ws.n_splits)` in the graph cache key (or in the workspace/model `dispatch_key()` "
            "helper) so reconfiguring Split-KV never replays a stale CUDA graph."
        ),
        tags=("python", "graphs", "paged_kv"),
        user_severity="advice",
        strict_severity="warning",
        internal_severity="advice",
    ),
    # --- Numerics & autograd ---
    LintRule(
        rule_id="SLK-PY-030",
        title="BF16 Trainer with master_weights=False and no stochastic rounding",
        summary="Pure-BF16 optimizer updates without master weights or stochastic rounding stall small updates.",
        default_severity="warning",
        category="numerics",
        fix="Enable `master_weights=True` or use `optimizer='adamw_sr'` / `stochastic_rounding=True`.",
        tags=("python", "autograd", "bf16"),
        user_severity="warning",
        strict_severity="warning",
        internal_severity="warning",
    ),
    LintRule(
        rule_id="SLK-PY-031",
        title="Probabilities passed directly into cross_entropy()",
        summary="`cross_entropy` expects raw unnormalized logits, not outputs of `softmax()` or `sigmoid()`.",
        default_severity="error",
        category="numerics",
        fix="Pass raw unnormalized logits straight to `cross_entropy(logits, targets)`.",
        tags=("python", "autograd", "numerics"),
        user_severity="error",
        strict_severity="error",
        internal_severity="error",
    ),
    LintRule(
        rule_id="SLK-PY-032",
        title="Optimizer arena 'master' slot read without dtype_name != 'float32' guard",
        summary="For FP32 parameters, optimizer updates leave the arena 'master' slot frozen at step 0.",
        default_severity="warning",
        category="numerics",
        fix="Gate `arena.view('master', name)` reads on `dtype_name(param) != 'float32'`.",
        tags=("python", "autograd", "numerics"),
        user_severity="warning",
        strict_severity="warning",
        internal_severity="warning",
    ),
    LintRule(
        rule_id="SLK-PY-033",
        title="Non-deterministic/RNG op inside recomputed custom_vjp",
        summary="Stateful or RNG ops inside `recompute=True` regions can mismatch forward/backward without `deterministic=False`.",
        default_severity="warning",
        category="autograd",
        fix="Mark `@custom_vjp(..., deterministic=False)` or pass explicit stateless RNG keys.",
        tags=("python", "autograd", "determinism"),
        user_severity="warning",
        strict_severity="warning",
        internal_severity="warning",
    ),
    LintRule(
        rule_id="SLK-PY-034",
        title="optimize=False on cross_entropy(linear(...)) materializes full logits",
        summary="Disabling fusion on large-vocab `cross_entropy(linear(...))` materializes huge intermediate logits.",
        default_severity="advice",
        category="performance",
        fix="Set `optimize=True` or call `linear_cross_entropy(...)` directly.",
        tags=("python", "autograd", "performance"),
        user_severity="advice",
        strict_severity="warning",
        internal_severity="advice",
    ),
    # --- AOT metadata & spec rules ---
    LintRule(
        rule_id="SLK-AOT-001",
        title="Invalid or incomplete aot_meta.json manifest",
        summary="Corrupt JSON or missing `abi_version`/`target`/`pdl` fields risk silent stale offline AOT hits.",
        default_severity="warning",
        category="aot",
        fix="Regenerate the AOT artifact and include explicit `abi_version`, `target`, and `pdl` metadata.",
        tags=("aot", "cache"),
        user_severity="warning",
        strict_severity="error",
        internal_severity="warning",
    ),
    LintRule(
        rule_id="SLK-AOT-002",
        title="Target or PDL flag mismatch between precompile spec and runtime launch",
        summary="Precompile and runtime paths must resolve identical `target` and `pdl` settings for offline cache hits.",
        default_severity="warning",
        category="aot",
        fix="Derive both precompile specs and runtime launches from one canonical `*_spec()` helper.",
        tags=("aot", "cache"),
        user_severity="warning",
        strict_severity="warning",
        internal_severity="warning",
    ),
    LintRule(
        rule_id="SLK-AOT-003",
        title="Hardcoded AOT export prefix outside canonical *_spec() module",
        summary="Duplicating versioned AOT export name strings outside their spec builder risks silent ABI drift.",
        default_severity="warning",
        category="aot",
        fix="Import the canonical `*_spec()` helper instead of hardcoding export prefixes.",
        tags=("aot", "hygiene"),
        user_severity=None,
        strict_severity="advice",
        internal_severity="warning",
    ),
    # --- Internal repo rules (generic, config-driven; ZERO private strings baked in) ---
    LintRule(
        rule_id="SLK-INT-001",
        title="Top-level torch or cutlass import in core package",
        summary="Core package modules must stay lazy and torch-free to preserve fast stdlib-only import.",
        default_severity="error",
        category="internal",
        fix="Move `torch`/`cutlass` imports inside the function that needs them (or guard under `TYPE_CHECKING`).",
        tags=("internal", "imports"),
        user_severity=None,
        strict_severity=None,
        internal_severity="error",
    ),
    LintRule(
        rule_id="SLK-INT-002",
        title="Package layered DAG violation",
        summary="Modules must only import downward or within the same layer (and never cross-import inside acyclic bands).",
        default_severity="error",
        category="internal",
        fix="Move shared helpers to a lower layer or pass dependencies explicitly.",
        tags=("internal", "architecture"),
        user_severity=None,
        strict_severity=None,
        internal_severity="error",
    ),
    LintRule(
        rule_id="SLK-INT-003",
        title="DSL _core purity or _verify torch-free violation",
        summary="`_core` must stay stdlib-only with no dynamic execution/import bypasses, and `_verify` must never import `torch`.",
        default_severity="error",
        category="internal",
        fix="Remove forbidden imports or dynamic execution calls from `_core`/`_verify`.",
        tags=("internal", "dsl", "architecture"),
        user_severity=None,
        strict_severity=None,
        internal_severity="error",
    ),
    LintRule(
        rule_id="SLK-INT-005",
        title="Missing SPDX-License-Identifier header",
        summary="Source files under the configured core root must declare an `SPDX-License-Identifier:` header.",
        default_severity="error",
        category="internal",
        fix="Prepend the repository SPDX copyright and license header.",
        tags=("internal", "license"),
        fixable=True,
        user_severity=None,
        strict_severity=None,
        internal_severity="error",
    ),
    LintRule(
        rule_id="SLK-INT-006",
        title="Unguarded cutlass import or pytest.importorskip('cutlass') in CPU test",
        summary="Unguarded `cutlass` imports break cutlass-free wheel CI and `pytest.importorskip` poisons `xdist` workers.",
        default_severity="error",
        category="internal",
        fix="Guard with `importlib.util.find_spec('cutlass') is None` or mark the test `@pytest.mark.compile`/`gpu`.",
        tags=("internal", "ci", "tests"),
        user_severity=None,
        strict_severity=None,
        internal_severity="error",
    ),
    LintRule(
        rule_id="SLK-INT-007",
        title="Verification-boundary violation in library code",
        summary="Library modules must not expose configured unverified bypass keywords or import test-only modules.",
        default_severity="error",
        category="internal",
        fix="Remove unverified bypass flags and test-only imports from shipped library code.",
        tags=("internal", "verification"),
        user_severity=None,
        strict_severity=None,
        internal_severity="error",
    ),
    LintRule(
        rule_id="SLK-INT-008",
        title="Configured forbidden pattern or word-list match",
        summary="Matches a pattern configured in `[tool.sleek.lint] forbidden-patterns` or `word-list-file`.",
        default_severity="error",
        category="internal",
        fix="Remove the flagged pattern or private path before committing/publishing.",
        tags=("internal", "hygiene"),
        user_severity=None,
        strict_severity=None,
        internal_severity="error",
    ),
    LintRule(
        rule_id="SLK-INT-009",
        title="ResourceConstraint reads plan field omitted from .fields tuple",
        summary="Omitting a field from `ResourceConstraint(..., fields=...)` hides invalid values from `feasible_for()`.",
        default_severity="warning",
        category="internal",
        fix="List every plan field read inside the constraint predicate in its `.fields` tuple.",
        tags=("internal", "dsl", "planner"),
        user_severity=None,
        strict_severity=None,
        internal_severity="warning",
    ),
    LintRule(
        rule_id="SLK-INT-010",
        title="Shell `| head` under `set -euo pipefail` risks SIGPIPE (rc=141)",
        summary="`head` closes stdin early, causing upstream writers to exit 141 and abort `pipefail` scripts.",
        default_severity="warning",
        category="internal",
        fix="Replace `| head -n 1` with `| sed -n '1p'` (or consume full stream).",
        tags=("internal", "shell"),
        fixable=True,
        user_severity=None,
        strict_severity=None,
        internal_severity="warning",
    ),
    # --- Meta rules ---
    LintRule(
        rule_id="SLK-LINT-001",
        title="Unused suppression directive or allowlist entry",
        summary="An inline `# sleek: ignore[...]` directive or `raw-ptx-allowlist` entry matched no diagnostic.",
        default_severity="advice",
        category="meta",
        fix="Remove the obsolete suppression directive or allowlist entry.",
        tags=("meta", "lint"),
        user_severity=None,
        strict_severity="warning",
        internal_severity="warning",
    ),
    LintRule(
        rule_id="SLK-LINT-002",
        title="Unknown rule ID in config or suppression directive",
        summary="A rule ID referenced in `[tool.sleek.lint]` or `# sleek: ignore[...]` does not exist.",
        default_severity="error",
        category="meta",
        fix="Run `sleek lint --rules` to list valid rule IDs.",
        tags=("meta", "lint"),
        user_severity="error",
        strict_severity="error",
        internal_severity="error",
    ),
)

_BASELINE_DRIFT_RULE = LintRule(
    rule_id="SLK-BASELINE-DRIFT",
    title="PTX fingerprint drifted from baseline lockfile or entry is missing",
    summary="Normalized PTX fingerprint disagrees with or is absent from the baseline lockfile.",
    default_severity="error",
    category="gate",
    fix="Inspect PTX diff (`sleek-ptx diff`) or refresh lockfile with `--write-baseline` if intentional.",
    tags=("gpu", "ptx", "baseline"),
    user_severity="error",
    strict_severity="error",
    internal_severity="error",
)


def _adapt_ptx_rule(r: Any) -> LintRule:
    is_agent = r.category == "agent"
    return LintRule(
        rule_id=r.rule_id,
        title=r.title,
        summary=r.summary,
        default_severity=r.default_severity,
        category=r.category,
        fix=r.fix,
        tags=("gpu", "ptx", "blackwell", r.category),
        fixable=False,
        user_severity=(None if is_agent else r.default_severity),
        strict_severity="error",
        internal_severity="error",
        hardware_contract=r.hardware_contract,
    )


LINT_RULES: dict[str, LintRule] = {r.rule_id: r for r in _LINT_RULE_LIST}
ALL_RULES: dict[str, LintRule] = {
    **{rid: _adapt_ptx_rule(r) for rid, r in PTX_RULES.items()},
    _BASELINE_DRIFT_RULE.rule_id: _BASELINE_DRIFT_RULE,
    **LINT_RULES,
}


def list_rules(*, category: str | None = None, profile: str | None = None) -> list[LintRule]:
    out = list(ALL_RULES.values())
    if category is not None:
        cat = str(category).strip().lower()
        out = [r for r in out if r.category.lower() == cat]
    if profile is not None:
        out = [r for r in out if r.severity_for(profile) is not None]
    return out


def get_rule(rule_id: str) -> LintRule:
    key = str(rule_id).strip().upper()
    if key not in ALL_RULES:
        raise KeyError(f"unknown sleek lint rule ID: {rule_id!r}")
    return ALL_RULES[key]


__all__ = [
    "ALL_RULES",
    "LINT_RULES",
    "PROFILES",
    "LintRule",
    "get_rule",
    "list_rules",
]
