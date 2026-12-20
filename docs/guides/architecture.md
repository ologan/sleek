# Sleek Compiler Architecture

Sleek compiles declarative tensor programs into verified NVIDIA Blackwell CuTe/PTX kernels.
The compiler core (`python/sleek/dsl/_core/`) is structured as a **strict 5-layer DAG** with zero upward imports and zero third-party runtime dependencies (`cutlass`, `torch`, `numpy` are never imported during planning or code generation).

---

## 1. Five-Layer Compiler DAG

Every module inside `python/sleek/dsl/_core/` lives in exactly one layer. Imports flow strictly downward (`Layer N` may only import `Layer <= N`), enforced continuously by `tests/dsl/test_layers.py`.

```mermaid
flowchart TD
    L1["Layer 1: Foundation<br/>base.py (Target, Card, DType, EmitError)"]
    L2["Layer 2: Frontend & Expressions<br/>expr.py · lang.py · mathform.py · reference.py"]
    L3["Layer 3: Graph IR & Family Lowering<br/>graph/ · lfam/ · softmax_order.py · coda_reparam.py"]
    L4["Layer 4: Planning & Formal Schedule Verification<br/>plan/ · ws/ (Tcgen05Spec + Peled POR BFS)"]
    L5["Layer 5: Target Code Generation & Packaging<br/>emit/ · artefacts.py · explain.py"]

    L5 --> L4
    L4 --> L3
    L3 --> L2
    L2 --> L1
```

| Layer | Package / Modules | Responsibility |
|---:|---|---|
| **1** | `base.py` | Data types (`dt`), Blackwell `Target` capability tree (`sm_100a`, `sm_100f`, `sm_103a`, `sm_103f`, `sm_120a`, `sm_121a`), `Card` descriptors, `EmitError`. |
| **2** | `expr.py`, `lang.py`, `mathform.py`, `reference.py` | User-facing `@kernel` / `ex.*` tracing frontend, `Dim`/`Tensor`/`Scalar` declarations, math-form desugaring. |
| **3** | `graph/`, `lfam/`, `softmax_order.py`, `coda_reparam.py` | Immutable `ProgramGraph` IR (`nodes.py`, `program.py`, `lower.py`, `product.py`, `macro.py`, `slabs.py`), family lowering (`lfam/*`), canonical `SoftmaxOrder` contract validation. |
| **4** | `plan/`, `ws/` | Declarative `PlanSchema` / `PlanField` solver (`plan/schema.py`, `plan/sm10x_gemm.py`, `plan/sm12x_gemm.py`, `plan/attn.py`, `plan/attn_bwd.py`, `plan/families.py`), deterministic schedule/numeric hashing, and formal warp-specialization specs (`ws/spec.py`, `ws/verify.py`, `ws/tcgen05_*.py`) verified by Peled Partial-Order-Reduction (POR) explicit-state BFS. |
| **5** | `emit/`, `artefacts.py`, `explain.py` | Self-contained CuTe Python emitters grouped by NVIDIA Blackwell ISA family (`emit/sm10x/`, `emit/sm12x/`, `emit/families/`, `emit/sinks/`), lock enforcement, and human-readable `explain()` reports. |

---

## 2. Blackwell ISA Capability Hierarchy

Sleek models NVIDIA's Blackwell silicon generations as an explicit capability inheritance tree rather than duplicating files per GPU SKU:

```mermaid
flowchart TD
    BW["BlackwellArch (emit/arch.py)<br/>TMA · mbarrier · BF16/FP16/MXFP8/FP4 · 256-bit loads"]
    SM10X["Sm10xArch (emit/sm10x/)<br/>tcgen05 UMMA · 512-col TMEM · 2-CTA cluster · CLC<br/>232,448 B SMEM (sm_100f / sm_100a)"]
    SM103["Sm103Arch (sm_103f / sm_103a)<br/>+ tcgen05.ld.red.max · 2x SFU EX2 throughput<br/>+ NVFP4 4x4 block-scaled MMA"]
    SM12X["Sm12xArch (emit/sm12x/)<br/>Warp mma.sync · ping-pong / cooperative warpgroups<br/>101,376 B SMEM (sm_120a)"]
    SM121["Sm121Arch (sm_121a)<br/>DGX Spark workstation tuning"]

    BW --> SM10X
    SM10X --> SM103
    BW --> SM12X
    SM12X --> SM121
```

* **`base.py` (`Target`)**: Declares feature sets incrementally (`BLACKWELL_COMMON_FEATURES` → `SM10X` / `SM12X` base sets → per-SKU additions like `sm_103f`'s `tcgen05_ld_red_max`) and exposes `target.family`, `target.parent`, `target.is_sm10x`, and `target.is_sm12x`.
* **`emit/arch.py` (`arch_for_target`)**: Resolves a target string to its capability object (`Sm100Arch`, `Sm103Arch`, `Sm120Arch`, `Sm121Arch`). Emitters query capabilities (for example `arch.has_ld_red_max`) instead of hardcoding architecture strings.
* **Shared Layer-5 helpers**: Cross-ISA codegen utilities sit directly under `emit/`:
  * `emit/softmax_helpers.py`: Online `exp2` softmax math, pure-PTX `ex2.approx` / `fma.rn.f32x2` / `cvt.rn.bf16x2` sequences, and `ex2_emu` polynomial helpers shared by `sm10x` forward and backward attention.
  * `emit/attn_lowp_common.py`: Shared 2-D strided head-tile G2S loaders and MX8 static/dynamic view emitters used by both `emit/sm10x/attn_lowp/` and `emit/sm12x/attn_lowp.py`.

---

## 3. Package Map (`python/sleek/dsl/_core/`)

```text
python/sleek/dsl/_core/
├── base.py                     # Layer 1: Target, Card, DType, EmitError
├── expr.py, lang.py, mathform.py, reference.py   # Layer 2: Frontend
├── softmax_order.py            # Layer 3: SoftmaxOrder model & contract checks
├── coda_reparam.py             # Layer 3: CoDA reparameterization passes
├── graph/                      # Layer 3: ProgramGraph IR
│   ├── nodes.py                #   IR op nodes (ProductOp, MapOp, ReduceOp, ...)
│   ├── program.py              #   ProgramGraph container & canonical hashing
│   ├── lower.py                #   Frontend -> ProgramGraph lowering
│   ├── product.py, macro.py    #   GEMM/attention macro graph builders
│   └── slabs.py                #   Multi-op slab composition
├── lfam/                       # Layer 3: Kernel family declarations & lowering
│   ├── _common.py              #   Shared dim/tensor/scalar IR helpers
│   ├── registry.py             #   FamilyDecl registry
│   └── attention.py, grouped_gemm.py, radix_sort.py, ...
├── plan/                       # Layer 4: Declarative PlanSchema planners
│   ├── schema.py               #   PlanField, DefaultRule, ResourceConstraint, FieldEffectDecl
│   ├── core.py                 #   Plan container, make_plan(), lock/numeric hashing
│   ├── sm10x_gemm.py           #   SM100/SM103 tcgen05 GEMM & chain schemas
│   ├── sm12x_gemm.py           #   SM120 warp-MMA GEMM schema
│   ├── attn.py, attn_bwd.py    #   Attention forward & backward schemas
│   └── families.py, family_plans.py
├── ws/                         # Layer 4: Warp-specialization specs & formal verifier
│   ├── spec.py                 #   Tcgen05Spec, Tcgen05Role, Tcgen05Channel, TmemResident
│   ├── verify.py               #   9 static checks + Peled POR explicit-state BFS
│   └── tcgen05_{gemm,attn,attn_bwd,attn_lowp,grouped,windowed_pointer}.py
└── emit/                       # Layer 5: CuTe Python emitters
    ├── arch.py                 #   BlackwellArch -> Sm10xArch/Sm103Arch & Sm12xArch/Sm121Arch
    ├── softmax_helpers.py      #   Shared Blackwell softmax & PTX exp2/pack helpers
    ├── attn_lowp_common.py     #   Shared sm10x/sm12x low-precision attention helpers
    ├── families/               #   Family dispatchers & target-agnostic emitters
    │   ├── attention.py        #     Dispatches sm10x vs sm12x attention & lowp
    │   ├── grouped_gemm.py     #     SM12x grouped GEMM + shared tile-decode helpers
    │   └── map.py, row.py, reduce.py, radix_sort.py, scan.py, ...
    ├── sinks/                  #   GEMM epilogue sink emitters (_reduce, _quant, _pick, _store)
    ├── sm12x/                  #   SM120/SM121 warp-MMA emitters
    │   ├── gemm.py, gemm_skeleton.py, gemm_epilogue.py
    │   └── attn.py, attn_lowp.py
    └── sm10x/                  #   SM100/SM103 tcgen05/TMEM emitters
        ├── gemm.py, gemm_epilogue.py, epilogue_helpers.py
        ├── chain.py, grouped.py, windowed_pointer.py
        ├── attn/               #     Forward tcgen05 attention
        │   ├── __init__.py     #       Dispatcher (ring / staged / simple)
        │   ├── common.py       #       Shared imports & staged constants
        │   ├── ring.py         #       Unified sKV ring + CLC + full-width sO
        │   ├── ring_roles.py   #       Ring warp-role emitters (MMA, TMA, softmax, corr, epi)
        │   ├── staged.py       #       Parameterized 1-CTA & 2-CTA staged emitter
        │   ├── staged_roles.py #       Staged warp-role emitters
        │   └── simple.py       #       Single-stage / diagnostic baseline emitter
        ├── attn_bwd/           #     5-MMA KV-outer tcgen05 causal GQA backward
        │   ├── __init__.py     #       Entrypoints & contract checks
        │   ├── ptx.py          #       Inline PTX & persistent tile preamble helpers
        │   ├── roles.py        #       Dual compute WGs + dQ reduce WG
        │   ├── kernel.py       #       16-warp setmaxnreg Stage A (1-CTA) & Stage B (2-CTA)
        │   └── companions.py   #       PDL preprocess, dQ postprocess, dKV postprocess
        └── attn_lowp/          #     D=64 FP16-MMA low-precision attention
            ├── kernel.py       #       Stage-structured forward / dq_saved / dkdv emitter
            ├── helpers.py      #       Device helpers & static/dynamic views
            └── epilogue.py     #       Mode-specific epilogues (QK-norm VJP, RoPE, MX8)
```

---

## 4. How to Read an `sm10x` Emitter

Every `sm10x` kernel follows the same three-stage pipeline from declarative spec to verified PTX:

1. **Plan (`plan/*.py`)**: Evaluates `PlanSchema` fields (tile geometry, `cta_group`, pipeline stages, softmax contracts) and checks `ResourceConstraint`s (SMEM capacity, 512-col TMEM budget, register pool). Every field is classified in `FIELD_EFFECT_DECLS` as `bits` (affects `numeric_hash()`), `code` (affects `plan.hash()`), `launch`, or `diagnostic`.
2. **Formal Schedule (`ws/tcgen05_*.py` → `ws/verify.py`)**: Constructs a `Tcgen05Spec` declaring warp roles, `setmaxnreg` budgets, TMEM column ranges (including explicit `alias_group`s), mbarrier/TMA/UMMA channels, and per-role `SchedStep` sequences. Before any CuTe source is emitted, `spec.verify()` runs 9 static checks plus Peled POR explicit-state BFS to prove deadlock freedom, barrier parity, TMEM non-aliasing, and proxy-fence coverage.
3. **Codegen (`emit/sm10x/*`)**: Reads tile sizes, TMEM offsets (`spec.res_map()`), and channel depths (`spec.chan_map()`) directly from the verified spec and emits a standalone CuTe Python module. Downstream, `sleek-ptx` (`fence_lint`) independently verifies the compiled PTX for proper proxy fences, `tcgen05` waits, and barrier hygiene, and confirms that an `allow_racy=True` control build fails the lint.

When reading a specific emitter such as `emit/sm10x/attn/ring.py`:
* Start at `__init__.py` to see dispatch conditions (`tcgen05.attn_ring_pipeline`, `tcgen05.attn_cta_group`).
* Read `ring.py` top-to-bottom for `SharedStorage`, TMEM column layout, pipeline setup, and the host `@cute.jit` launcher.
* Jump into `ring_roles.py` for each specialized warp group's loop (scheduler/CLC, TMA load, `tcgen05` MMA, softmax, correction, epilogue).

---

## 5. How to Add a Kernel Family

1. **Layer 3 — Declare & lower (`lfam/<family>.py`)**: Define a `FamilyDecl`, use `lfam/_common.py` (`add_dim`, `add_tensor`, `add_scalar`) to lower frontend ops into `ProgramGraph`, and register it in `lfam/__init__.py`.
2. **Layer 4 — Plan (`plan/family_plans.py` or `plan/<family>.py`)**: Declare a `PlanSchema` with explicit `PlanField` domains, `DefaultRule`s, and `ResourceConstraint`s. Classify every new field key in `plan/schema.py::FIELD_EFFECT_DECLS`.
3. **Layer 4 — Warp-specialization spec (`ws/tcgen05_<family>.py`)** *(for `tcgen05` / multi-role kernels)*: Express roles, TMEM residents, channels, and per-role `SchedStep`s as a `Tcgen05Spec` and add uncapped `spec.verify(stage_cap=None)` + planted-fault unit tests.
4. **Layer 5 — Emit (`emit/families/<family>.py`, plus `emit/sm10x/` or `emit/sm12x/` as needed)**: Emit self-contained CuTe Python using `arch_for_target(target)` for capability branching and register the `FamilySpec` in `emit/families/registry.py`.
5. **Verify**: Add layer/unit tests (`pytest tests/dsl/test_layers.py`), float64 oracle checks, `fence_lint` PASS/control-FAIL checks, and local or Modal GPU verification (`sleek verify`).

---

## 6. Static Autograd, CLI & Remote Runner Layout

The composable zero-PyTorch autograd engine (`sleek.autograd`), CLI (`sleek._cli`), and standalone remote runner (`sleek.remote`) follow the same modular discipline, keeping every public orchestration module focused and below 1,000 LOC:

```text
python/sleek/autograd/
├── __init__.py         # Public API exports (value_and_grad, Trainer, AdamW, ops, checkpoints)
├── _tracer.py          # Pure-CPU functional tracer, Var IR, custom_vjp, reverse-mode VJP lowering
├── _ops.py             # Differentiable ops + exact CPU reference & VJP (matmul, norms, rope, embedding, attention, xent)
├── _compiled.py        # AutogradStep container, float64 check_grad, SlabPlan inspection (.explain() / .to_dict())
├── _optim.py           # Zero-PyTorch AdamW (FP32 master, global grad-norm clip, cosine_lr) & zero-pickle .npz checkpoints
├── _trainer.py         # Ergonomic zero-alloc Trainer (CPU & single-CUDAGraph / micro-step GPU loops)
├── _gpu_kernels.py     # Cached Sleek @kernel builders for GPU forward/backward lowering
├── _gpu_lower.py       # Per-op GPU dispatch table lowering traced ops into StepGraph blocks
├── _gpu_runner.py      # GpuAutogradRunner (static Arena slabs, CUDAGraph train/accum/apply capture & replay)
└── _gpu.py             # compile_step_gpu entrypoint & public re-exports

python/sleek/_cli/
├── __init__.py         # Shared CLI formatting, JSON output & exit-code helpers
├── local.py            # Offline/local subcommands (doctor, catalog, explain, build, inspect, audit, init, skills)
└── remote.py           # Execution/remote subcommands (run, verify, bench, compare, batch, tune, cache, spend)

python/sleek/remote/
├── _cuda_driver.py     # Pure-stdlib ctypes libcuda driver wrapper & host/device helpers (zero sleek import)
├── _worker.py          # External-watchdog subprocess manager & worker loop (zero sleek import)
└── runner.py           # Standalone kernel & multi-stage pipeline execution engine (ships bare into Modal)
```

See [Static Autograd & Zero-Allocation Training](autograd.md) for usage examples and benchmarks.

---

## 7. Memory Orthogonality & Multi-GPU Roadmap Contracts

Sleek's IR preserves two architectural boundaries so future scale-out never forces invasive rewrites:

- **Orthogonal quantization, slab pools & optimizer placement:** `TensorSpec.pool` separates logical memory classes (e.g., `"default"`, `"mx_codes"`, `"mx_scales"`), block-scaled `MXFP8` / `MXFP4` / `NVFP4` scales live as distinct aligned tensors rather than hidden flat-buffer assumptions, and `Arena` / `Layout` decouples optimizer state (`m`, `v`, FP32 `master`) from parameter storage.
- **Explicit capability contracts:** Hardware-specific limits (warp size, SMEM/TMEM capacity, `tcgen05` / FP8 / MX8 instructions, CUDA graph capture rules) remain isolated behind `BlackwellArch` (`emit/arch.py`) and explicit `NoKernelError` / `CaptureError` refusals rather than silent precision downgrades or slow fallbacks.
- **Planned SPMD type checking (post-single-GPU roadmap):** Sleek currently targets single-GPU Blackwell workloads. When multi-GPU collectives land on top of `StepGraph` and `Block.comm_collective`, `TensorSpec` will carry static SPMD placement semantics (`Varying`, `Partial`, `Replicate`) verified during CPU planning — failing loudly if an unreduced `Partial` tensor enters a non-linear op before reduction.
