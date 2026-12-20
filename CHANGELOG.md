# Changelog

All notable changes to Sleek will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.1] - 2026-12-20

### Added

- **Bundled Agent Skills & `sleek skills` CLI:** Ships `sleek-kernels` and `sleek-autograd-runtime` both in
  `.agents/skills/` (for `npx skills add ologan/sleek` and repository checkouts) and version-locked inside
  `ologan-sleek` wheels (`sleek/_dsl_data/skills/`). Added `sleek skills [list|path|install]` supporting default
  `.agents/skills/`, `--claude`, `--all`, `--global`, `--dest`, `--skill`, `--force`, `--dry-run`, and `--json`.
- **Region-based checkpointing (`ag.region` / `ag.checkpoint`), replay safety & liveness introspection:**
  - Upgraded `ag.checkpoint(fn, *args, name=None, recompute=True)` and added nestable `with ag.region(name, recompute=...)`
    supporting explicit `recompute=False` save sub-regions inside `recompute=True` layers (e.g., save attention,
    recompute MLP), automatic dead-recomputation pruning, and `~60%`–`81%` transient slab VRAM reductions inside the
    same static `StepGraph` and `CUDAGraph`.
  - Added replay-safety guards and stateless RNG helpers: `ag.custom_vjp(..., deterministic=False)` fails loudly at CPU
    trace time inside `recompute=True` regions; added `ag.is_recomputing()`, `ag.in_checkpoint_region()`,
    `ag.current_region()`, and stateless counter RNG keys (`ag.rng_key`, `ag.fold_in`, `ag.split_key`).
  - Added `SlabPlan.liveness_report()` / `AutogradStep.liveness_report()` / `Trainer.liveness_report()` (and
    `step.explain(liveness=True)`) answering "why is this tensor alive?" (`CHECKPOINT_INPUT`, `SAVED_FOR_BACKWARD`,
    `RECOMPUTE_TEMP`, `BACKWARD_GRAD`, `FWD_TEMP`), peak-watermark breakdowns, early-stop pruned-op counts, and
    automatic checkpoint-bloat warnings.
- **CUDA Graph observability, parity self-check & `$0.00` CPU hero-run planning:**
  - Added `cuGraphDebugDotPrint` (`CUDAGraph.debug_dot(path, verbose=False)`) and `cuStreamGetCaptureInfo_v2` live node
    counting in `sleek._native` (zero build-time CUDA header dependency).
  - Added `sleek.cuda.graph_region(name)` and zero-dependency optional `sleek.cuda.nvtx_range(name)` bridging to
    `nvtx` / `libnvToolsExt.so.1`; `CUDAGraph.regions`, `CUDAGraph.explain()`, and `CUDAGraph.to_dict()` report exact
    node ranges per named region (`fwd/layer_0`, `recompute/layer_0`, `bwd/layer_0`, `adamw_step`) with
    `private_pool_bytes = 0`.
  - Added zero-mutation, zero-fill-isolated `verify_graph_parity()` (`0`-bit diff check between eager `fwd+bwd` and
    captured `CUDAGraph` replay), `GpuAutogradRunner.profile_regions()` CUDA-event timing breakdown vs. `replay_n`,
    and `SLEEK_LINEINFO=1` → `CUTE_DSL_LINEINFO=1` forwarding for Nsight Compute (`ncu`) source correlation.
  - Added 100% VRAM breakdown to `ag.Trainer.summary()` (and human-readable `ag.Trainer.explain()`), pure-CPU
    `ag.Trainer.plan_memory(..., device="b200")`, and nominal Blackwell hardware presets in
    `sleek.memory_plan.device_preset(...)` plus `Plan.by_region()`, `Plan.summary()`, and `Plan.explain()`.
- **Fused row `sleek.autograd.softmax`:** Added numerically stable fused row softmax forward and backward kernels.
- **Explicit PyTorch footgun guardrails:**
  - `ag.Trainer` refuses disconnected/unused entries in `params` at CPU trace time (`ValueError`, opt-out via
    `allow_unused_params=True`).
  - `sleek.autograd` refuses implicit outer-product broadcasts (`(N, 1) + (N,) -> (N, N)`) at CPU trace time while
    keeping standard bias/row broadcasts (`(M, N) + (N,) -> (M, N)`).
  - `ag.cross_entropy` rejects inputs produced by `ag.softmax` or `ag.sigmoid` at CPU trace time (`ValueError`), and
    exports the explicit alias `ag.cross_entropy_from_logits`.
  - `sleek.Tensor.__bool__` refuses CUDA tensors (`TypeError`, preventing hidden device-to-host syncs) and
    multi-element CPU/meta tensors (`RuntimeError`).
  - Synchronous host/device transfers (`cpu()`, `item()`, `tolist()`, `numpy(force=True)`, synchronous `copy_()`, and
    8-byte host-staged `fill_()`) and uncached kernel compilation (`sleek.compile`, `sleek.hosted` cache misses)
    raise `CaptureError` during active `sleek.cuda.graph(...)` capture (async pinned `non_blocking=True` DMA remains
    supported).
  - `sleek.from_dlpack(obj, *, readonly=None)` automatically marks tensors with `requires_grad=True` read-only so
    in-place writes cannot silently bypass PyTorch's autograd version counter, and refuses to drop producer-mandated
    `DLPACK_FLAG_BITMASK_READ_ONLY` flags.
- **CLI ergonomics:** Added `sleek --version` / `-V`, `sleek doctor --json` (with bundled Agent Skills summary),
  and `sleek init autograd <path>` zero-PyTorch static-slab training starter.

### Changed

- **Unified inspection & reporting APIs:** Standardised human-readable reports on `.explain() -> str` (and `__str__`)
  and structured dictionaries on `.to_dict() -> dict` / `.summary() -> dict` across `LivenessReport`, `GradCheckReport`,
  `GraphParityReport`, `CUDAGraph`, `Trainer`, `AutogradStep`, and `memory_plan.Plan`.
- **Codebase modularisation & hygiene:** Split oversized orchestration modules (`autograd/_gpu.py` + `_gpu_lower.py`,
  `__main__.py` + `_cli/{local,remote}.py`, `remote/runner.py` + `_cuda_driver.py` + `_worker.py`) below 1,000 LOC,
  consolidated BF16/graph/lfam helpers, enforced SPDX headers across `python/sleek/`, and cleared all Ruff lint errors
  across `python/sleek`, `packages/sleek-ptx`, and `showcases`.

### Fixed

- Fixed `sleek doctor` GPU name lookup (`_native.device_name()` takes 0 arguments) and made `sleek doctor --no-gpu`
  skip CUDA driver probing completely.
- Improved `sleek explain` error output for unknown catalog names (actionable stderr message and exit status `2`
  instead of a raw traceback).
- Fixed `scripts/stamp_dev_version.py` for workspace-versioned `Cargo.toml`, `__version__` strings in
  `python/sleek/__init__.py` and `packages/sleek-ptx/src/sleek_ptx/__init__.py`, and rolling `dev` `sleek-ptx>=` pins
  (`--bump-patch` in `.github/workflows/wheels.yml`).
- Added `sleek-ptx` source distribution (`.tar.gz`) builds alongside wheels and `Changelog` PyPI project URLs for both
  `ologan-sleek` and `sleek-ptx`.
- Added missing `@pytest.mark.gpu` marker to `test_live_gpu_max_active_clusters_and_runner_parity` so sequential
  CPU-only pytest runs never initialize CUDA.
- Fixed the FlexAttention `causal_block_mask` / `return_lse=True` quickstart snippet, PyPI-safe documentation URLs,
  trailing Markdown table formatting in `docs/dsl/FIELD_CLASSES.md`, and `sleek-ptx` PyPI install instructions.

## [0.1.0] - 2026-12-18

### Added

- **PTX static checks (`sleek-ptx`):** Pure-Python, zero-dependency PTX fence lint (`fence.proxy.async`, `cp.async`,
  1-D bulk TMA, `tcgen05` TMEM lifecycle, PDL entry-wait contracts, barrier count checks), structural PTX
  fingerprinting (`raw`, `norm`, `bag`), instruction-bag diffs, SASS statistics, and the `sleek-ptx` CLI.
- **Lean CUDA runtime (`sleek`, `crates/sleek-native`):** Portable `manylinux_2_28` `abi3` Rust/PyO3 native runtime
  (`dlopen("libcuda.so.1")`, no CUDA toolkit needed to build) with tensors, DLPack, streams, events, async slab
  pool (`cuMemAllocAsync` / `cuMemFreeAsync`), cached `CUDAGraph` replay pool, static `Arena` with `0xA5` poison
  checking, memory planning (`StepGraph` / `SlabPlan`), flat tensor I/O, and timing — zero PyTorch required.
- **Typed Blackwell kernel generator (`sleek.dsl`):**
  - Targets `sm_120a` (GeForce RTX 50xx), `sm_121a` (DGX Spark), `sm_100f` / `sm_100a` (B200), and
    `sm_103f` / `sm_103a` (B300, with automatic `sm_103f -> sm_103a` block-scaled resolution) with 100% catalog
    planning coverage and zero-recompile `sm_100f` portability across B200 and B300.
  - Declarative mathform, explainable provenance-checked plans, declarative `TmemPacker` + `Tcgen05Spec` Peled-POR
    verified warp specialization (including `emit_skeleton()` export), pure-NumPy exact & float64-bound oracle, and
    Schema-3 verification records bundled inside the wheel.
  - Native `tcgen05` FlashAttention-4-class forward (1-CTA & 2-CTA, `D=64/128/256`, `sm_103f` `tcgen05.ld.red`
    row-max) and backward (deterministic & non-deterministic), full Blackwell FlexAttention parity (4-D batched
    `(B, H, T, D)` CSR `BlockMask` O(1) sparse skipping, symbolic `score_mod`/`mask_mod`, `doc_id`, `head_bias`),
    optional zero-copy `sleek.torch` bridge (`torch.compile(fullgraph=True)` + autograd), CODA fused Transformer
    ops, hardware mixed `kind::mxf8f6f4` GEMMs, TMA-multicast GEMM clusters up to `4x4`, 1-CTA & 2-CTA (`256x256`)
    `BF16` / `MXFP8` / `MXFP4` / `NVFP4` ragged MoE Grouped GEMMs, CUB-class device primitives (`sleek.algorithms`),
    and fused expression tracing (`sleek.fuse`).
- **Static zero-PyTorch autograd & single-`CUDAGraph` training (`sleek.autograd`):**
  - Functional CPU tracing (`value_and_grad`, `custom_vjp`), exact `float64` finite-difference `check_grad`,
    liveness-packed static transient `Arena` slabs (`51%+` VRAM savings), and Blackwell GPU lowering across
    `matmul`/`linear`, `rms_norm`, `layer_norm`, `swiglu`/`silu`/`gelu`/`relu`/`relu2`, `rope`/`rope_cos_sin`
    (2-D/3-D/4-D), deterministic `embedding` (`ex.segsum`), `attention`, and `cross_entropy`.
  - 100% CUDA-graphed `AdamW` (FP32 master weights, exact device bias correction, global `max_grad_norm` clipping,
    `cosine_lr`), zero-allocation static-arena micro-batch gradient accumulation (`capture_accum_step`), safe
    zero-pickle `.npz` checkpointing (`save_checkpoint` / `load_checkpoint` with `0`-bit `CUDAGraph` resume), and
    five-line `ag.Trainer`.
- **Cheap `.so` local & Modal execution (`sleek.remote`) + unified `sleek` CLI:**
  - Content-addressed local CPU AOT `.so` cache (`$SLEEK_HOME/cache/aot/`), `GLIBC <= 2.39` portability check,
    `Executor`, `Session`, and `PipelineSpec` switching seamlessly between `--backend local` (zero cloud spend) and
    `--backend modal:B200` / `modal:B300` with hard `BudgetLedger` spend caps and zero remote compilation.
  - Unified `sleek` console script: `sleek doctor`, `catalog`, `explain`, `build`, `inspect`, `audit`, `init`,
    `run`, `verify`, `bench`, `compare`, `batch`, `tune`, `cache`, `spend`.
- **Showcases (`showcases/01`–`08`):** Custom verified kernel, workstation-to-B200 portability & determinism, dynamic MoE
  with CUDA Graphs, FlashAttention-4 on Sleek, custom attention research & autotuning, FlexAttention parity,
  FP4/MXFP8 MoE grouped GEMM, and zero-PyTorch static autograd LM training.
