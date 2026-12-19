# Changelog

All notable changes to Sleek will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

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
