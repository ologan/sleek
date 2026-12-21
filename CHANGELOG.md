# Changelog

All notable changes to Sleek will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.4] - 2026-12-21

### Added

- **Public Layer-2 `sleek.ptx` Runtime & `sleek.quant` BF16 Helpers (`python/sleek/ptx.py`, `python/sleek/quant.py`):**
  - Promoted `sleek._ptx_runtime` to public Layer-2 `sleek.ptx` (`NativeKernel`, `compile_ptx_to_cubin`, `get_native_kernel`, `resolve_target`, `resolve_stream`, `find_ptxas`, `parse_ptxas_version`, `parse_ptxas_verbose`, `resolve_acf_provenance`, and reusable zero-spill PTX 8.8+ codegen helpers `f32_hex`, `emit_ld_elem`, `emit_st_elem`, `emit_warp_reduce_sum`, `emit_cta_reduce_sum_256`).
  - Added framework-preserving zero-`import torch` helpers `sleek.ptx.alloc_like` and `sleek.ptx.dtype_name` (deduplicating internal `_alloc_like` implementations in `_compile.py` and `paged_kv.py`) and re-exported `f32_to_bf16_u16` / `bf16_u16_to_f32` from `sleek.quant`.

### Changed

- **Extracted Domain-Specific `cuEquivariance` Suite Out of Core Sleek (`-5,983 LOC`):**
  - Removed `sleek.equivariance`, `sleek.torch.{spherical_harmonics, segmented_tensor_product, triangle_multiplicative_update, attention_pair_bias}`, and `showcases/09-cuequivariance-blackwell/` from core `ologan-sleek` (cutting `sleek.torch` by 33% and keeping core focused on general-purpose Blackwell compilation, runtime, attention, and static-slab autograd).
  - Extracted the full clean-room Blackwell `cuEquivariance` suite (`spherical_harmonics`, `o3_clebsch_gordan`, `SegmentedTensorProduct` / `ChannelWiseTensorProduct`, `triangle_multiplicative_update`, `attention_pair_bias`, and optional `torch.library.custom_op` bindings) into standalone `ologan/sleek-experiments/cuequivariance/` built strictly on public `sleek.ptx` + `sleek.compile` APIs with zero private `sleek._*` imports.

## [0.1.3] - 2026-12-21

### Added

- **CUDA 13.4 / 13.5 Locality Domains, Green Contexts, Unified Graphs, & PTX ISA 9.5 (`crates/sleek-native`, `sleek.cuda`, `sleek.graph`, `sleek-ptx`, Showcase 10):**
  - Added cohesive spatial-locality runtime around `sleek.cuda.GreenContext` (isolated SM partitions + balanced workqueues + matching localized memory pools), `sleek.cuda.locality_info()` (uniform vs supplemental-SM discovery), `partition_by_locality(mode="uniform" | "max")`, `discover_sm_split(...)`, `split_sms(...)`, localized `MemoryPool`, `localized_mempool()`, `locality_domain=...` on `sleek.{empty,zeros,full,empty_like}` / `Arena` / `VmmArena`, and fail-loud `audit_locality(..., strict=True)` (`LocalityMismatchError`).
  - Integrated retained-locality fork/join CUDA Graphs (`sleek.cuda.fork_join(...)`), `ParameterizedGraph(..., green_ctx=gc, check_locality=True)` with automatic `cuCtxFromGreenCtx` materialization and unified `cuGraphExecNodeSetParams` updates (`17/17` CUDA 13.5 graph capabilities active), unified `BuiltGraph` in-place updates (`update_memcpy_1d`, `update_memset_1d`, `update_child_graph`, `update_event_record`, `update_event_wait`, `set_node_enabled`), per-Green-Context Perfetto trace swimlanes, and `sleek doctor` locality/MPS reporting.
  - Added PTX ISA 9.5 capabilities in `sleek.dsl.arch` (`has_ptx95_trig_2pi`, `has_ptx95_locality_sregs`, `has_atom_b16`, `has_atom_b128`, `has_cp_wait_sync_restrict`), `sleek-ptx` PTX 9.5 fingerprinting / `fence_lint` / human-readable `cuobjdump --dump-elf-symbols` (`sleek-ptx symbols`, `sleek-ptx sass --symbols`), and provenance-hashed CompileIQ ACF (`--apply-controls` via `acf_path` or `SLEEK_PTXAS_ACF`).
  - Added torch-free `showcases/10-locality-green-graphs/` and `docs/dsl/CUDA_135_LOCALITY_AND_PTX95.md`, verified across RTX 5070 Ti (`1` domain `[70]`, `12.23x` noisy-neighbor latency isolation), NVIDIA B200 (`2` domains, uniform `[70, 70]`, max `[76, 72]`, hardware `driver_locality_domain` `0`/`1`, `24.38x` latency isolation), and NVIDIA B300 (`2` domains, uniform `[70, 70]`, max `[74, 74]`, `22.62x` latency isolation) using one portable `sm_100f` cubin bundle (`0 B` spills).
- **Generic Blackwell Quantization Primitives, `StaticArenaOptimizer`, & Masterless BF16 Stochastic Rounding (`sleek.quant`, `sleek.autograd`, `sleek.torch`):**
  - Added Layer-2 `sleek.quant` with generic reusable Blackwell quantization & stochastic-rounding primitives: `NF4_CODEBOOK`, `supports_hw_bf16_sr(target)` (empirical `ptxas 13.5` guard enabling native hardware `cvt.rs.bf16x2.f32` on `sm_100a`/`sm_103a` and exact IEEE-safe software bit-add SR on `sm_120a`/`sm_121a`/`sm_100f`/`sm_103f`), deterministic bijective counter PRNG `lowbias32_np` / `emit_ptx_lowbias32`, `sr_f32_to_bf16_u16_np` / `emit_ptx_bf16_round`, register-only `0 B`-spill 16-entry codebook emitters `emit_ptx_decode16` / `emit_ptx_bracket16`, and predicated load/store emitters `emit_ptx_load_elem` / `emit_ptx_store_param`.
  - Promoted `ag.StaticArenaOptimizer` as a public base class (static 16-byte-aligned scalar arena, fused GPU L2 grad-norm clipping, pure-PTX GPU `tick_u32`, `set_lr`, `grad_norm`, `reset_step_state`, `bytes_per_param`, `locality_domain`, and `CUDAGraph`-safe state serialization), upgraded `ag.Trainer` to accept custom optimizer instances / factories (`callable(params) -> optimizer`) and `Trainer.plan_memory(..., optimizer=..., optimizer_state_bytes_per_param=...)`, and added masterless BF16-SR mode on `ag.AdamW(..., master_weights=False, stochastic_rounding=True)` (`optimizer="adamw_sr"`) and PyTorch drop-in `sleek.torch.AdamW` (`CUDAGraph`-capturable). (4-bit `ZipSR-AdamW` is built standalone on these public primitives in `sleek-experiments/zipsr-adamw/`.)
- **Fused Chunked Linear Cross-Entropy (`sleek.autograd`, `sleek.torch`):**
  - Added `ag.linear_cross_entropy(hidden, weight, targets, chunk_size="auto", ignore_index=-100, label_smoothing=0.0, z_loss=0.0, softcap=0.0)` and `sleek.torch.linear_cross_entropy` avoiding `[M, V]` logits/d_logits materialisation (`-64.8%` VRAM at `V=65,536`, `-82.5%` / `5.72x` less VRAM at `V=128,256`; verified `1.027 ms` fwd+bwd on B200 with `8.01 MiB` slab peak at `[512, 512, 32768]`).
  - Added automatic pass-3.5 graph fusion in `optimize_traced_ops` (`cross_entropy(linear(h, w), targets) -> linear_cross_entropy`) when `optimize=True`.
- **Complete NVIDIA `cuEquivariance`-Class Ops Suite (`sleek.equivariance`, `sleek.torch`, Showcase 09):**
  - Added `sleek.equivariance`: `spherical_harmonics` (`l_max in 0..4`, `16.17 µs` on B200 / `34.8 µs` on RTX 5070 Ti for `[65536, 3->25]`), clean-room `o3_clebsch_gordan` + sparse-CG PTX compiler `SegmentedTensorProduct` / `ChannelWiseTensorProduct` (`30.81 µs` on B200 for `[8192, 64, 9->9]`), `triangle_multiplicative_update` (outgoing & incoming, Blackwell Tensor Core `mma.sync.aligned.m16n8k16` batched GEMM, `367.1 µs` on B200 for `[1, 128, 128, 64]`), and `attention_pair_bias` (unexpanded 5-D `[B, 1, H, N, N]` bias shared across diffusion replicas). All 4 ops include exact analytic backward, `0 B` spills across `sm_120a`/`sm_100f`/`sm_103f`, bit-exact determinism, `sleek.torch` autograd wrappers, and torch-free `showcases/09-cuequivariance-blackwell/run.py`.
- **End-to-End PDL (`griddepcontrol`), Blackwell Capability Matrix, & CUTLASS 4.9.0 Audit:**
  - Added `docs/dsl/CUTLASS_49_PRIMITIVES_AUDIT.md`, `sleek.dsl.arch.capability_matrix()`, `Target.{has_cvt_rs_bf16, has_redux_f32, has_block_scaled_fp4, has_tma_reduce_store}`, and `sleek.explain(Target)`.
  - Added `sleek_ptx.pdl_lint_text`, `griddepcontrol` PTX fingerprinting, PDL stats in `CompiledKernel.inspect()` / `sleek.explain(ck)`, DSL `pins={"pdl": True}` (`map`, `map_cols`, `cta_rows`), and `ParameterizedGraph(..., upgrade_pdl=True)` (`1.15x–1.17x` speedup across dynamic shapes on B200 with 0-bit parity and 1 variant).
- **Zero-PyTorch Chrome/Perfetto Traces, Unified Paged-KV Decode, & Footgun Guardrails Wave 2:**
  - Added `export_chrome_trace(path)` on `CUDAGraph`, `ParameterizedGraph`, `GpuAutogradRunner`, and `ag.Trainer` (valid Perfetto JSON with real CUDA-event region durations and static-slab live-VRAM `"ph": "C"` counter tracks, zero Kineto/PyTorch).
  - Added pure-PTX zero-spill Blackwell Paged-KV GQA Decode + `PagedKVCache` (`python/sleek/paged_kv.py`, `D in {64, 128}`, `block_size in {16, 32, 64}`, GQA/MQA/MHA, `softcap`, empty-row finite `0.0` + `-inf` LSE guard, `1,015.7 GB/s` on B200 / `508.0 GB/s` on RTX 5070 Ti, zero-recompile `CUDAGraph` replay as `kv_lens` grows in-place) wired directly into `sleek.attention(..., page_table=..., kv_lens=...)`.
  - Added compile-time footgun diagnostics: BF16 masterless non-SR weight-stalling warning in `ag.Trainer` & `Trainer.plan_memory`, large-vocab materialized logits warning in `AutogradStep`, and non-contiguous / overlapping dynamic-input storage guards in `ParameterizedGraph`.
  - Added `SLEEK_PTX_CUBIN_CACHE` and `SLEEK_PTX_OFFLINE=1` for offline precompiled cubin reuse on bare cloud GPU containers without `ptxas`.

### Changed

- **Closed Local Blackwell (`sm_120a`) Performance Gaps:**
  - Upgraded `cta_rows` single-pass emitter (`rmean` + 1-D `col_in`), lifting Snowflake FastKernels geomean on RTX 5070 Ti from `1.23x / 1.00x` to `1.62x` vs eager / `1.32x` vs `torch.compile` (`9/9 PASS`).
  - Added 24 vectorized 4-BF16 pure-PTX `[Add+]RMSNorm`, `cross_entropy`, and GQA fold backward kernels (`_fast_norms.py`, wired into both pure-Sleek `sleek.autograd` and `sleek.torch`) plus wave-pipelined `sm12x_attn_bwd v3`, accelerating RTX 5070 Ti fwd+bwd head-to-head vs PyTorch 2.13: `Add+RMSNorm` `2.12x` faster (`1.57x` faster than PyTorch), `Cross-Entropy` `10.35x` faster (`5.13x` faster than PyTorch), `Causal GQA` det `1.67x` faster, and `Triangle Attention` det `1.38x` faster.
- **Codebase Modularisation, Unified Layer-2 PTX Runtime, & API Consistency (Clean Break):**
  - Decomposed Rust `crates/sleek-native` monoliths (`driver.rs` -> `driver/` 10 modules, `graph_ops.rs` -> `graph_ops/` 7 modules + `vmm.rs`), removed 7 dead optional FFI symbols, replaced raw magic integers with named `CU_*` constants, and aligned `crates/sleek-host-verify` metadata with the workspace version.
  - Extracted shared Layer-2 `sleek._ptx_runtime` (`NativeKernel`, thread-safe `compile_ptx_to_cubin`, unified `resolve_target` / `resolve_stream`, shared PTX emitter primitives; lazily exported `NativeKernel` & `compile_ptx_to_cubin` at top-level `sleek`), split `sleek.torch` into a 7-module package (migrating `triangle_multiplicative_update` & `attention_pair_bias` to `@torch.library.custom_op` for `torch.compile(fullgraph=True)` parity and wiring `PagedKVCache` / `page_table` / `kv_lens` into `sleek.torch.attention`), split `sleek.equivariance` (zero `sleek.autograd` imports), extracted `_cuda_locality.py` & shared `ChromeTraceBuilder` (`_cuda_trace.py`), and modularised `sleek_ptx` (`_parse.py`, `_cfg.py`, rule modules).
  - Canonicalised `cross_entropy` across both `sleek.autograd` and `sleek.torch` (removing `cross_entropy_from_logits` and misleading `autograd.grad` alias), removed deprecated shims (`sleek.dsl._tools`, `sleek.compat`, `sleek.remote.{b200_runner,fa4_harness,modal_harness}`), pruned redundant `sleek.algorithms` legacy aliases/constants, moved internal remote dev harnesses under `sleek.remote._dev/`, aligned `pyproject.toml [tool.maturin] exclude`, and consolidated chronological test files into feature-oriented test modules with complete `@pytest.mark.{gpu,compile}` coverage.

### Fixed

- Fixed 4 native Rust bugs: intermediate VRAM / `LIVE_BYTES` leak on OOM in `NativePatchExecutor::execute` (RAII `TempDeviceAllocs`), 10 PyO3 `.unwrap()` panics in `NativePatchExecutor::new` (`dict_req`), partial-init pinned buffer/event leaks in `files.rs` (RAII `StagingBuffers`), and `< 16 B` tensor copy crash in `crates/sleek-host-verify/src/cuda.rs`.
- Fixed silent `sm_120a` fallback in `_resolve_target` (`cuda.compute_capability()` -> `cuda.get_device_capability()`), 10 broken `Stream.from_external` call sites silently dropping CUDA streams (including removing an illicit `import torch` in `_compile.py`), `int` stream crash in `paged_kv`, permanent 2-tuple cache miss in `sleek.models.attention`, stale `AdamW.state_dict()` step count after `CUDAGraph.replay()`, `AdamW.precompile_kernels(stochastic_rounding=...)`, NumPy BF16-SR `AdamW.step()`, unbounded `_STP_REGISTRY` / `_ATTN_REGISTRY` caches in `sleek.torch`, `scripts/build_wheel.py` dead code, and `scripts/test_wheel_outside.py` `ologan_sleek-*.whl` glob.
- Fixed `_lower_mse_loss` GPU backward lowering in `sleek.autograd._gpu_lower`.
- Fixed inline-brace `.entry foo(...) {` function header parsing in `sleek_ptx.fence_lint.functions()`.

## [0.1.2] - 2026-12-21

### Added

- **Parameterized Dynamic-Shape CUDA Graphs & CUDA 13.5 Native Graph Engine (`sleek.graph`, `sleek.cuda`, `crates/sleek-native`):**
  - Added symbolic host-side tracing (`SymInt`, `SymPtr`, `SymTensor`, `SymFloat`, `strict_trace=True` `UnsafeConcretizationError` detection, and `LocalDispatchScope` / `local_dispatch` per-node `CUfunction` switching) feeding a two-phase Rust bytecode evaluator (`NativePatchExecutor`) in `sleek._native`.
  - Added `ParameterizedGraph` with static interval-coloured `memory_mode="liveness_arena"` (512-byte aligned single-arena intermediates, `-60.8%` to `-68.8%` peak VRAM savings, zero intermediate Python `Tensor` objects) and `memory_mode="caching_allocator"`, progressive runtime graph chunking (`chunking="auto"`, `4 -> 8 -> 16`), post-launch `Tensor` wrapping, `StaticAddress` `address_pinned=True` / `t.pin_address()` invariants for RDMA/NVSHMEM/NCCL buffers, and Tier 1–3 multi-backend integration (`NativeKernel`, Sleek `@kernel` + `ctx.call_attention(...)` with official `cuTensorMapReplaceAddress` 128-byte TMA descriptor patching, and opt-in Tier-3 `opaque_call` ABI-padding-aware `dual_capture_diff` byte-diffing).
  - Added CUDA 13.5 native graph APIs with graceful optional `dlsym` fallback on older drivers: `sleek.cuda.driver_version()`, `sleek.cuda.graph_capabilities()`, `sleek.cuda.memcpy_batch(...)` (`CU_GRAPH_NODE_TYPE_MEMCPY_BATCH = 14`, with automatic non-NULL stream-0 ordering), `GraphBuilder` / `BuiltGraph` (`MEMCPY_BATCH`, `CONDITIONAL` `IF`/`WHILE`/`SWITCH`, `add_child_graph_node`, Programmatic Dependent Launch `pdl_deps` / `CUDAGraph.edges()` / `CUDAGraph.upgrade_pdl_edges()`, and `device_updatable` nodes), zero-`nvcc` pure-PTX 8.4 `WhileGraphRunner` / `DecodeWhileRunner` (`build_while_graph`, `build_decode_while_graph`), and capture-safe deferred teardown (`memory::run_or_defer`) preventing `CUDA_ERROR_STREAM_CAPTURE_INVALIDATED` during Python GC.
  - Added `docs/guides/parameterized-graphs.md` and verified portable `sm_100f` binaries across RTX 5070 Ti (`sm_120a`), B200 (`sm_100f`), and B300 (`sm_103f`).
- **Unified Blackwell Attention (`sleek.attention`) with Full Local (`sm_120a`) & Datacenter (`sm_100f`/`sm_103f`) Backward:**
  - Promoted one cohesive attention surface across `sleek.attention(...)`, `sleek.torch.attention(...)`, and `sleek.autograd.attention(...)` (with shared compile/BlockMask caches, `variant=...` support, and algebraic `score_mod` simplification + joint forward/backward CSE).
  - Implemented native `sm_120a`/`sm_121a` warp-MMA deterministic 3-kernel attention backward (`D=64/128`), closing the workstation-vs-datacenter backward gap.
  - Added zero-copy 5-D broadcast `score_bias` with fused FP32 L2-atomic `dBias` backward (`score_bias_grad=True`) and zero-copy `key_mask` (`uint8`/`bool`) across `sm_120a`, `sm_100f`, and `sm_103f` (powering zero-copy AlphaFold / Boltz Triangle Attention without expanding `[B, H, T, T]` bias tensors).
- **Transparent Static Autograd Fusion, Cached Forward Stats, GPU `custom_vjp`, & `post_step_fn` (`sleek.autograd`):**
  - Added a `< 2 ms` static graph optimization pass (`optimize=True` by default, opt-out `optimize=False`, proofs in `sleek.explain(step)` / `step.optimizations`) that automatically fuses `rms_norm(x + r, w) -> add_rms_norm`, `silu(g) * u -> swiglu`, scale chains, and dead pure ops without crossing checkpoint boundaries.
  - Added fused `ag.add_rms_norm`, cached forward `rstd` in `rms_norm` / `layer_norm` and `lse` in `cross_entropy`, dead saved-tensor pruning, and GPU-backed `ag.custom_vjp(..., fwd_gpu=..., bwd_gpu=...)`.
  - Added `ag.Trainer(..., post_step_fn=...)` folding custom post-optimizer ops (e.g., `nGPT` hyperspherical retractions) into the same single training `CUDAGraph`, automatic CUDA 13.5 `MEMCPY_BATCH` batch loading (`>= 2` contiguous CUDA batch tensors), and Showcase 08 `--mode transformer` (full Transformer block with `ag.attention` fwd+bwd).
- **Differentiable Zero-Copy PyTorch Bridge (`sleek.torch`):**
  - Added drop-in `sleek.torch.{attention, rms_norm, add_rms_norm, swiglu, cross_entropy_from_logits}` and differentiable `sleek.torch.wrap_kernel(..., outputs=..., backward=...)` registered via `torch.library.custom_op` + `register_fake` + `register_autograd` for `torch.compile(fullgraph=True)` + `loss.backward()` + `CUDAGraph` compatibility while keeping core `sleek` 100% torch-free.
- **Autotuner v2, Polymorphic `sleek.explain(...)`, `sleek.cuda.time_graph(...)`, & Expanded `sleek.models`:**
  - Added nearest-shape `TuneCache` lookup (`sleek.compile(..., use_tuned=True)`), successive-halving multi-shape autotuner (`sleek.autotune`), and 1-line CUDA-graphed CUDA-event timing (`sleek.cuda.time_graph(fn, flush_l2_mb=...)` returning `TimingReport` with `.explain()` / `.to_dict()`).
  - Upgraded top-level `sleek.explain(...)` to dispatch polymorphically across `Program`, `AttentionVariant`, `CompiledAttention`, `CompiledKernel`, `ExternalKernel`, `BlockMask`, `AutogradStep`, `Trainer`, `CUDAGraph`, `ParameterizedGraph`, `Plan`, `TimingReport`, and autotune reports.
  - Expanded zero-PyTorch Hugging Face `sleek.models.CausalLM` (`Qwen2`, `Qwen3`, `SmolLM3`, `Mistral`, `Llama4` incl. `MobileLLM-R1-140M`), adding single-launch zero-overshoot GPU `WHILE` EOS decode (`use_while_graph=True`), verified-safe PDL edge upgrades, and opt-in graphed prefill.
  - Added thread-safe AOT `.so` caching (`sleek.remote.aot_cache`), `ExternalKernel` FP4/N-D launches, remote `score_bias` forwarding, and reproducible `scripts/run_release_benchmarks.py`.

### Changed

- **Unified `sleek.attention` API (clean break):** Replaced `sleek.flex_attention` / `sleek.torch.flex_attention` / `sleek.autograd.flex_attention` and the redundant `attn_bias` alias with canonical `sleek.attention` / `sleek.torch.attention` / `sleek.autograd.attention` and `score_bias`.
- **Modal default base image:** Aligned `sleek.remote.modal_backend` default container image to `nvidia/cuda:13.5.1-base-ubuntu24.04`.

### Fixed

- **CUDA 13.5 (`ptxas 13.5.79`) SM10x attention backward register rebalance:** Rebalanced `attn_bwd_reg_budget()` CTAPOOL warpgroup register splits so all `sm_100f` and `sm_103f` attention backward variants (`plain`, `softcap`, `alibi`, `block_mask+doc_id`, `score_bias+dBias+key_mask+softcap`, 1-CTA & 2-CTA) compile with `0 B` local stack spills and `fence_lint=pass` under CUDA 13.5.
- Fixed `sleek init attention` duplicate program export, `sleek explain` on `ExternalKernel` / `AttentionVariant`, `_attn_bwd_fake` frozen `score_bias` shape handling, TorchDynamo `_tensor_ndim` `callable()` trap under `torch.compile(fullgraph=True)`, `ag.attention(..., mask_mod=...)` pre-capture `BlockMask` materialisation (`0` graph allocs), `BlockMask.adapt()` doc-causal/window preservation, unclosed file handle in `models/config.py`, and falsy `tuned_pins={}` overwrite in `CompiledKernel.__init__`.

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
