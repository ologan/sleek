# Changelog

All notable changes to Sleek will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.3.3] - 2026-12-31

### Added

- **Calibrated GQA Paged-KV Split-KV & Multi-Layer Offload (`sleek.paged_kv`, `sleek.models.serve`):**
  - Calibrated `resolve_paged_kv_splits(..., Hkv=...)` on SM120 silicon (`target_ctas=16*eff_sms`, `eff_max_tok=512`, `min_len=2*block_size`) for dynamic Split-KV paged GQA decode while preserving legacy `Hkv=None` behavior.
  - Added multi-layer host-RAM offload helpers `offload_layer_blocks` and `reload_layer_blocks` in `sleek.paged_kv` (avoiding duplicate `begin_offload` errors when sharing a `BlockAllocator` across layers) and serving state snapshots `SamplingSlotSnapshot` / `SlotStateProtocol` in `sleek.models.serve`.
  - Added refcounted prefix-cache block pinning on `BlockAllocator` (`pin_blocks`, `unpin_blocks`, `pin_prefix`, `unpin_all`, `is_pinned`, `pin_count`, `pinned_blocks`, plus `stats()` keys `"pinned_blocks"` and `"pinned_evictable_blocks"`), tracking zero-ref pinned blocks in `_pinned_evictable` outside `_evictable` so `num_free_blocks` excludes pinned capacity, `allocate()` stays O(1), `reclaimable_blocks()` skips pinned blocks, `cow_block()` copies instead of mutating in place, and offload / invalidation paths preserve zero-leak invariants.
- **Quantized Decode Heuristics, `MultiLinearGroup` & Deterministic Split-K (`sleek.quant`):**
  - Added `MultiLinearGroup`, `MULTI_LINEAR_GEMV_MAX_M`, `choose_multi_linear_rows_per_cta`, `choose_multi_linear_split_k`, and `choose_quant_gemm_tile_n` covering `BN=32` decode tiles, large-`N` direct MXFP8 `BN=32` selection, W4A16/W8A16 decode heuristics, and deterministic Split-K dispatch, finalizing `launch_quant_gemm` `tile_n`/`tile_m` after `split_k` resolution for eager/capture parity.
- **Native CUDA 13.5 PDL on Split-K BF16/FP16 GEMMs & Reducers (`sleek.splitk`, `sleek.models`):**
  - Added uniform PDL (`griddepcontrol.wait` / `launch_dependents` and `use_pdl`) to non-TMA BF16/FP16 dense GEMMs and split-k reducers (explicitly refusing `pdl=True` on `tma_reduce_f32`), threaded through `list_splitk_aot_specs`, `precompile_splitk_kernels`, `splitk_{bf16,f16,fp8_blockwise}_gemm`, and `scripts/warm_aot_cache.py`.
- **Fail-Closed Capture PDL Audit & Blackwell Target/L2 Helpers (`sleek._capture`, `sleek.target`, `sleek.ptx`, `sleek.cuda`):**
  - Added `eval_pdl_lint_dict`, `pdl_verdict_for_cobject`, `begin_capture_audit`, `end_capture_audit`, and `record_kernel_launch` in `sleek._capture`, wired across all 16 custom CuTe AOT launchers (`paged_kv`, `ssm`, `models`, `mla`, `tma_reduce`, `_attn_fp8`, `block_mask_gpu`, `autograd`) so `CUDAGraph.pdl_audit()` enforces fail-closed PDL safety across full LLM graphs.
  - Added `supports_l2_256b_hint` (`sleek.target`, re-exported from `sleek.ptx`) and `reset_persisting_l2_cache_size` (`sleek.cuda`).
- **Static Linter Rules `SLK-PY-018`, `SLK-PY-019` & `SLK-PY-024` (`sleek.lint`):**
  - Added `SLK-PY-018` (warning: persisting L2 cache carve-out set without cleanup), `SLK-PY-019` (warning: `offload_blocks(..., allocator=...)` inside a loop), and `SLK-PY-024` (advice: mutable `n_splits` omitted from CUDA graph cache key), plus updated `SLK-PY-005` and `SLK-PY-015` guidance. Unifies `sleek lint` at **71** rules (`27` `sleek-ptx` + repository/Python/DSL/AOT rules).

### Fixed

- **Eager/Capture Dispatch & Serving Hygiene (`sleek.quant`, `sleek.models.serve`, `sleek.graph`, `sleek.paged_kv`):**
  - Aligned eager and graph-capture dispatch keys across `quant`, `paged_kv`, and `models.serve`, hardened `sleek.cuda` persisting-L2 cleanup, and updated bundled `.agents/skills/` adversarial review catalogs and rule counts (`71` `sleek lint` / `27` `sleek-ptx`).
  - Documented and tested the 2B/4B-aligned slice contract for `GpuSamplingState.resample_cohort_token0`, confirming unaligned `slot_offset % 4 != 0` cohorts (e.g., `slot_offset=1, b_nonempty=2`) run safely with zero hidden 16-byte alignment requirement inside the built-in scalar `sleek_serving_gpu_sample_step_top_kp` kernel.

## [0.3.2] - 2026-12-30

### Added

- **Quantized Paged KV Cache, Split-KV Decode & Host-RAM Offload (`sleek.paged_kv`, `crates/sleek-native`):**
  - Extended `PagedKVCache` and `plan_kv_layer_vram` for FP8 E4M3, INT8, and asymmetric KV storage (with scale bytes), Split-KV paged decode (`resolve_paged_kv_splits`, `paged_kv_decode_scratch_shapes`), fused `write_and_decode_paged_kv`, dequant-gathering `gather_paged_kv`, and `BlockAllocator` `namespace` isolation for copy-on-write prefix sharing.
  - Added portable pinned host-RAM tiering (`HostBlockPool`, `OffloadHandle`, `offload_blocks`, `reload_blocks`) with async DMA and on-the-fly INT8/FP8 pack/unpack CuTe AOT kernels (`list_paged_kv_extended_aot_specs`, `precompile_paged_kv_extended_kernels`, `list_paged_kv_offload_aot_specs`, `precompile_paged_kv_offload_kernels`), plus `stream_capture_id` (`cuStreamGetCaptureInfo_v2`) in `crates/sleek-native` and `_CAPTURE_GEN` tracking in `sleek.cuda`.
  - Re-exported `gather_paged_kv`, `paged_kv_decode`, `paged_kv_decode_scratch_shapes`, `paged_kv_prefill`, `resolve_paged_kv_splits`, `rope_and_write_paged_kv`, and `write_and_decode_paged_kv` through `sleek.ops`.
- **Varlen & Slot-Indexed SSM / Linear-Attention Primitives & INT8 State Compression (`sleek.ssm`):**
  - Added document-boundary (`doc_id` / `doc_slot_ids` / `doc_state`) and slot-indexed (`state_slot_ids` / `has_slot_ids`) updates plus configurable `state_dtype` and `keep_start_gate` across `causal_conv1d`, `gated_deltanet_*`, `gated_deltaproduct_*`, and `mamba2_ssd_*` paths.
  - Added zero-PyTorch symmetric INT8 recurrent state compression (`pack_state_int8`, `unpack_state_int8`, `state_compress_aot_spec`) with indirect `slot_ids` indexing and `v`/`k`/`head` scale axes.
- **Graph-Capturable GPU Sampling State & Heterogeneous Multi-Linear GEMM (`sleek.models.serve`, `sleek.quant`):**
  - Added `GpuSamplingState`, `GpuSamplingConfig`, `compute_inv_temperature_f32`, `derive_request_seed`, `lowbias32_u32`, `sample_top_k_p_step_cpu`, and `validate_sampling_params` backed by Layer-2 CuTe AOT `sleek_serving_gpu_sample_step_top_kp` (slot-independent counter RNG, 2-level BF16 radix histogram, zero global scratch, offline-safe `ensure_compiled`) and registered `models_serve` (`list_serving_aot_specs`, `precompile_serving_kernels`) in `sleek.aot`.
  - Added `multi_linear_gemm`, `multi_linear_gemm_scratch_shape`, `list_multi_linear_gemm_aot_specs`, and `rows_per_cta=64` dispatch in `build_multi_linear_desc` for heterogeneous mixed-format (BF16 + MXFP8 + NVFP4) Tensor-Core multi-projection GEMMs.
- **Per-Row NVFP4 Quantization, Per-Row Split-K Reduce & Sparse Column Residual Protection (`sleek.quant`, `sleek.splitk`, `sleek.aot`):**
  - Added single-pass `0 B`-spill per-row 1×16 NVFP4 activation quantization (`scale_granularity="per_row"` in `quantize_blockscaled`, returning per-row scales in `BlockScaledTensor.tensor_scale` with `inv_tensor_scale=None`; CuTe factory/spec `make_nvfp4_quant_row_1x16_per_row` and `nvfp4_quant_row_per_row_spec` in `sleek.quant._blockscaled`, with `list_nvfp4_quant_{,per_row_}aot_specs` lazily re-exported in `sleek.quant` via PEP 562) with 64-bit scale-factor addressing and padding-CTA zeroing.
  - Added per-row `s_a` support (`per_row_sa=True` in `splitk_reduce_scaled_spec` / `get_splitk_reduce_scaled_kernel` / `launch_splitk_reduce_scaled`, auto-dispatched in `sleek.splitk.splitk_reduce_scaled` when `s_a.numel() > 1`) and C-ABI parameter-type verification across vec4 and scalar-tail paths.
  - Added massive-activation column protection (`ColumnQuantAudit`, `audit_quant_columns`, `compute_smooth_scales`, `SparseColumnResidual`, `extract_sparse_col_residual`, `add_sparse_col_residual` with `epilogue="none"|"relu2"`, strided output slices, and hardware PDL launch wiring, `list_sparse_col_residual_aot_specs`, `precompile_sparse_col_residual_kernels`) and registered `"quant_sparse_col"` in `sleek.aot._registry`.
- **`@kernel` DSL Row Broadcasting (`sleek.dsl`):**
  - Added `[M, 1]` row-input broadcasting support across `map`, `rows`, `cta_rows`, `cta_reduce`, and `dual_quantize` emitters (`mathform.py`, `plan/families.py`).
- **Offline `ExternalKernel` AOT Persistence & Static PTX Rule `SLK-BAR-002` (`sleek._aot`, `sleek.kernel`, `sleek-ptx`):**
  - Added `ExternalKernel` offline AOT cache persistence with pruned AST callable dependency signatures (`_external_aot_cache_key`, `_external_spec_hash`, `_external_callable_source_sig`) and eager `.load()` on `DSLKernelHandle` / `CompiledKernel` (refused during CUDA Graph capture with `CaptureError`).
  - Added the 27th `sleek-ptx` static rule `SLK-BAR-002` (error: loop back-edge shared-memory WAR race without unconditional `bar.sync 0`, with shifted ping-pong mask handling and 1,338-line test suite; `27/27` rules covered, `55` unique clean PTX bodies, `F1 = 1.0`). Unifies `sleek lint` at 68 rules (`27` `sleek-ptx` + repository/DSL/AOT rules).

### Fixed

- **Wheel-Safe CPU Worker Budget (`sleek._cpu_budget`):**
  - Moved `worker_limit()` and `MAX_WORKERS_OUTSIDE_CPU_HOLD` to Layer-0 `sleek._cpu_budget` (honoring `SLEEK_CPU_LIMIT`), re-exporting them through `sleek._kernel_store` and using `worker_limit()` directly in `sleek.hosted` so release wheels never fail importing dev-only helpers.
- **Inspect `--allow-spill` Forwarding (`sleek._cli.local`):**
  - Forwarded `allow_spill=bool(args.allow_spill)` into artifact compilation during `sleek inspect`.
- **Skills & Public Adversarial Catalogs (`.agents/skills/`):**
  - Updated bundled `.agents/skills/` rule counts (`27` `sleek-ptx` / `68` `sleek lint` rules) and public adversarial review catalogs (`catalog-aot-packaging.md`, `catalog-graphs-streams.md`, `catalog-kernels-ptx.md`, including CuTe `.launch(...)` `use_pdl=use_pdl` / `get_cached_aot_launcher(..., pdl=use_pdl)` wiring).

## [0.3.1] - 2026-12-29

### Added

- **Zero-PyTorch Native Text Embeddings & Reranking (`sleek.models`):**
  - Added `TextEmbeddingModel`, `EmbeddingWorkspace`, `CrossEncoderReranker`, and `BidirectionalEncoder` (`bert`, `roberta`, `xlm-roberta` with HF `pad_token_id + 1` position offsets and `max_sequence_length`), Matryoshka `dim` truncation prior to FP32 L2 normalization, zero KV cache, zero full `lm_head`, and 6 `models_embedding` CuTe AOT kernels (`0 B` spills).
- **OpenAI-Compatible Embeddings Endpoint (`sleek.models.serve`):**
  - Added `POST /v1/embeddings` on `SleekServingServer` supporting string, list, and token-ID `input`, `dimensions`, `encoding_format: "float" | "base64"`, `max_embedding_batch`, a dedicated GPU scheduler thread, and both embeddings-only and co-served modes.
- **Stateful `causal_conv1d`, Batched GQA Prefill & `GDPWorkspace` (`sleek.ssm`, `sleek.models`):**
  - Added zero-copy `causal_conv1d(..., conv_state_in=...)` and race-free `T < K - 1` `causal_conv1d_extract_state` (150 AOT variants, `0 B` spills).
  - Added batched 4D `pos_dev` `sleek.models.attention.prefill` (`sleek_attn_gqa_prefill_v2`, `0 B` spills) and `GDPWorkspace.slice_for`.
- **Tokenizer Compatibility & Optional Extra (`sleek.models.serve.tokenizer`, `ologan-sleek[tokenizer]`):**
  - Added dual `tokenizers 0.x` & `1.0+` (`CompiledTokenizer`) support, `SimpleJsonTokenizer` support for `WordPiece`, `SentencePiece`, `TemplateProcessing`, and `RobertaProcessing`, and the optional `ologan-sleek[tokenizer]` extra (`tokenizers>=0.20,<2`, also included in `ologan-sleek[all]`).

### Fixed

- **Dynamic `sleek.lint` Version Tracking (`sleek.lint`):**
  - Updated `sleek.lint` to report `tool_version` dynamically from `sleek.__version__` / `report["version"]`, removing hardcoded `"0.3.0"` defaults.
- **C-ABI Guards in `causal_conv1d` Launchers (`sleek.ssm._conv1d`):**
  - Added explicit `expected_param_types` C-ABI guards across all 11 CuTe AOT launchers in `sleek.ssm._conv1d`.
- **SM10x PDL Drain Ordering (`sleek.dsl`):**
  - Added `cp.async.bulk.wait_group(0, read=False)` drain before `griddepcontrol.launch_dependents` in `sm10x` dense and grouped GEMM emitters (`SLK-PDL-003` clean on `sm_100f`).
- **Skills & Public Adversarial Catalogs (`.agents/skills/`):**
  - Updated bundled `.agents/skills/` and public adversarial catalogs covering `cuEventQuery` in global capture and odd-offset `u8[1:].view(...)` pointer alignment.

## [0.3.0] - 2026-12-28

### Added

- **Unified Zero-PyTorch Static Linter (`sleek lint`, `sleek.lint`, `sleek-ptx`):**
  - Added `sleek_ptx.{check_artifact,extract_ptx,is_binary_object,fingerprint_text,min_target_for_ptx,classify_ptx_target}` (pure stdlib, eliminating 3× duplicated binary/PTX checking across `sleek-ptx` CLI, MCP, and `sleek verify-port`) and generalized `sleek_ptx.to_sarif()` for non-PTX rule descriptors.
  - Added Layer-2 `python/sleek/lint/` and `sleek lint` CLI (plus deprecated `sleek audit` alias, `.pre-commit-hooks.yaml`, `.github/actions/sleek-lint/action.yml`, and thinned `lint_gpu_hygiene.py` shim): unites all 26 `sleek-ptx` rules with `SLK-PTX-001..004` (DSL-first raw-PTX/fragment checks), `SLK-PY-001..034` (`SLK-PY-020` private-import error by default in `user`), `SLK-AOT-001..003`, config-driven `SLK-INT-001..010` (`[tool.sleek.lint]` in `pyproject.toml`, ignoring `[tool.ruff]` suppressions), inline `# sleek: ignore[RULE] -- reason`, safe `--fix` autofixes, `text`/`concise`/`json`/`sarif`/`github` reporters, stat-indexed disk cache (`137.8 ms` warm across 478 files vs `6,482 ms` prior AST script — `47×` faster), and opt-in L2 `@kernel(..., lint=...)` / `SLEEK_LINT=1` hook.
- **Compile-Time Velocity, Unified CAS & Compile Daemon (`sleek._aot`, `sleek._cas`, `sleek._compile_daemon`, `sleek cache`):**
  - Memoized toolchain/`ptxas --version` signatures (`15.2×` median warm cache-hit speedup: `18.5 ms -> 1.22 ms`), made `nvdisasm -c` SASS disassembly opt-in (`with_sass=True` / `SLEEK_AOT_SASS=1`) while keeping strict non-`bool` `int` `stack_bytes == 0` checks, added normalized symbol-level AST dep hashing (`aot-factory-v2`), replaced unindexed `mtime_ns` offline lookup with atomic pinned `offline_index.json` (`SLEEK_AOT_OFFLINE=1` fails loud on stale/missing keys), and added `SLEEK_AOT_RECORD` JSONL recording.
  - Added 2-level pure-stdlib CAS (`python/sleek/_cas/`: L1 logical -> L2 `(ptx_norm_sha, ptxas_flags, max_regs, fmad, target, ptxas_ver, ...)` with early cutoff, GC, closure export/import, and pluggable local/Modal/HTTP/S3 tiers), Unix-socket compile daemon `sleekd` (`python/sleek/_compile_daemon/`, honoring `_cpu_budget` and refusing compile when offline), `sleek cache {status,gc,push,pull,export,import}`, usage-driven `warm_aot_cache.py --from-record` (+ `autograd` suite), and portable `sm_100f` target routing (preserving `sm_103f -> sm_103a` for block-scaled ops).
- **Blackwell Hardware Expansion (`sleek.dsl`, `sleek.splitk`, `crates/sleek-native`):**
  - MoE / Grouped GEMM: opt-in `grouped_gemm.online_tma_desc` (`SLK-FENCE-006` PASS fenced / FAIL unfenced), `grouped_gemm.tile_schedule='clc'` (Peled-POR `truncated=False`, `0 B` spills), zero-pad `threads=192`/`256`, and fixed `test_dsl_2cta_dgrad_por.py` unfenced-control fence check.
  - Dense GEMM & Stream-K: `tcgen05.fallback_cluster_shape_mn`, `tma_cache_policy` (`evict_first`/`evict_last`), `tma_prefetch`, and `sleek.splitk.streamk_{bf16,f16}_gemm` (`0 B` spills across `sm_120a`/`sm_100f`/`sm_103f`, refuses `deterministic=True`).
  - Added `CU_CLUSTER_SCHEDULING_POLICY_RUBIN_DSMEM_LOCALITY = 3` in `crates/sleek-native/src/driver/ffi.rs` and forward alias `tcgen05.attn_softmax_v2` -> canonical `tcgen05.attn_ptx_softmax` (`0` lock/baseline churn).
- **Researcher Ergonomics, Remote Jobs & Forensics (`sleek.{kernel,ops,memory,aot,remote,bench,check,probe,bisect}`):**
  - Added L1 `sleek.memory` (`Workspace` protocol, `preset`, `plan`, `MemoryPlan` text/SVG, `sleek mem show`), L2 `sleek.aot` facade (`register`, `warm`, `record`, `status`, `prune`, `sleek aot`), C1–C5 `sleek.remote` (`preflight --replay`, `flock`'d Ledger v2 with mandatory `max_usd`, air-gapped `run` across Modal/Vast.ai/Verda adapters, async-signal-safe `Checkpointer`, cross-target `verify`), and CPU-only `sleek forecast --to B200`.
  - Added L5 `sleek.bench` (interleaved A/B + 95% CI + roofline + SVG), torch-free `sleek.check` (ULP/bitwise/rel-L2 + edge probes; PyTorch adapter in `sleek.torch._check`), graph-capturable `sleek.probe` (CuTe AOT `0 B` spills, 256-thread butterfly `amax`, 16-bin log2 histogram), bit-exact `sleek.bisect` (prefix-SHA-256 binary search for first divergent DAG node), `sleek.graph.{capture,while_,if_}`, and fail-closed `ParameterizedGraph(..., upgrade_pdl="auto")`.
  - Added root `AGENTS.md` engineering contract and `tests/test_domain_agnostic.py`.

### Changed

- **Cleaner Public API & Module Layout (`v0.3.0` breaking cleanup):**
  - Slimmed top-level `sleek.__all__` (`90 -> 57`: core primitives, 23 subpackages/surfaces, 5 errors, 19 dtypes — stdlib-only lazy import preserved). Moved 27 model-family/primitive ops under L3 `sleek.ops.*` alongside CuTe DSL AOT `sleek.ops.{cast,copy_strided,gather_rows}`.
  - Split `sleek.ptx.py` into L2 `sleek.target` + `sleek.ptx/` package (including typed `Sig`/`In`/`Out`/`typed_ptx` helper over `NativeKernel`), introduced unified L5 `sleek.kernel/` facade (fixing `_compile.py` error swallow & `Program.target` mutation), merged `models/{server,_server,serving,_serving}` -> `models/serve/`, retired `sleek/kernels.py` & `sleek/kernel_handle.py`, and kept `StepGraph`/`SlabPlan`/`TensorSpec` solely in `sleek.graph`.
  - Grouped `sleek.autograd.Trainer` kwargs (`batch=`, `optimizer=`, `schedule=`, `runtime=`, `device=mem.preset(...)`, implementing `Workspace`).
  - Renamed domain-specific internal modules (`dion_bank`/`muon_arena`/`anvil_bank`/`warpspeed`/`coda_reparam`/`_hf2026_ops`) to domain-agnostic names (`376/376` catalog hashes unchanged) and cleaned stale `"pure-PTX"` labels & `*_ptx` CuTe-output module names (WP1–WP3; `sm_120a` AdamW parity `0.9969×`/`0.9988×`).
  - Updated `docs/{DESIGN-PRINCIPLES,ARCHITECTURE,GUARANTEES,guidelines}.md`, `docs/dsl/*.md`, and added `docs/v030_migration_ledger.json`.
- **CUTLASS / CuTe DSL `4.9.1` Toolchain Upgrade (`nvidia-cutlass-dsl[cu13]==4.9.1`):**
  - Upgraded the pinned `nvidia-cutlass-dsl[cu13]` dependency from `4.9.0` to `4.9.1` across `pyproject.toml`, `uv.lock`, `python/sleek/dsl/_core/target_caps.py`, `scripts/test-wheels.sh`, docs, and bundled skills.
  - Verified `0` capability diffs across `sm_100a`/`sm_103a`/`sm_100f`/`sm_103f`, `1,154/1,154` Layer-2 AOT specs warmed with `0 B` spills, `108/108` shifted `sm_120a` C5 baselines re-verified on live RTX 5070 Ti (`108/108` bit-exact probe digests vs. `4.9.0`, prior `4.9.0` records preserved under `alternates`, `375/375` `sm_120a` baselines green), and `176 B -> 0 B` stack elimination on `sm_100f` `coda_swiglu_fwd` (`704 B -> 432 B` on `sm_120a` `coda_down_partial_rms_mx8`) plus SM107 15-bit SMEM v2 descriptor masks (`16328 -> 32712`) and redundant `.param` pruning.

### Removed

- Deleted dead hand-PTX fragment emitters from `sleek.quant._common` (`emit_ptx_*`, `emit_ue8m0_to_f32`, `emit_*_decode_pair`, `emit_smem_bf16_row_dot`) and their `sleek.quant` re-exports (WP2).

### Fixed

- Fixed `SLEEK_AOT_OFFLINE=1` silent stale-`mtime_ns` kernel hit hazard (`_aot.py`), `tests/models/test_fused_adapter_gpu.py` target count (`72 -> 90`), and `tests/dsl/test_dsl_2cta_dgrad_por.py` unfenced 2-CTA control check.

## [0.2.3] - 2026-12-27

### Added

- **B300 Native Ultra FP4 (`SM103MmaMXF4NVF4Op`, `K = 96`, `NVFP4_SM103`) & First-Class `sm_100a`/`sm_103a` Targets (`sleek.dsl`, `sleek.quant`, `sleek.ptx`, `sleek.models`):**
  - Added native Blackwell Ultra (`sm_103a`) `block_scale::block16` `K = 96` (`4×` scale factor IDs, `sm103_8x4x4` layout, `tcgen05.sf_stages` circular pipeline) across `sleek.dsl` (`NVFP4_SM103` preset, `plan/sm10x_gemm.py`, `ws/tcgen05_gemm.py`, `emit/sm10x/gemm.py`, epilogue quantiser), verified with `0 B` spills, `0` `LDL`/`STL`, and `UTCMMA`/`UTCCP` SASS audits on 1-CTA (`128×128`, `128×256`) and 2-CTA (`256×128`, `256×256`) tiles.
  - Promoted `sm_100a` and `sm_103a` to first-class arch-specific targets across `sleek.ptx`, `sleek.hosted`, `sleek.models`, and AOT target lists while preserving `sm_100f`/`sm_103f` portable fallback chains and zero capture-time driver queries (`_hosted_live_device_arch`).
- **High-SM-Count Blackwell Inference Fast Paths (`sleek.ssm`, `sleek.quant`):**
  - Added `bv_tile = 16` forward state recurrence (`make_delta_state_recurrence_kernel`, `_select_state_rec_bv_tile`) in `sleek.ssm` (`GDN`/`GDP` and autograd lowering), doubling CTA count (`96 -> 192` at `Hv = 48, Dv = 64`) to saturate high-SM Blackwell GPUs (`148–170+` SMs) with `+11%–+14.5%` kernel speedup, `0 B` spills across all 6 Blackwell targets, and 0-bit exact parity vs. `bv_tile = 32`.
  - Added `L1::no_allocate` streaming weight loads (`ld.global.nc.L1::no_allocate[.L2::256B].v4.b32`) across `MXFP8`, `NVFP4`, and fused `multi_linear` GEMVs in `sleek.quant._cute_gemv`, delivering `+5.3%–+9.2%` latency reduction (`89%–96%` DRAM SOL) while keeping activations L1-cached (`0 B` spills, 0-bit exact parity).
  - Added single-launch NVFP4 `amax` fast path (`sleek_nvfp4_amax_part_s1_*`, `nvfp4_amax_use_single_cta`, `1.26×–1.89×` faster on decode/small-M activations) with versioned AOT export names preventing stale offline cache collisions and zero-alloc `CUDAGraph` compatibility.
- **7-Skill Blackwell Agent Skills Toolkit (`sleek skills`, `.agents/skills/`):**
  - Published the full 7-skill Blackwell Agent Skills toolkit (including `sleek-quickstart` onboarding) bundled into `ologan-sleek` wheels (`sleek skills list` / `sleek skills install`) and `npx skills add ologan/sleek`.

### Changed

- **Packaging & Wheel CI Hardening:**
  - Bounded `apache-tvm-ffi>=0.1.16,<0.2` in `pyproject.toml` (avoiding yanked `0.1.14.post1`) and added a `uv pip install --dry-run` pre-release resolver gate plus cross-arch `--python-platform` support in `scripts/test-wheels.sh`.
  - Guarded all CuTe-dependent CPU unit tests with `pytest.importorskip("cutlass")` across 33 test modules so driver-less / no-`cutlass` wheel CI runs cleanly (`542+` passed, `0` failed).

### Fixed

- Fixed SM103 `tcgen05` planner/ws/emitter cluster validation (rejecting illegal 1-CTA `(2, 1)` multicast clusters and `split_ab=True` on SM103 `K = 96` with `E-PIN`/`E-SHAPE` while preserving 2-CTA `(2, 1)` `mcast_sfb`) and achieved exact 1:1 SMEM budget parity across `plan`, `ws`, and `emit` (including `compact_pair_stores`, `tma_epi_names`, `sQColTmp + sColVec` joint `ctas_per_sm` cap, and `tcgen05_ctas_per_sm_limit` feasibility fields).
- Fixed capture-time driver-query safety in `sleek.models._dsl_ops._hosted_target_chain(None)` and `sleek.models.attention.hosted_lowp_attention_kernel` (`0` CUDA driver calls when `_capture.depth > 0`).
- Fixed `tests/autograd/test_r117_hf2026_ops_cpu.py::test_lower_hf2026_dispatch_and_norms_cpu` tuple-index check after `dt_dw` addition in `rms_norm_gated_bwd`.

## [0.2.2] - 2026-12-27

### Added

- **Unified CuTe DSL 4.9.0 Kernel Architecture & Layer-2 AOT Compiler (`sleek._aot`, all 47 kernel modules):**
  - Unified **47 hand-written Pure-PTX kernel emitter files (`193` `.visible .entry` kernels, `~86.2k` LOC)** across `autograd/`, `algorithms/`, `models/`, `paged_kv/`, `quant/`, `ssm/`, `mla/`, `blockwise_fp8/`, `splitk/`, `tma_reduce/`, and `dsl/_device/` onto unpatched NVIDIA CuTe DSL (`nvidia-cutlass-dsl[cu13]==4.9.0` + `apache-tvm-ffi==0.1.14.post1`, now core dependencies of `ologan-sleek`; empty `compile`/`dsl` extras preserved for backwards compatibility).
  - Added Layer-2 AOT compiler and runtime (`sleek._aot`: content-SHA256 stat-memoized AST-transitive dependency hashing, zero-alloc TLS C-ABI `CuteAotLauncher` with unified S1–S5 stream dispatch, target-aware spill-free `max_regs` fallback, `SLEEK_AOT_OFFLINE=1` air-gapped execution, and parallel `precompile_cute_factories` / `scripts/warm_aot_cache.py` warming `1,132/1,132` specs with `0 B` spills).
  - Enforced a permanent AST guard (`tests/test_package_layers.py::test_no_raw_ptx_entries_outside_allowlist`) permitting raw `.visible .entry` PTX in **exactly 3 hardware/driver files** absent from CuTe 4.9.0 / NVVM (`graph/_cond_ptx.py`, `dist/_ptx.py`, `remote/_cuda_driver.py`).
  - Verified **`1.0461×` geomean speedup (`-4.40%` average latency)** across 140 cold-L2 Blackwell micro-benchmarks vs. pre-refactor Pure-PTX (`fp8_attn_sm12x` `1.89×`, `top_k_p` `3.82×`, `gated_ema_scan_fwd` `2.93×`, `gdn_fwd`/`gdp_fwd` `1.23×–1.25×`, `paged_kv_decode` `1.18×`, `nvfp4`/`mxfp8` GEMM `+6.4%–+6.6%`).
- **CuTe-4.9-Aligned Declarative `BlockScaled` Architecture (`sleek.dsl.BlockScaled`, `sleek.quant._blockscaled`):**
  - Added layered hybrid `BlockScaled` descriptor, `QuantPolicy`, and layout algebra (`cutlass_128x4`, `sm103_8x4x4`, `flat_2d`) across Layer-0 `sleek.dsl._core.blockscaled`, graph/oracle IR, and Layer-2/3 CuTe AOT kernels (`BlockScaledTensor`, `quantize_blockscaled`, `NVFP4_RNE` + `norm_const`, `MXFP8`, `MXFP4`, `FP8_BLOCK128`), unifying `sleek.quant`, `sleek.blockwise_fp8`, `sleek.splitk`, and `sleek.autograd` NVFP4/FP8 quantization with `0 B` spills across Blackwell targets.
- **Blackwell Launch-Bounds, Split-K Linear Dispatch, & Toolchain-Aware C5 Baselines (`sleek.dsl`, `sleek.models`, `sleek.quant`, `baselines/`):**
  - Exposed `compile.min_blocks_per_mp` (`.minnctapersm`) launch-bounds metadata in `@kernel` / `sleek.dsl` plan schemas and code emission (`0/376` catalog lock churn).
  - Upgraded `sleek.models.layers.linear_bf16` to auto-dispatch `M >= 8, N >= 512, K >= 64` to Blackwell Split-K Tensor-Core `sleek.splitk.splitk_bf16_gemm(mode="deterministic")` (with optional `workspace` for zero-alloc `CUDAGraph` capture, delivering `+79%` BF16 batched throughput at `B = 16..64` while keeping hosted `bf16_gemm` for compute-bound large-M prefill).
  - Upgraded `sleek.quant.nvfp4_modelopt_linear` with format-aware `M = 5..8` (`N >= 256, K >= 256`) Split-K Tensor-Core dispatch (`1.10×–2.06×` faster than SIMT GEMV, preserving explicit `split_k=1` for 0-bit exact SMEM GEMV parity).
  - Added `type(t) is _SleekTensor` fast paths across `sleek._tensor_checks` reducing per-op Python dispatch overhead on native Sleek tensors.
  - Upgraded C5 verification baselines (`baselines/sm_120a/`, `scripts/check_baselines.py`) with fail-closed `ptxas`-toolchain-aware matching and refreshed all 15 `tile_schedule="clc"` `sm_120a` baselines against real RTX 5070 Ti GPU float64 oracles on CUDA 13.5 (`375/375` `sm_120a` C5 baselines green, `0` drifted).

### Changed

- **Core Dependencies & Packaging:** Promoted `nvidia-cutlass-dsl[cu13]==4.9.0` and `apache-tvm-ffi==0.1.14.post1` into core `[project].dependencies` in `pyproject.toml`; updated `README.md`, `docs/ARCHITECTURE.md`, `docs/api-v1.md`, `docs/GUARANTEES.md`, `docs/dsl/FIELD_CLASSES.md`, and bundled `.agents/skills/sleek-kernels/SKILL.md`.
- **Modularity & Clean-Room Hygiene:** Modularised `sleek.mla`, `sleek.blockwise_fp8`, `sleek.splitk`, and `sleek.tma_reduce` into focused packages (`__init__.py` + `_cute.py`), retired legacy `*_ptx` internal modules and exports, and kept core Sleek strictly general-purpose primitives.

## [0.2.1] - 2026-12-23

### Added

- **Pure-PTX Blackwell Gated EMA Scan & Deterministic Ragged Segment Ops (`sleek.algorithms`, `sleek.torch`):**
  - Added segmented causal 1st-order gated EMA scan (`gated_ema_scan`, `gated_ema_scan_bwd`, `gated_ema_step`, `EMABwdWorkspace`, float64 oracles, and offline PTX 8.8/9.5 emitters) handling `doc_id` resets and `doc_id < 0` masked tails with zero `log(1 - p)` singularity, `0` global atomics, `0 B` spills, and clean `fence_lint` across `sm_120a`, `sm_100f`, `sm_103f`, and compile-only `sm_107f`.
  - Added deterministic atomic-free ragged segment and chunk primitives (`prefix_chunk_indices`, `ChunkIndices`, `segment_broadcast`, `segment_reduce_add`, `gather_rows_batched`, `scatter_rows_batched`) for `CUDAGraph`-capturable hierarchical / variable-chunk sequence workloads (`0` `atom.*` instructions, bit-exact across Blackwell cards).
  - Registered differentiable Layer-6 `sleek.torch.gated_ema_scan` (`register_autograd` + `gated_ema_scan_bwd` + `gated_ema_step` + `EMABwdWorkspace`), verified with `torch.library.opcheck`, `torch.compile(fullgraph=True)`, and `torch.cuda.CUDAGraph`.
- **Pure-PTX Blackwell Causal Depthwise 1-D Convolution (`sleek.ssm`, `sleek.torch`):**
  - Added `causal_conv1d`, `causal_conv1d_bwd`, `causal_conv1d_step`, `Conv1dBwdWorkspace`, float64 oracles, and offline PTX emitters (`K in {2, 3, 4}`, optional fused SiLU, optional `doc_id` resets, `BF16`/`FP16`/`FP32`), verified with `0 B` spills across all 4 targets and `< 1e-13` float64 prefill-vs-step parity.
  - Registered differentiable Layer-6 `sleek.torch.causal_conv1d` (`register_autograd` + `causal_conv1d_bwd` + `causal_conv1d_step` + `Conv1dBwdWorkspace`), verified under `opcheck`, `torch.compile(fullgraph=True)`, and `CUDAGraph`.
- **Zero-Host-Sync GPU Dynamic CSR `BlockMask` Builder (`sleek.dsl.block_mask`, `sleek._compile`, `sleek.ptx`):**
  - Added a 4-kernel pure-PTX GPU dynamic CSR `BlockMask` pipeline (`allocate_document_block_mask_gpu`, `build_document_block_mask_gpu`, `doc_id < 0` padding masking, and zero-sync `CUDAGraph`-safe tile adaptation `_adapt_block_mask`) cleanly split across `_oracle/block_mask_gpu.py` and `_device/block_mask_gpu.py`, plus `sleek.ptx.alloc_empty` while preserving `sleek.dsl`'s pure-stdlib import invariant.
- **Flat Depth-1 CUDA 13.5 Conditional `IF` & Mixed `IF+WHILE` Graph Runners (`sleek.graph`):**
  - Added pure-PTX `0 B`-spill conditional graph runners (`IfGraphRunner`, `StageSpec`, `StagedIfPlan`, `StagedIfGraphRunner`, `StagedConditionalPlan`, `StagedConditionalGraphRunner`, `build_if_graph`, `plan_staged_if_graph`, `build_staged_if_graph`, `plan_staged_conditional_graph`, `build_staged_conditional_graph`) enforcing CUDA 13.5's `max_conditional_depth <= 1` rule for flat sibling `IF` and mixed `child` + `IF` + conditional `WHILE` single-graph execution (`14/14` 3-way bit-exact `RTX 5070 Ti == B200 == B300` async decode).
- **Static-Slab Autograd Eval, Aux Telemetry, WSD Schedules & Per-Parameter Optimizer Scales (`sleek.autograd`):**
  - Added forward-only `CUDAGraph` evaluation (`Trainer.eval_step`, `StepGraph.run(..., forward_only=True)`, `StepGraphRunner.run_forward_eager`), protected auxiliary telemetry outputs (`return loss, aux` / `aux_names` / `Trainer.last_aux`, guarded from DCE/fusion via `protected_outputs`), and Warmup-Stable-Decay LR schedule (`ag.wsd_lr`, `lr_schedule="wsd"` supporting `1-sqrt`, `linear`, and `cosine`).
  - Added per-parameter `param_lr_scales` and `param_wd_scales` across `StaticArenaOptimizer`, `ag.AdamW`, `adamw_bf16_sr` (with Blackwell hardware `cvt.rs.bf16x2.f32` verified bit-identical to software SR on B200/B300), and `ag.Trainer`.
  - Added autograd graph ops `ag.gated_ema_scan`, `ag.causal_conv1d`, `ag.gather_rows`, `ag.segment_broadcast`, `ag.pad_channels`, `ag.slice_channels`, `ag.l2_normalize`, `ag.causal_shift`, `ag.sum_last`, `ag.mean_last`, and `doc_mask=True` / `doc_id` dynamic `BlockMask` lowering in `ag.attention`.
  - **Live 3-GPU Verification (`SLEEK_PTX_OFFLINE=1`, `SLEEK_DSL_BLOCK=torch`):** `21/21` hierarchical/looped primitive digests (`results/modal/r103_{b200,b300}_hierarchical_looped.json`) and `14/14` staged conditional decode digests verified 3-way bit-exact across RTX 5070 Ti (`sm_120a`), B200 (`sm_100f`), and B300 (`sm_100f` on `sm_103`).

### Changed

- **Bundled Agent Skills & Docs Refresh:** Updated bundled `.agents/skills/{sleek-kernels,sleek-autograd-runtime}/SKILL.md` (and `references/attention-and-targets.md`), `README.md`, `docs/ARCHITECTURE.md`, and `docs/api-v1.md` to cover 26-rule `sleek-ptx` + MCP, `sleek.ssm` (`mamba2_ssd` + `causal_conv1d`), `sleek.splitk`, `sleek.algorithms` (`gated_ema_scan` + ragged segment ops), GPU CSR `BlockMask`, flat `IF`/`IF+WHILE` graphs, `sleek synthesize`, `sleek serve`, and `ag.Trainer` `eval_step`/`aux`/`wsd_lr`/`param_lr_scales`.

### Fixed

- Fixed an `IndentationError` in `ex.colsum` code generation (`python/sleek/dsl/_core/emit/families/rows.py`) for non-32-aligned widths when `reds` is empty.
- Fixed narrow-width 16-byte vectorisation alignment in `adamw_bf16_sr` (`_needs_narrow` checks multiples of `8` for BF16/FP16 and `4` for FP32, supporting narrow `[D, 4]` `conv1d` weights).
- Fixed Mamba-2 SSD `SLEEK_PTX_OFFLINE=1` backward lowering (`python/sleek/autograd/_gpu_lower.py`) to precompile the `has_z=False` Stage-B0 `y_pre` recompute cubin when `z` is present and forward-intermediate cubins in `bwd_only` mode.

## [0.2.0] - 2026-12-22

### Added

- **Continuous-Batching Paged-KV Serving Core, W4A16 Weight-Only Decode, & Dual-Die Isolation (`sleek.paged_kv`, `sleek.quant`, `sleek.models`, Showcase 11):**
  - Extended `PagedKVCache` with `locality_domain=...`, reference-counted SHA-256 copy-on-write prefix caching (`BlockAllocator`, `-69.0%` KV blocks on 8× shared 128-tok prompts), single-launch fused `rope_and_write_paged_kv`, and chunked `paged_kv_prefill` (all pure-PTX 8.8, `0 B` spills across `sm_120a`/`sm_100f`/`sm_103f`).
  - Added generic pure-PTX 8.8 zero-spill group-wise W4A16 weight-only quantisation and decode linear (`pack_w4_groupwise`, `dequantize_w4_groupwise`, `w4a16_linear` for `nvfp4`/`nf4`, `3.76×` weight VRAM collapse, `2.61×–2.98×` B=1 & `2.48×–6.59×` B=4 speedup on DRAM-bound RTX 5070 Ti).
  - Added `sleek.models.serving` (`GpuSampler` pure-PTX greedy + 2-level radix top-k/top-p sampler with zero `[B, V]` CPU transfers, `PagedWorkspace`, `ContinuousBatchEngine` with single-`CUDAGraph` batched decode & `0` loop allocations, and dual-die `GreenContext` prefill/decode isolation delivering **`5.08×` median / `4.92×` p95** on B200 and **`5.11×` median / `4.82×` p95** on B300) plus torch-free `showcases/11-paged-serving-blackwell/`.
- **`sleek-ptx` CI/SARIF Adoption Gate & `sleek verify-port` (`packages/sleek-ptx`, `sleek._cli.verify_port`):**
  - Added 15-rule structured catalog (`SLK-FENCE-001..004`, `SLK-COUNT-001..002`, `SLK-TCGEN05-001..006`, `SLK-PDL-001..002`, `SLK-SPILL-001`) with `error`/`advice` severities (`severity_mode="ci"` + `--strict`), OASIS SARIF 2.1.0 output (`--sarif`), `sleek-ptx rules`, and unified `sleek-ptx check` CI gate (lint + PDL + SASS stack budget + fingerprint baseline drift) while keeping `sleek-ptx` 100% Python stdlib-only.
  - Added `sleek verify-port` for NaN-safe byte-exact SHA-256 and adversarial-probe equivalence auditing of external kernels (verified bit-exact `sm_100f` cross-card parity `B200 == B300`).
- **DeepSeek-Class Blackwell Primitives (`sleek.mla`, `sleek.blockwise_fp8`, `sleek.tma_reduce`):**
  - Added pure-PTX 8.8 zero-spill Multi-Head Latent Attention (MLA) absorbed paged decode (`MLACache`, `mla_paged_decode`, `D_latent in {128, 256, 512}`, `D_rope in {32, 64}`): DeepSeek-V3/R1 `B=1, H=128, L=2048` in `147.5 µs` RTX 5070 Ti / `180.3 µs` B200 / `172.0 µs` B300; `B=8, H=32, L=4096` reaching **`3,222.8 GB/s`** eff. on B200 and **`3,332.3 GB/s`** eff. on B300.
  - Added pure-PTX 8.8 zero-spill DeepSeek-style FP8 blockwise GEMM (`1×128` × `128×128` FP32 block scales: `quantize_fp8_1x128`, `quantize_fp8_128x128`, `fp8_blockwise_gemm`, `fp8_blockwise_grouped_gemm`): `179.0 TFLOPS` dense / `127.1 TFLOPS` MoE on RTX 5070 Ti, `271.1 TFLOPS` dense / `204.5 TFLOPS` MoE on B200, and `281.9 TFLOPS` dense / `215.1 TFLOPS` MoE on B300 (`fence_lint=PASS`, `0 B` spills).
  - Added 1-D bulk and 2-D `CUtensorMap` hardware TMA reduce-store (`tma_reduce_add_rows`, `encode_tma_2d_f32`, `emit_ptx_tma_reduce_{1d,2d}_f32`; `1.07×–1.21×` across Split-K/dBias vs scalar atomics on RTX 5070 Ti, `fence_lint=PASS` / unfenced control `FAIL`, `0 B` spills across all targets).
- **Tier-1 Proof-Carrying E-Graph & Empirical Next-Gen `sm_107`/`sm_110` Targets (`sleek.dsl._core.egraph`, `score_mod`, `autograd._opt`, `sleek.dsl.arch`):**
  - Added zero-dependency deterministic equality saturation (`EGraph`, `RewriteRule` tagged `exact` vs `fast_contract`, DAG-aware Blackwell cost extraction, `RewriteProof` traces in `< 0.7 ms` per saturation / `< 2 ms` joint forward+backward pair) powering `supercompile_score_expr`, `supercompile_score_pair` (`-25%` to `-37.5%` inner-loop cost), and `egraph_optimize_step_ops` (`-37.5%` to `-66.7%` `StepGraph` cost, respecting checkpoint/region boundaries).
  - Empirically probed `ptxas 13.5.79` (PTX 9.5) across all 38 instruction forms for compile-only Vera Rubin (`sm_107f`/`sm_107a`, `tmem_cols=576`, `trace.mark`) and Thor (`sm_110f`/`sm_110a`, `Sm110Arch`) in `sleek.dsl.arch` (`NEXTGEN_TARGETS`, `capability_matrix(include_nextgen=True)`).
- **Multi-GPU Blackwell Foundations (`sleek.dist`, `crates/sleek-native`):**
  - Added dynamic `dlsym` CUDA VMM Multicast (`cuMulticast*`, `MulticastGroup`), per-device streams/peer access, and zero-static-dependency `dlopen("libnccl.so.2")` collectives (`NcclComm` — `ldd _native.abi3.so` retains zero `libnccl`/`libcuda` linkage and `GLIBC <= 2.34`).
  - Added `sleek.dist` (`topology_info`, `ProcessGroup`, `MulticastArena`) and pure-PTX 8.8 NVSwitch `multimem` kernels (`multimem_all_reduce_ptx` `18 regs`, 1-shot fused `multimem_all_reduce_rms_norm_ptx` `31 regs`, `0 B` spills on `sm_100f`/`sm_103f`), verified live on **`2× B200` NVLink 5**: `16 KB` `multimem` AllReduce **`18.31 µs`** (`1.08×` faster than NCCL 2.32.7 `19.84 µs`), `64 KB` **`19.24 µs`** (`1.00×` parity), 1-shot fused `AllReduce + Residual + RMSNorm (16×4096)` **`29.67 µs`**, FP32 `err = 0.0`, and all 4 dynamic NCCL collectives verified exact.
- **Multi-GPU Product Synthesis: `TP=2` Serving & Static-Slab DDP `ag.Trainer` (`sleek.dist`, `sleek.models`, `sleek.autograd`, Showcase 12):**
  - Extended `crates/sleek-native` and `sleek.dist` with `SLEEK_CUDA_DEVICE` primary ordinal binding (`cuda.py`, `DLMeta`, `NcclComm`), POSIX-FD `SCM_RIGHTS` (`MSG_CMSG_CLOEXEC`) cross-process `MulticastRank` / `init_multicast_rank_ipc` with `0 B`-spill device-side `graph_barrier=True` per-CTA epoch barriers, `CUDAGraph.reset()`/`close()`, and automatic captured-graph tracking & teardown inside `ProcessGroup.close()` and `MulticastRank.close()` (eliminating NCCL `>= 2.26` `ncclCommDestroy` self-deadlock and VMM use-after-unmap).
  - Added zero-PyTorch Tensor-Parallel serving (`TransformerConfig.sharded_for_tp`, `Weights.from_safetensors(..., tp_rank, tp_world_size)`, `Weights.shard_from`, `sleek.models.tp` `TPGroup` / `SimulatedTPTeam`) wired into `ContinuousBatchEngine` (`from_weights`, `close()`, `capture_error_mode="thread_local"`, 1-shot fused NVLink `multimem_all_reduce_rms_norm` or dynamic `dlopen(libnccl)` fallback inside a single per-rank `CUDAGraph`). Verified live on **`2× B200` NVLink 5**: `100%` (64/64) token parity vs `TP=1` for both `multimem` (`435.72 µs/step`, `32` fused calls, `0` allocs) and `nccl` (`419.66 µs/step`, `0` allocs), plus cross-process POSIX-FD `MulticastRank` 50× `CUDAGraph` replay at **`30.04 µs/replay`** (`peer_bit_exact=True`).
  - Added zero-PyTorch Static-Slab DDP `ag.Trainer` (`sleek.autograd._ddp.StaticDDPBucket`, pure-PTX `0 B`-spill pack/unpack+scale, `broadcast_init=True`, dedicated persistent non-blocking `_ddp_stream`, `ddp_vmm_aligned_bytes`, `plan_memory(..., world_size=...)`). Verified live on **`2× B200` NVLink 5** (10 steps, `mb=64/rank`, global `128`): **`0.1522 ms/step`** across both `nccl` (`38` graph nodes) and `multimem` (`36` graph nodes), bit-exact `rank0 == rank1`, `max_param_diff=9.77e-4` vs `1× B200` reference, `328,192 B` static bucket, `0` loop allocs.
  - Added torch-free `showcases/12-multi-gpu-blackwell/` (`--mode local` & `--mode multi-gpu`).
- **Frontier Blackwell Kernel Ceiling (`tcgen05` DeepSeek FP8 Blockwise GEMM, FP8 `E4M3` FA4 Forward, & Deterministic `D=256` Attention Backward):**
  - **Native 2-CTA `tcgen05` DeepSeek `1×128 × 128×128` FP8 Blockwise GEMM (`dense` + `grouped` MoE):** Added reusable `cluster=(cx, cy, cz)` launch support in `crates/sleek-native` (`cuLaunchKernelEx` + monotonic dynamic-SMEM high-water cache + fixed `CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED=14`) and `NativeKernel.launch`, cached 2-D/3-D `uint8` `SWIZZLE_128B` `CUtensorMap` encoders (`encode_tma_{2d,3d}_u8`), uncapped Peled-POR `Tcgen05Spec` (`ws/tcgen05_blockwise_fp8.py`, `1,826` states, `truncated=False`), and clean-room pure-PTX 8.8 2-CTA `tcgen05.mma.cta_group::2.kind::f8f6f4` emitter (`emit/sm10x/blockwise_fp8.py`, `0 B` spills, `fence_lint=PASS` / unfenced control `FAIL`, `UTCQMMA.2CTA` with `0` `LDL`/`STL` in SASS). Auto-dispatched in `sleek.blockwise_fp8` on `sm_100*`/`sm_103*`: **`1,351.3 TF/s` (`4.89×` vs warp-MMA) on B200** and **`1,444.8 TF/s` (`5.02×`) on B300** at `4096³` (peaking at **`1,406.6 TF/s` B200 / `1,483.7 TF/s` B300** at `8192×4096×4096`), and **`1,295.1 TF/s` (`4.88×`) B200 / `1,357.1 TF/s` (`4.92×`) B300** on ragged MoE (`E=8`), with `max_abs=2e-6` FP32, mutated-offset `CUDAGraph` replay, and bit-exact `B200 == B300` (`sm_100f`).
  - **Verified FP8 (`E4M3`) `tcgen05` & `sm_120a` FlashAttention-4 Forward (`SoftmaxOrder(p_round="e4m3")`, Causal Scale-Leak Guard):** Extended `SoftmaxOrder` with `p_round="e4m3"` (exponent-exact `2^8` bias with automatic cancellation in `O / d_fin` and `-8*ln(2)` LSE correction), enforced plan-time causal V-scale leak refusal (`EmitError("E-ATTN-CAUSAL-SCALE-LEAK")`, exempting `per_block` only under `bf16_diagonal_band=True` or explicit `OPT_CONTRACT("attn_fp8_shared_v_scale")`), added pure-NumPy float64 bound-mode oracle (`fp8_attention_oracle_f64`), uncapped Peled-POR `ws/tcgen05_attn_fp8.py`, and pure-PTX `0 B`-spill emitters for `sm_100f`/`sm_103f` (`emit/sm10x/attn/fp8.py`) and `sm_120a` (`emit/sm12x/attn_fp8.py`) wired into `sleek.attention(...)`. Verified live on RTX 5070 Ti, B200 (`356.0` causal / `486.8 TF/s` bidir), and B300 (`371.7` causal / `511.4 TF/s` bidir), proving `0.117` unprotected leak collapses to **exact `0`-bit causal isolation** under `bf16_diagonal_band=True`, and bit-exact `B200 == B300`.
  - **Deterministic `D=256` Attention Backward (`sm_120a` + `sm_100f`/`sm_103f`):** Closed `docs/dsl/LIMITS.md` §1.1 `attention/` to 100% across both `sm_120a` (`BM=32, BN=32, D=256`, `70 KiB` SMEM, `0 B` spills, full `AttentionVariant` parity) and `sm_100f`/`sm_103f` (`emit/sm10x/attn_bwd/d256.py` + `companions.py`: 1-CTA `128×64×256`, `512/512` TMEM, `219 KiB` SMEM, `(32, 224, 224, 32)` CTAPOOL, uncapped Peled-POR `5,919` states `truncated=False`, `0 B` spills, `fence_lint=PASS` / control `FAIL`, arbitrary `T >= 1` via 4-D TMA OOB clipping). Verified live across 5/5 variants on RTX 5070 Ti, B200 (**`285.7 TF/s` det** vs `285.4` nondet), and B300 (**`302.2 TF/s` det** vs `302.4` nondet), with 0-bit determinism and bit-exact `B200 == B300`.
- **Tier-2 Supercompilation: Peled-POR Offline Schedule Synthesizer, `[synthesised]` Plan Provenance, & Vera Rubin (`sm_107f`) Schedules (`sleek.dsl.synthesize`, `sleek synthesize`, `ws/synthesize.py`, `plan/synthesized_table.py`):**
  - Added 4-stage offline schedule synthesizer (`sleek.dsl.synthesize` + stdlib-only `ws/synthesize.py` + `python -m sleek synthesize`): (1) hardware resource-conservation pruning (`CTAPOOL` register splits, TMEM, SMEM), (2) uncapped Peled-POR (`truncated=False`), (3) CPU `ptxas` `0 B` spill gate + `sleek-ptx` `fence_lint=PASS` + `ptx_norm` deduplication (plus isolated-subprocess CuTeDSL compilation for `synthesize_program_schedules`), and (4) optional silicon timing callback & auditable `SynthesisReport`.
  - Added first-class `"synthesised"` `Field.provenance` (preserving `Field.evidence_ref`, enforcing `E-PROV` structural checks & cross-card `"inherited"` demotion without touching existing `LOCK_SCHEMA=15` locks) and immutable `SYNTHESIZED_SCHEDULES` registry (`plan/synthesized_table.py`).
  - Added compile-only **Vera Rubin (`sm_107f`/`sm_107a`)** schedule & PTX 9.5 support (`tmem_alloc_chunks`, `tmem_needs_exclusive`, single `.exclusive` `tcgen05.alloc`/`.dealloc` for `544`/`576`-col TMEM verified with `ptxas 13.5.79` + `nvdisasm`, 15-bit `0x7FFF` SMEM descriptors covering `334,848 B` SMEM, non-power-of-2 `kv_stages=2..8` & `ab_stages=2..8`, all `0 B` spills & `fence_lint=PASS` / control `FAIL`; clearly labelled `unmeasured_compile_only`).
  - **Live B200 & B300 Silicon Synthesis Wins (`results/modal/r96_{b200,b300}_synthesize.json`, 100% 0-bit exact `B200 == B300`):**
    - **`fp8_attn_tcgen05` `D=128` (`kv_stages: 4 -> 2` promoted as default):** dropping SMEM `148.7 -> 83.1 KiB` unlocked **2 concurrent CTAs/SM**, accelerating B200 causal **`355.8 -> 556.2 TF/s` (`1.56×`)** / bidir **`489.1 -> 798.4 TF/s` (`1.63×`)** and B300 causal **`372.1 -> 584.3 TF/s` (`1.57×`)** / bidir **`513.1 -> 839.0 TF/s` (`1.64×`)**, 0-bit exact across `kv_stages in {2, 3, 4, 5, 6}`.
    - **`blockwise_fp8` 2-CTA Dense & MoE:** Stage-3 spill pruner automatically rejected all 7 spilling `acc_stages=1` MoE schedules (`STACK=12 B`) on CPU; `ab_stages=4, acc_stages=2` reached **`1,417.9 TF/s` B200 / `1,457.9 TF/s` B300** (`4096³`), **`1,491.2 TF/s` B300** (`8192×4096²`), and **`1,339.2 TF/s` B200 / `1,387.5 TF/s` B300** MoE (`E=8`, `+8.1%–+9.0%` over `ab_stages=3`) while saving `49 KiB` SMEM vs `ab_stages=6`.
- **Zero-PyTorch OpenAI SSE Server (`sleek serve`), `sleek.torch` Blackwell Custom-Op Drop-Ins, & `sleek-ptx` CI Action / Corpus Audit:**
  - **Zero-Dependency OpenAI-Compatible Serving (`sleek.models.server`, `sleek serve`):** Added pure-stdlib `ThreadingHTTPServer` (`SleekServingServer`, `ServerConfig`, pure-stdlib `SimpleJsonTokenizer` fallback, UTF-8 & non-leaking stop-sequence SSE streaming, single GPU scheduler thread over `ContinuousBatchEngine`, `GET /health`, `GET /v1/models`, `GET /metrics` Prometheus + `?format=json`, `POST /v1/completions`, `POST /v1/chat/completions`, constant-time Bearer `--api-key`, RFC chunked decoding, bounded socket timeouts, `--weights-dtype bf16|nvfp4|nf4`, `--dual-die`). Verified live on RTX 5070 Ti with `HuggingFaceTB/SmolLM2-135M` (`bf16` & `nvfp4` `3.765×` compression, `0.204 s` warm CUDA start, `decode_graph_replays=15`, zero PyTorch / zero FastAPI).
  - **`sleek.torch` Blackwell `@torch.library.custom_op` Drop-Ins (`sleek.torch._primitives`, `_attention`):** Wrapped `mla_paged_decode` (+ `MLACache`), `quantize_fp8_1x128`, `quantize_fp8_128x128`, `fp8_blockwise_gemm`, `fp8_blockwise_grouped_gemm`, `pack_w4_groupwise`, `w4a16_linear`, `tma_reduce_add_rows` (`mutates_args=("dst",)`), and FP8 (`E4M3`) `sleek.torch.attention` (`E-ATTN-CAUSAL-SCALE-LEAK` + `bf16_diagonal_band=True`), all verified on RTX 5070 Ti under `torch.compile(fullgraph=True)` and `torch.cuda.CUDAGraph` while Layers 0–5 remain 100% `SLEEK_DSL_BLOCK=torch` clean.
  - **Reusable `sleek-ptx` GitHub Action & Empirical 15-Rule Corpus Audit (`.github/actions/sleek-ptx-check/action.yml`, `scripts/run_ptx_corpus_audit.py`):** Added composite GitHub Action uploading OASIS SARIF 2.1.0 to GitHub Code Scanning with hardened workflow commands & summary tables, plus reproducible zero-GPU 15-rule corpus audit (`results/benchmarks/ptx_corpus_audit.json`: **`15/15` rules covered, `43/43` unique clean PTX bodies + `2` active PDL TN controls, `TN=44, FP=0, TP=25, FN=0, F1=1.0000`**, `25.8 kernels/s`, valid SARIF 2.1.0).
- **Pure-PTX Blackwell Mamba-2 SSD Chunk-Scan & Recurrent Decode (`sleek.ssm`, `sleek.torch`):**
  - Added Layer-3 zero-PyTorch `sleek.ssm` (`mamba2_ssd_chunk_scan`, `mamba2_ssd_step`, `SSDWorkspace`, independent pure-NumPy `mamba2_ssd_reference_f64` oracle, and 6 offline PTX 8.8/9.5 emitters) closing the final remaining gap (`mamba2_ssd`) in `docs/dsl/LIMITS.md` §1.1 `attention/`.
  - All 6 pure-PTX kernels (Blackwell Tensor Core `mma.sync.aligned.m16n8k16` chunk state, causal Gram `CB`, fused intra+inter+`D`+`silu(z)` output scan, `v4.f32` software-pipelined inter-chunk state passing, warp-scan cumsum with overflow-free NaN-preserving `dt_softplus` & `dt_limit`, and single-kernel 0-SMEM in-place recurrent decode step) compile with **`0 B` spills** and clean `fence_lint` across `sm_120a`, `sm_100f`, `sm_103f`, and compile-only Vera Rubin `sm_107f`.
  - Registered Layer-6 `sleek.torch.mamba2_ssd_chunk_scan` and `sleek.torch.mamba2_ssd_step` (`mutates_args=("state",)` + explicit Autograd guard) verified under `torch.compile(fullgraph=True, dynamic=True)` and `torch.cuda.CUDAGraph`.
  - **Live 3-GPU Verification (`results/modal/r99_{b200,b300}_mamba2_ssd.json`, air-gapped `48`-cubin `sm_100f` bundle, `SLEEK_PTX_OFFLINE=1`):** **5/5 SHA-256 digests 3-way bit-exact (`RTX 5070 Ti == B200 == B300`)**, `rel_l2 = 0.0020–0.0023` vs float64 oracle, `0 B` `CUDAGraph` replay allocs; Mamba-2 2.7B prefill (`4×4096×64×64, N=128`) at **`3.719 ms` (`4.41 M tok/s`) RTX 5070 Ti -> `1.112 ms` (`14.73 M tok/s`) B200 -> `1.077 ms` (`15.21 M tok/s`) B300** (Nemotron-H 8-group `1.110 ms` / `14.76 M tok/s`, wide-head `P=128` `1.073 ms` / `15.27 M tok/s`), and single-token recurrent decode (`B=128, H=64, P=64, N=128`) at **`755 GB/s` RTX 5070 Ti -> `4,887 GB/s` B200 -> `4,980 GB/s` B300 (`6.60×`)**.
- **Blackwell Split-K GEMMs with Deterministic & Single-Kernel 2-D Hardware TMA Reduce-Store (`sleek.splitk`, `sleek.torch`, `sleek-ptx`):**
  - Added Layer-3 zero-PyTorch `sleek.splitk` (`splitk_bf16_gemm`, `splitk_fp8_blockwise_gemm`, `SplitKWorkspace`, `choose_split_k`, independent float64 oracles, and offline PTX 8.8/9.5 emitters) closing the Split-K schedule gap in `docs/dsl/LIMITS.md` §1.
  - Pure-PTX 2-stage `cp.async` XOR-swizzled Tensor-Core kernels (`tile_m in {16, 64}`, `BN=64`; BF16 `m16n8k16` & DeepSeek `1×128 × 128×128` FP8 `m16n8k32`) support `mode="deterministic"` (0-bit ascending FP32 reduction) and single-kernel `mode="tma_reduce"` (`cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group` via cached Layer-2 `encode_tma_2d_f32`, `0 B` workspace for FP32, `0 B` spills across `sm_120a`/`sm_100f`/`sm_103f`/`sm_107f`, `fence_lint=PASS` / unfenced control `SLK-FENCE-001` `FAIL`).
  - Hardened `sleek-ptx` `SLK-FENCE-001` to statically verify unpredicated shared-space `fence.proxy.async.shared::cta` between generic SMEM writes (`st.shared`/`stmatrix`/`red.shared`/`atom.shared`, excluding `st.async`) and bulk TMA stores/reductions (incl. `.sem.scope` & `.shared::cluster.shared::cta`, rejecting `.global`-only or predicated fences, `0` false positives across corpus).
  - Registered Layer-6 `sleek.torch.splitk_bf16_gemm` & `sleek.torch.splitk_fp8_blockwise_gemm` (+ `SplitKWorkspace`, `choose_split_k`) verified under `torch.compile(fullgraph=True, dynamic=True)` and `torch.cuda.CUDAGraph` (including zero-DLPack `sleek.Tensor` workspaces).
  - **Live 3-GPU Verification (`results/modal/r100_{b200,b300}_splitk.json`, air-gapped `19`-cubin `sm_100f` bundle, `SLEEK_PTX_OFFLINE=1`):** **4/4 deterministic SHA-256 digests 3-way bit-exact (`RTX 5070 Ti == B200 == B300`)**, `0.000000` FP32 TMA reduce `rel_l2` vs float64, `0 B` `CUDAGraph` replay allocs; accelerates all 10 decode shapes **`2.42×–6.46×`** on B200/B300 (BF16 `8×1024×16384`: **`5.99×`/`6.03×` B200**, **`5.81×`/`6.46×` B300**; BF16 `1/8/16×4096×16384`: **`3.20×–3.25×`** at **`3,296 GB/s`**; DeepSeek FP8 `8×1024×16384`: **`4.61×`/`5.28×` B200**, **`4.49×`/`5.14×` B300**; FP8 `1×2048×7168`: **`2.56×–3.00×`**; FP8 `8/16×4096×16384`: **`2.92×–3.07×`** at **`2,541 GB/s`**).
- **End-to-End Differentiable Mamba-2 SSD Backward (`sleek.ssm`, `sleek.torch`):**
  - Modularised `sleek.ssm` into Layer-3 package `python/sleek/ssm/{__init__,_fwd,_bwd}.py` and added pure-PTX 8.8/9.5 zero-atomic analytic backward (`mamba2_ssd_chunk_scan_bwd`, `SSDBwdWorkspace`, independent unchunked float64 oracle `mamba2_ssd_bwd_reference_f64` verified to `< 1e-8` vs central finite differences) producing all 9 exact gradients (`dx`, `ddt`, `dA`, `dB`, `dC`, `dD`, `dz`, `ddt_bias`, `dinitial_states`) with `0 B` spills & clean `fence_lint` across `sm_120a`, `sm_100f`, `sm_103f`, and compile-only Vera Rubin `sm_107f`.
  - Upgraded Layer-6 `sleek.torch.mamba2_ssd_chunk_scan` (`return_final_states={False, True}`) with real `register_autograd` backed by `@torch.library.custom_op("sleek::mamba2_ssd_chunk_scan_bwd")` (`loss.backward()`, `torch.compile(fullgraph=True, dynamic=True)` fwd+bwd, and zero-DLPack `torch.cuda.CUDAGraph` fwd+bwd capture/replay).
  - **Live 3-GPU Verification (`results/modal/r101_{b200,b300}_ssm_bwd.json`, air-gapped `33`-cubin `sm_100f` bundle, `SLEEK_PTX_OFFLINE=1`):** **27/27 backward gradient SHA-256 digests 3-way bit-exact (`RTX 5070 Ti == B200 == B300`)**, `max rel_l2 = 0.0030–0.0046` vs float64 across all 9 grads, `0 B` 14-node `CUDAGraph` replay allocs; Mamba-2 2.7B full `fwd + bwd` training (`4×4096×64×64, N=128`, 19 graph nodes) at **`16.94 ms` (`0.97 M tok/s`) RTX 5070 Ti -> `5.348 ms` (`3.06 M tok/s`) B200 -> `5.167 ms` (`3.17 M tok/s`) B300 (`3.28×`)** (Nemotron-H 8-group `5.271 ms` / `3.11 M tok/s`, long-context 8K `5.396 ms` / `3.04 M tok/s`, wide-head `P=128` `5.175 ms` / `3.17 M tok/s`).
- **`sleek-ptx` v2 (26 Rules + Stdlib MCP Server) & Remote-Modal `sleek verify-port` (`packages/sleek-ptx`, `sleek._cli.verify_port`):**
  - Expanded `sleek-ptx` from 15 to **26 structured PTX/Blackwell rules** (still 100% Python stdlib-only): added `SLK-TCGEN05-007..011` (TMEM alloc/dealloc pairing & multi-warp sync, elected-lane `elect.sync` CFG projection for empty `tcgen05.commit`, `cta_group::2` `.cluster` alignment, and TMEM column-budget bounds), `SLK-FENCE-005..006` (proxy fence before/after TMA bulk ops and missing `mbarrier.arrive.expect_tx`), `SLK-PDL-003` (`--pdl-expected`), `SLK-ISA-001..003` (deprecated `sm_100` target checks, PTX 9.5 feature-version mismatches, unguarded `cvt.rs` target traps), plus `--inductor-cache` directory scanning and `--anti-hack` reward-hacking heuristics. Corpus audit (`results/benchmarks/ptx_corpus_audit.json`): **`26/26` rules covered, `TN=54, FP=0, TP=46, FN=0, F1=1.0000`**, valid OASIS SARIF 2.1.0.
  - Added pure-stdlib JSON-RPC 2.0 MCP server (`sleek-ptx mcp`, `sleek_ptx.mcp_server`) exposing 5 verification tools (`ptx_check`, `ptx_lint`, `ptx_rules`, `ptx_fingerprint`, `ptx_pdl_lint`) for MCP clients and IDEs.
  - Extended `sleek verify-port` with cross-card `--ref-backend` / `--port-backend` (`local`, `modal:B200`, `modal:B300`), `--modal-max-usd`, `--dry-run-plan`, and declarative `--spec PATH` verification manifests.
- **L2 Persistence Context Limits, CuTe 4.9 / CUDA 13.5 Guardrails, & Pure-PTX `WHILE` Graph Runners (`crates/sleek-native`, `sleek.cuda`, `sleek.dsl`, `sleek.graph`):**
  - Bound `cuCtxSetLimit`/`cuCtxGetLimit` (`CU_LIMIT_PERSISTING_L2_CACHE_SIZE`), `CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE` / `MAX_ACCESS_POLICY_WINDOW_SIZE`, `CU_ACCESS_PROPERTY_STREAMING`, and `cuDeviceGraphMemTrim` (`sleek.cuda.device_graph_mem_trim()`), fixing silent `0 B` L2 persistence when the per-context persisting L2 cache limit had not been raised (`l2_persist_window(..., miss_prop="streaming", auto_limit=True)`).
  - Added CuTe DSL 4.9 & CUDA 13.5 compile/graph guardrails: `.entry` name sanitisation against `"cutlass"` substring traps (`#3389`), `CUTE_DSL_ARCH` validation (`#3681`), `--divmod-semantics`, `SLEEK_DISABLE_CUTE_EXT_COMPILE` (`#3966`), and conditional graph handle/scope checks.
  - Added reusable domain-agnostic pure-PTX conditional `WHILE` graph runners (`PredicateWhileRunner`, `PingPongWhileRunner` with zero-`MEMCPY` `unroll_k=2` buffer swapping, and `BudgetedWhileRunner`) in `sleek.graph`.
- **Autograd & Bounded Runtime Primitives for Looped, SSM, & Batch-Invariant Workloads (`sleek.autograd`, `sleek.algorithms`, `sleek.paged_kv`, `sleek.splitk`):**
  - Added `ag.stop_gradient`, $O(1)$ in-place running fan-out gradient accumulation (`8×–32×` slab reduction on weight-tied looped graphs), `ag.mamba2_ssd_chunk_scan`, and generic chunked `ag.linear_logprobs` (with optional `temperature` and `return_entropy`, avoiding `[M, V]` logit materialisation).
  - Added `CUDAGraph`-safe `gather_rows_bounded` / `scatter_rows_bounded` in `sleek.algorithms`, shared-layer KV mapping (`kv_layer_map`) in `PagedKVCache`, and deterministic `batch_invariant=True` mode on `sleek.splitk` (`splitk_bf16_gemm`, `splitk_fp8_blockwise_gemm`: 0-bit exact `M=1 == M=16` invariance).
- **`sleek.torch` Differentiable FP8 Blockwise Autograd, Batch-Invariance, Parameterised Graphs, & TorchInductor Pass (`sleek.torch`):**
  - Added differentiable `register_autograd` backward for `sleek.torch.fp8_blockwise_gemm` and `sleek.torch.fp8_blockwise_grouped_gemm` (including zero-padded non-128 tail handling and exact zero-gradient handling for empty MoE experts).
  - Added `sleek.torch.enable_batch_invariance()`, `sleek.torch.ParameterizedGraphModule`, and official TorchInductor `SleekInductorPass` (`post_grad_custom_post_pass`) for automatic Blackwell kernel fusion and PTX hygiene checking.

### Changed

- **Modularity, `SLK-TCGEN05-005` Severity, & Bundled-Skill Hygiene:** Split `models/serving.py`, `paged_kv.py`, `_cli/verify_port.py`, and `dist.py` into focused `< 1,000`-LOC packages (`models/_serving/`, `paged_kv/`, `_cli/verify_port/`, `dist/`) with 100% backward-compatible public imports; calibrated `SLK-TCGEN05-005` (`tcgen05.wait::ld` advice on `missing`/`order`, escalated to `error` under `--strict`) so compiled FA4 `sm_100a` PTX passes default CI checks cleanly; updated `README.md`, `docs/api-v1.md`, `docs/GUARANTEES.md`, `.agents/skills/{sleek-kernels,sleek-autograd-runtime}/SKILL.md`, `packages/sleek-ptx/README.md`, and `CITATION.cff`.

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
