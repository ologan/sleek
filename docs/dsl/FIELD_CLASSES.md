# Plan Field Effect Classes and Sweep Results

Generated from live `PlanSchema` declarations and the W1.1–W1.4 classification sweep
(machine-readable data in `tests/dsl/field_class_sweep.json`).

## Classes

Every plan field belongs to one of four classes declared in `sleek.dsl._core.plan.schema.FIELD_EFFECT_DECLS`:

- **`bits`**: governs floating-point reduction order, contraction, or arithmetic semantics (enters the numeric plan).
- **`code`**: governs schedule, layout, staging, or code generation; changing it must preserve every output bit.
- **`launch`**: governs launch configuration (`grid`, `max_active_clusters`); must preserve every output bit.
- **`diagnostic`**: changes what a kernel writes or stalls computation with no valid reference (`attn.diag_mode`, `*.withhold_tile`); never swept, never enters a numeric plan, and refused by `verify` / `update` with `E-DIAGNOSTIC`.

## Summary

- Enumerable pinnable fields swept: **132** (`bits`: 10, `code`: 121, `launch`: 1)
- Desk GPU verified fields: **86** (253 variant runs across 2 partial-tile order-sensitive shapes each)
- `code` or `launch` fields that moved an output bit on the desk GPU: **0**
- `sm_100f`-only fields marked `compiled only` (queued for B200 L1 / W1.5): **44** (63 `other_ptx` variants)
- Non-enumerable / excluded fields: **92** unbounded (incl. `colred.col_tile`, `code`, desk & B200 verified `0` bit diffs), **83** non-pinnable (incl. `attn.bwd_dq_mode`, `bits`), **9** diagnostic, **7** single-value

## Experimental Findings (W1.2–W1.4)

### Reclassified `code` -> `bits` (5 fields)

- sink.<o>.order (W1.2: read by block_order() in _oracle/interp.py)
- row.threads (W1.4: changes CTA column-stride and cross-warp FP32 reduction tree on row_cta_*)
- scan.threads (W1.4: changes tile size and Blelloch prefix tree on FP32 scan_lookback)
- rbk.threads (W1.4: changes tile size and cross-tile FP32 reduction order on rbk_f32_f32_add_cub)
- sbk.threads (W1.4: changes tile size and cross-tile FP32 scan order on sbk_f32_f32_add_exc_cub)

### Reclassified `code` -> `diagnostic`

- attn.diag_mode (Update 3.1: replaces output with scores or first-block P)
- <family>.withhold_tile (fault-injection tile stall for watchdog testing)

### Illegal Schema Domains Caught and Fixed (5 schemas)

- batched_dual_quantize threads: IntRange(32, 1024, 32) -> ChoiceSet((128,)), pinnable=False (hardcoded 4-warp sm[4, 128])
- eos_segments threads: IntRange(32, 1024, 32) -> ChoiceSet((128,)), pinnable=False (hardcoded 4-warp smem carry)
- row_warp threads: derived 32 * rows_per_cta marked pinnable=False
- grouped_gemm.threads (and derived threads): IntRange(32, 1024, 32) -> ChoiceSet((default_threads,)), pinnable=False (fixed MMA warp layout)
- sm120 atom_layout: added extra_check enforcing valid _atom_candidates tiling and perm_n <= sink.<o>.epi_tile[1]

### Notes

- compile.fmad=False acts at ptxas SASS assembly (--ptxas-options=--fmad=false) so PTX is identical (same_ptx); 8 float kernels tested on desk GPU were bit-equal because Sleek emits explicit FMA intrinsics.
- recipe.release_fence=False on batched_bf16_affine failed fence lint (refused: lint) and was never run on GPU.

## Swept Enumerable Fields

| Field | Class | Targets | Sampling | Programs | Refused | Lint | Same PTX | Other PTX | Moved | Device Status |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---|
| `atom_layout` | `code` | sm_120a | every value | 1 | 13 | 0 | 0 | 1 | 0 | desk verified |
| `attn.alibi` | `bits` | sm_100f, sm_103f, sm_120a | every value | 4 | 0 | 0 | 0 | 4 | 4 | desk & B200/B300 verified (Tier-1 geometric per-head ALiBi slopes, float64 oracle pass, 0 B stack, B200==B300 bit-exact) |
| `attn.alibi_scale` | `bits` | sm_100f, sm_103f, sm_120a | sampled | 4 | 0 | 0 | 0 | 4 | 4 | desk & B200/B300 verified (multiplier on ALiBi slopes when `attn.alibi=True`) |
| `attn.batched_4d` | `bits` | sm_100f, sm_103f, sm_120a | every value | 5 | 0 | 0 | 0 | 5 | 5 | desk & B200/B300 verified (4-D `(B, H, T, D)` zero-copy physical ABI, float64 oracle pass, 0 B stack, B200==B300 bit-exact) |
| `attn.block_mask` | `bits` | sm_100f, sm_103f, sm_120a | every value | 5 | 0 | 0 | 0 | 5 | 5 | desk & B200/B300 verified (CSR `BlockMask` O(1) sparse block-skipping fwd + deterministic `q_sem_ranks` bwd, float64 oracle pass, 0 B stack, B200==B300 bit-exact) |
| `attn.doc_mask` | `bits` | sm_100f, sm_103f, sm_120a | every value | 5 | 0 | 0 | 0 | 5 | 5 | desk & B200/B300 verified (exact unaligned `doc_id[b,q]==doc_id[b,k]` masking fwd+bwd, float64 oracle pass, 0 B stack, B200==B300 bit-exact) |
| `attn.head_bias` | `bits` | sm_100f, sm_103f, sm_120a | every value | 5 | 0 | 0 | 0 | 5 | 5 | desk & B200/B300 verified (captured 1-D per-head float32 `head_bias[H_q]` fwd+bwd, float64 oracle pass, 0 B stack, B200==B300 bit-exact) |
| `attn.key_mask` | `bits` | sm_100f, sm_103f, sm_120a | every value | 5 | 0 | 0 | 0 | 5 | 5 | desk & B200/B300 verified (zero-copy 5-D/2-D `uint8` key validity mask fwd+bwd, exact `O=0, LSE=-inf` on all-masked rows, 0 B stack) |
| `attn.mask_mod` | `bits` | sm_100f, sm_103f, sm_120a | sampled | 5 | 0 | 0 | 0 | 5 | 5 | desk & B200/B300 verified (declarative boolean `ScoreCond` partial-block masking fwd+bwd, float64 oracle pass, 0 B stack, B200==B300 bit-exact) |
| `attn.bwd_nondet_dq` | `bits` | sm_100f | every value | 2 | 0 | 0 | 0 | 1 | 0 | compiled only (B200 verified 40/40 probes + 8/8 determinism; `OPT_CONTRACT('attn_bwd_nondet_dq')` opt-in) |
| `attn.bwd_pack_factor` | `code` | sm_100f | every value | 2 | 0 | 0 | 0 | 2 | 0 | compiled only (B200 verified pf=0,1,2 vs float64 oracle + 2-run bit-exact determinism) |
| `attn.bwd_spt` | `code` | sm_100f | every value | 2 | 0 | 0 | 0 | 1 | 0 | compiled only (B200 verified vs float64 oracle + 2-run bit-exact determinism) |
| `attn.causal` | `bits` | sm_100f, sm_120a | every value | 4 | 0 | 0 | 0 | 4 | 4 | desk & B200 verified (dense `causal=False` vs float64 oracle on sm_120a & sm_100f) |
| `attn.ex2_checkerboard` | `bits` | sm_100f | every value | 1 | 0 | 0 | 0 | 1 | 0 | compiled only (B200 opt-in checkerboard SMSP FMA/MUFU exp2 verified vs float64 oracle) |
| `attn.fast_softmax` | `bits` | sm_100f | every value | 1 | 0 | 0 | 0 | 1 | 0 | compiled only (B200 opt-in `OPT_CONTRACT('attn_fast_softmax')` verified 0 bit diffs vs reverse_kv replay + float64 oracle) |
| `attn.fixed_shift` | `bits` | sm_100f | every value | 1 | 0 | 0 | 0 | 1 | 0 | compiled only (B200 opt-in `OPT_CONTRACT('attn_fixed_shift')` zero-rescale dense forward verified vs float64 oracle) |
| `attn.fixed_shift_val` | `bits` | sm_100f | sampled | 1 | 0 | 0 | 0 | 1 | 0 | compiled only (B200 opt-in `OPT_CONTRACT('attn_fixed_shift')` log-space shift parameter verified vs float64 oracle) |
| `attn.pdl` | `code` | sm_100f, sm_120a | every value | 5 | 0 | 0 | 10 | 2 | 0 | desk verified |
| `attn.score_bias` | `bits` | sm_100f, sm_103f, sm_120a | every value | 5 | 0 | 0 | 0 | 5 | 5 | desk & B200/B300 verified (zero-copy broadcast 4-D/5-D FP32/BF16 score bias + fused L2-atomic `dBias` backward, 0 B stack) |
| `attn.score_mod` | `bits` | sm_100f, sm_103f, sm_120a | sampled | 4 | 0 | 0 | 0 | 4 | 4 | desk & B200/B300 verified (pure-Python symbolic `ScoreExpr` forward + symbolic autodiff `diff_score()` SM10x backward, 0 B stack, B200==B300 bit-exact) |
| `attn.sink_logit` | `bits` | sm_100f, sm_103f, sm_120a | sampled | 4 | 0 | 0 | 0 | 4 | 4 | desk & B200/B300 verified (exact virtual attention-sink logit folded into online softmax + SM10x backward, 0 B stack, B200==B300 bit-exact) |
| `attn.softcap` | `bits` | sm_100f, sm_103f, sm_120a | sampled | 4 | 0 | 0 | 0 | 4 | 4 | desk & B200/B300 verified (`cap * tanh.approx(s / cap)` on scaled logits + SM10x backward, 0 B stack on `sm_100f`/`sm_120a`, B200==B300 bit-exact) |
| `batched_topk.threads` | `code` | sm_100f, sm_120a | every value | 1 | 0 | 0 | 8 | 0 | 0 | desk verified (0 other_ptx) |
| `colred.partial` | `code` | sm_100f, sm_120a | every value | 1 | 4 | 0 | 0 | 0 | 0 | desk verified (0 other_ptx) |
| `colred.whole` | `code` | sm_100f, sm_120a | every value | 1 | 0 | 0 | 0 | 2 | 0 | desk verified |
| `compile.fmad` | `bits` | sm_100f, sm_120a | every value | 33 | 0 | 0 | 126 | 0 | 0 | desk verified |
| `compile.max_regs` | `code` | sm_100f, sm_120a | sampled: 4 of 241 | 1 | 0 | 0 | 4 | 0 | 0 | desk verified (ptxas `--maxrregcount=N`, same PTX, bit-equal) |
| `compile.min_blocks_per_mp` | `code` | sm_100f, sm_120a | sampled: 3 of 33 | 1 | 0 | 0 | 0 | 6 | 0 | compiled only (emits PTX `.minnctapersm N` launch bound via CuTe `LaunchConfig`; code-only occupancy hint) |
| `compile.static_stride` | `code` | sm_100f, sm_120a | every value | 2 | 0 | 0 | 0 | 4 | 0 | desk verified |
| `doc_bounds.max_seq` | `code` | sm_100f, sm_120a | every value | 1 | 0 | 0 | 6 | 0 | 0 | desk verified (0 other_ptx) |
| `epilogue.0.contract` | `bits` | sm_100f, sm_120a | every value | 2 | 0 | 0 | 1 | 2 | 1 | desk verified |
| `grouped_gemm.acc_stages` | `code` | sm_100f | every value | 1 | 0 | 0 | 0 | 1 | 0 | compiled only (B200 verified 28/28 bit-equal across all 7 MoE grouped GEMMs) |
| `grouped_gemm.cta_group` | `code` | sm_100f | every value | 1 | 0 | 0 | 0 | 1 | 0 | compiled only (B200/B300 verified 24/24 bit-equal & 8/8 ragged oracles PASS) |
| `grouped_gemm.pdl` | `code` | sm_120a | every value | 1 | 0 | 0 | 0 | 1 | 0 | desk verified |
| `grouped_gemm.stages` | `code` | sm_120a | every value | 1 | 0 | 0 | 0 | 1 | 0 | desk verified |
| `grouped_gemm.swizzle` | `code` | sm_120a | every value | 1 | 0 | 0 | 0 | 3 | 0 | desk verified |
| `hist.mode` | `code` | sm_100f, sm_120a | every value | 1 | 0 | 0 | 0 | 4 | 0 | desk verified |
| `hist.threads` | `code` | sm_100f, sm_120a | every value | 1 | 0 | 0 | 0 | 10 | 0 | desk verified |
| `max_active_clusters` | `launch` | sm_100f, sm_120a | every value | 1 | 0 | 0 | 7 | 11 | 0 | desk verified |
| `model.pdl` | `code` | sm_100f, sm_120a | every value | 1 | 0 | 0 | 0 | 2 | 0 | desk verified |
| `ntr.threads` | `code` | sm_100f, sm_120a | every value | 1 | 0 | 0 | 0 | 10 | 0 | desk verified |
| `ntr.vec` | `code` | sm_100f, sm_120a | every value | 1 | 0 | 0 | 0 | 2 | 0 | desk verified |
| `ntr.watchdog` | `code` | sm_100f, sm_120a | every value | 1 | 0 | 0 | 2 | 2 | 0 | desk verified |
| `partial_tiles` | `code` | sm_100f, sm_120a | every value | 1 | 0 | 0 | 0 | 2 | 0 | desk verified (B200 4/4 + B300 verified 2/2 SM120 == B200 == B300 3-way bit-exact, `0xA5` canaries intact, `0` bit diffs) |
| `pdl` | `code` | sm_120a | every value | 1 | 0 | 0 | 0 | 1 | 0 | desk verified |
| `pdl.release` | `code` | sm_120a | every value | 1 | 0 | 0 | 0 | 2 | 0 | desk verified |
| `radix_sort.threads` | `code` | sm_100f, sm_120a | every value | 1 | 0 | 0 | 0 | 10 | 0 | desk verified |
| `rbk.threads` | `bits` | sm_100f, sm_120a | every value | 1 | 0 | 0 | 0 | 10 | 2 | desk verified |
| `rbk.vec` | `code` | sm_100f, sm_120a | every value | 1 | 0 | 0 | 0 | 2 | 0 | desk verified |
| `rbk.watchdog` | `code` | sm_100f, sm_120a | every value | 1 | 0 | 0 | 2 | 2 | 0 | desk verified |
| `recipe.mainloop` | `code` | sm_120a | every value | 1 | 0 | 0 | 0 | 1 | 0 | desk verified |
| `recipe.release_fence` | `code` | sm_100f, sm_120a | every value | 1 | 1 | 1 | 0 | 1 | 0 | desk verified |
| `reduce.butterfly` | `bits` | sm_100f, sm_120a | every value | 4 | 0 | 0 | 8 | 8 | 4 | desk verified |
| `reduce.contract` | `bits` | sm_100f, sm_120a | every value | 4 | 0 | 0 | 8 | 0 | 0 | desk verified (0 other_ptx) |
| `reduce.ctas` | `code` | sm_100f, sm_120a | every value | 0 | 0 | 0 | 0 | 0 | 0 | desk verified (0 other_ptx) |
| `reduce.serial` | `bits` | sm_100f, sm_120a | every value | 2 | 0 | 0 | 4 | 0 | 0 | desk verified (0 other_ptx) |
| `reduce.slots` | `code` | sm_100f, sm_120a | every value | 3 | 2 | 0 | 10 | 0 | 0 | desk verified (0 other_ptx) |
| `rle.threads` | `code` | sm_100f, sm_120a | every value | 1 | 0 | 0 | 0 | 10 | 0 | desk verified |
| `rle.vec` | `code` | sm_100f, sm_120a | every value | 1 | 0 | 0 | 0 | 2 | 0 | desk verified |
| `rle.watchdog` | `code` | sm_100f, sm_120a | every value | 1 | 0 | 0 | 2 | 2 | 0 | desk verified |
| `rope.threads` | `code` | sm_100f, sm_120a | every value | 1 | 0 | 0 | 0 | 8 | 0 | desk verified |
| `row.kept` | `code` | sm_100f, sm_120a | every value | 3 | 0 | 0 | 6 | 0 | 0 | desk verified (0 other_ptx) |
| `row.stream` | `code` | sm_100f, sm_120a | every value | 2 | 4 | 0 | 2 | 0 | 0 | desk verified (0 other_ptx) |
| `row.threads` | `bits` | sm_100f, sm_120a | every value | 3 | 6 | 0 | 0 | 18 | 9 | desk verified |
| `sbk.threads` | `bits` | sm_100f, sm_120a | every value | 1 | 0 | 0 | 0 | 10 | 5 | desk verified |
| `sbk.vec` | `code` | sm_100f, sm_120a | every value | 1 | 0 | 0 | 0 | 2 | 0 | desk verified |
| `sbk.watchdog` | `code` | sm_100f, sm_120a | every value | 1 | 0 | 0 | 2 | 2 | 0 | desk verified |
| `scan.pdl` | `code` | sm_100f, sm_120a | every value | 1 | 0 | 0 | 4 | 0 | 0 | desk verified (0 other_ptx) |
| `scan.schedule` | `code` | sm_100f, sm_120a | every value | 1 | 0 | 0 | 2 | 2 | 0 | desk verified |
| `scan.threads` | `bits` | sm_100f, sm_120a | every value | 1 | 0 | 0 | 0 | 10 | 5 | desk verified |
| `scan.vec` | `code` | sm_100f, sm_120a | every value | 1 | 0 | 0 | 0 | 2 | 0 | desk verified |
| `scan.watchdog` | `code` | sm_100f, sm_120a | every value | 1 | 0 | 0 | 2 | 2 | 0 | desk verified |
| `scan.ws_stages` | `code` | sm_100f, sm_120a | every value | 1 | 0 | 0 | 16 | 0 | 0 | desk verified (0 other_ptx) |
| `seg_radix_sort.threads` | `code` | sm_100f, sm_120a | every value | 1 | 0 | 0 | 10 | 0 | 0 | desk verified (0 other_ptx) |
| `select.threads` | `code` | sm_100f, sm_120a | every value | 1 | 0 | 0 | 0 | 10 | 0 | desk verified |
| `select.vec` | `code` | sm_100f, sm_120a | every value | 1 | 0 | 0 | 0 | 2 | 0 | desk verified |
| `select.watchdog` | `code` | sm_100f, sm_120a | every value | 1 | 0 | 0 | 2 | 2 | 0 | desk verified |
| `shape` | `code` | sm_120a | every value | 1 | 0 | 0 | 0 | 1 | 0 | desk verified |
| `sink.act.via` | `code` | sm_120a | every value | 1 | 0 | 0 | 0 | 1 | 0 | desk verified |
| `sink.c.epi_stage` | `code` | sm_120a | every value | 1 | 0 | 0 | 0 | 5 | 0 | desk verified |
| `sink.c_mirror.epi_stage` | `code` | sm_120a | every value | 1 | 0 | 0 | 0 | 5 | 0 | desk verified |
| `sink.d.epi_stage` | `code` | sm_120a | every value | 1 | 0 | 0 | 0 | 7 | 0 | desk verified |
| `sink.main.via` | `code` | sm_120a | every value | 1 | 0 | 0 | 0 | 1 | 0 | desk verified |
| `sink.out.epi_stage` | `code` | sm_120a | every value | 1 | 0 | 0 | 0 | 7 | 0 | desk verified |
| `sink.q.via` | `code` | sm_120a | every value | 1 | 0 | 0 | 0 | 1 | 0 | desk verified |
| `sink.side.via` | `code` | sm_120a | every value | 1 | 0 | 0 | 0 | 1 | 0 | desk verified |
| `stages.SmemAB` | `code` | sm_120a | every value | 1 | 0 | 0 | 0 | 1 | 0 | desk verified |
| `tcgen05.ab_stages` | `code` | sm_100f | every value | 1 | 3 | 0 | 0 | 5 | 0 | compiled only |
| `tcgen05.acc_stages` | `code` | sm_100f | every value | 1 | 0 | 0 | 0 | 1 | 0 | compiled only |
| `tcgen05.attn_clc_late_claim` | `code` | sm_100f | every value | 1 | 0 | 0 | 0 | 1 | 0 | compiled only (B200 verified 0 bit diffs vs v4_u_clc2 & v51_exact on b128_d128) |
| `tcgen05.attn_clc_stages` | `code` | sm_100f | every value | 4 | 0 | 0 | 0 | 1 | 0 | compiled only (B200 verified 0 bit diffs across all 4 prefill programs; promoted 2 on b128_d128) |
| `tcgen05.attn_cta_group` | `code` | sm_100f, sm_103f | every value | 1 | 0 | 0 | 0 | 1 | 0 | compiled only (B200 & verified + B300 verified verified 2-CTA v5.4 bit-exact & FP64 oracle PASS) |
| `tcgen05.attn_l2_group` | `code` | sm_100f, sm_103f | every value | 1 | 0 | 0 | 0 | 1 | 0 | compiled only (B300 verified & B200 verified 0 bit diffs vs l2_group=1; +4.6% on B300 16K MHA causal) |
| `tcgen05.attn_lpt` | `code` | sm_100f | every value | 1 | 0 | 0 | 0 | 1 | 0 | compiled only (B200 verified LPT True vs False bit-equal across all 4 attention programs) |
| `tcgen05.attn_p_release_cols` | `code` | sm_100f | every value | 1 | 0 | 0 | 0 | 2 | 0 | compiled only (B200 verified 0 bit diffs for 32/64 vs 96 on `v53_exact`; `r38_l2_fa4_fwd_b200.json`) |
| `tcgen05.attn_split_qk` | `code` | sm_100f | every value | 1 | 0 | 0 | 0 | 1 | 0 | compiled only (B200 verified 0 bit diffs vs `v53_exact`; `r38_l2_fa4_fwd_b200.json`) |
| `tcgen05.attn_o_interior_skip` | `code` | sm_100f | every value | 1 | 0 | 0 | 0 | 1 | 0 | compiled only (B200 verified 0 bit diffs on b128_d128) |
| `tcgen05.attn_opt` | `code` | sm_100f | every value | 1 | 0 | 0 | 0 | 1 | 0 | compiled only (B200 verified 20/20 bit-equal) |
| `tcgen05.attn_pack_gqa_4d` | `code` | sm_100f | every value | 1 | 0 | 0 | 0 | 1 | 0 | compiled only (B200 verified 0 bit diffs vs v4_u_clc2 & v51_exact on b128_d128) |
| `tcgen05.attn_pack_gqa_group` | `code` | sm_100f | every value | 1 | 0 | 0 | 0 | 1 | 0 | compiled only (B200 group=4 verified 0 bit diffs vs v4_u_clc2 & v51_exact on b128_d128) |
| `tcgen05.attn_rescale_pipe` | `code` | sm_100f | every value | 2 | 0 | 0 | 0 | 2 | 0 | compiled only (B200 verified 59/59 probes 0 bit diffs) |
| `tcgen05.attn_sched` | `code` | sm_100f | every value | 1 | 0 | 0 | 0 | 1 | 0 | compiled only |
| `tcgen05.attn_so_alias_sq` | `code` | sm_100f | every value | 3 | 0 | 0 | 0 | 1 | 0 | compiled only (B200 verified 0 bit diffs across b128_d128, d128, b128_d64) |
| `tcgen05.attn_so_stages` | `code` | sm_100f | every value | 2 | 0 | 0 | 0 | 1 | 0 | compiled only (B200 verified 59/59 probes 0 bit diffs) |
| `tcgen05.attn_ptx_softmax` | `code` | sm_100f | every value | 1 | 0 | 0 | 0 | 1 | 0 | compiled only |
| `tcgen05.attn_unified_softmax` | `code` | sm_100f | every value | 1 | 0 | 0 | 0 | 1 | 0 | compiled only (B200 verified 0 bit diffs on b128_d128; promoted True on b128_d128) |
| `tcgen05.attn_ring_pipeline` | `code` | sm_100f | every value | 1 | 0 | 0 | 0 | 1 | 0 | compiled only (B200 verified 0 bit diffs vs v4_u_clc2 & float64 oracle; +30.85% 8K GQA / +33.83% 16K MHA; promoted True on b128_d128) |
| `tcgen05.bwd_cta_group` | `code` | sm_100f | every value | 2 | 0 | 0 | 0 | 1 | 0 | compiled only (B200 1-CTA D=64 & 2-CTA D=128 verified 4/4 shapes vs float64 oracle + 2-run bit-exact determinism) |
| `tcgen05.cluster_shape_mn` | `code` | sm_100f | every value | 1 | 1 | 0 | 0 | 0 | 0 | compiled only |
| `tcgen05.correction_wg` | `code` | sm_100f | every value | 1 | 0 | 0 | 0 | 1 | 0 | compiled only |
| `tcgen05.cta_group` | `code` | sm_100f | every value | 1 | 0 | 0 | 0 | 1 | 0 | compiled only |
| `tcgen05.ctas_per_sm` | `code` | sm_100f | every value | 1 | 0 | 0 | 0 | 1 | 0 | compiled only (B200 verified 12/12 bit-exact on mlp_backward, mlp_backward_vjp, nl_mlp_backward; 1.668x vs verified; promoted 2 on quant_tma_store) |
| `tcgen05.early_acc_release` | `code` | sm_100f | every value | 1 | 0 | 0 | 0 | 1 | 0 | compiled only |
| `tcgen05.epi_1bar` | `code` | sm_100f | every value | 1 | 0 | 0 | 0 | 1 | 0 | compiled only |
| `tcgen05.epi_elect` | `code` | sm_100f | every value | 1 | 0 | 0 | 0 | 1 | 0 | compiled only |
| `tcgen05.epi_stages` | `code` | sm_100f | every value | 1 | 0 | 0 | 0 | 7 | 0 | compiled only |
| `tcgen05.kv_stages` | `code` | sm_100f | every value | 1 | 2 | 0 | 0 | 0 | 0 | compiled only |
| `tcgen05.l2_group_size` | `code` | sm_100f | every value | 1 | 0 | 0 | 0 | 6 | 0 | compiled only |
| `tcgen05.mma_tiler_mn` | `code` | sm_100f | every value | 1 | 0 | 0 | 0 | 5 | 0 | compiled only |
| `tcgen05.pack_gqa` | `code` | sm_100f | every value | 1 | 0 | 0 | 1 | 1 | 0 | compiled only |
| `tcgen05.q_stage` | `code` | sm_100f | every value | 1 | 0 | 0 | 0 | 1 | 0 | compiled only |
| `tcgen05.quant_tma_store` | `code` | sm_100f | every value | 1 | 0 | 0 | 0 | 1 | 0 | compiled only (B200 verified `0` bit diffs across all 6 outputs on `nl_mlp_backward`/`mlp_backward`/`mlp_backward_vjp`; `3.6475×` settled, `0 B` stack; SM120 == B200 == B300 3-way bit-exact) |
| `tcgen05.raster` | `code` | sm_100f | every value | 1 | 0 | 0 | 1 | 1 | 0 | compiled only |
| `tcgen05.regs_epi` | `code` | sm_100f | every value | 1 | 0 | 0 | 1 | 3 | 0 | compiled only |
| `tcgen05.regs_load` | `code` | sm_100f | every value | 1 | 0 | 0 | 1 | 3 | 0 | compiled only |
| `tcgen05.regs_mma` | `code` | sm_100f | every value | 1 | 0 | 0 | 1 | 3 | 0 | compiled only |
| `tcgen05.sf_stages` | `code` | sm_103a, sm_103f | every value | 0 | 0 | 0 | 0 | 0 | 0 | compiled only (SM103 Ultra FP4 K=96 circular scale-factor pipeline stages) |
| `tcgen05.sfa_tmem_cols` | `code` | sm_100f | every value | 0 | 0 | 0 | 0 | 0 | 0 | compiled only |
| `tcgen05.sfb_tmem_cols` | `code` | sm_100f | every value | 0 | 0 | 0 | 0 | 0 | 0 | compiled only |
| `tcgen05.smem_cap` | `code` | sm_100f | every value | 1 | 3 | 0 | 1 | 2 | 0 | compiled only |
| `tcgen05.split_ab` | `code` | sm_100f | every value | 1 | 0 | 0 | 1 | 1 | 0 | compiled only |
| `tcgen05.tile_k` | `code` | sm_100f | every value | 1 | 1 | 0 | 0 | 1 | 0 | compiled only |
| `tcgen05.tile_schedule` | `code` | sm_100f | every value | 1 | 0 | 0 | 1 | 1 | 0 | compiled only |
| `tcgen05.fallback_cluster_shape_mn` | `code` | sm_100f | sampled: 1 of 7 | 1 | 0 | 0 | 0 | 0 | 0 | compiled only |
| `tcgen05.tma_cache_policy` | `code` | sm_100f | every value | 1 | 0 | 0 | 0 | 0 | 0 | compiled only |
| `tcgen05.tma_prefetch` | `code` | sm_100f | every value | 1 | 0 | 0 | 0 | 0 | 0 | compiled only |
| `tma_cache_policy` | `code` | sm_120a | every value | 1 | 0 | 0 | 0 | 0 | 0 | compiled only |
| `tma_prefetch` | `code` | sm_120a | every value | 1 | 0 | 0 | 0 | 0 | 0 | compiled only |
| `grouped_gemm.online_tma_desc` | `code` | sm_100f | every value | 1 | 0 | 0 | 0 | 0 | 0 | compiled only |
| `grouped_gemm.threads` | `code` | sm_100f | every value | 2 | 0 | 0 | 0 | 0 | 0 | compiled only |
| `grouped_gemm.tile_schedule` | `code` | sm_100f | every value | 1 | 0 | 0 | 0 | 0 | 0 | compiled only |
| `tcgen05.tmem_cols` | `code` | sm_100f | every value | 1 | 4 | 0 | 0 | 0 | 0 | compiled only |
| `tcgen05.use_tma_o` | `code` | sm_100f | every value | 1 | 0 | 0 | 0 | 1 | 0 | compiled only |
| `tcgen05.use_tma_store` | `code` | sm_100f | every value | 1 | 0 | 0 | 0 | 1 | 0 | compiled only |
| `tcgen05.values.addend.load` | `code` | sm_100f | every value | 1 | 0 | 0 | 1 | 1 | 0 | compiled only (B200/verified/verified verified 0 bit diffs) |
| `tcgen05.values.c.load` | `code` | sm_100f | every value | 1 | 0 | 0 | 1 | 1 | 0 | compiled only (B200/verified/verified verified 0 bit diffs) |
| `tcgen05.values.pre.load` | `code` | sm_100f | every value | 1 | 0 | 0 | 1 | 1 | 0 | compiled only (B200 verified `0` bit diffs across all 6 outputs on `nl_mlp_backward`/`mlp_backward`/`mlp_backward_vjp`; SM120 == B200 == B300 3-way bit-exact) |
| `tcgen05.values.r.load` | `code` | sm_100f | every value | 1 | 0 | 0 | 1 | 1 | 0 | compiled only (B200/verified/verified verified 0 bit diffs) |
| `tcgen05.warp_skip_unit_o` | `code` | sm_100f | every value | 1 | 0 | 0 | 2 | 0 | 0 | compiled only |
| `threads` | `code` | sm_100f, sm_120a | every value | 32 | 32 | 0 | 211 | 20 | 0 | desk verified |
| `three_way.threads` | `code` | sm_100f, sm_120a | every value | 1 | 0 | 0 | 0 | 10 | 0 | desk verified |
| `three_way.vec` | `code` | sm_100f, sm_120a | every value | 1 | 0 | 0 | 0 | 2 | 0 | desk verified |
| `three_way.watchdog` | `code` | sm_100f, sm_120a | every value | 1 | 0 | 0 | 2 | 2 | 0 | desk verified |
| `tile_domain.group` | `code` | sm_120a | every value | 1 | 0 | 0 | 0 | 5 | 0 | desk verified |
| `tile_mnk` | `code` | sm_100f, sm_120a | every value | 1 | 0 | 0 | 2 | 69 | 0 | desk verified |
| `tile_schedule.ring` | `code` | sm_120a | every value | 1 | 0 | 0 | 0 | 8 | 0 | desk verified |
| `ubk.threads` | `code` | sm_100f, sm_120a | every value | 1 | 1 | 0 | 0 | 9 | 0 | desk verified |
| `ubk.vec` | `code` | sm_100f, sm_120a | every value | 1 | 0 | 0 | 0 | 2 | 0 | desk verified |
| `ubk.watchdog` | `code` | sm_100f, sm_120a | every value | 1 | 0 | 0 | 2 | 2 | 0 | desk verified |
| `values.addend.load` | `code` | sm_120a | every value | 1 | 0 | 0 | 0 | 1 | 0 | desk verified |
| `values.c.load` | `code` | sm_120a | every value | 1 | 0 | 0 | 0 | 1 | 0 | desk verified |
| `values.c.read` | `code` | sm_120a | every value | 0 | 0 | 0 | 0 | 0 | 0 | desk verified (0 other_ptx) |
| `values.column.load` | `code` | sm_120a | every value | 0 | 0 | 0 | 0 | 0 | 0 | desk verified (0 other_ptx) |
| `values.freq.load` | `code` | sm_120a | every value | 0 | 0 | 0 | 0 | 0 | 0 | desk verified (0 other_ptx) |
| `values.pos.load` | `code` | sm_120a | every value | 0 | 0 | 0 | 0 | 0 | 0 | desk verified (0 other_ptx) |
| `values.pre.load` | `code` | sm_120a | every value | 1 | 0 | 0 | 0 | 2 | 0 | desk verified |
| `values.pre.read` | `code` | sm_120a | every value | 1 | 0 | 0 | 0 | 1 | 0 | desk verified |
| `values.qk_mask.load` | `code` | sm_120a | every value | 0 | 0 | 0 | 0 | 0 | 0 | desk verified (0 other_ptx) |
| `values.r.load` | `code` | sm_120a | every value | 1 | 0 | 0 | 0 | 1 | 0 | desk verified |
| `values.r.read` | `code` | sm_120a | every value | 1 | 0 | 0 | 0 | 1 | 0 | desk verified |
| `values.target.load` | `code` | sm_120a | every value | 0 | 0 | 0 | 0 | 0 | 0 | desk verified (0 other_ptx) |
| `values.v_mask.load` | `code` | sm_120a | every value | 0 | 0 | 0 | 0 | 0 | 0 | desk verified (0 other_ptx) |

## Excluded Fields (Cannot Be Swept Enumerably)

### Diagnostic (9)

`attn.diag_mode`, `ntr.withhold_tile`, `rbk.withhold_tile`, `rle.withhold_tile`, `sbk.withhold_tile`, `scan.withhold_tile`, `select.withhold_tile`, `three_way.withhold_tile`, `ubk.withhold_tile`

### Unbounded (92)

`batched_topk.max_reg_segment`, `colred.col_tile`, `colred.merge_cols`, `colred.merge_slices`, `colred.rows_per_warp`, `colred.unroll`, `elems_per_thread`, `grid`, `grouped_gemm.max_ctas`, `grouped_gemm.max_groups`, `grouped_gemm.tile_mnk`, `hist.ctas_per_sm`, `hist.max_ctas`, `hist.smem_bins`, `map.cols`, `map.contract`, `ntr.delay_grid`, `ntr.first_ns`, `ntr.items`, `ntr.spin_ns`, `ntr.tile`, `ntr.watchdog_cycles`, `pointer.tile`, `radix_sort.items`, `radix_sort.tile`, `rbk.delay_grid`, `rbk.first_ns`, `rbk.items`, `rbk.spin_ns`, `rbk.tile`, `rbk.watchdog_cycles`, `recipe.op_family`, `recipe.ref`, `reduce.tile`, `reduce.vec`, `rle.delay_grid`, `rle.first_ns`, `rle.items`, `rle.spin_ns`, `rle.tile`, `rle.watchdog_cycles`, `row.cols`, `row.contract`, `row.mx`, `row.rows_per_warp`, `rows_per_cta`, `sbk.delay_grid`, `sbk.first_ns`, `sbk.items`, `sbk.spin_ns`, `sbk.tile`, `sbk.watchdog_cycles`, `scan.delay_grid`, `scan.first_ns`, `scan.items`, `scan.spin_ns`, `scan.tile`, `scan.watchdog_cycles`, `seg_radix_sort.items`, `seg_radix_sort.tile`, `select.delay_grid`, `select.first_ns`, `select.items`, `select.spin_ns`, `select.tile`, `select.watchdog_cycles`, `sink.c.epi_tile`, `sink.c.store_atom`, `sink.c_mirror.epi_tile`, `sink.c_mirror.store_atom`, `sink.d.epi_tile`, `sink.d.store_atom`, `sink.lse.slots`, `sink.out.epi_tile`, `sink.out.store_atom`, `three_way.delay_grid`, `three_way.first_ns`, `three_way.items`, `three_way.spin_ns`, `three_way.tile`, `three_way.watchdog_cycles`, `tile_order`, `tile_schedule`, `ubk.delay_grid`, `ubk.first_ns`, `ubk.items`, `ubk.spin_ns`, `ubk.tile`, `ubk.watchdog_cycles`, `values.c.tma`, `values.pre.tma`, `values.r.tma`

### Non-pinnable (83)

`anvil.op`, `arrivals.SmemAB.consumer`, `arrivals.SmemAB.producer`, `arrivals.order`, `attn.acc_o`, `attn.acc_s`, `attn.bwd_dq_mode`, `attn.head_dim`, `attn.op`, `attn.softmax_order`, `attn.tile_qkv`, `card`, `compile_route`, `dion.op`, `epilogue.0.expr`, `epilogue.0.held`, `epilogue.0.inputs`, `epilogue.1.expr`, `epilogue.1.held`, `epilogue.1.inputs`, `epilogue.2.expr`, `epilogue.2.held`, `epilogue.2.inputs`, `extents`, `family`, `grid`, `grouped_gemm.mode`, `grouped_gemm.precision`, `grouped_gemm.threads`, `mma_inst_mnk`, `mma_op`, `model.op`, `muon.op`, `permutation_mnk`, `pointer.op`, `program.core`, `regs.compute`, `regs.launch`, `regs.load`, `sf_vec`, `shape`, `sink.act.blocks`, `sink.act.smem`, `sink.act.v_pitch`, `sink.act.v_rows`, `sink.lse.fold`, `sink.lse.order`, `sink.main.blocks`, `sink.main.smem`, `sink.main.v_pitch`, `sink.main.v_rows`, `sink.q.blocks`, `sink.q.smem`, `sink.q.v_pitch`, `sink.q.v_rows`, `sink.q.xch_floats`, `sink.rmax.order`, `sink.rstd_out.fold`, `sink.rstd_out.order`, `sink.rsum.order`, `sink.side.blocks`, `sink.side.smem`, `sink.side.v_pitch`, `sink.side.v_rows`, `smem_bytes`, `smem_capacity`, `smem_map`, `symmetric_contract`, `tap.t.via`, `taps`, `target`, `tcgen05.l2_bytes`, `tcgen05.tmem_cols`, `threads`, `threads.epilogue`, `tile_domain`, `tile_order`, `tile_schedule`, `tma_bytes.SmemAB`, `warps.compute`, `warps.groups`, `warps.load`, `warps.padding`

### Single-value (7)

`col.lanes`, `dual.tile_c`, `dual.tile_r`, `elems_per_thread`, `grouped_gemm.stages`, `rows_per_cta`, `threads`

## B200 Field-Class Verification (`sm_100f`)

Verified on NVIDIA B200 (`sm_100f`, `$0.1608` USD, `76.6 s` wall):

- **Total `sm_100f`-only `other_ptx` variants tested:** `53` across `4` Sleek programs (`attn_prefill_tc_gqa_b128_d128`, `batched_bf16_affine`, `bf16_compare_code`, `bf16_gemm_f32_acc`).
- **Bit-equal (`0` bit diffs vs default `sm_100f` kernel across 2 order-sensitive shapes):** **`50 / 53`** (including **`9 / 9`** `tcgen05.regs_epi`, `tcgen05.regs_load`, and `tcgen05.regs_mma` register-split variants, each passing a 1-shape smoke check under watchdog first).
- **`code` fields that moved output bits:** **`0`** (`g1_bits_moved: []`).
- **Timeouts (`3 / 53`):** `tcgen05.values.addend.load="tma"`, `tcgen05.values.c.load="tma"`, and `tcgen05.values.r.load="tma"` each hit the `15.0 s` watchdog and triggered clean worker respawns. All three are instances of the known open 2-CTA `PipelineTmaAsync` epilogue consumer-release hang (`down_tma`); none moved output bits.

### Additional Classified Epilogue & Load Fields

| Field | Class | Sampling | Targets | Device Status |
|---|---|---|---|---|
| `epilogue.1.contract` | `bits` | every value | sm_100f, sm_120a | verified on desk |
| `sink.dx.epi_stage` | `code` | every value | sm_120a | verified on desk |
| `sink.dz.epi_stage` | `code` | every value | sm_120a | verified on desk |
| `sink.h1.epi_stage` | `code` | every value | sm_120a | verified on desk |
| `sink.h2.epi_stage` | `code` | every value | sm_120a | verified on desk |
| `sink.o.epi_stage` | `code` | every value | sm_120a | verified on desk |
| `sink.q_h2.via` | `code` | every value | sm_120a | verified on desk |
| `tcgen05.values.h1.load` | `code` | every value | sm_100f | compiled only |
| `tcgen05.values.r_in.load` | `code` | every value | sm_100f | compiled only |
| `tcgen05.values.skip.load` | `code` | every value | sm_100f | compiled only |
| `values.gamma.load` | `code` | every value | sm_120a | verified on desk |
| `values.h1.load` | `code` | every value | sm_120a | verified on desk |
| `values.r_in.load` | `code` | every value | sm_120a | verified on desk |
| `values.r_in.read` | `code` | every value | sm_120a | verified on desk |
| `values.s.load` | `code` | every value | sm_120a | verified on desk |
| `values.skip.load` | `code` | every value | sm_120a | verified on desk |
| `values.z.load` | `code` | every value | sm_120a | verified on desk |
