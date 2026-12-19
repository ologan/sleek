# Showcase 2B: Desk-to-B200 Portability & Determinism

> **Write and verify a kernel on a desk card (`sm_120a`); run the exact same program on Blackwell B200/B300 (`sm_100f`) with one digest per declared order and zero PyTorch.**

**One command, from an installed Sleek wheel (zero PyTorch, `< 15 s` on a desk RTX 5070 Ti or any Blackwell GPU):**

```bash
python3 showcases/02-desk-to-b200/run.py
```

For CPU-only two-target planning and Schema-3 record verification (Steps 1–2 without a GPU):

```bash
python3 showcases/02-desk-to-b200/run.py --cpu-only
```

## What the Script Proves Live

1. **One Program, Two Targets, Identical `numeric_hash` (Step 1, CPU):**
   Plans 6 representative multi-family Sleek programs on both `sm_120a` (desk Blackwell) and `sm_100f` (datacenter B200/B300 `tcgen05`):
   - `bf16_gemm` — dense BF16 GEMM (`tcgen05.MmaF16BF16Op`)
   - `mx8_gemm` — block-scaled MXFP8 GEMM (`tcgen05.MmaMXF8F6F4Op`)
   - `coda_down_partial_rms_mx8` — CODA fused down-projection + partial RMSNorm (`tcgen05.MmaMXF8F6F4Op`)
   - `grouped_bf16_dgrad` — MoE Grouped GEMM `v2` (`tcgen05.MmaF16BF16Op`, `128×256`)
   - `attn_prefill_tc_gqa_d64` — Online-Softmax Causal GQA Attention `v3` (`tcgen05.MmaF16BF16Op`)
   - `copy_pointer_tiled_forward` — `tcgen05` Windowed Pointer (`tcgen05.mma.cta_group::1.kind::f16`)

   Asserts `numeric_hash(sm_120a) == numeric_hash(sm_100f)` on all 6 programs and verifies each committed `sm_100f` Schema-3 baseline record (`verified.pass == True`, `0` lint violations, `0 B` stack).
2. **100.0% Catalog Readiness on `sm_100f` and `sm_103f` (Step 2, CPU):**
   Walks all **376** Sleek catalog programs (`0` refusals on `sm_100f` and `sm_103f`, **92** native `tcgen05` programs with `0` `warp_mma`, **159** committed `sm_100f` Schema-3 records) — see `docs/dsl/TARGET_SUPPORT.md`.
3. **Deterministic Guarded Local Execution & Digest Proof (Step 3, GPU):**
   Launches `bf16_gemm`, `mx8_gemm`, `coda_down_partial_rms_mx8`, and `grouped_bf16_dgrad` via `sleek.kernel(...)` with zero PyTorch (`SLEEK_DSL_BLOCK=torch`), verifies guarded Schema-3 dispatch (`attested == 0`), confirms **`0` bit diffs** against the committed baseline digest on every kernel (including identical default-probe digests across `sm_120a` and B200 `sm_100f` for `mx8_gemm` and `grouped_bf16_dgrad`), and prints `SHOWCASE_02_DIGEST=<64-hex-sha256>`.

## Measured B200 / B300 Results (`sm_100f` / `sm_103f`)

All datacenter numbers below are measured on NVIDIA B200 (`sm_100f`, CC 10.0, 148 SMs, `nvidia-cutlass-dsl 4.9.0`, CUDA 13.2) and B300 (`sm_100f` & `sm_103f`, CC 10.3, 148 SMs) using interleaved CUDA-Graph timing (`A,B,A,B,A,B`), rotating `>= 140 MiB` pools, `0xA5` canary guards, `0 B` stack frames (`ptxas -v`), and `sleek-ptx` fence lint PASS / control FAIL:

| Capability | Headline B200 / B300 Result |
|---|---|
| **Full-catalog `sm_100f` / `sm_103f` coverage** | **100.0% (`376 / 376` Sleek catalog programs, `0` refusals)**, `92` native `tcgen05` programs, `159` live B200 Schema-3 records, `0 B` stack |
| **Cross-card bit-exact determinism (SM120 == B200 == B300)** | Byte-identical `sm_100f` `.so` binaries run zero-recompile on NVIDIA B300 SXM6 AC (`sm_103a`, 275 GB): `32/32` bit-exact `B300 == B200` SHA-256 parity + exhaustive `2^32` 8-op `.approx` unary math (`514/514` buckets) |
| **FA4 Forward (`tcgen05` Causal & Dense)** | B200 causal `1,320.8 TF/s` (`102.2%`), B200 2-CTA dense `1,470.3–1,519.2 TF/s` (`101.4%–105.4%`); B300 native `sm_103f` `1,455.2 TF/s` (`101.4%` vs native FA4 on 16K MHA causal) |
| **FA4 Backward (`2-CTA` `D=128` & `1-CTA` `D=64`)** | Pure-FP32 BWD up to `1,262.6 TF/s` (B300 8K MHA) & `1,500.1 TF/s` (B300 8K dense); `dq_fp16` up to `1,550.4 TF/s` (`100.6%` dense), deterministic & non-deterministic modes |
| **CODA full Transformer layers** | **`+25.3%` to `+53.1%` faster `fwd`**, **`+7.3%` to `+16.7%` faster full `fwd_bwd`** across Llama-3 8B/70B configs, **`-22.0%` to `-44.8%` peak `fwd` activation VRAM** |
| **MoE Grouped GEMM `v2`** | **`1,445.8–1,533.3 TF/s`** MXFP8 (`E=8`), **`997.8–1,042.5 TF/s`** BF16 (`128×256`), **`501.7 TF/s`** MXFP8 `wgrad` |

## Expected Output Lines

```text
Step 1 (6 representative multi-family programs, sm_120a == sm_100f numeric_hash):
...
Step 2 (Catalog-wide two-target readiness): sm_100f=376/376 (100.0%, refused=0), tcgen05=92, numeric_hash_equal=375/375, sm_100f_records=159 (... probes, 0 B stack)
Step 3 (Deterministic GPU execution on sm_120a, 4 kernels, ... s): bit_diffs=0, launch_stats=...
...
SHOWCASE_02_DIGEST=<64-hex-sha256>
```
