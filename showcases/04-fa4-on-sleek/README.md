# Showcase 4: FlashAttention-4 on Sleek (`tcgen05` Forward & Backward)

> **Clean-room Blackwell `tcgen05` FlashAttention-4 forward & backward in Sleek — bit-exact by default, opt-in `OPT_CONTRACT` fast mode matching unmodified upstream FA4, wheel-runnable with zero PyTorch.**

## Licensing & Two-Tier Clean-Room Boundary

- **Tier 1 (Sleek core `python/sleek/...`):** 100% clean-room `OLOGAN Inc` BSD-3-Clause (`0` copied lines across all external reference trees, verified by `scripts/check_no_copied_lines.py` with `ALLOWLIST = frozenset()`).
- **Tier 2 (`showcases/04-fa4-on-sleek/`):** Standalone FA4-on-Sleek showcase and head-to-head benchmark suite carrying explicit FlashAttention **BSD-3-Clause** attribution (`docs/dsl/FLASH-ATTENTION-BSD-3-Clause.txt`, dual SPDX headers in every file, and `docs/dsl/LICENSING.md` entry), while remaining clean-room (`0` copied lines) and zero-PyTorch in its default wheel-runnable path.
- Upstream `flash_attn.cute` comparison (`--compare-fa4`) is isolated inside `bench_fa4_ref.py` and invoked only as a child subprocess when explicitly requested.

## Exact vs Opt-In `OPT_CONTRACT` Modes

| Mode | Forward (`attn_prefill_tc_gqa_b128_d128`) | Backward (`D=64` & `D=128`) |
|---|---|---|
| **`exact` (default)** | Zero `OPT_CONTRACT`s; 100% bit-exact deterministic online-softmax (`0` bit diffs across 2 runs and `B300 == B200` zero-recompile) | Deterministic semaphore-ordered `dQ` default (`0` bit diffs across 2 runs) |
| **`fast` (opt-in)** | Explicit `OPT_CONTRACT("attn_rescale_skip")` + `OPT_CONTRACT("attn_ex2_emu")` (and `OPT_CONTRACT("attn_fast_softmax")` when available) | Explicit `OPT_CONTRACT("attn_bwd_nondet_dq")` non-deterministic `dQ` accumulation |
| **`all`** | Plans, POR-verifies, and benchmarks both `exact` and `fast` modes side-by-side | Plans, POR-verifies, and benchmarks both deterministic and `attn_bwd_nondet_dq` modes |

## CLI Usage

**CPU-only (plans, uncapped Peled-POR verification, & Schema-3 audit; zero PyTorch):**

```bash
SLEEK_DSL_BLOCK=torch python3 showcases/04-fa4-on-sleek/run.py --cpu-only
```

**Default GPU verification (zero PyTorch; runs full `sm_100f` fwd+bwd on B200/B300, or live `d64`/`d128` forward + clean `sm_100f`-only skip on `sm_120a`):**

```bash
SLEEK_DSL_BLOCK=torch python3 showcases/04-fa4-on-sleek/run.py --mode all --json /tmp/showcase_04.json
```

**Same-session head-to-head comparison against unmodified upstream `flash_attn.cute` (isolated subprocess):**

```bash
python3 showcases/04-fa4-on-sleek/run.py --mode all --seq-len 8192 --compare-fa4 --fa4-root /path/to/flash-attention
```

## B200 & B300 (`sm_100f` / `sm_103a`) Results

*All B200 and B300 numbers below are same-session interleaved head-to-head measurements against unmodified upstream FlashAttention-4 (`flash_attn.cute`) on NVIDIA B200 (`sm_100f`, CC 10.0, 148 SMs) and NVIDIA B300 SXM6 AC (`sm_103a`, CC 10.3, 148 SMs, `44/44` byte-identical zero-recompile B200 `sm_100f` `.so` binaries, `32/32` bit-exact `B300 == B200` SHA-256 parity).*

| Workload (`B=1`, BF16) | Unmodified FA4 (B200) | Sleek Best (B200) | Unmodified FA4 (B300 `sm_100f` / native `sm_103f`) | Sleek Zero-Recompile `sm_100f` (B300) | Verification |
|---|---:|---:|---:|---:|---|
| **Fwd Causal** (`8K`, `H=32/8`, `D=128`) | `1,292.0 TF/s` (`shipped`) | **`1,320.8 TF/s`** (**`101.75%`** cn / **`102.23%`** raw) | `1,375.1` / `1,426.2 TF/s` | **`1,377.8 TF/s`** (**`100.20%`** vs `sm_100f` / `96.62%` vs `sm_103f`) | `26/26` FP64 oracles, `20/20` `B300==B200` |
| **Fwd Causal** (`16K`, `H=16/16`, `D=128`) | `1,327.8 TF/s` (`shipped`) | `1,302.1 TF/s` (`98.06%` raw / `112.98%` cn vs `no_short`) | `1,380.5` / `1,491.5 TF/s` | `1,340.6 TF/s` (`97.11%` vs `sm_100f` / `89.88%` vs `sm_103f`) | `26/26` FP64 oracles, `0` bit diffs (`exact`) |
| **Fwd Dense** (`8K`, `H=32/8`, `D=128`) | `1,347.5 TF/s` (`shipped`) | **`1,447.3 TF/s`** (**`102.78%`** cn / **`107.41%`** raw, `fixed_shift`) | `1,526.6` / `1,703.1 TF/s` | **`1,558.4 TF/s`** (**`102.08%`** vs `sm_100f` / `91.51%` vs `sm_103f`) | `rel_l2=0.00222`, `lse_max=8e-6` vs FP64 |
| **Fwd Dense** (`16K`, `H=16/16`, `D=128`) | `1,311.9 TF/s` (`shipped`) | **`1,397.9 TF/s`** (**`106.56%`** raw, `fixed_shift`) | `1,534.1` / `1,806.9 TF/s` | `1,488.1 TF/s` (`97.00%` vs `sm_100f` / `82.36%` vs `sm_103f`) | `rel_l2=0.00222` vs FP64 |
| **Bwd Causal** (`8K`, `H=32/8`, `D=64`) | `882.0` BWD / `814.1` E2E | **`970.0` BWD (`109.97%`)** / **`946.3` E2E (`116.24%`)** | `1,005.9` BWD / `929.2` E2E | **`1,073.5` BWD (`106.73%`)** / **`1,025.2` E2E (`110.34%`)** | `34/34` oracles, `12/12` det `B300==B200` |
| **Bwd Causal** (`4K`, `H=32/8`, `D=128`) | `1,057.8` BWD / `896.1` E2E | **`1,156.4` BWD (`109.33%`; FP32 `100.56%`)** / **`940.0` E2E** | `1,147.2` BWD / `928.1` E2E | **`1,262.4` BWD (`110.05%`; FP32 `103.56%`)** / **`1,017.0` E2E (`109.56%`)** | `4/4` bit-exact det, `5/5` deadlock stress |
| **Bwd Causal** (`8K`, `H=32/8`, `D=128`) | `1,176.1` BWD / `1,032.2` E2E | **`1,179.3` BWD (`100.28%`)** / **`1,101.1` E2E (`106.68%`)** | `1,257.9` BWD / `1,157.5` E2E | **`1,324.6` BWD (`105.30%`; FP32 `99.50%`)** / `1,150.2` E2E (`99.37%`) | `34/34` oracles (`max rel_l2=0.00298`) |
| **Bwd Causal** (`8K`, `H=16/16`, `D=128`) | `1,206.4` BWD / `1,091.6` E2E | **`1,236.6` BWD (`102.50%`)** / **`1,096.9` E2E (`100.88%` cn)** | `1,262.5` BWD / `1,159.2` E2E | **`1,278.6` BWD (`101.27%`)** / **`1,204.7` E2E (`103.91%`)** | `5/5` deadlock stress (`0` respawns) |
| **Bwd Dense** (`8K`, `H=16/16`, `D=128`) | `1,285.1` BWD / `1,293.4` E2E | `1,202.3` BWD (`1,295.2` L1) / **`1,215.9` E2E (`101.70%` cn)** | `1,387.9` BWD / `1,260.4` E2E | **`1,413.7` BWD (`101.86%`)** / **`1,312.7` E2E (`104.15%`)** | `dense_fs_fp16` `rel_l2=0.00298` vs FP64 |

### Native `sm_103f` (`v5.4` Forward) & Pure-FP32 Backward (`v2.6`) Additions

*Verified across `92/92` FP64 oracles on B300 and B200:*

- **Native `sm_103f` `v5.4` Forward (`tcgen05.ld.red` + `tcgen05.attn_l2_group=4` + 2-CTA `KV_STAGES=6`):**
  - B300 `16k_mha_causal`: **`1,455.2 TF/s`** (**`101.4%`** vs native 148-SM `fa4_sm103f` `1,435.4 TF/s`).
  - B300 `8k_gqa_causal`: **`1,468.0 TF/s`** (`91.6%` vs `fa4_sm103f`, `+8.7%` over `sm_100f` portable).
  - B200 `8k_gqa_dense` & `16k_mha_dense` (2-CTA `v5.4` `fixed_shift`): **`1,470.3 TF/s` (`101.4%`)** and **`1,519.2 TF/s` (`105.4%`)** vs `fa4_shipped`.
- **Pure-FP32 Backward `v2.6` (`dq_chunk_cols=8` 4-stage SMEM ring + `swz4`/`swz8` + dense KV-fastest):**
  - `+4.6%..+16.2%` pure-FP32 speedup over `v2.5` (`c16`) across causal shapes on both B200 and B300 (`1,127.3 TF/s` on B200 8K MHA, `1,262.6 TF/s` on B300 8K MHA, `1,500.1 TF/s` `97.4%` on B300 8K dense pure-FP32, and **`1,550.4 TF/s` `100.6%`** on B300 8K dense `dq_fp16`).

## Expected Output Digest Lines

```text
Step 1 (CPU sm_100f plans, uncapped Peled-POR, & Schema-3 audit):
  ...
SHOWCASE_04_CPU_DIGEST=65567de805de6c73dabf1221827c261c856b047516fb68fadd07d55f8fde9a32
Step 2 (Zero-PyTorch GPU verification on ...):
  ...
SHOWCASE_04_FWD_DIGEST=<64-hex-sha256>
SHOWCASE_04_BWD_DIGEST=<64-hex-sha256>   # emitted on B200/B300 (sm_100f/sm_103a) when backward catalog kernels are active
```
