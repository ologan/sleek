# Iterate on Blackwell B200 / B300 with `.so` Bundles & Modal

Sleek lets you write and compile kernels **locally on CPU** (no GPU required on your laptop or workstation), verify PTX synchronization order statically with `sleek-ptx`, and run the exact same compiled `.so` binary on either:

- **Your local GPU** (`--backend local`, `$0.00`), or
- **Modal cloud GPUs** (`--backend modal:B200`, `modal:B300`, `modal:H100`, `modal:L4`) with **zero remote compilation**, **zero PyTorch**, and a **hard USD spend cap**.

Because compilation happens once locally into a content-addressed `.so` cache (`$SLEEK_HOME/cache/aot/`) and only the compact `.so` bundle (~10–350 KiB) is uploaded to Modal, a typical B200/B300 iteration takes **~15–25 seconds** and costs pennies (~$0.03–$0.06). Moreover, a single `sm_100f` `.so` binary runs **zero-recompile** on both NVIDIA B200 (`sm_100a`) and NVIDIA B300 (`sm_103a`).

## Prerequisites

Install Sleek with the `compile` (for local CPU AOT compilation) and `remote` (for Modal) extras:

```bash
pip install "ologan-sleek[all]"
modal setup   # one-time Modal authentication (stored locally by Modal; Sleek never reads or logs tokens)
```

Verify your environment without touching a GPU:

```bash
sleek doctor --no-gpu
```

## 1. Build & Cache a Portable `.so` Locally (CPU Only)

Compile any catalog program or your own `@kernel` file (`path/to/kernel.py[:symbol]`) on CPU (`CUDA_VISIBLE_DEVICES=""`)
for Blackwell datacenter (`sm_100f`) or native B300 (`sm_103f`):

```bash
sleek build rms_norm_bf16 --target sm_100f
sleek build affine_bf16.py --target sm_100f
```

Sleek automatically:

1. Compiles the kernel on CPU into a C-ABI shared library (`.so`) + header (`.h`) + `manifest.json`.
2. Runs `sleek-ptx` fence lint and PTX fingerprinting.
3. Checks `GLIBC <= 2.39` portability so the `.so` loads cleanly inside Ubuntu 24.04 Modal containers.
4. Caches the result under `$SLEEK_HOME/cache/aot/<target>/<key>/`. Running `sleek build` again is an instant `CACHE HIT` (`0.0s`).
5. Inspect or clean cached artifacts anytime with `sleek cache list` and `sleek cache prune --keep-days 14`.

## 2. Zero-Cost CPU Preflight & Cost Estimate (`sleek inspect`, `--dry-run`, `$0.00`)

Before spending anything on Modal, run static CPU preflight (`REG`, `STACK` spill check, `sleek-ptx` fence lint, `GLIBC <= 2.39`, and SASS mix) and inspect bundle size and typical vs. worst-case cost:

```bash
sleek inspect rms_norm_bf16 --target sm_100f
sleek run rms_norm_bf16 --backend modal:B200 --dry-run
sleek bench rms_norm_bf16 --backend modal:B300 --dry-run
```

By default, `sleek run/verify/bench/compare/batch/tune` automatically runs CPU preflight *before* creating a Modal container and blocks launches with local-memory spills (`STACK > 0`, override with `--allow-spill`), failed `fence_lint`, or missing `verify` oracles. Repeated runs with unchanged `.so`, inputs, and oracle return an instant local `VerdictCache` hit (`$0.00`; pass `--fresh` or `--no-verdict-cache` to re-run).

## 3. Switch Seamlessly Between Local GPU and Modal

Run and verify against the NumPy oracle on a local GPU (`$0.00`), including schedule/variant `--pin KEY=VAL` overrides, single-container autotuning (`sleek tune`), or custom `ExternalKernel` files:

```bash
sleek verify rms_norm_bf16 --backend local --write-record
sleek bench rms_norm_bf16 --backend local --reps 40
sleek compare attn_prefill_tc_gqa_b128_d128 attn_prefill_tc_gqa_b128_d128 \
  --cand-pin attn.softcap=50.0 --backend modal:B200 --max-usd 0.50
sleek compare attn_prefill_tc_gqa_b128_d128 --targets sm_100f,sm_103f \
  --backend modal:B300 --max-usd 0.50
sleek tune bf16_gemm --backend modal:B200 --max-usd 0.50
sleek bench bf16_gemm --backend modal:B200 --use-tuned --max-usd 0.50
```

By default, `sleek.remote` times kernels on a dedicated non-blocking CUDA stream using **CUDA Graph replay** (`cuda_graph=True, graph_iters=5`, with graceful fallback to direct stream timing), **per-group interleaved `A/B/C/C/B/A` timing** across candidates in `compare` / `tune`, and **bootstrap 95% confidence intervals** (`[ci95_low, ci95_high]`) — eliminating host launch jitter and thermal drift (`--no-cuda-graph` / `--no-interleaved` to disable). Mixed-target bundles (such as `--targets sm_100f,sm_103f` on `modal:B300`) benchmark portable and native binaries side-by-side inside **ONE** container; for block-scaled FP4/MXFP8 programs (`nvfp4_gemm`, `mx8_gemm`, `grouped_mx8_gemm`), Sleek automatically resolves `sm_103f -> sm_103a` under CUTLASS 4.9.0. Multi-stage pipelines (`PipelineSpec`, including 3-kernel `tcgen05` attention backward via `Executor.verify_attention_bwd` / `Executor.autotune_attention_bwd` / `--backward` and end-to-end 4-stage `fwd -> bwd` attention pipelines via `Executor.verify_attention_fwd_bwd` / `Session.add_attention_fwd_bwd` / `--fwd-bwd` with zero host round-trip and per-phase `fwd`/`bwd` timing) run through the exact same `Bundle`, CUDA-graphed worker, `VerdictCache`, and `BudgetLedger`.

Run a multi-kernel or shape sweep in **ONE** Modal container via `sleek batch sweep.json --backend modal:B200 --max-usd 0.50`, or verify single programs directly:

```bash
sleek verify rms_norm_bf16 --backend modal:B200 --max-usd 0.50 --write-record
sleek bench rms_norm_bf16 --backend modal:B300 --target sm_100f --dims R=4096,C=2048 --reps 40 --max-usd 0.50
```

Passing `--write-record` stamps a local **Schema-3 Verification Record** once all remote oracle checks pass.

## 4. Batch Multiple Kernels in One Modal Container (Python API)

To amortize one Modal container boot across an entire sweep of kernels or shapes, use `Executor.session()`. Preflight cost estimation runs on CPU with zero GPU spend:

```python
from sleek.remote import Executor

ex = Executor.from_spec("modal:B200", target="sm_100f", max_usd=0.50)
est = ex.estimate()
assert est["backend"] == "modal:B200" and est["target"] == "sm_100f"
print(f"Estimated worst-case cost: ${est['worst_case_usd']:.4f} (cap ${est['ledger_cap_usd']:.2f})")
```

Then batch multiple kernels or shapes into ONE remote container launch (~$0.05 total):

```python title="Batched Modal Session"
from sleek.remote import Executor

ex = Executor.from_spec("modal:B200", target="sm_100f", max_usd=0.50)
with ex.session(job="my-sweep", input_mode="oracle") as sess:
    sess.add("rms_norm_bf16", dims={"R": 256, "C": 576})
    sess.add("residual_add_bf16", dims={"R": 256, "C": 576})

for v in sess.verdicts:
    for kv in v.kernels:
        print(kv.name, kv.status, f"oracle_pass={kv.oracle_pass}", f"median={kv.median_us:.1f} us")
```

To run the exact same Python script locally with zero changes, swap `"modal:B200"` to `"local"`.

## Spend Guardrails & Security

- **Hard cap before launch:** `BudgetLedger` checks worst-case billable seconds (`boot_est + timeout + scaledown_window`) against `--max-usd` (or `SLEEK_MODAL_MAX_USD`) *before* creating a Modal container and raises `BudgetExceededError` if it would exceed your cap. Inspect cumulative spend anytime with `sleek spend`.
- **Minimal idle billing:** Containers launch with `scaledown_window=2` and `max_containers=1`, guarded by a per-kernel subprocess watchdog so hangs or sticky CUDA errors cannot burn GPU seconds.
- **Zero credential handling:** Sleek never reads, logs, or transmits `~/.modal.toml` or `MODAL_TOKEN_*`; authentication is handled solely by the `modal` SDK.
