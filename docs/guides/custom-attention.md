# Implementing a New Attention Architecture on Blackwell

When designing a new attention variant on NVIDIA Blackwell (`sm_120a` desk workstation -> `sm_100f` B200 / `sm_103f` B300), most engineering time and cloud GPU spend goes into rediscovering hardware constraints: 512-column TMEM layouts, SMEM staging rings, register-pool splits, async proxy fences, local-memory spills, and oracle harnesses.

Sleek exposes its architectural knowledge across a **3-tier reuse ladder** so you reuse as much as possible, catch bugs on CPU for `$0.00`, and only launch a Modal container when your binary has already passed static preflight.

```mermaid
flowchart TB
    Idea["New Attention Architecture"] --> Fit{"Fits QK^T -> ScoreMod/Mask -> OnlineSoftmax -> PV?"}
    Fit -- Yes --> T1["Tier 1: sleek.dsl.attention.AttentionVariant<br/>~6 lines -> Reuses sm_120a + sm_100f/sm_103f ring + float64 oracle"]
    Fit -- No --> T2["Tier 2: sleek.dsl.arch + sleek.dsl.schedule + sleek.dsl.inspect<br/>Hardware budgets + Peled POR deadlock/race proof + spill/lint check ($0.00)"]
    T2 --> T3["Tier 3: ExternalKernel + Custom Oracle on sleek.remote<br/>CPU Preflight -> VerdictCache -> Single-Container Modal B200/B300"]
    T1 --> T3
```

## Tier 1: Declarative Attention Variants (~6 Lines — Forward + Backward)

If your variant modifies logits, masking, or softmax normalization — such as **Logit Softcap** (`cap * tanh(s / cap)`), **ALiBi** geometric per-head slopes, **Attention Sinks** (virtual sink logit folded into the online-softmax denominator with zero extra KV tiles or TMEM), **Sliding Window**, **Bidirectional (`causal=False`)**, **zero-copy 5-D `score_bias` (+ fused FP32 L2 `score_bias_grad`) & `key_mask`** (e.g. AlphaFold / Triangle Attention), **document masks & CSR `BlockMask`**, or arbitrary pure-Python **`score_mod` / `mask_mod`** expressions (`tanh`, `log2`, `exp2`, `minimum`, `maximum`, `clamp`, `where`, `+ - * / abs < <= > >=`) — call `sleek.attention(q, k, v, ...)` directly (or `sleek.torch.attention` inside PyTorch, `sleek.autograd.attention` inside static-slab training, or `sleek.dsl.attention.AttentionVariant` for explicit AOT compilation and `sleek.explain(variant)` inspection).

You inherit the entire `sm_120a`/`sm_121a` warp-MMA forward **and** deterministic 3-kernel backward emitter (`Br=64, Bc=64`, arbitrary `T`, `0 B` stack, `fence_lint=pass`, full feature parity), the `sm_100f`/`sm_103f` `tcgen05` unified-ring forward emitter (512-col TMEM, `sQ[2]`/`sKV[3]`/`sO[2]`, 192/192/72/56 regs, CLC + LPT, `0 B` stack), **SM10x 3-kernel `tcgen05` backward emission**, algebraic `ScoreExpr` simplification + joint forward/backward CSE (`simplify_score_expr` / `emit_cute_expr_pair`, visible in `sleek.explain(variant)`), Peled POR schedule proofs, and matching pure-NumPy float64 oracles:

```python
import sleek
from sleek.dsl import make_plan
from sleek.dsl.attention import AttentionVariant, attention_shape, log2, tanh

variant = AttentionVariant(
    name="log_decay_attn",
    head_dim=128,
    causal=True,
    score_mod=lambda s, q, k, h, h_q: 15.0 * tanh(s / 15.0) - 0.1 * log2(1.0 + abs(q - k)),
)
dims, scalars = attention_shape(seq=2048, heads=8, kv_heads=2, head_dim=128)

prog_b200 = variant.program(target="sm_100f")
prog_desk = variant.program(target="sm_120a")
bwd_desk, _, _ = variant.backward_module(target="sm_120a")          # local GeForce Blackwell backward!
bwd_src, bwd_spec, _ = variant.backward_module(target="sm_100f")    # B200/B300 tcgen05 backward + joint-CSE diff_score()!
print(sleek.explain(variant))
print("sm_100f plan:", make_plan(prog_b200).hash()[:12], "bwd tmem:", bwd_spec.tmem_cols)
```

You can also scaffold a starter file directly from the CLI:

```bash
sleek init attention my_attn.py
sleek explain my_attn.py --target sm_100f
sleek inspect my_attn.py --target sm_100f
sleek verify my_attn.py --backend local
sleek verify my_attn.py --backward --backend modal:B200 --bench-dims T=2048 --max-usd 0.50
sleek verify my_attn.py --fwd-bwd --backend modal:B300 --bench-dims T=2048 --max-usd 0.50
sleek tune my_attn.py --backward --backend modal:B200 --bench-dims T=2048 --max-usd 0.50
sleek compare my_attn.py --backward --targets sm_100f,sm_103f --bench-dims T=2048 --backend modal:B300 --max-usd 0.50
sleek compare attn_prefill_tc_gqa_b128_d128 my_attn.py --backend modal:B200 --max-usd 0.50
sleek tune my_attn.py --backend modal:B200 --max-usd 0.50
```

You can also invoke the first-class 3-kernel backward pipeline (`preprocess -> main_bwd -> dq_postprocess`), single-container backward autotuner (`Executor.autotune_attention_bwd(...)`), or end-to-end 4-stage `fwd -> bwd` pipeline (`Executor.verify_attention_fwd_bwd(...)` / `Session.add_attention_fwd_bwd(...)`, passing live GPU `(O, LSE)` directly into backward and verifying all 5 tensors `(O, LSE, dQ, dK, dV)` with per-phase `fwd`/`bwd` timings) directly from Python — reusing the content-addressed CPU AOT cache, `0 B` spill preflight, float64 oracle, and interleaved CUDA-graphed timing.

## Tier 2: Public Blackwell Budgets, Intent-Driven Schedule Synthesis & Static Inspection ($0.00)

For structurally new architectures (e.g., Sigmoid Attention, Differential Attention, or MLA with asymmetric `D_qk`/`D_v`), you do not need to manually specify warp counts, ping-pong stages, register budgets, or TMEM column ranges. Start from intent with `auto_attention_schedule` / `enumerate_attention_schedules` and inspect target hardware budgets on CPU before writing kernel code:

```python
from sleek.dsl.arch import describe_target, hardware_budget
from sleek.dsl.schedule import auto_attention_schedule, verify_schedule

b100 = hardware_budget("sm_100f")
b103 = hardware_budget("sm_103f")
assert b100["tmem_cols"] == 512 and b103["has_ld_red_max"]

spec = auto_attention_schedule("my_attn", target="sm_100f", head_dim=128, needs_online_rescale=True)
assert verify_schedule(spec)["ok"]  # Peled POR deadlock/race + budget proof ($0.00)
print(describe_target("sm_103f"))
```

When you need custom topologies, `sleek.dsl.schedule` also exports the lower-level primitives (`Tcgen05Spec`, `Tcgen05Role`, `TmemResident`, `Tcgen05Channel`, `RoleSchedule`, `verify_schedule`, `summarize_schedule`) to verify SMEM capacity, CTA register pool (`65,536` regs), TMEM column aliasing, mbarrier arrival counts, and Peled POR interleavings in milliseconds on CPU.

Before touching a cloud GPU, run `sleek inspect <program_or_file> --target sm_100f` (or `sleek.dsl.inspect.inspect_artifact`) to check:

- **`REG` and `STACK` (local-memory spills):** catches spills (`STACK > 0`) on CPU before spending Modal dollars.
- **`sleek-ptx` `fence_lint`:** catches missing `fence.proxy.async` / TMEM fences statically.
- **`GLIBC <= 2.39`:** ensures the `.so` loads cleanly inside Ubuntu 24.04 Modal containers.
- **Blackwell SASS mix:** prints `UTCHMMA`, `UTMALDG`, `UTMASTG`, `LDTM`, `MUFU`, `BAR`, `FENCE` counts.

## Tier 3: Custom CuTe DSL Kernels on `sleek.remote`

For a completely hand-written CuTe DSL kernel, scaffold a starter with `sleek init external my_kernel.py` and wrap your `@cute.jit` builder directly with **`ExternalKernel.from_cute(...)`** (no manual `Contract` boilerplate or `cute.runtime.make_fake_compact_tensor` wiring required; Sleek derives both automatically and compiles inside an isolated CPU subprocess). For pre-built C-ABI `.so` libraries, `compile_cute_to_so(...)` + `ExternalKernel(...)` remain available. Sleek validates your `.h` parameter order against `Contract` on CPU, runs CPU preflight, and executes the `.so` identically on `--backend local`, `--backend modal:B200`, and zero-recompile `--backend modal:B300`.

## Automatic Schedule Tuning & Minimizing Modal Spend

1. **Develop on CPU & desk first (`$0.00`):** Run `sleek explain`, `sleek inspect`, and `sleek verify --backend local` before launching Modal.
2. **Autotune schedules in ONE container (`sleek tune` / `Executor.autotune`):** Sleek enumerates legal `code`-class schedules (`cta_group`, `kv_stages`, `attn_clc_late_claim`, `attn_p_release_cols`, `attn_l2_group`, `attn_split_qk`), deduplicates by `plan.hash()`, compiles in parallel on CPU, prunes spills and duplicate PTX for `$0.00`, and packs every unique-PTX survivor into **ONE** Modal container (~`$0.02–$0.08` total).
3. **Never launch single-kernel sweeps:** Use `sleek compare <base> <cand>`, `sleek batch sweep.json`, `sleek tune <prog>`, or `Executor.session()` to amortize container boot and keep A/B timing drift `< 0.2%`.
4. **Reuse cached verdicts & portable `sm_100f` binaries:** `VerdictCache` (`$SLEEK_HOME/cache/verdicts/`) skips redundant remote launches when the `.so`, PTX, inputs, and oracle are unchanged (`--fresh` to override), and one `sm_100f` bundle runs zero-recompile on both B200 and B300.

See `showcases/05-custom-attention-research/` (covering all three tiers: baseline + Gemma Softcap/Sink + ALiBi + custom `score_mod` `log_decay_attn` + SM10x backward schedule preview + `ExternalKernel.from_cute` Sigmoid Attention verified bit-exact across B200 and B300) and `showcases/06-autotune-blackwell/` (interleaved CUDA-graphed single-container autotuning with 95% CIs across GEMM+epilogue, MoE Grouped GEMM, custom Attention, Norm, and `--compare-native` B300 `sm_100f` vs `sm_103f`).
