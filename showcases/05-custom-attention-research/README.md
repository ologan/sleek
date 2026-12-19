# Showcase 5: Custom Attention Research on Blackwell (Minimal Modal Spend)

This runnable showcase demonstrates Sleek's **3-tier reuse ladder** for implementing and benchmarking new attention architectures on Blackwell (`sm_120a` workstation -> `sm_100f` B200 / zero-recompile B300):

- **Tier 1 (`sleek.dsl.attention.AttentionVariant`):** Define Gemma-style **Logit Softcap + Attention Sink** (`softcap=50.0, sink_logit=0.5`), **ALiBi** (`alibi=True`), and custom symbolic **`score_mod`** (`log_decay_attn`: `15 * tanh(s / 15) - 0.1 * log2(1 + |q - k|)`) in ~6 lines of Python, reusing Sleek's verified `sm_120a` warp-MMA and `sm_100f`/`sm_103f` `tcgen05` unified-ring forward & backward pipelines (with exact symbolic autodiff `diff_score()`), Peled POR schedule proofs, and pure-NumPy float64 oracles.
- **Tier 2 (`sleek.dsl.arch` + `sleek.dsl.schedule` + `sleek.dsl.inspect`):** Inspect Blackwell ISA hardware budgets (`sm_100f` / `sm_103f` / `sm_120a`), synthesize & Peled-POR-prove custom forward (`auto_attention_schedule`) and SM10x backward (`auto_attention_bwd_schedule`) schedules in one call, and verify `0 B` local-memory stack spills + `sleek-ptx` fence lint before touching a GPU.
- **Tier 3 (`ExternalKernel.from_cute` + Custom Oracle on `sleek.remote`):** Implement a hand-written CuTe DSL **Sigmoid Self-Attention** kernel (`O = sigmoid(Q K^T * scale + bias) @ V`, causal) with `ExternalKernel.from_cute(...)`, pack it alongside the Tier-1 variants into **one** batched container (`Executor.session`, interleaved CUDA graphs + 95% CIs), and run identically on local `sm_120a` (`$0.00`), Modal `B200`, and zero-recompile Modal `B300`.

## Running the Showcase

CPU-only preflight (plan, Peled POR schedule proof, AOT compile, `REG`/`STACK`/SASS/fence-lint check — `$0.00`, no GPU needed):

```bash
python showcases/05-custom-attention-research/run.py --backend cpu --target sm_100f --backward --show-stats
```

Verify & A/B compare on a local desk Blackwell GPU (`sm_120a`, `$0.00`):

```bash
python showcases/05-custom-attention-research/run.py --backend local --show-stats
```

Run the entire suite (baseline + Softcap/Sink + ALiBi + `log_decay_attn` + custom Sigmoid `ExternalKernel`, plus `--backward` 3-kernel `tcgen05` backward pipeline) in **ONE** batched Modal B200 container (`~$0.05–$0.15`), or zero-recompile / native `sm_103f` on Modal B300:

```bash
python showcases/05-custom-attention-research/run.py --backend modal:B200 --target sm_100f --backward --max-usd 0.50 --show-stats
python showcases/05-custom-attention-research/run.py --backend modal:B300 --target sm_103f --backward --max-usd 0.50 --show-stats
```
