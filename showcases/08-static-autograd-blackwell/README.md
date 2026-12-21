# Showcase 08: Sleek-Style Static Autograd on Blackwell

Demonstrates `sleek.autograd` — **zero hidden global tape, zero `requires_grad` flags, zero PyTorch** — from a
single residual SwiGLU MLP block (`--mode mlp`, default) up to full token-ID-to-loss single-`CUDAGraph` language-model
and Transformer training (`--mode transformer`, `--mode trainer`, `--mode token-lm`, `--mode lm-train`) with
`embedding`, `rope`, `attention` (fwd+bwd), `rms_norm` / `layer_norm`, transparent static fusion (`add_rms_norm`,
`swiglu`, `linear_cross_entropy`), `cross_entropy`, global-clipped `AdamW` + `cosine_lr`, static-arena `micro_steps`
gradient accumulation, optional `ag.checkpoint` recomputation, and safe zero-pickle `.npz` checkpointing.

## What it proves

1. **Pure-CPU static planning & automatic fusion:** `step.explain()` / `sleek.explain(tr.compiled)` prints the full
   forward + reverse-mode schedule (including automatic `fuse_add_rms_norm` and `fuse_swiglu` proofs, and automatic
   fan-out gradient accumulation on residual skips), exact peak VRAM, and transient slab savings (`50–61%` on a single
   block; `76–81%` on 1–2 layer Transformers) before touching a GPU.
2. **Automatic `float64` finite-difference verification:** `step.check_grad()` verifies every analytical
   gradient against central finite differences on CPU.
3. **Zero-aliasing GPU execution & single-`CUDAGraph` training:** `step.compile_gpu(...)` and `ag.Trainer` compile
   cached Sleek `@kernel`s (`0 B` stack, `fence_lint == pass`), prove zero live transient overlap with
   `poison_freed=True`, verify `0`-bit eager-vs-graph parity (`tr.verify_graph_parity(...)`), and capture
   `[fwd + bwd + clip + AdamW]` (including full Transformer `ag.attention` fwd+bwd or static-arena `micro_steps > 1`
   accumulation) with **`0` loop allocations** and **`0`-bit diff** checkpoint resume.

## Run

```bash
# Full Transformer block (embedding + RoPE + causal GQA ag.attention fwd+bwd + auto-fused add_rms_norm & swiglu)
# Supports --layers N, --checkpoint, and --no-optimize for A/B fusion comparison
SLEEK_DSL_BLOCK=torch python showcases/08-static-autograd-blackwell/run.py --backend cpu --mode transformer --show-stats
SLEEK_DSL_BLOCK=torch python showcases/08-static-autograd-blackwell/run.py --backend local --mode transformer --show-stats

# 5-line ag.Trainer (embedding + rope + layer_norm + SwiGLU + cross_entropy + micro_steps=2 + safe .npz checkpoint)
SLEEK_DSL_BLOCK=torch python showcases/08-static-autograd-blackwell/run.py --backend cpu --mode trainer --show-stats
SLEEK_DSL_BLOCK=torch python showcases/08-static-autograd-blackwell/run.py --backend local --mode trainer --show-stats

# Token-ID-to-loss single-CUDAGraph LM training (0.187 ms/step, 51.2% slab saved, 0 loop allocs on RTX 5070 Ti)
SLEEK_DSL_BLOCK=torch python showcases/08-static-autograd-blackwell/run.py --backend local --mode token-lm --show-stats

# Default mode: Residual SwiGLU MLP static slab + float64 gradcheck + 0xFF poison verification
SLEEK_DSL_BLOCK=torch python showcases/08-static-autograd-blackwell/run.py --backend local --mode mlp --show-stats
```
