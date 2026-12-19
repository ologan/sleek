# Showcase 08: Sleek-Style Static Autograd on Blackwell

Demonstrates `sleek.autograd` — **zero hidden global tape, zero `requires_grad` flags, zero PyTorch** — from a
single residual SwiGLU MLP block (`--mode mlp`) up to full token-ID-to-loss single-`CUDAGraph` language-model
training with `embedding`, `rope`, `layer_norm`, `SwiGLU`, `cross_entropy`, global-clipped `AdamW` + `cosine_lr`,
static-arena `micro_steps` gradient accumulation, and safe zero-pickle `.npz` checkpointing (`--mode trainer`,
`--mode token-lm`, `--mode lm-train`).

## What it proves

1. **Pure-CPU static planning:** `step.explain()` prints the full forward + reverse-mode schedule (including
   automatic fan-out gradient accumulation on residual skips), exact peak VRAM, and transient slab savings
   (`50–61%` on a single block; `76–81%` on 1–2 layer Transformers) before touching a GPU.
2. **Automatic `float64` finite-difference verification:** `step.check_grad()` verifies every analytical
   gradient against central finite differences on CPU.
3. **Zero-aliasing GPU execution & single-`CUDAGraph` training:** `step.compile_gpu(...)` and `ag.Trainer` compile
   cached Sleek `@kernel`s (`0 B` stack, `fence_lint == pass`), prove zero live transient overlap with
   `poison_freed=True`, and capture `[fwd + bwd + clip + AdamW]` (or static-arena `micro_steps > 1` accumulation)
   with **`0` loop allocations** and **`0`-bit diff** checkpoint resume.

## Run

```bash
# 5-line ag.Trainer (embedding + rope + layer_norm + SwiGLU + cross_entropy + micro_steps=2 + safe .npz checkpoint)
SLEEK_DSL_BLOCK=torch python showcases/08-static-autograd-blackwell/run.py --backend cpu --mode trainer --show-stats
SLEEK_DSL_BLOCK=torch python showcases/08-static-autograd-blackwell/run.py --backend local --mode trainer --show-stats

# Token-ID-to-loss single-CUDAGraph LM training (0.187 ms/step, 51.2% slab saved, 0 loop allocs on RTX 5070 Ti)
SLEEK_DSL_BLOCK=torch python showcases/08-static-autograd-blackwell/run.py --backend local --mode token-lm --show-stats

# Residual SwiGLU MLP static slab + float64 gradcheck + 0xFF poison verification
SLEEK_DSL_BLOCK=torch python showcases/08-static-autograd-blackwell/run.py --backend local --mode mlp --show-stats
```
