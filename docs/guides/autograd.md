# Static Autograd & Zero-Allocation Training (`sleek.autograd`)

`sleek.autograd` brings composable reverse-mode automatic differentiation to Sleek with **zero PyTorch dependency**, **zero hidden global tape**, and **zero per-step GPU memory allocations**.

Every training step is traced once on CPU into a static `StepGraph`, packed into a minimum-VRAM `SlabPlan` (reusing transient activation and gradient buffers across non-overlapping lifetimes with optional `0xA5` poison verification), lowered to cached Blackwell `@kernel`s, and captured into a single `CUDAGraph` alongside `AdamW`.

---

## 1. Quickstart with `ag.Trainer`

`ag.Trainer` wires `value_and_grad`, GPU lowering, static-slab planning, `AdamW` (with FP32 master weights, global gradient-norm clipping, and cosine LR warmup/decay), `CUDAGraph` capture, micro-batch gradient accumulation, and safe zero-pickle `.npz` checkpoints into one transparent helper.

Pass `np.ndarray` parameters to test and debug on CPU, or pass CUDA `sleek.Tensor` parameters (`sleek.from_numpy(...).to("cuda")`) to run as a single zero-allocation `CUDAGraph` on Blackwell:

```python
import numpy as np
import sleek.autograd as ag

rng = np.random.default_rng(0)
M, D, H, V = 8, 8, 16, 12
cos_np, sin_np = ag.rope_cos_sin(seq_len=M, head_dim=D)

def loss_fn(x, targets, cos_t, sin_t, ln_w, ln_b, w_gate, w_up, w_down, w_lm):
    xr = ag.rope(x, cos_t, sin_t)
    xn = ag.layer_norm(xr, ln_w, ln_b)
    mlp = ag.linear(ag.swiglu(ag.linear(xn, w_gate), ag.linear(xn, w_up)), w_down)
    return ag.cross_entropy(ag.linear(xr + mlp, w_lm), targets)

params = {
    "ln_w": np.ones((D,), dtype=np.float32),
    "ln_b": np.zeros((D,), dtype=np.float32),
    "w_gate": (rng.standard_normal((H, D)) * 0.2).astype(np.float32),
    "w_up": (rng.standard_normal((H, D)) * 0.2).astype(np.float32),
    "w_down": (rng.standard_normal((D, H)) * 0.2).astype(np.float32),
    "w_lm": (rng.standard_normal((V, D)) * 0.2).astype(np.float32),
}

trainer = ag.Trainer(
    loss_fn,
    params=params,
    batch_specs={"x": ((M, D), "float32"), "targets": ((M,), "int32")},
    static_inputs={"cos_t": cos_np, "sin_t": sin_np},
    lr=1.5e-2,
    max_grad_norm=1.0,
    warmup_steps=2,
    total_steps=10,
    min_lr=1.5e-3,
    micro_steps=1,  # set >1 for zero-allocation static-arena gradient accumulation
)

batch = {
    "x": (rng.standard_normal((M, D)) * 0.5).astype(np.float32),
    "targets": rng.integers(0, V, size=(M,), dtype=np.int32),
}
loss = trainer.step(batch)
assert np.isfinite(loss) and trainer.step_count == 1

ckpt = trainer.save("ckpt.npz", meta={"epoch": 1})   # allow_pickle=False safe .npz archive
meta = trainer.load(ckpt)                            # in-place restore (0-bit CUDAGraph resume on GPU)
assert meta == {"epoch": 1}
```

Every underlying object remains directly accessible on `trainer.compiled`, `trainer.runner`, `trainer.optimizer`, `trainer.params`, and `trainer.batch_slots`.

---

## 2. Explicit Lower-Level API (`value_and_grad`, `check_grad`, `SlabPlan`)

When you want explicit control over tracing, finite-difference gradient verification, or slab memory inspection, call `ag.value_and_grad` directly:

```python
import numpy as np
import sleek.autograd as ag

rng = np.random.default_rng(1)
M, D, H = 8, 8, 12
x_np = (rng.standard_normal((M, D)) * 0.5).astype(np.float32)
w_np = (rng.standard_normal((H, D)) * 0.3).astype(np.float32)

def loss_fn(x, w):
    return ag.mean_all(ag.silu(ag.linear(x, w)))

step = ag.value_and_grad(
    loss_fn,
    specs={"x": ((M, D), "float32"), "w": ((H, D), "float32")},
    argnums=(1,),  # differentiate only w.r.t. w
)

# 1. Exact float64 central finite-difference gradient check on CPU
report = step.check_grad({"x": x_np, "w": w_np}, eps=1e-4, rtol=1e-3, atol=1e-5)
assert report.passed, report.summary()

# 2. Inspect static liveness-packed transient VRAM savings before touching a GPU
plan = step.slab_plan
assert plan.planned_transient_bytes <= plan.naive_transient_bytes
```

On a Blackwell GPU, lower the compiled step to cached `@kernel`s and capture a single `CUDAGraph` with `AdamW`:

```python title="Needs a GPU"
import numpy as np
import sleek
import sleek.autograd as ag

rng = np.random.default_rng(2)
M, D, H = 64, 64, 128
x_g = sleek.from_numpy((rng.standard_normal((M, D)) * 0.5).astype(np.float32)).to("cuda")
w_g = sleek.from_numpy((rng.standard_normal((H, D)) * 0.3).astype(np.float32)).to("cuda")

step = ag.value_and_grad(
    lambda x, w: ag.mean_all(ag.silu(ag.linear(x, w))),
    specs={"x": ((M, D), "float32"), "w": ((H, D), "float32")},
    argnums=(1,),
)
runner = step.compile_gpu({"x": x_g, "w": w_g})
opt = ag.AdamW({"w": w_g}, lr=1e-2, max_grad_norm=1.0)
runner.capture_train_step(opt)
runner.train_step()
assert np.isfinite(runner.loss())
```

---

## 3. Supported Differentiable Operators

All operators below provide exact CPU reference forward/VJP (`check_grad` verified) and cached Blackwell GPU lowering with `0 B` stack spills:

| Category | Operators | Notes |
|---|---|---|
| **Linear & Matmul** | `matmul(a, b)`, `linear(x, w, bias=None)` | Blackwell BF16 Tensor Core GEMMs (`tcgen05` on B200/B300, warp MMA on RTX 50xx) with exact BF16/FP32 backward |
| **Normalization** | `rms_norm(x, w, eps=1e-5)`, `layer_norm(x, w, b=None, eps=1e-5)` | Fused row forward & backward (`dx`, `dw`, `db`) |
| **Activations & MLP** | `relu`, `relu2`, `silu`, `gelu`, `sigmoid`, `tanh`, `swiglu(g, u)` | Fused forward/VJP; `swiglu` lowers to single-pass SwiGLU forward and backward kernels |
| **Positional & Token** | `rope(x, cos, sin)`, `rope_cos_sin(seq_len, head_dim, theta=10000.0)`, `embedding(table, ids, offsets=..., pos=...)`, `prepare_embedding_segments(ids, vocab)` | `rope` supports 2-D, 3-D, and 4-D tensors (`rope(dy, cos, -sin)` inverse rotation backward); `embedding` uses deterministic CSR segment-sum backward (`ex.segsum`) |
| **Attention** | `attention(q, k, v, causal=False, ...)` | Uses Sleek's verified Blackwell FlashAttention forward (`sm_120a`/`sm_100f`/`sm_103f`) and deterministic 3-kernel `tcgen05` backward (`sm_100f`/`sm_103f`) |
| **Losses & Reductions** | `softmax(x, axis=-1)`, `cross_entropy(logits, targets)`, `mse_loss(pred, target)`, `sum_all`, `mean_all` | Fused numerically-stable row softmax and online log-sum-exp cross-entropy forward & backward |
| **Elementwise & Shape** | `add`, `sub`, `mul`, `div`, `neg`, `scale`, `exp`, `log`, `reshape`, `transpose(x, dim0, dim1)`, `+ - * /` | `transpose` lowers axis swaps preserving the innermost dim (e.g. `[B, T, H, D] <-> [B, H, T, D]`) to zero-alloc coalesced GPU gathers; plus `@ag.custom_vjp` for custom differentiable primitives |

---

## 4. Micro-Batch Gradient Accumulation (`micro_steps > 1`)

Large effective batch sizes run with **zero per-step allocations** by allocating one static 16-byte-aligned FP32 accumulator `Arena` and capturing two uploaded `CUDAGraph`s:

1. **Accumulate graph (`runner.accum_step()`):** `[forward + backward + accum += g]`
2. **Apply graph (`runner.apply_accum()`):** `[accum *= 1/K + AdamW.step(accum) + zero accum]`

Use `ag.Trainer(..., micro_steps=K)` and pass a list of `K` micro-batch dicts to `trainer.step([...])`, or call `runner.capture_accum_step(opt, micro_steps=K)` directly.

---

## 5. Safe Zero-Pickle Checkpointing (`0`-Bit `CUDAGraph` Resume)

`ag.save_checkpoint` and `ag.load_checkpoint` (or `trainer.save` / `trainer.load`) store raw NumPy arrays (bit-exact `uint16` for `bfloat16`) plus UTF-8 JSON metadata inside a standard `.npz` file and strictly load with `np.load(..., allow_pickle=False)`:

- Safe against untrusted checkpoint files (zero pickle execution).
- Validates parameter names, shapes, and dtypes before modifying state.
- Restores GPU parameters and `AdamW` moments (`m`, `v`, FP32 `master`, bias-correction powers, `lr`, `step_count`) **in-place** without changing device pointer addresses — allowing an already-captured `CUDAGraph` to resume with **`0`-bit diff** and zero recapture.

---

## 6. Pure-CPU Cross-Compilation & Offline Deployment (`SLEEK_AOT_OFFLINE=1`)

Cross-compile every kernel of an `AutogradStep` (including `tcgen05` FlashAttention forward/backward, `micro_steps` gradient accumulation, and `AdamW`) on a CPU-only machine (`CUDA_VISIBLE_DEVICES=""`) and run the resulting relocatable `.so` cache on a bare Blackwell cloud GPU with zero PyTorch, zero CUTLASS, and zero remote compilation:

```text
# On your local CPU laptop/workstation:
grad_specs = step.precompile("sm_100f", micro_steps=4)
ag.AdamW.precompile_kernels(param_specs, grad_specs, target="sm_100f", max_grad_norm=1.0)

# On a bare B200 or B300 host (copy $SLEEK_HOME/cache/aot/sm_100f/ + libcute_dsl_runtime.so):
SLEEK_HOME=/path/to/bundle SLEEK_AOT_OFFLINE=1 SLEEK_DSL_BLOCK=torch python train.py
```

---

## 7. Runnable Showcase (`showcases/08-static-autograd-blackwell`)

Run the end-to-end static autograd showcase on CPU or a local Blackwell GPU with zero PyTorch:

```bash
# Pure CPU (5-line ag.Trainer + micro_steps=2 + safe .npz checkpoint round-trip)
SLEEK_DSL_BLOCK=torch python showcases/08-static-autograd-blackwell/run.py --backend cpu --mode trainer --show-stats

# Local Blackwell GPU (single CUDAGraph / static-arena grad accum, 0 loop allocs)
SLEEK_DSL_BLOCK=torch python showcases/08-static-autograd-blackwell/run.py --backend local --mode trainer --show-stats
SLEEK_DSL_BLOCK=torch python showcases/08-static-autograd-blackwell/run.py --backend local --mode token-lm --show-stats
```
