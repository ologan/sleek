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
assert report.passed, report.explain()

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
| **Normalization** | `rms_norm(x, w, eps=1e-5)`, `add_rms_norm(x, residual, w, eps=1e-5)`, `layer_norm(x, w, b=None, eps=1e-5)` | Fused row forward & backward (`dx`, `dw`, `db`) with cached forward `rstd`/`mean` stats; `add_rms_norm` fuses residual add + RMSNorm into one pass |
| **Activations & MLP** | `relu`, `relu2`, `silu`, `gelu`, `sigmoid`, `tanh`, `swiglu(g, u)` | Fused forward/VJP; `swiglu` lowers to single-pass SwiGLU forward and backward kernels |
| **Positional & Token** | `rope(x, cos, sin)`, `rope_cos_sin(seq_len, head_dim, theta=10000.0)`, `embedding(table, ids, offsets=..., pos=...)`, `prepare_embedding_segments(ids, vocab)` | `rope` supports 2-D, 3-D, and 4-D tensors (`rope(dy, cos, -sin)` inverse rotation backward); `embedding` uses deterministic CSR segment-sum backward (`ex.segsum`) |
| **Attention** | `attention(q, k, v, causal=None, score_mod=..., mask_mod=..., block_mask=..., ...)` | Unified Blackwell attention (`sm_120a`/`sm_121a` warp-MMA & `sm_100f`/`sm_103f` `tcgen05` fwd **and** deterministic 3-kernel bwd): causal/GQA, sliding window, softcap, ALiBi, sinks, `score_mod`/`mask_mod` (simplified + joint-CSE), CSR `BlockMask` |
| **Losses & Reductions** | `softmax(x, axis=-1)`, `cross_entropy(logits, targets)` (`cross_entropy_from_logits`), `mse_loss(pred, target)`, `sum_all`, `mean_all` | Fused numerically-stable row softmax and online log-sum-exp cross-entropy from raw logits (rejects `softmax`/`sigmoid` inputs at CPU trace time) |
| **Elementwise & Shape** | `add`, `sub`, `mul`, `div`, `neg`, `scale`, `exp`, `log`, `reshape`, `transpose(x, dim0, dim1)`, `+ - * /` | `transpose` lowers axis swaps preserving the innermost dim (e.g. `[B, T, H, D] <-> [B, H, T, D]`) to zero-alloc coalesced GPU gathers; plus `ag.region(name, recompute=...)` / `ag.checkpoint(fn, *args, name=..., recompute=...)`, `ag.custom_vjp(..., fwd_gpu=..., bwd_gpu=..., deterministic=...)`, and stateless counter RNG keys (`ag.rng_key`, `ag.fold_in`, `ag.split_key`) |

---

## 4. Micro-Batch Gradient Accumulation (`micro_steps > 1`)

Large effective batch sizes run with **zero per-step allocations** by allocating one static 16-byte-aligned FP32 accumulator `Arena` and capturing two uploaded `CUDAGraph`s:

1. **Accumulate graph (`runner.accum_step()`):** `[forward + backward + accum += g]`
2. **Apply graph (`runner.apply_accum()`):** `[accum *= 1/K + AdamW.step(accum) + zero accum]`

Use `ag.Trainer(..., micro_steps=K)` and pass a list of `K` micro-batch dicts to `trainer.step([...])`, or call `runner.capture_accum_step(opt, micro_steps=K)` directly.

---

## 5. Region-Based Checkpointing (`ag.region` & `ag.checkpoint`) and Liveness Introspection

Label source-aligned regions with `with ag.region(name, recompute=...)` or wrap repeated blocks in `ag.checkpoint(layer_fn, *args, name=..., recompute=True)` to drop internal activations after forward and rematerialize only the intermediates required by backward (with automatic early-stop dead-recomputation pruning) inside the exact same static `StepGraph`, `SlabPlan`, and single `CUDAGraph`:

- **Nested save sub-regions:** Place `with ag.region("attn", recompute=False):` inside an enclosing `recompute=True` layer region to keep expensive attention outputs saved while rematerializing the MLP.
- **Replay safety & stateless RNG:** Pass `deterministic=False` on `ag.custom_vjp(...)` for stochastic/non-deterministic ops — Sleek refuses to trace them inside a `recompute=True` region at CPU trace time (`ValueError`) unless wrapped in `recompute=False`. Check `ag.is_recomputing()` to guard Python side effects, and derive per-region randomness with stateless counter keys (`ag.rng_key`, `ag.fold_in`, `ag.split_key`).
- **"Why is this tensor alive?" (`liveness_report()`):** Call `step.liveness_report()` or `trainer.liveness_report()` (or `step.explain(liveness=True)`) on CPU (`$0.00`) to inspect exact peak-watermark live tensors, retention reasons (`CHECKPOINT_INPUT`, `SAVED_FOR_BACKWARD`, `RECOMPUTE_TEMP`, `BACKWARD_GRAD`, `FWD_TEMP`), early-stop pruned ops, and automatic warnings if a checkpoint retains more boundary input bytes than it frees.

```python
from sleek import autograd as ag

def layer(x, g, wg, wu, wd):
    h = ag.rms_norm(x, g)
    return x + ag.linear(ag.swiglu(ag.linear(h, wg), ag.linear(h, wu)), wd)

def build(use_ckpt: bool) -> ag.AutogradStep:
    def loss_fn(x, *rest):
        target = rest[-1]
        for i in range(4):
            args = rest[4 * i : 4 * (i + 1)]
            x = ag.checkpoint(layer, x, *args, name=f"layer_{i}", recompute=use_ckpt)
        return ag.mse_loss(x, target)
    specs = {"x": ((32, 16), "float32")}
    for i in range(4):
        specs.update({f"g{i}": ((16,), "float32"), f"wg{i}": ((48, 16), "float32"),
                      f"wu{i}": ((48, 16), "float32"), f"wd{i}": ((16, 48), "float32")})
    specs["target"] = ((32, 16), "float32")
    return ag.value_and_grad(loss_fn, specs=specs, argnums=tuple(range(17)))

s_base, s_ckpt = build(False), build(True)
assert s_ckpt.slab_plan.planned_transient_bytes < s_base.slab_plan.planned_transient_bytes
rep = s_ckpt.liveness_report()
assert any(r.name == "layer_0" and r.recompute for r in rep.regions)
```

---

## 5b. CUDA Graph Observability, Parity Self-Check & CPU Hero-Run Planning

- **100% VRAM accounting & `$0.00` CPU dry-runs:** `trainer.summary()` returns a structured dict breaking down every GPU byte (`params_bytes`, `grads_bytes`, `loss_bytes`, `static_inputs_bytes`, `batch_slots_bytes`, `slab_peak_bytes`, `optimizer_state_bytes`, `accum_arena_bytes`, and `cuda_graph_private_pool_bytes = 0`), while `trainer.explain()` prints a human-readable report combining the VRAM breakdown and liveness peak. Predict a datacenter Blackwell run on a laptop CPU with `ag.Trainer.plan_memory(..., device="b200")` (powered by nominal presets in `sleek.memory_plan.device_preset("b200" | "b300" | "rtx6000pro" | "rtx5090" | "rtx5070ti")`, or pass a live `memory_plan.device_record()`).
- **Named CUDA graph regions, DOT export & optional NVTX:** `StepGraphRunner` and `GpuAutogradRunner` automatically wrap named regions and phases (`fwd/layer_0`, `recompute/layer_0`, `bwd/layer_0`, `adamw_step`) in `sleek.cuda.graph_region(...)` during capture. Inspect `g.regions`, `g.explain()`, and `g.to_dict()` in Python, export Graphviz topologies via `g.debug_dot("step.dot", verbose=True)` (`cuGraphDebugDotPrint`), and automatically emit NVTX ranges for `nsys profile --trace=cuda,nvtx --cuda-graph-trace=node` when `nvtx` or `libnvToolsExt.so.1` is installed.
- **Bit-exact eager-vs-graph parity & region profiling:** Call `trainer.verify_graph_parity(batch)` to zero GPU output buffers between an eager step and a captured `CUDAGraph` replay and confirm `0`-bit diff across loss and every gradient without mutating parameters (`report.explain()` / `report.to_dict()`). Call `trainer.runner.profile_regions()` to measure per-region CUDA-event latencies vs. full `replay_n` launch savings. Set `SLEEK_LINEINFO=1` during compilation to forward `CUTE_DSL_LINEINFO=1` for Nsight Compute (`ncu`) source correlation.

---

## 5c. Transparent Static Graph Fusion (`optimize=True` by Default)

Unlike opaque JIT compilers that spend minutes guessing at dynamic fusions, `sleek.autograd` runs a `< 2 ms` deterministic algebraic fusion pass (`sleek.autograd._opt`) at CPU trace time before building the `SlabPlan` — and prints every applied rewrite and estimated slab savings in `sleek.explain(step)` / `step.optimizations`:

- **`fuse_add_rms_norm`:** `h = x + r; y = ag.rms_norm(h, w)` automatically fuses into `ag.add_rms_norm(x, r, w)` (even when the residual sum `h` is also consumed downstream by a skip connection!).
- **`fuse_swiglu`:** `ag.silu(g) * u` (or `u * ag.silu(g)`) automatically fuses into `ag.swiglu(g, u)`, dropping the `silu` activation tensor from the static slab.
- **`fold_scale_scale` & `dce_unused_op`:** folds consecutive `scale`/`neg` chains and eliminates pure ops whose outputs never reach the loss.
- **Strict scope & opt-out:** never fuses across `ag.region` / `ag.checkpoint` boundaries; pass `optimize=False` to `ag.value_and_grad(...)` or `ag.Trainer(...)` for exact A/B comparison.

---

## 6. Guardrails by Design (CPU Trace-Time Checks)

Because `sleek.autograd` traces a static step graph on CPU before allocating GPU memory, common silent dynamic-autograd footguns are caught up front or eliminated structurally:

- **No forgotten `zero_grad()` or `loss.item()` tape leaks:** `ag.Trainer` owns and overwrites its static gradient slabs every step (accumulation requires explicit `micro_steps=K`), returns plain Python `float` losses, and holds no dynamic tape on tensors.
- **No silent in-place history corruption or `eval()` / `no_grad()` split:** `Var` handles are immutable SSA values (buffer aliasing belongs exclusively to `SlabPlan`, verifiable with `poison_freed=True`), and training plans (`ag.Trainer`) are separate from stateless compiled kernels.
- **Disconnected parameters fail loudly:** `ag.Trainer` verifies that every tensor in `params` contributes to the traced loss (pass `allow_unused_params=True` only when intentionally skipping a parameter).
- **No silent outer-product broadcasts:** `(N, 1) + (N,) -> (N, N)` raises `ValueError` at trace time (standard bias/row broadcasts like `(M, N) + (N,) -> (M, N)` remain allowed).
- **No probabilities into `cross_entropy`:** Passing `ag.softmax(...)` or `ag.sigmoid(...)` into `ag.cross_entropy` / `ag.cross_entropy_from_logits` raises `ValueError` at trace time.

```python
import sleek.autograd as ag

for bad_fn, specs in [
    (lambda a, b: ag.mean_all(a + b), {"a": ((4, 1), "float32"), "b": ((4,), "float32")}),
    (lambda lg, tg: ag.cross_entropy(ag.softmax(lg), tg), {"lg": ((4, 8), "float32"), "tg": ((4,), "int32")}),
]:
    try:
        ag.value_and_grad(bad_fn, specs=specs, argnums=(0,))
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError at CPU trace time")
```

---

## 7. Safe Zero-Pickle Checkpointing (`0`-Bit `CUDAGraph` Resume)

`ag.save_checkpoint` and `ag.load_checkpoint` (or `trainer.save` / `trainer.load`) store raw NumPy arrays (bit-exact `uint16` for `bfloat16`) plus UTF-8 JSON metadata inside a standard `.npz` file and strictly load with `np.load(..., allow_pickle=False)`:

- Safe against untrusted checkpoint files (zero pickle execution).
- Validates parameter names, shapes, and dtypes before modifying state.
- Restores GPU parameters and `AdamW` moments (`m`, `v`, FP32 `master`, bias-correction powers, `lr`, `step_count`) **in-place** without changing device pointer addresses — allowing an already-captured `CUDAGraph` to resume with **`0`-bit diff** and zero recapture.

---

## 8. Pure-CPU Cross-Compilation & Offline Deployment (`SLEEK_AOT_OFFLINE=1`)

Cross-compile every kernel of an `AutogradStep` (including `tcgen05` FlashAttention forward/backward, `micro_steps` gradient accumulation, and `AdamW`) on a CPU-only machine (`CUDA_VISIBLE_DEVICES=""`) and run the resulting relocatable `.so` cache on a bare Blackwell cloud GPU with zero PyTorch, zero CUTLASS, and zero remote compilation:

```text
# On your local CPU laptop/workstation:
grad_specs = step.precompile("sm_100f", micro_steps=4)
ag.AdamW.precompile_kernels(param_specs, grad_specs, target="sm_100f", max_grad_norm=1.0)

# On a bare B200 or B300 host (copy $SLEEK_HOME/cache/aot/sm_100f/ + libcute_dsl_runtime.so):
SLEEK_HOME=/path/to/bundle SLEEK_AOT_OFFLINE=1 SLEEK_DSL_BLOCK=torch python train.py
```

---

## 9. Runnable Showcase (`showcases/08-static-autograd-blackwell`)

Run the end-to-end static autograd showcase on CPU or a local Blackwell GPU with zero PyTorch:

```bash
# Pure CPU (5-line ag.Trainer + full Transformer block with auto-fused add_rms_norm & swiglu)
SLEEK_DSL_BLOCK=torch python showcases/08-static-autograd-blackwell/run.py --backend cpu --mode transformer --show-stats

# Local Blackwell GPU (full Transformer block with sm_120a ag.attention fwd+bwd, auto-fusion, single CUDAGraph, 0 loop allocs)
SLEEK_DSL_BLOCK=torch python showcases/08-static-autograd-blackwell/run.py --backend local --mode transformer --show-stats

# Local Blackwell GPU (multi-layer checkpointed Trainer + token-LM)
SLEEK_DSL_BLOCK=torch python showcases/08-static-autograd-blackwell/run.py --backend local --mode trainer --layers 4 --checkpoint --show-stats
SLEEK_DSL_BLOCK=torch python showcases/08-static-autograd-blackwell/run.py --backend local --mode token-lm --show-stats
```
