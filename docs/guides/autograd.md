# Static Autograd & Zero-Allocation Training (`sleek.autograd`)

`sleek.autograd` brings composable reverse-mode automatic differentiation to Sleek with **zero PyTorch dependency**, **zero hidden global tape**, and **zero per-step GPU memory allocations**.

Every training step is traced once on CPU into a static `StepGraph`, packed into a minimum-VRAM `SlabPlan` (reusing transient activation and gradient buffers across non-overlapping lifetimes with optional `0xA5` poison verification), lowered to cached Blackwell `@kernel`s and zero-spill pure-PTX kernels, and captured into a single `CUDAGraph` alongside `AdamW`.

---

## 1. Quickstart with `ag.Trainer`

`ag.Trainer` wires `value_and_grad`, GPU lowering, static-slab planning, `AdamW` (with FP32 master weights or masterless BF16 stochastic rounding, global gradient-norm clipping, and cosine/WSD LR schedules), `CUDAGraph` capture, micro-batch gradient accumulation, optional NUMA-local initialization, and safe zero-pickle `.npz` checkpoints into one transparent helper.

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
| **Linear & Matmul** | `matmul(a, b)`, `linear(x, w, bias=None)`, `mxfp8_linear(x, w, bias=None)` | Blackwell BF16 and OCP MXFP8 (`E4M3` + `UE8M0` block-32) Tensor Core GEMMs (`tcgen05` on B200/B300, warp MMA on RTX 50xx) with exact BF16/FP32/MXFP8 backward and wave-optimal Split-K `dW` |
| **Normalization** | `rms_norm(x, w, eps=1e-5)`, `add_rms_norm(x, residual, w, eps=1e-5)`, `layer_norm(x, w, b=None, eps=1e-5)`, `add_layer_norm(x, residual, w, b=None, eps=1e-5)` | 256-bit vectorized single-pass PTX forward & backward (`dx`, `dw`, `db`) with cached `rstd`/`mean` stats, fused residual-add variants, and fused `norm -> MX8` emission when feeding `mxfp8_linear` |
| **Activations & MLP** | `relu`, `relu2`, `silu`, `gelu(x, approximate="tanh"\|"none")`, `gelu_tanh`, `sigmoid`, `tanh`, `swiglu(g, u)` | Fused forward/VJP; `gelu_tanh` and `swiglu` fuse directly into row-major MX8 quantization when feeding `mxfp8_linear` |
| **Positional, QKV & Token** | `rope(x, cos, sin)`, `rope_cos_sin(seq_len, head_dim, theta=10000.0)`, `qkv_split_transpose(qkv, n_heads, n_kv_heads=None)`, `embedding(table, ids, offsets=..., pos=...)`, `prepare_embedding_segments(ids, vocab)` | `rope` supports 2-D, 3-D, and 4-D tensors (`rope(dy, cos, -sin)` inverse rotation backward); `qkv_split_transpose` fuses QKV split + `(B, T, H, D) -> (B, H, T, D)` transpose for MHA/GQA; `embedding` uses deterministic CSR segment-sum backward (`ex.segsum`) |
| **Attention & Sequence** | `attention(q, k, v, causal=None, score_mod=..., mask_mod=..., block_mask=..., ...)`, `mamba2_ssd_chunk_scan(...)`, `causal_conv1d(...)`, `gated_ema_scan(...)` | Unified Blackwell attention (`sm_120a`/`sm_121a` warp-MMA & `sm_100f`/`sm_103f` `tcgen05` fwd **and** deterministic 3-kernel bwd: causal/GQA, sliding window, softcap, ALiBi, sinks, `score_mod`/`mask_mod`, CSR `BlockMask`) plus pure-PTX Blackwell SSM, causal 1-D conv, and gated EMA scans |
| **Losses & Reductions** | `softmax(x, axis=-1)`, `cross_entropy(logits, targets)`, `linear_cross_entropy(hidden, weight, targets, ...)`, `linear_logprobs(...)`, `mse_loss(pred, target)`, `sum_all`, `mean_all`, `sum_last`, `mean_last` | Fused numerically-stable row softmax, online LSE cross-entropy from raw logits (rejects `softmax`/`sigmoid` inputs at CPU trace time), and chunked fused `linear_cross_entropy` avoiding `[M, V]` logit & `d_logits` materialization (supports `chunk_size="auto"`, `ignore_index`, `label_smoothing`, `z_loss`, `softcap`, `valid_vocab`, and `recompute_logits`) |
| **Elementwise & Shape** | `add`, `sub`, `mul`, `div`, `neg`, `scale`, `exp`, `log`, `reshape`, `transpose(x, dim0, dim1)`, `gather_rows`, `segment_broadcast`, `pad_channels`, `slice_channels`, `l2_normalize`, `causal_shift`, `stop_gradient`, `+ - * /` | `transpose` lowers axis swaps preserving the innermost dim (e.g. `[B, T, H, D] <-> [B, H, T, D]`) to zero-alloc coalesced GPU gathers; plus `ag.region(name, recompute=...)` / `ag.checkpoint(fn, *args, name=..., recompute=...)`, `ag.custom_vjp(..., fwd_gpu=..., bwd_gpu=..., deterministic=...)`, and stateless counter RNG keys (`ag.rng_key`, `ag.fold_in`, `ag.split_key`) |

---

## 3b. MXFP8-Hybrid Linear, Fused Activation -> MX8, Wave-Optimal Split-K `dW`, & Padded-Vocab `linear_cross_entropy`

### MXFP8-Hybrid Linear (`ag.mxfp8_linear`) & Fused Producer Quantization

`ag.mxfp8_linear(x, weight, bias=None)` runs OCP MXFP8 (`E4M3` codes + `UE8M0` block-32 scales) across forward, `dX`, and `dW` on Blackwell whenever `x` and `weight` are 2-D `bfloat16` tensors with `M`, `N`, and `K` positive multiples of `32` (and transparently delegates to `ag.linear` otherwise):

- **Exact MXFP8 backward:** Forward quantizes `X` and `W` along `K`; `dX` quantizes `dY` row-wise and `W` column-wise; `dW` quantizes `dY` and `X` column-wise — matching the exact NumPy MXFP8 quantize-dequantize reference used by CPU `step.check_grad(...)`.
- **Fused producer -> MX8 emission:** When `rms_norm`, `add_rms_norm`, `layer_norm`, `add_layer_norm`, `gelu(..., approximate="tanh")` / `gelu_tanh`, or `swiglu` feeds directly into `mxfp8_linear`, Sleek lowers a single-pass pure-PTX kernel that produces the BF16 activation (when needed for backward or residual skips) and the row-quantized MX8 codes + UE8M0 scales in one HBM sweep, avoiding an extra full-tensor quantization round-trip.

### Wave-Optimal Split-K `dW`

In Transformer backward passes, weight-gradient (`dW = dY^T @ X`) GEMMs often have relatively small `(M_out, N_out)` compared to a long reduction dimension `K_red = B * T`, leaving datacenter GPUs under-occupied without Split-K. Sleek automatically selects a wave-optimal Split-K slice count `S in [1, 8]` for both BF16 `linear` and `mxfp8_linear` `dW` GEMMs:

- Queries the live GPU SM count via `sleek.ptx.resolve_sm_count` (or the target device record in `Trainer.plan_memory`), adapting automatically to 148-SM B200 / B300 SXM6 AC, 160-SM nominal B300, and 70-SM RTX 5070 Ti without hardcoded SKU constants.
- Sizes `S <= floor(target_clusters / clusters_mn)` against `target_clusters = num_sms // cta_group` (`256×256×64` BF16 / `256×128×128` MXFP8 2-CTA clusters on `sm_10x`; `128×128` 1-CTA tiles on `sm_12x`), requiring `>= 4` K-tiles per slice so Split-K fills a single wave with zero tail-wave quantization penalty and reduces partials deterministically via vectorized PTX.
- Set `SLEEK_AUTOGRAD_DW_SPLITK=0` to disable Split-K `dW` for controlled A/B benchmarking.

### Padded-Vocab & Memory/Compute Tradeoffs in `ag.linear_cross_entropy`

`ag.linear_cross_entropy(hidden, weight, targets, ...)` supports two key production LM-head knobs:

- **`valid_vocab`:** For Tensor-Core-padded vocabularies (e.g., `valid_vocab=50257` inside a `V=50304` weight matrix), columns in `[valid_vocab, V)` are excluded from softmax, log-sum-exp, and label smoothing, and `d_weight[valid_vocab:]` is guaranteed identically zero.
- **`recompute_logits`:** Defaults to `True`, recomputing `[B_c, V]` logit chunks during backward so peak scratch stays bounded to one `[B_c, V]` BF16 slice. Set `recompute_logits=False` when VRAM headroom allows retaining the `[M, V]` BF16 forward logits slab and overwriting it in-place with `d_logits` during backward, eliminating the backward logit GEMM entirely.

You can validate MXFP8 linear, padded-vocab `linear_cross_entropy`, and `$0.00` datacenter VRAM planning purely on CPU:

```python
import sleek.autograd as ag

M, D, H, V_PAD, V_VALID = 64, 64, 128, 128, 100

def lm_loss(x, targets, w_fc1, w_fc2, w_lm):
    h = ag.gelu(ag.mxfp8_linear(x, w_fc1), approximate="tanh")
    y = ag.mxfp8_linear(h, w_fc2)
    return ag.linear_cross_entropy(
        y, w_lm, targets, valid_vocab=V_VALID, recompute_logits=True
    )

plan = ag.Trainer.plan_memory(
    lm_loss,
    param_specs={
        "w_fc1": ((H, D), "bfloat16"),
        "w_fc2": ((D, H), "bfloat16"),
        "w_lm": ((V_PAD, D), "bfloat16"),
    },
    batch_specs={"x": ((M, D), "bfloat16"), "targets": ((M,), "int32")},
    device="b200",
    optimizer="adamw_sr",
    micro_steps=4,
    single_graph_micro_steps=True,
)
assert plan["fits"] and plan["cuda_graph_private_pool_bytes"] == 0
assert plan["total_accounted_bytes"] > 0
```

---

## 4. Micro-Batch Gradient Accumulation (`micro_steps > 1`) & Single-`CUDAGraph` Execution

Large effective batch sizes run with **zero per-step allocations** using ONE static 16-byte-aligned FP32 accumulator `Arena`, a 1-launch PDL multi-tensor gradient accumulator (`mt_grad_accum`), and GPU-side scalar loss accumulation (zero per-micro-step host syncs):

1. **Default two-graph mode (`single_graph_micro_steps=False`):** Captures two uploaded `CUDAGraph`s:
   - **Accumulate graph (`runner.accum_step()`):** `[forward + backward + mt_grad_accum + loss_accum]` (replayed `K` times, reusing one batch-slot set).
   - **Apply graph (`runner.apply_accum()`):** `[optional DDP + AdamW.step(accum, scale=1/K) + optional post_step_fn + zero_accum + loss_finalize]`.
2. **Single-`CUDAGraph` mode (`single_graph_micro_steps=True`):** Pass `ag.Trainer(..., micro_steps=K, single_graph_micro_steps=True)` (or call `runner.capture_single_accum_step(opt, micro_batch_slots=...)` directly) to pre-allocate `K` static GPU batch-slot sets and capture **all `K` micro-steps + DDP + optimizer update + accumulator reset into ONE uploaded `CUDAGraph`** (`runner.full_accum_graph`). Each `trainer.step([b_0, ..., b_{K-1}])` stages all `K` micro-batches into their slots and issues a single `cuGraphLaunch`, eliminating all `K` host graph-launch boundaries. `Trainer.plan_memory(..., micro_steps=K, single_graph_micro_steps=True)` includes the exact `K - 1` extra batch-slot bytes in its VRAM budget.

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

## 5b. CUDA Graph Observability, `Trainer.plan_memory()`, NUMA-Local Init & Green Contexts

- **100% VRAM accounting & `$0.00` CPU hero-run planning (`Trainer.plan_memory()`):** `trainer.summary()` returns a structured dict breaking down every GPU byte (`params_bytes`, `grads_bytes`, `loss_bytes`, `aux_bytes`, `static_inputs_bytes`, `batch_slots_bytes`, `slab_peak_bytes`, `optimizer_state_bytes`, `accum_arena_bytes`, `ddp_bucket_bytes`, and `cuda_graph_private_pool_bytes = 0`), while `trainer.explain()` prints a human-readable report combining the VRAM breakdown and liveness peak. Predict any datacenter Blackwell run on a laptop CPU with `ag.Trainer.plan_memory(..., device="b200")` (powered by nominal presets in `sleek.memory_plan.device_preset("b200" | "b300" | "rtx6000pro" | "rtx5090" | "rtx5070ti")`, or pass a live `memory_plan.device_record()`). `plan_memory()` runs the exact GPU-lowered `SlabPlan` (including `_lce_buf`, FlashAttention, MXFP8, Split-K `dW`, and `single_graph_micro_steps` batch-slot scratches) without compiling kernels or touching CUDA, checks `fits` / `headroom_bytes`, and emits guard warnings (for example, BF16 weights with `master_weights=False` and `stochastic_rounding=False`).
- **Named CUDA graph regions, DOT export & optional NVTX:** `StepGraphRunner` and `GpuAutogradRunner` automatically wrap named regions and phases (`fwd/layer_0`, `recompute/layer_0`, `bwd/layer_0`, `adamw_step`) in `sleek.cuda.graph_region(...)` during capture. Inspect `g.regions`, `g.explain()`, and `g.to_dict()` in Python, export Graphviz topologies via `g.debug_dot("step.dot", verbose=True)` (`cuGraphDebugDotPrint`), and automatically emit NVTX ranges for `nsys profile --trace=cuda,nvtx --cuda-graph-trace=node` when `nvtx` or `libnvToolsExt.so.1` is installed.
- **Bit-exact eager-vs-graph parity, region profiling & Perfetto trace export:** Call `trainer.verify_graph_parity(batch)` to zero GPU output buffers between an eager step and a captured `CUDAGraph` replay and confirm `0`-bit diff across loss and every gradient without mutating parameters (`report.explain()` / `report.to_dict()`). Call `trainer.runner.profile_regions()` to measure per-region CUDA-event latencies vs. full `replay_n` launch savings, or export a Chrome/Perfetto JSON timeline with `trainer.export_chrome_trace("step.json", profile=True)` (wrapping `runner.export_chrome_trace(...)` / `CUDAGraph.export_chrome_trace(...)`). Set `SLEEK_LINEINFO=1` during compilation to forward `CUTE_DSL_LINEINFO=1` for Nsight Compute (`ncu`) source correlation.
- **NUMA-local initialization (`sleek.numa.apply()` / `SLEEK_NUMA_AUTO=1` / `Trainer(..., numa_bind=...)`):** On multi-socket or multi-die Linux servers, bind host threads and pinned batch-staging pools to the target GPU's PCIe-local NUMA node before CUDA context creation so host-to-device DMA and checkpoint I/O stay off cross-socket links. Call `sleek.numa.apply()` at startup, launch under `sleek numa exec --role gpu -- ...` or `SLEEK_NUMA_AUTO=1`, or pass `numa_bind=True` to `ag.Trainer(...)`. See [docs/guides/numa.md](numa.md) for full details.
- **CUDA 13.5 `MEMCPY_BATCH`, `post_step_fn`, `locality_domain`, `green_ctx`, & `TrainerRuntimeConfig`:**
  - When a CUDA 13.5 driver exposes `MEMCPY_BATCH` (`sleek.cuda.graph_capabilities()["memcpy_batch"]`), `ag.Trainer` automatically batches multi-tensor device-to-slot copies into a single `sleek.cuda.memcpy_batch(...)` submission on every `trainer.step(batch)`.
  - Pass `post_step_fn=...` to `ag.Trainer(...)` or `runner.capture_train_step(opt, post_step_fn=...)` / `capture_accum_step(...)` to capture zero-allocation post-optimizer work (such as weight retraction, norm projection, or EMA updates) directly inside the same single `CUDAGraph`.
  - Pass `locality_domain=d` or `green_ctx=gc` (or bundle runtime execution knobs in `ag.TrainerRuntimeConfig`) to `ag.Trainer(...)`, `ag.AdamW(...)`, or any `ag.StaticArenaOptimizer` subclass to co-locate optimizer state arenas and training streams on a specific CUDA 13.5 locality domain / `GreenContext` (see [CUDA_135_LOCALITY_AND_PTX95.md](../dsl/CUDA_135_LOCALITY_AND_PTX95.md)).

---

## 5c. Optimizers: Masterless BF16-SR `AdamW`, `StaticArenaOptimizer`, & `sleek.quant`

Alongside standard FP32-master `ag.AdamW`, `sleek.autograd` ships masterless BF16 stochastic-rounding `AdamW` (also exposed under `sleek.torch.AdamW`) and the public `ag.StaticArenaOptimizer` base class for building custom single-`CUDAGraph`-capturable Blackwell optimizers:

- **Masterless BF16-SR `ag.AdamW(params, master_weights=False, stochastic_rounding=True)` (`optimizer="adamw_sr"`):** eliminates FP32 shadow master weights (`-4 B/param`, `8 B/param` vs `12 B/param`) while retaining unbiased BF16 parameter updates via stochastic rounding driven by a deterministic counter-based `lowbias32` PRNG and pure-PTX GPU `tick_u32` (zero host syncs).
- **Hardware vs portable stochastic rounding (`0 B` spills, `sleek.quant`):** `sleek.quant` provides the reusable Layer-2 primitives (`NF4_CODEBOOK`, `supports_hw_bf16_sr`, `lowbias32_np`, `sr_f32_to_bf16_u16_np`, and `0 B`-spill PTX emitters `emit_ptx_{lowbias32,decode16,bracket16,bf16_round,load_elem,store_param}`). Automatically emits native hardware `cvt.rs.bf16x2.f32` on arch-specific datacenter Blackwell (`sm_100a` / `sm_103a`) and exact IEEE-safe software bit-addition SR (`(bits + (r16 & 0xFFFF)) >> 16`) on portable `sm_100f` / `sm_103f` and workstation `sm_120a` / `sm_121a`.
- **Custom optimizers via `ag.StaticArenaOptimizer` & `ag.Trainer`:** Subclass `ag.StaticArenaOptimizer` to inherit static 16-byte-aligned scalar arenas, fused GPU L2 gradient-norm clipping, `tick_u32`, `set_lr`, `grad_norm`, `locality_domain`, and `CUDAGraph`-safe checkpointing. Pass an instance (`optimizer=my_opt`) or a factory (`optimizer=lambda params: MyOpt(params, ...)`) directly to `ag.Trainer(...)`, and pass `optimizer=MyOpt` or `optimizer_state_bytes_per_param=...` to `ag.Trainer.plan_memory(...)`. For an end-to-end 4-bit quantized optimizer (`~1.0625 B/param`, `11.3×` state compression) built on these exact public APIs, see [`sleek-experiments/zipsr-adamw/`](https://github.com/ologan/sleek-experiments/tree/main/zipsr-adamw).

---

## 5d. Transparent Static Graph Fusion (`optimize=True` by Default)

Unlike opaque JIT compilers that spend minutes guessing at dynamic fusions, `sleek.autograd` runs a `< 2 ms` deterministic algebraic fusion pass (`sleek.autograd._opt`) at CPU trace time before building the `SlabPlan` — and prints every applied rewrite and estimated slab savings in `sleek.explain(step)` / `step.optimizations`:

- **`fuse_add_rms_norm`:** `h = x + r; y = ag.rms_norm(h, w)` (including reshape-bridged 3-D -> 2-D forms) automatically fuses into `ag.add_rms_norm(x, r, w)` even when the residual sum `h` is also consumed downstream by a skip connection.
- **`fuse_add_layer_norm`:** `h = x + r; y = ag.layer_norm(h, w[, b])` (including reshape-bridged forms) automatically fuses into `ag.add_layer_norm(x, r, w[, b])`.
- **`fuse_swiglu`:** `ag.silu(g) * u` (or `u * ag.silu(g)`) automatically fuses into `ag.swiglu(g, u)`, dropping the `silu` activation tensor from the static slab.
- **`fold_scale_scale`:** folds consecutive single-use `scale`/`neg` chains.
- **`fuse_linear_cross_entropy`:** automatically fuses `ag.cross_entropy(ag.linear(h, w), targets)` into chunked `ag.linear_cross_entropy(h, w, targets, chunk_size="auto")` for large-vocabulary BF16 heads (`V >= 2048`, `M >= 64`, no bias, single-use logits), eliminating `[M, V]` logits and `[M, V]` `d_logits` from the static slab. You can also call `ag.linear_cross_entropy(...)` explicitly to configure `chunk_size`, `ignore_index`, `label_smoothing`, `z_loss`, `softcap`, `valid_vocab`, or `recompute_logits`.
- **`dce_unused_op`:** eliminates pure ops whose outputs never reach the loss.
- **Strict scope & opt-out:** never fuses across `ag.region` / `ag.checkpoint` boundaries; pass `optimize=False` to `ag.value_and_grad(...)` or `ag.Trainer(...)` for exact A/B comparison.

---

## 6. Guardrails by Design (CPU Trace-Time Checks)

Because `sleek.autograd` traces a static step graph on CPU before allocating GPU memory, common silent dynamic-autograd footguns are caught up front or eliminated structurally:

- **No forgotten `zero_grad()` or `loss.item()` tape leaks:** `ag.Trainer` owns and overwrites its static gradient slabs every step (accumulation requires explicit `micro_steps=K`), returns plain Python `float` losses, and holds no dynamic tape on tensors.
- **No silent in-place history corruption or `eval()` / `no_grad()` split:** `Var` handles are immutable SSA values (buffer aliasing belongs exclusively to `SlabPlan`, verifiable with `poison_freed=True`), and training plans (`ag.Trainer`) are separate from stateless compiled kernels.
- **Disconnected parameters fail loudly:** `ag.Trainer` verifies that every tensor in `params` contributes to the traced loss (pass `allow_unused_params=True` only when intentionally skipping a parameter).
- **No silent outer-product broadcasts:** `(N, 1) + (N,) -> (N, N)` raises `ValueError` at trace time (standard bias/row broadcasts like `(M, N) + (N,) -> (M, N)` remain allowed).
- **No probabilities into `cross_entropy`:** Passing `ag.softmax(...)` or `ag.sigmoid(...)` into `ag.cross_entropy` raises `ValueError` at trace time.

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
