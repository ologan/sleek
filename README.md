# Sleek

**Verified, zero-spill NVIDIA Blackwell GPU kernels — from a 5-line Python call to a Peled-POR-proved `tcgen05` warp-specialized pipeline.**

Sleek compiles typed GPU kernels (`sleek.dsl`) and audits any Blackwell kernel (`.ptx`, `.cubin`, `.so`, or `.py`) across workstation Blackwell (`sm_120a`, `sm_121a`) and datacenter Blackwell (`sm_100f` B200, `sm_103f`/`sm_103a` B300) built on unpatched CuTe DSL.

- **Zero PyTorch core**: `numpy` is the sole runtime dependency; optional `sleek.torch` bridges directly into PyTorch (`torch.Tensor`, current CUDA stream, `CUDAGraph`, and `torch.compile`) with zero copies.
- **Verified before launch**: static `sleek-ptx` `fence_lint` (Rules 1–6), `0 B` local-memory stack enforcement, Peled-POR explicit-state schedule verification, float64 oracles, and content-keyed Schema-3 records.
- **One program, one digest across Blackwell**: bit-exact deterministic outputs across RTX 5070 Ti (`sm_120a`), B200 (`sm_100f`), and B300 (`sm_103f`), with cheap local-compile / remote-execute `.so` bundles on Modal (`sleek.remote`).

Copyright (c) 2026 OLOGAN Inc. Licensed under the [BSD-3-Clause License](LICENSE).

---

## Five-Line Workflows

### 1. Unified Blackwell Attention (`BlockMask`, `score_mod`, `score_bias`, `key_mask`, & Deterministic Backward)

```python
import sleek
from sleek.dsl.attention import document_block_mask

bm = document_block_mask(cu_seqlens=[0, 317, 1024, 1500, 4096], seq_len=4096)
out = sleek.attention(
    q, k, v,
    block_mask=bm,
    doc_id=doc_id,                                 # exact unaligned document boundaries
    score_mod=lambda s, q, k, h, h_q: s - 0.05 * abs(q - k),
)                                                  # zero-copy sleek.Tensor or torch.Tensor (no PyTorch required)
```

Inside PyTorch, swap `sleek.attention` for `sleek.torch.attention` for full `loss.backward()` across **both** local GeForce/Workstation Blackwell (`sm_120a`/`sm_121a`) and datacenter B200/B300 (`sm_100f`/`sm_103f`, including fused FP32 `dBias` when `score_bias.requires_grad=True`) and `torch.compile(fullgraph=True)` support, alongside drop-in fused `sleek.torch.{rms_norm, add_rms_norm, swiglu, cross_entropy_from_logits}` and differentiable `sleek.torch.wrap_kernel(..., outputs=..., backward=...)`. Inspect any variant, kernel, autograd step (including automatic fusion proofs), or timing report on CPU with `sleek.explain(...)`:

```python
import sleek
import sleek.torch as st

out = st.attention(q, k, v, causal=False, score_bias=pair_bias, key_mask=mask)
```

### 2. Write & Call a Typed `@kernel` in Three Lines

```python
import sleek
from sleek.dsl import BF16, dims, kernel, stdlib

M, N, K = dims(M=None, N=None, K=None)

@kernel(target="sm_120a")
def linear_silu(a: BF16[M, K], b: BF16[N, K]):
    return {"c": BF16(stdlib.silu(a @ b.T))}

fn = sleek.compile(linear_silu)                    # compiles once, caches .so, returns callable
fn(a=a, b=b, c=c)                                  # accepts sleek.Tensor or zero-copy torch.Tensor
```

### 3. Audit Any Blackwell Kernel on CPU (`fence_lint`, `REG`, `STACK`, SASS)

```bash
# Works on raw .ptx (zero CUDA toolkit needed), .cubin/.o/.so, or any .py kernel
python -m sleek audit my_kernel.ptx --target sm_100f
python -m sleek audit my_kernel.py --target sm_100f --modal B200
```

### 4. Prove a Warp-Specialized `tcgen05` Schedule & Emit a Compile-Ready CuTe DSL Skeleton

```python
from sleek.dsl.schedule import auto_attention_schedule

spec = auto_attention_schedule("my_attn", target="sm_100f", head_dim=128)
spec.verify()                                      # 9 static checks + Peled-POR BFS deadlock/race proof
src = spec.emit_skeleton()                         # 1024B SharedStorage, TmemAllocator, setmaxnreg, 0 B stack
```

---

## Install

```bash
# Core runtime (numpy only; requires Python >= 3.11; Python import is `sleek`)
pip install ologan-sleek

# With kernel compiler (unpatched CuTe DSL) and optional Modal runner
pip install "nvidia-cutlass-dsl[cu13]==4.9.0" modal==1.5.3

# Verify installation, active Blackwell GPU, and bundled Schema-3 records
python -m sleek doctor
```

From source (requires Rust + `maturin`):

```bash
maturin develop --release
pip install -e ".[dev]"
```

### Agent Skills

Sleek ships two focused [Agent Skills](https://agentskills.io) — **`sleek-kernels`** (Blackwell `@kernel` DSL, custom attention, CPU static preflight, Modal verification, and `sleek.torch` interop) and **`sleek-autograd-runtime`** (zero-PyTorch static-slab autograd, single-`CUDAGraph` training, AOT cross-compile, arenas, and `sleek.algorithms`). They are published in `.agents/skills/` in this repository and bundled version-locked inside the `ologan-sleek` wheel:

```bash
# Install version-matched skills from the installed wheel into .agents/skills/ (default)
sleek skills install

# Target Claude Code (.claude/skills/), both directories, or user home (~/.agents/skills/ ...)
sleek skills install --claude
sleek skills install --all
sleek skills install --global          # combine with --claude or --all as needed

# Inspect bundled skills or print their installed path inside site-packages
sleek skills list
sleek skills path
```

You can also install them directly from GitHub with the open Skills CLI:

```bash
npx skills add ologan/sleek
```

---

## Blackwell Targets

| Target | Hardware | SMs | Highlights |
| :--- | :--- | ---: | :--- |
| `sm_120a` | RTX 5070 Ti / GeForce Blackwell | 70 | Fast `$0.00` local iteration; BF16, F16, MXFP8, MXFP4, NVFP4, mixed `F8xF4`, full Blackwell Attention forward **and** deterministic 3-kernel backward (`BlockMask`/`score_mod`/`mask_mod`/`doc_id`/`head_bias`/`score_bias` + fused `dBias`/`key_mask`), CUB-parity algorithms, CUDA Graphs |
| `sm_121a` | DGX Spark | 48 | CPU compilation, target planning, static checks, and `sm_121a` attention fwd+bwd emission supported |
| `sm_100f` / `sm_100a` | NVIDIA B200 (CC 10.0) | 148 | Native `tcgen05` 1-CTA / 2-CTA & TMA-multicast GEMM, MoE grouped GEMM (`BF16`/`MXFP8`/`MXFP4`/`NVFP4`), FA4 forward & deterministic backward + sparse `BlockMask` skipping, `0 B` stack |
| `sm_103f` / `sm_103a` | NVIDIA B300 (CC 10.3) | 148 | Zero-recompile `sm_100f` binary portability (`B300 == B200` bit-exact) + native `sm_103f` `tcgen05.ld.red` attention and automatic `sm_103a` block-scaled MMA resolution |

---

## Showcases

Eight runnable showcases walk through Sleek end-to-end (add `--show-stats` to print compile/runtime summaries):

| # | Showcase | What it demonstrates |
| :-: | :--- | :--- |
| 1 | [Your Kernel, Verified](showcases/01-your-kernel-verified/README.md) | Static `fence_lint` race audit on an external kernel + Schema-3 verification and guarded launch |
| 2 | [Desk-to-B200 Portability & Determinism](showcases/02-desk-to-b200/README.md) | Identical `numeric_hash` across `sm_120a` and `sm_100f`, deterministic execution, `B300 == B200` bit-exactness |
| 3 | [Single-CUDA-Graph Dynamic Top-k MoE](showcases/03-dynamic-moe/README.md) | Declarative `sleek.graph` `StepGraph` + `SlabPlan` + single-`CUDAGraph` dynamic BF16 & MXFP8 Top-k MoE |
| 4 | [FlashAttention-4 on Sleek](showcases/04-fa4-on-sleek/README.md) | Clean-room Blackwell `tcgen05` FA4 forward & deterministic backward, Peled-POR proof, zero-PyTorch parity |
| 5 | [Custom Attention Research](showcases/05-custom-attention-research/README.md) | 3-tier reuse (`AttentionVariant`, `auto_attention_schedule`, `ExternalKernel.from_cute`) in one Modal container |
| 6 | [Blackwell Schedule Autotuning](showcases/06-autotune-blackwell/README.md) | CPU-pruned, single-container interleaved CUDA-Graphed autotuning across GEMM & attention schedules |
| 7 | [Blackwell FlexAttention (`BlockMask` + `score_mod`)](showcases/07-flex-attention-blackwell/README.md) | 4-D batched forward & deterministic backward with unaligned `doc_id`, prefix-LM+softcap, 75%-sparse skipping, and `head_bias` |
| 8 | [Static-Slab Autograd on Blackwell](showcases/08-static-autograd-blackwell/README.md) | Zero-PyTorch static-slab autograd, automatic transparent graph fusion (`add_rms_norm`, `swiglu`), full Transformer block (`--mode transformer` with `ag.attention` fwd+bwd), `ag.Trainer`, `ag.checkpoint`, single-`CUDAGraph` training, and safe zero-pickle `.npz` checkpoints |

```bash
# Run Showcase 7 on CPU preflight, local RTX 5070 Ti, or Modal B200/B300
python showcases/07-flex-attention-blackwell/run.py --backend cpu --show-stats
python showcases/07-flex-attention-blackwell/run.py --backend local --show-stats
python showcases/07-flex-attention-blackwell/run.py --backend modal:B200 --backward --show-stats
```

---

## Core Components

- **`sleek` (`crates/sleek-native`, `python/sleek/`)**: Rust/PyO3 CUDA Driver runtime (`Tensor` with `StaticAddress` `address_pinned`, streams, events, `CUDAGraph` + CUDA 13.5 `GraphBuilder` / `memcpy_batch` / `CONDITIONAL` / PDL edges / `device_updatable` nodes, `sleek.cuda.time_graph`, `DLPack 1.0+`, L2 persistence windows, `safetensors` I/O), unified `sleek.attention(...)`, polymorphic `sleek.explain(...)`, zero-friction `sleek.compile(..., use_tuned=True)`, unified `sleek.kernel(...)`, and CLI (`doctor`, `audit`, `inspect`, `explain`, `build`, `run`, `verify`, `bench`, `compare`, `tune`, `batch`, `init`, `cache`, `spend`, `skills`).
- **`sleek.torch` (optional)**: Zero-copy PyTorch bridge (`attention`, `rms_norm`, `add_rms_norm`, `swiglu`, `cross_entropy_from_logits`, and differentiable `wrap_kernel`) registered via `torch.library.custom_op` + `register_fake` + `register_autograd`, keeping PyTorch's active CUDA stream and `CUDAGraph` capture intact while core `sleek` stays 100% torch-free.
- **`sleek.dsl`**: Three-layer pure-Python compiler (Language & Graph -> Plan -> Emit) with `AttentionVariant`, `BlockMask`, symbolic `score_mod`/`mask_mod`, `Tcgen05Spec` Peled-POR verifier + `emit_skeleton()`, `sleek-ptx` `fence_lint`, float64 oracles, and two-file plan locks.
- **`sleek.algorithms`**: Graph-safe device-wide parallel primitives (`reduce`, `scan` incl. WarpSpeed TMA, `select`, `partition`, `rle`/`reduce_by_key`/`scan_by_key`, `histogram`, `radix_sort`, `batched_topk`, `segmented_radix_sort`).
- **`sleek.graph` & `sleek.models`**: Declarative `StepGraph` + `SlabPlan` transient memory planner, single-`CUDAGraph` executor, **Parameterized Dynamic-Shape CUDA Graphs** (`ParameterizedGraph`, `SymInt`/`SymPtr`, liveness arena vs caching allocator, progressive runtime chunking, Tier 1–3 multi-backend integration incl. `cuTensorMapReplaceAddress` TMA patching & dual-capture fallback), and torch-free Transformer inference/training building blocks.
- **`sleek.remote`**: Local CPU AOT compile -> content-addressed `.so` cache -> zero-compile remote execution on Modal (`B200`, `B300`, `H100`, `L4`) with hard `BudgetLedger` USD caps.
- **`crates/sleek-host-verify`**: Standalone zero-Python Rust CLI host loading Sleek `.so`/`.h`/`.manifest.json` artifacts directly over `dlopen` + CUDA Driver API.

---

## Documentation

- [docs/quickstart.md](docs/quickstart.md) — installation, `sleek.compile`, `sleek.torch`, `sleek audit`, and examples
- [docs/GUARANTEES.md](docs/GUARANTEES.md) — verification, determinism, concurrency, and runtime contract guarantees
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — package layers, compiler pipeline, and Blackwell target tiers
- [docs/DESIGN-PRINCIPLES.md](docs/DESIGN-PRINCIPLES.md) — design laws and automated enforcement index
- [docs/guides/parameterized-graphs.md](docs/guides/parameterized-graphs.md) — Parameterized Dynamic-Shape CUDA Graphs (`SymInt`/`SymPtr`, liveness arena, progressive chunking) & CUDA 13.5 graph features
- [docs/api-v1.md](docs/api-v1.md) — runtime API contract (tensors, streams, graphs, DLPack, I/O)
- [docs/dsl/README.md](docs/dsl/README.md) — `sleek.dsl` overview, verification, and external kernel workflow
- [docs/dsl/STATUS.md](docs/dsl/STATUS.md) — verified catalog status, B200/B300 performance, and plan provenance
- [docs/dsl/LIMITS.md](docs/dsl/LIMITS.md) — scope boundaries, CUTLASS capability matrix, and open issues
- [docs/dsl/ALGORITHMS.md](docs/dsl/ALGORITHMS.md) — `sleek.algorithms` architecture and CUB parity
- [docs/dsl/FORMATS.md](docs/dsl/FORMATS.md) — block-scaled MXFP8 / MXFP4 / NVFP4 specifications
- [docs/dsl/LICENSING.md](docs/dsl/LICENSING.md) — per-file origin and third-party notices

---

## Acknowledgements

Sleek builds on and learns from the open GPU systems community, in particular:

- **[NVIDIA CUTLASS & CuTe DSL](https://github.com/NVIDIA/cutlass)** and the NVIDIA PTX ISA, which power Sleek's kernel compilation back end and synchronisation rules.
- **[FlashAttention](https://github.com/Dao-AILab/flash-attention)** and **[QuACK](https://github.com/Dao-AILab/quack)** (Dao Lab) — Sleek is written clean-room without copying their code, yet owes a debt to them and rides in their wake: their open Blackwell kernel engineering set the algorithmic, structural, and performance bar we learn from and measure against.
- **[PyTorch](https://pytorch.org/)**, whose tensor semantics (`shape`, `stride()`, `dtype`, views, `copy_`, `to`, `fill_`) Sleek adopts for familiarity and interoperates with at zero copy over DLPack.

See the full credits (including DLPack, Apache TVM-FFI, NumPy, `safetensors`, Rust/PyO3/Maturin, and ThunderKittens) at [ologan.com/acknowledgements](https://ologan.com/acknowledgements/).
