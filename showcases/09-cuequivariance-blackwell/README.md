# Showcase 09 — Zero-PyTorch Blackwell Equivariance Ops Suite (`sleek.equivariance`)

Demonstrates all four clean-room Sleek `cuEquivariance` / AlphaFold3 / Boltz-1 / MACE primitives on NVIDIA Blackwell (`sm_120a`, `sm_100f`, `sm_103f`) with **zero PyTorch dependency** (`SLEEK_DSL_BLOCK=torch` clean), **`0 B` stack spills**, and **bit-exact deterministic** execution:

1. **Real Spherical Harmonics (`spherical_harmonics` / `spherical_harmonics_backward`):** fused register-only $Y_\ell^m$ evaluation for $\ell_{\max} \in \{0, 1, 2, 3, 4\}$ (up to 25 components), `CUDAGraph`-capturable forward and analytic backward.
2. **Sparse Clebsch-Gordan Tensor Products (`SegmentedTensorProduct`, `ChannelWiseTensorProduct`, `o3_clebsch_gordan`):** clean-room sparse Clebsch-Gordan compiler generating zero-spill forward and backward PTX kernels across arbitrary irrep paths (e.g. $\ell=(0,1,2) \times (0,1,2) \to (0,1,2)$) with CPU static preflight (`tp.inspect(dt=..., target=...)`).
3. **Triangle Multiplicative Update (`triangle_multiplicative_update` / `triangle_multiplicative_update_backward`):** outgoing and incoming fused Blackwell Tensor Core pair contractions (`BF16`) with analytic backward.
4. **Attention with Pair Bias (`attention_pair_bias` / `attention_pair_bias_backward`):** zero-copy 5-D $M$-replica diffusion broadcast sharing a single `[B, N, N, D_z]` pair bias across $M$ replicas without materializing `[B, M, H, N, N]` expanded bias tensors, paired with fused FP32 `dBias` backward.

## What It Proves

- **Pure-CPU multi-target preflight (`--cpu-only`, `$0.00`):** compiles and inspects the sparse Clebsch-Gordan tensor product kernels across `sm_120a`, `sm_100f`, and `sm_103f`, verifying `0 B` local-memory stack spills on every target without touching a GPU.
- **Zero-PyTorch GPU execution & CUDA Graphs:** times `spherical_harmonics` and `ChannelWiseTensorProduct` inside zero-allocation `sleek.cuda.time_graph` replays, runs fused Tensor Core `triangle_multiplicative_update`, and executes zero-copy 5-D $M$-replica `attention_pair_bias` reporting avoided bias-expansion VRAM.
- **Drop-in PyTorch interop (`sleek.torch`):** all four primitives are also exposed as differentiable, `torch.compile(fullgraph=True)`-compatible `torch.library.custom_op` wrappers via `sleek.torch.{spherical_harmonics, segmented_tensor_product, triangle_multiplicative_update, attention_pair_bias}`.

## Run

```bash
# Pure-CPU static preflight across sm_120a, sm_100f, sm_103f ($0.00, zero PyTorch)
SLEEK_DSL_BLOCK=torch python showcases/09-cuequivariance-blackwell/run.py --cpu-only

# Full local Blackwell GPU execution & CUDAGraph timings (zero PyTorch)
SLEEK_DSL_BLOCK=torch python showcases/09-cuequivariance-blackwell/run.py
```
