# Showcase 1: Your Kernel, Verified

**One command, from an installed Sleek wheel:**

```bash
python showcases/01-your-kernel-verified/run.py
```

What it demonstrates (zero PyTorch, zero copied third-party code in Sleek):
1. **Static Race Audit on an Unmodified Upstream Kernel (`Part A`):** Compiles NVIDIA CUTLASS's unmodified SM120 persistent ping-pong block-scaled GEMM (`dense_blockscaled_gemm_persistent_pingpong.py`) through `sleek.dsl.external.ExternalKernel` and runs `fence_lint`, catching the real missing `fence.proxy.async` before `consumer_release` statically (`lint = "fail"`, `0/N` releases fenced). *(Note: keep this showcase internal until the prepared upstream CUTLASS fix `fix/sm120-pingpong-release-fence` is filed.)*
2. **End-to-End Verification & Guarded Launch (`Part B`):** Registers an external hand-written `@cute.kernel` with a declared `Contract`, pure-NumPy `reference`, and seeded `probe` through `sleek.kernel(external=..., reference=..., probe=...)`; Sleek verifies it with `fence_lint` + its own probe/reference comparison, writes a content-keyed Schema-3 record (`class == "exact"`), launches it through the guarded handle, and prints the deterministic output SHA-256 digest.
3. **SM100/SM103 Production Leg:** See `scripts/run_r23_modal_sm100.py` for verifying unmodified NVIDIA `tcgen05` BF16 and MXFP8 GEMMs on Modal B200/B300 through the exact same `ExternalKernel` + verification record pipeline.
