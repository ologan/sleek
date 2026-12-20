# Showcase 1: Your Kernel, Verified

**One command, from an installed Sleek wheel:**

```bash
python showcases/01-your-kernel-verified/run.py
```

What it demonstrates (zero PyTorch, zero copied third-party code in Sleek):
1. **Static Race Audit on an External Kernel (`Part A`):** When `CUTEDSL_EXAMPLES` points to a local NVIDIA CUTLASS checkout, compiles its SM120 persistent ping-pong block-scaled GEMM example (`dense_blockscaled_gemm_persistent_pingpong.py`) through `sleek.dsl.external.ExternalKernel` and runs `fence_lint`, demonstrating static missing-fence detection (`lint = "fail"`, `0/N` releases fenced). Skips cleanly when `CUTEDSL_EXAMPLES` is unset.
2. **End-to-End Verification & Guarded Launch (`Part B`):** Registers an external hand-written `@cute.kernel` with a declared `Contract`, pure-NumPy `reference`, and seeded `probe` through `sleek.kernel(external=..., reference=..., probe=...)`; Sleek verifies it with `fence_lint` + its own probe/reference comparison, writes a content-keyed Schema-3 record (`class == "exact"`), launches it through the guarded handle, and prints the deterministic output SHA-256 digest.
