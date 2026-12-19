# Your First Verified Kernel

This guide walks through writing a custom typed Sleek kernel, inspecting its plan and mathform on CPU, checking its
PTX statically, and executing it with a Schema-3 verification record.

## 1. Scaffold or Define a Typed Kernel (CPU-Only, Zero PyTorch)

You can scaffold a ready-to-run starter for any Blackwell family with `sleek init {gemm|fused|attention|external} my_kernel.py`, or write a typed `@kernel` file directly (e.g., `affine_bf16.py`):

```python title="affine_bf16.py"
from sleek.dsl import BF16, F32, dims, f32, kernel
from sleek.dsl import make_plan

R, C = dims(R=1, C=1)

@kernel(target="sm_120a")
def affine_bf16(x: BF16[R, C], scale: F32[C], bias: F32[C]):
    return {"y": BF16(f32(x) * scale + bias)}

plan = make_plan(affine_bf16)
print("program:", affine_bf16.name, "numeric_hash:", plan.numeric_hash())
```

You can also inspect any shipped catalog program across multiple Blackwell targets purely on CPU — no CUDA driver, no
compiler, and no PyTorch required:

```python
from sleek.dsl._core.catalog import load_catalog
from sleek.dsl import make_plan

cat = load_catalog()
p120 = cat.program("bf16_gemm")
p120.target = "sm_120a"
p100 = cat.program("bf16_gemm")
p100.target = "sm_100f"

pl120 = make_plan(p120)
pl100 = make_plan(p100)
assert pl120.numeric_hash() == pl100.numeric_hash()
print("bf16_gemm numeric_hash (sm_120a == sm_100f):", pl120.numeric_hash())
```

## 2. Inspect the Plan & Mathform

Before compiling or touching a GPU, inspect every derived and arbitrary choice Sleek makes for either your own file or
any shipped catalog program:

```bash
sleek explain affine_bf16.py --target sm_100f
sleek explain bf16_gemm --target sm_100f
sleek explain bf16_gemm --target sm_120a
```

If a file defines multiple `@kernel` programs, pick one explicitly with `affine_bf16.py:affine_bf16`.

## 3. Preflight, Autotune & Run Anywhere

Run static CPU preflight (`REG`, `STACK` spill check, `sleek-ptx` fence lint, `GLIBC <= 2.39`), autotune legal schedules in ONE container (saving the winner to local `TuneCache`), and run or verify on either your local GPU (`$0.00`) or Modal (`B200` / `B300`):

```bash
sleek inspect affine_bf16.py --target sm_100f
sleek verify affine_bf16.py --backend local --write-record
sleek tune affine_bf16.py --backend local
sleek bench affine_bf16.py --backend local --use-tuned
sleek verify affine_bf16.py --backend modal:B200 --max-usd 0.50 --write-record
sleek bench affine_bf16.py --backend modal:B300 --target sm_100f --max-usd 0.50
```

See [Iterate on Blackwell B200 / B300 with `.so` Bundles & Modal](remote-modal.md) for batched sessions, cache
inspection (`sleek cache`), spend tracking (`sleek spend`), and spend guardrails.
