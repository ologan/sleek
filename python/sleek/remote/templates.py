# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Starter templates for ``sleek init <gemm|fused|attention|external|autograd> <path>``."""
from __future__ import annotations

from pathlib import Path

GEMM_TEMPLATE = '''\
# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Typed Blackwell GEMM + fused epilogue (@kernel) reusing Sleek's sm_120a & sm_100f/sm_103f pipelines.

CPU-only plan & preflight ($0.00):
    sleek explain {filename} --target sm_100f
    sleek inspect {filename} --target sm_100f

Verify & autotune on local desk GPU ($0.00) or ONE Modal B200 container (~$0.05):
    sleek verify {filename} --backend local
    sleek tune {filename} --backend modal:B200 --max-usd 0.50
    sleek bench {filename} --backend modal:B200 --use-tuned --max-usd 0.50
"""
from sleek.dsl import BF16, dims, f32, gelu, kernel

M, N, K = dims(M=None, N=None, K=None)


@kernel(name="{stem}", target="sm_100f")
def program(a: BF16[M, K], b: BF16[N, K], r: BF16[M, N]):
    return {{"c": BF16(gelu(a @ b.T) + f32(r))}}
'''

FUSED_TEMPLATE = '''\
# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Typed Blackwell fused row-wise kernel (@kernel) reusing Sleek's row/norm codegen & oracle.

CPU-only plan & preflight ($0.00):
    sleek explain {filename} --target sm_100f
    sleek inspect {filename} --target sm_100f

Verify & autotune on local desk GPU ($0.00) or Modal B200 (~$0.05):
    sleek verify {filename} --backend local
    sleek tune {filename} --backend local
"""
from sleek.dsl import BF16, F32, dims, ex, kernel

M, C = dims(M=None, C=None)


@kernel(name="{stem}", target="sm_100f")
def program(x: BF16[M, C], gamma: F32[C], eps: F32.scalar):
    rstd = ex.rsqrt(ex.mean(x * x, axis=-1) + eps)
    return {{"y": BF16(x * rstd * gamma), "rstd": F32(rstd)}}
'''

ATTENTION_TEMPLATE = '''\
# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Tier-1 declarative attention variant reusing Sleek's verified Blackwell pipelines.

CPU-only plan & preflight ($0.00):
    sleek explain {filename} --target sm_100f
    sleek inspect {filename} --target sm_100f

Verify on local desk GPU ($0.00):
    sleek verify {filename} --backend local

Compare vs. standard causal attention in ONE Modal B200 container (~$0.05):
    sleek compare attn_prefill_tc_gqa_b128_d128 {filename} --backend modal:B200 --max-usd 0.50
"""
from sleek.dsl.attention import AttentionVariant

variant = AttentionVariant(
    name="{stem}",
    head_dim=128,
    block_kv=128,
    causal=True,
    softcap=50.0,       # Gemma-2 style logit softcap (0.0 disables)
    alibi=False,        # True enables geometric per-head ALiBi slopes
    sink_logit=0.5,     # Virtual attention-sink logit folded into softmax (None disables)
)

# Export a Program (defaulting to sm_100f; Sleek CLI overrides --target cleanly)
program = variant.program(target="sm_100f")
'''

EXTERNAL_TEMPLATE = '''\
# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Tier-3 custom hand-written CuTe DSL kernel on Sleek's verification & Modal `.so` rails.

CPU-only preflight ($0.00):
    sleek inspect {filename} --target sm_100f

Verify on local desk GPU ($0.00) or Modal B200/B300 (~$0.05, zero remote compile):
    sleek verify {filename} --backend local
    sleek verify {filename} --backend modal:B200 --target sm_100f --max-usd 0.50
"""
import numpy as np

from sleek.dsl.external import ExternalKernel


def build_host():
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    @cute.kernel
    def _k(x: cute.Tensor, y: cute.Tensor, n: cutlass.Int32, scale: cutlass.Float32):
        tid, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        bdim, _, _ = cute.arch.block_dim()
        idx = bid * bdim + tid
        if idx < n:
            v = x[idx] * scale
            y[idx] = v / (cutlass.Float32(1.0) + cute.math.exp(-v))

    @cute.jit
    def _host(x: cute.Tensor, y: cute.Tensor, n: cutlass.Int32, scale: cutlass.Float32, stream: cuda_driver.CUstream):
        _k(x, y, n, scale).launch(grid=((n + cutlass.Int32(255)) // cutlass.Int32(256), 1, 1), block=(256, 1, 1), stream=stream)

    return _host


def _oracle(inputs, dims, scalars):
    v = inputs["x"].astype(np.float64) * float(scalars.get("scale", 1.0))
    return {{"y": (v / (1.0 + np.exp(-v))).astype(np.float32)}}, {{"y": {{"mode": "tol", "rtol": 1e-5, "atol": 1e-5}}}}


kernel = ExternalKernel.from_cute(
    "{stem}",
    build_host,
    args=[("x", "f32", ("N",), "in"), ("y", "f32", ("N",), "out"), ("n", "i32", ()), ("scale", "f32", ())],
    target="sm_100f",
    oracle_fn=_oracle,
    default_dims={{"N": 4096}},
    default_scalars={{"n": 4096, "scale": 0.5}},
)
'''


AUTOGRAD_TEMPLATE = '''\
# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Zero-PyTorch static-slab autograd starter (`ag.Trainer`, `ag.checkpoint`, `check_grad`, `SlabPlan`).

Run on CPU ($0.00, no GPU required):
    python3 {filename}

Run as a single zero-allocation CUDAGraph on a local Blackwell GPU ($0.00):
    python3 {filename} --gpu
"""
from __future__ import annotations

import argparse

import numpy as np

import sleek
import sleek.autograd as ag


def mlp_block(x, gamma, w_gate, w_up, w_down):
    h = ag.rms_norm(x, gamma, eps=1e-5)
    return x + ag.linear(ag.swiglu(ag.linear(h, w_gate), ag.linear(h, w_up)), w_down)


def loss_fn(x, targets, gamma, w_gate, w_up, w_down, w_head):
    h = ag.checkpoint(mlp_block, x, gamma, w_gate, w_up, w_down)
    return ag.cross_entropy_from_logits(ag.linear(h, w_head), targets)


def main() -> None:
    ap = argparse.ArgumentParser(description="Sleek static-slab autograd starter ({stem})")
    ap.add_argument("--gpu", action="store_true", help="Run as a single CUDAGraph on a local Blackwell GPU")
    ap.add_argument("--steps", type=int, default=5, help="Training steps to execute (default: 5)")
    args = ap.parse_args()

    rng = np.random.default_rng(0)
    m_tok, d_model, d_ff, vocab = (64, 64, 128, 64) if args.gpu else (8, 16, 32, 12)
    raw_params = {{
        "gamma": np.ones((d_model,), dtype=np.float32),
        "w_gate": (rng.standard_normal((d_ff, d_model)) * 0.2).astype(np.float32),
        "w_up": (rng.standard_normal((d_ff, d_model)) * 0.2).astype(np.float32),
        "w_down": (rng.standard_normal((d_model, d_ff)) * 0.2).astype(np.float32),
        "w_head": (rng.standard_normal((vocab, d_model)) * 0.2).astype(np.float32),
    }}
    params = (
        {{k: sleek.from_numpy(v).to("cuda") for k, v in raw_params.items()}}
        if args.gpu
        else raw_params
    )

    tr = ag.Trainer(
        loss_fn,
        params=params,
        batch_specs={{"x": ((m_tok, d_model), "float32"), "targets": ((m_tok,), "int32")}},
        lr=1.5e-2,
        max_grad_norm=1.0,
        warmup_steps=2,
        total_steps=max(args.steps, 2),
        name="{stem}",
    )
    print(tr.compiled.explain())

    if not args.gpu:
        sample = {{
            **raw_params,
            "x": (rng.standard_normal((m_tok, d_model)) * 0.5).astype(np.float32),
            "targets": rng.integers(0, vocab, size=(m_tok,), dtype=np.int32),
        }}
        rep = tr.compiled.check_grad(sample, eps=1e-4, rtol=1e-3, atol=1e-5)
        assert rep.passed, rep.explain()
        print(rep.explain())

    for s in range(args.steps):
        batch = {{
            "x": (rng.standard_normal((m_tok, d_model)) * 0.5).astype(np.float32),
            "targets": rng.integers(0, vocab, size=(m_tok,), dtype=np.int32),
        }}
        loss = tr.step(batch)
        print(f"step {{s + 1}}/{{args.steps}}: loss={{loss:.6f}} lr={{tr.lr:.5f}}")


if __name__ == "__main__":
    main()
'''


_TEMPLATES: dict[str, str] = {
    "gemm": GEMM_TEMPLATE,
    "fused": FUSED_TEMPLATE,
    "attention": ATTENTION_TEMPLATE,
    "external": EXTERNAL_TEMPLATE,
    "autograd": AUTOGRAD_TEMPLATE,
}


def scaffold_kernel_file(kind: str, dest: str | Path, *, force: bool = False) -> Path:
    """Write a starter ``gemm``, ``fused``, ``attention``, ``external``, or ``autograd`` file to ``dest``."""
    p = Path(dest)
    if p.exists() and not force:
        raise FileExistsError(f"Destination already exists: {p} (pass --force to overwrite)")
    tmpl = _TEMPLATES.get(kind)
    if tmpl is None:
        opts = ", ".join(sorted(_TEMPLATES))
        raise ValueError(f"Unknown template kind {kind!r} (expected one of: {opts})")
    stem = p.stem.replace("-", "_")
    body = tmpl.format(filename=p.name, stem=stem)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(body, encoding="utf-8")
    return p


__all__ = [
    "ATTENTION_TEMPLATE",
    "AUTOGRAD_TEMPLATE",
    "EXTERNAL_TEMPLATE",
    "FUSED_TEMPLATE",
    "GEMM_TEMPLATE",
    "scaffold_kernel_file",
]
