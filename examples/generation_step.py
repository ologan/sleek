# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""The step building block generation needs, on Sleek. Toy kernels: this shows the API, not speed.

Every per-step value lives in device buffers: the current token (`state`), the position counter (`pos`), the
generated tokens (`out`). One step is two kernels: `logits` reads `state` and `pos` and writes V scores, mixing in a
counter-based hash of (seed, position, column) (the stand-in for sampling noise keyed by seed and position);
`pick` writes the arg-max where the next step reads it (`state`), appends it to `out[pos]` and advances `pos`. The
host captures one step into a CUDA graph and queues k replays with no host read in between, then reads `out`
once. k eager steps give the same bits.

  python examples/generation_step.py          (needs an NVIDIA GPU and the CuTe DSL: the `compile` extra)
"""
import functools

import numpy as np

import sleek
import sleek._kernel_store

V = 256         # columns of the toy "logits"
K_MAX = 64      # capacity of the generated-token buffer


@functools.cache
def kernels():
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    from cutlass import Float32, Int32

    class Logits:
        @cute.jit
        def __call__(self, mState: cute.Tensor, mPos: cute.Tensor, mLogits: cute.Tensor, seed: Int32,
                     stream: cuda.CUstream):
            self.kernel(mState, mPos, mLogits, seed).launch(grid=[1, 1, 1], block=[V, 1, 1], stream=stream)

        @cute.kernel
        def kernel(self, mState: cute.Tensor, mPos: cute.Tensor, mLogits: cute.Tensor, seed: Int32):
            j, _, _ = cute.arch.thread_idx()
            tok, p = mState[0], mPos[0]
            h = tok * Int32(1103515245) + p * Int32(-1640531535) + Int32(j) * Int32(668265263) + seed
            h = h ^ (h >> 15)
            h = h * Int32(-2048144789)
            h = h ^ (h >> 13)
            mLogits[j] = Float32(h & Int32(0xFFFF)) * Float32(1.0 / 65536.0)

    class Pick:
        @cute.jit
        def __call__(self, mLogits: cute.Tensor, mState: cute.Tensor, mPos: cute.Tensor, mOut: cute.Tensor,
                     stream: cuda.CUstream):
            self.kernel(mLogits, mState, mPos, mOut).launch(grid=[1, 1, 1], block=[1, 1, 1], stream=stream)

        @cute.kernel
        def kernel(self, mLogits: cute.Tensor, mState: cute.Tensor, mPos: cute.Tensor, mOut: cute.Tensor):
            best = Float32(-1.0)
            bi = Int32(0)
            for j in cutlass.range(V, unroll=1):
                v = mLogits[j]
                take = v > best
                bi = cutlass.select_(take, Int32(j), bi)
                best = cutlass.select_(take, v, best)
            p = mPos[0]
            mState[0] = bi
            mOut[p] = bi
            mPos[0] = p + Int32(1)

    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)

    def fake(dt, n):
        return cute.runtime.make_fake_tensor(dt, (n,), stride=(1,), assumed_align=4)

    lg = sleek._kernel_store.compile(Logits(), fake(Int32, 1), fake(Int32, 1), fake(Float32, V), Int32(0), stream,
                               options="--enable-tvm-ffi")
    pk = sleek._kernel_store.compile(Pick(), fake(Float32, V), fake(Int32, 1), fake(Int32, 1), fake(Int32, K_MAX), stream,
                               options="--enable-tvm-ffi")
    return lg, pk


class Decoder:
    """Device state of one sequence and its prepared step (two prepared kernel calls)."""

    def __init__(self, first_token, seed):
        lg, pk = kernels()
        self.state = sleek.tensor([first_token], dtype=sleek.int32, device="cuda")
        self.pos = sleek.zeros(1, dtype=sleek.int32, device="cuda")
        self.logits = sleek.zeros(V, dtype=sleek.float32, device="cuda")
        self.out = sleek.zeros(K_MAX, dtype=sleek.int32, device="cuda")
        self.calls = (sleek.PreparedCall(lg, self.state, self.pos, self.logits, seed),
                      sleek.PreparedCall(pk, self.logits, self.state, self.pos, self.out))

    def step(self):
        for c in self.calls:
            c()


def eager(k, first_token=7, seed=1234):
    d = Decoder(first_token, seed)
    for _ in range(k):
        d.step()
    return d.out.cpu().numpy()[:k].copy()


def graphed(k, first_token=7, seed=1234):
    d = Decoder(first_token, seed)
    g = sleek.cuda.CUDAGraph()
    s = sleek.cuda.Stream()
    s.wait_stream(sleek.cuda.current_stream())
    with sleek.cuda.graph(g, stream=s):  # capture one step: nothing runs yet
        d.step()
    sleek.cuda.current_stream().wait_stream(s)
    for _ in range(k):                   # k replays queued, no host read in between
        g.replay()
    return d.out.cpu().numpy()[:k].copy()  # one read of a small buffer


def graphed_while(k, first_token=7, seed=1234):
    """Single-launch CUDA 12.4+/13.5 WHILE loop executing all k steps on GPU (0 nvcc, 1 cuGraphLaunch)."""
    from sleek.graph import build_while_graph

    d = Decoder(first_token, seed)
    g = sleek.cuda.CUDAGraph()
    s = sleek.cuda.Stream()
    s.wait_stream(sleek.cuda.current_stream())
    with sleek.cuda.graph(g, stream=s):
        d.step()
    w = build_while_graph(g, stream=s)
    w.run(k, stream=s)                   # ONE single cuGraphLaunch runs all k iterations on GPU
    sleek.cuda.current_stream().wait_stream(s)
    return d.out.cpu().numpy()[:k].copy()


if __name__ == "__main__":
    a, b = eager(32), graphed(32)
    print("eager        ", a.tolist())
    print("graphed      ", b.tolist())
    print("bitwise equal (k-replay):", np.array_equal(a, b))
    if sleek.cuda.graph_capabilities().get("conditional_nodes"):
        c = graphed_while(32)
        print("graphed_while", c.tolist())
        print("bitwise equal (1-launch WHILE):", np.array_equal(a, c))
