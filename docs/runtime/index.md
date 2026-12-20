# The runtime

`sleek` holds tensors on the GPU and on the host, moves bytes between them, and launches kernels on streams and in
CUDA graphs. Core `sleek.Tensor` does no implicit maths of its own: there is no hidden dynamic tape, no operator
library, and no dispatcher (opt-in static-slab reverse-mode differentiation lives in `sleek.autograd` — see
[Static autograd & training](../guides/autograd.md)). A computation is a kernel you launch, usually one compiled with
the CuTe DSL; on the host, NumPy does the maths.

What it gives you:

- **Tensors** with torch's names and meanings for what they share (`shape`, `stride()`, `dtype`, views, `copy_`,
  `to`, `fill_`), on three devices: `cuda` (the GPU), `cpu` (NumPy arrays, page-locked if you ask) and `meta`
  (shapes only, no memory).
- **DLPack** both ways, without copies: torch, NumPy and kernels compiled with the CuTe DSL take Sleek tensors, and
  Sleek takes torch's and NumPy's. `sleek.from_dlpack(obj)` honours producer `DLPACK_FLAG_BITMASK_READ_ONLY` flags and
  automatically marks tensors with `requires_grad=True` read-only by default (preventing silent PyTorch autograd
  version-counter corruption; pass `readonly=False` only when intentionally mutating a writable buffer).
- **Streams, events and CUDA graphs** (`sleek.cuda`), and `PreparedCall`, a kernel bound to its arguments once.
- **Flat tensor files** (`sleek.io`): the safetensors layout, checked before anything is installed, loaded straight
  into device memory.
- **Arenas** (`sleek.arena`), **memory plans** made before anything is allocated (`sleek.memory_plan`) and an
  interleaved **timing** protocol for competing kernels (`sleek.timing`).

Importing `sleek` loads only the standard library, and nothing touches CUDA until a tensor is placed on the GPU.
The native module needs the NVIDIA driver (`libcuda`) at run time, and no CUDA toolkit. Sleek drives one GPU, device 0;
choose it with `CUDA_VISIBLE_DEVICES`.

## Tensors

```python
import numpy as np
import sleek

x = sleek.from_numpy(np.arange(12, dtype=np.float32)).reshape(3, 4)
assert (x.shape, x.stride(), x.dtype) == ((3, 4), (4, 1), sleek.float32)

col = x[:, 1]                              # a view: the same memory
col.fill_(-1.0)
assert x.numpy()[0].tolist() == [0.0, -1.0, 2.0, 3.0]

b = sleek.zeros(4, dtype=sleek.bfloat16)   # NumPy has no bfloat16: the host holds its bits
assert b.numpy().dtype == np.uint16
```

Element types have torch's names: `bool`, `uint8` to `uint64`, `int8` to `int64`, `float16`, `bfloat16`, `float32`,
`float64`, the FP8 types `float8_e4m3fn`, `float8_e5m2`, `float8_e8m0fnu`, `float8_e4m3fnuz`, `float8_e5m2fnuz`, and
`float4_e2m1fn_x2` (two FP4 values per byte). Types NumPy lacks are stored on the host as unsigned integers of the
same width: `numpy()` returns their bits, never converted values. `view(dtype)` reinterprets bits of the same width.

An operation that would need a kernel Sleek does not have raises `NoKernelError` instead of doing something slow:
a dtype conversion on the device, a copy between two strided layouts that is not a 2-D pitched copy, a non-contiguous
device `reshape()`, or gathering with an index tensor. Calling `bool(tensor)` on a CUDA tensor raises `TypeError`
(preventing hidden device-to-host syncs), and `bool(tensor)` on a multi-element host tensor raises `RuntimeError`.
Do such work in your own kernel, or on the host with NumPy, where you can see it.

The `meta` device has shapes, dtypes and strides and no memory, for checking a layout before anything is allocated:

```python
import sleek

w = sleek.empty(4096, 4096, dtype=sleek.bfloat16, device="meta")
assert (w.shape, w.stride(), w.numel() * w.dtype.itemsize) == ((4096, 4096), (4096, 1), 32 << 20)
```

On the GPU, copies follow the current stream, and so do kernels compiled with the CuTe DSL for TVM-FFI
(`--enable-tvm-ffi`): they take Sleek tensors as they are and launch on Sleek's current stream.

```python title="Needs a GPU"
import numpy as np
import sleek

x = sleek.from_numpy(np.arange(8, dtype=np.float32)).to("cuda")
y = sleek.empty_like(x)
side = sleek.cuda.Stream()
side.wait_stream(sleek.cuda.current_stream())     # x was copied on the current stream
with sleek.cuda.stream(side):
    y.copy_(x)                                     # runs on `side`
side.synchronize()
assert y.cpu().numpy().tolist() == list(range(8))
```

## CUDA graphs

`sleek.cuda.graph` captures what the block issues into a `CUDAGraph`; `replay()` runs it again on the current stream.
A graph keeps alive every tensor its work touches, so dropping your references cannot free memory a replay still
uses. Allocating, compiling an uncached kernel (`sleek.compile` / `sleek.hosted`), or performing synchronous
host/device transfers (`cpu()`, `item()`, `tolist()`, `numpy(force=True)`, or synchronous `copy_()`) during a capture
raises `CaptureError` (allocate, warm up, and transfer before capturing, or use pinned memory with `non_blocking=True`);
frees during a capture wait for its end.

```python title="Needs a GPU"
import sleek

y = sleek.zeros(1024, device="cuda")
g = sleek.cuda.CUDAGraph()
with sleek.cuda.graph(g):           # captured on a side stream, not run
    y.fill_(2.0)
g.replay()
sleek.cuda.synchronize()
assert float(y.cpu().numpy().sum()) == 2048.0

try:
    with sleek.cuda.graph(sleek.cuda.CUDAGraph()):
        sleek.empty(16, device="cuda")
except sleek.CaptureError as e:
    print("refused:", e)
```

`sleek.PreparedCall(kernel, *args)` binds a compiled kernel to its arguments once; calling it launches on the
current stream without converting the arguments again. A graph that captures a prepared call keeps it alive.

### Graph observability (`graph_region`, `debug_dot`, NVTX)

Wrap logical phases or layers in `with sleek.cuda.graph_region(name):` during capture to record exact CUDA node spans
on `g.regions` (via `cuStreamGetCaptureInfo_v2`), print an indented breakdown with `g.explain()` (or inspect
`g.to_dict()`), and export the full
Graphviz topology via `g.debug_dot("step.dot", verbose=True)` (`cuGraphDebugDotPrint`). When the optional `nvtx`
Python package or `libnvToolsExt.so.1` is installed, `graph_region` (and `sleek.cuda.nvtx_range`) also emits NVTX
markers automatically for `nsys profile --trace=cuda,nvtx --cuda-graph-trace=node`. Outside capture, `graph_region`
makes zero CUDA calls and tags allocations in `sleek.memory_plan`.

## Flat tensor files

`sleek.io.save` writes named tensors in the safetensors layout, in the order given, with the data section aligned to
4096 bytes. Every reader checks the whole header first and raises `FlatFileError` naming the field at fault; nothing is
unpickled.

```python
import numpy as np
import sleek
from sleek import io

io.save("weights.flat", {"w": sleek.from_numpy(np.ones((2, 3), np.float32))}, {"note": "example"})
flat = io.read("weights.flat", expect={"w": (sleek.float32, (2, 3))})
assert flat.metadata == {"note": "example"} and flat.array("w").numpy().sum() == 6.0
```

- `read(path, expect=None)` reads the whole data section into one read-only host buffer, after checking names, dtypes
  and shapes against `expect`. Check the values, then install them with `copy_`.
- `load(path, into=None, method="direct")` copies each tensor straight into device memory, into the tensors of `into`
  or new ones. `method` is `direct` (O_DIRECT readers through page-locked buffers, bypassing the page cache),
  `parallel` (the same readers through the page cache), `pinned` (one reader), `read` or `mmap`.
- `load_safetensors_dir(path, into=None)` reads a checkpoint directory as other tools write it: one
  `model.safetensors`, or shards named by `model.safetensors.index.json`. A tied weight stored twice is accepted only
  if both copies are equal bit for bit (`allow_tied_aliases`).
- `read_header(path)` returns the checked header; `residency(path)` and `evict(path)` measure and drop the file's pages
  in the page cache, to time a cold load.

```python title="Needs a GPU"
import numpy as np
import sleek
from sleek import io

io.save("w.flat", {"w": sleek.from_numpy(np.arange(6, dtype=np.float32))})
out = io.load("w.flat", method="pinned")
stats = out.pop(None)                   # timings and byte counts
assert out["w"].is_cuda and out["w"].cpu().numpy().tolist() == list(range(6))
print(stats["bytes"], "bytes")
```

## Arenas

A `Layout` places named regions, in ordered groups, in one element space; an `Arena` holds one contiguous storage per
role (say, values and gradients) with the same offsets, and a view per region. On the `meta` device an arena has no
memory, so its sizes can be checked before it is allocated on the GPU with the very same offsets.

```python
import sleek
from sleek.arena import Arena, Layout

layout = Layout([("weights", [("w0", (64, 32)), ("w1", (32, 8))]),
                 ("biases", [("b0", (32,)), ("b1", (8,))])], align=16)
arena = Arena(layout, {"value": sleek.bfloat16, "grad": sleek.float32})     # meta: no memory
assert layout.total == 2352 and layout.span("biases") == (2304, 2352)       # b1: 8 elements padded to 16
assert arena.view("grad", "w1").shape == (32, 8)
```

## Memory plans

Inside `sleek.memory_plan.planning(device)`, every request for GPU memory returns a planned tensor at an address that
is not memory, and the plan records the request, its caller, its active `sleek.cuda.graph_region`, and its lifetime:
the peak of a program is known before a byte is allocated, and without a GPU. `device` describes the GPU planned for
(`memory_plan.device_record()` reads exact hardware numbers on a GPU host, or use nominal Blackwell profiles via
`memory_plan.device_preset("b200" | "b300" | "rtx6000pro" | "rtx5090" | "rtx5070ti")` on a laptop CPU). Inspect
results with `plan.by_site()`, `plan.by_region()`, `plan.summary()` (reporting headroom and
`cuda_graph_private_pool_bytes = 0`), and `plan.explain()`.

```python
import sleek
from sleek import memory_plan

with memory_plan.planning(memory_plan.device_preset("b200")) as plan:
    with sleek.cuda.graph_region("weights"):
        a = sleek.empty(1000, dtype=sleek.float32, device="cuda")
    with sleek.cuda.graph_region("activations"):
        b = sleek.zeros(256, 4, dtype=sleek.bfloat16, device="cuda")
assert plan.peak_bytes == 1000 * 4 + 256 * 4 * 2
assert plan.summary()["fits"] and plan.summary()["cuda_graph_private_pool_bytes"] == 0
```

## Timing

`sleek.timing.compare({name: launch})` times competing launches the same way for all: each candidate's launches are
captured once as a short CUDA graph over rotating input sets (so that consecutive calls do not find their inputs in
L2), the graphs are replayed interleaved in rotating order, and each candidate gets the median over at least five
rounds. A candidate that allocates during capture is reported with an error and no time.

## Errors

| Exception | Raised for |
|---|---|
| `NoKernelError` | an operation on a GPU tensor that Sleek has no kernel for |
| `CudaError` | a driver call that failed; `args` is (message, driver error name, code) |
| `OutOfMemoryError` | a `CudaError` for GPU or page-locked host memory exhaustion |
| `CaptureError` | something not allowed while a CUDA graph is captured (allocation, synchronous host/device copy, or uncached kernel compilation) |
| `sleek.io.FlatFileError` | a flat file whose header, names, dtypes, shapes or size are not as they must be |
