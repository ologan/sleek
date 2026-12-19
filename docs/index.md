# Sleek

Sleek tells you what a GPU kernel computes, bit for bit, and keeps telling you after the kernel, the compiler, or the
card changes. It targets NVIDIA Blackwell (`sm_120a`, `sm_100f`, `sm_103f`) and builds on CuTe DSL with zero PyTorch
in core Sleek (plus an optional zero-copy `sleek.torch` bridge for `torch.compile(fullgraph=True)` and autograd).

- **Start:** [Install](start/install.md) Sleek and `sleek-ptx` from portable `manylinux_2_28` wheels or source, then call any `@kernel` or 4-D `AttentionVariant` (`BlockMask`, `score_mod`, `doc_id`, `head_bias`) via `sleek.compile(...)` or audit any `.ptx`/`.cubin`/`.so`/`.py` on CPU with `sleek audit`.
- **Guides:** [Your first verified kernel](guides/first-kernel.md), [Compiler architecture](guides/architecture.md),
  [Static autograd & training (`sleek.autograd`)](guides/autograd.md),
  [Custom attention research](guides/custom-attention.md),
  [Local & Modal `.so` iteration](guides/remote-modal.md),
  [Schema-3 verification records](guides/verification-records.md), [The runtime](runtime/index.md),
  [PTX checks (`sleek-ptx`)](ptx/index.md), and [Building wheels](guides/building-wheels.md).
- **Reference:** [CLI & environment variables](reference/cli.md) and [Plan field classes](dsl/FIELD_CLASSES.md).
