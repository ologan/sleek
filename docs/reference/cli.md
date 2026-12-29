# CLI Reference

Sleek installs two command-line tools:

- **`sleek`** (`python -m sleek`): environment diagnostics, catalog inspection, CPU-only planning & `.so` AOT compilation, and local / Modal GPU execution, verification, and benchmarking.
- **`sleek-ptx`** (`python -m sleek_ptx`): standalone, zero-dependency PTX fence lint, structural fingerprinting, instruction-bag diffing, and SASS inspection.

## `sleek`

| Command | Summary |
|---|---|
| `sleek --version` / `-V` | Print the installed `sleek` version and exit. |
| `sleek doctor [--no-gpu] [--json]` | Inspect installed package, active CUDA device, `sleek-ptx`, `nvidia-cutlass-dsl`, `modal`, `$SLEEK_HOME`, bundled Schema-3 verification records, and bundled Agent Skills (`--no-gpu` skips CUDA probing completely). |
| `sleek catalog [--target sm_100f] [--filter SUBSTR] [--json]` | List shipped catalog programs and whether a Schema-3 verification record exists for `--target`. |
| `sleek explain PROGRAM [--target sm_100f] [--pin K=V]` | Pure-CPU explanation of mathform, derived/arbitrary/pinned plan fields, and provenance for a catalog name or `file.py[:symbol]` (no GPU required). |
| `sleek build PROGRAM [--target sm_100f] [--pin K=V] [--fresh] [--json]` | Compile a catalog name, `AttentionVariant`, `ExternalKernel`, or `file.py[:symbol]` on CPU (`CUDA_VISIBLE_DEVICES=""`) into `$SLEEK_HOME/cache/aot/<target>/`, check `GLIBC <= 2.39`, collect `REG`/`STACK`, fingerprint PTX, and run `sleek-ptx` fence lint. |
| `sleek inspect TARGET [--target sm_100f] [--pin K=V] [--allow-spill] [--json]` | CPU-only static preflight report: hardware capability budget, `REG`, `STACK` spill check, Blackwell SASS opcode mix, `sleek-ptx` `fence_lint`, and `GLIBC` portability. |
| `sleek audit PATH [--target sm_100f] [--allow-spill] [--modal] [--json]` | Zero-install CPU triage for any raw `.ptx`, `.cubin`/`.o`/`.so`, or `.py` kernel: runs `sleek-ptx` `fence_lint` (zero CUDA toolkit required for `.ptx`), optional `ptxas`/`cuobjdump` `REG`/`STACK` spill check, and `GLIBC` portability. |
| `sleek run PROGRAM [--backend local\|modal:B200\|modal:B300] [--dims K=V,...] [--scalars K=V,...] [--pin K=V] [--use-tuned] [--max-usd 0.50] [--dry-run] [--json]` | Preflight on CPU, reuse cached `.so` (and local `VerdictCache` / optional `TuneCache`), and execute on the selected backend. |
| `sleek verify PROGRAM [--backend local\|modal:B200\|modal:B300] [--pin K=V] [--use-tuned] [--backward\|--fwd-bwd] [--bench-dims K=V,...] [--cta-group 1\|2] [--nondet-dq] [--write-record] [--record-dir DIR] [--max-usd 0.50] [--dry-run]` | Verify `PROGRAM` (catalog name, `AttentionVariant`, `ExternalKernel`, or `file.py[:symbol]`) against its pure-NumPy oracle on the chosen backend (3-kernel SM10x backward with `--backward`, or end-to-end 4-stage `fwd -> bwd` with `--fwd-bwd` verifying all 5 tensors `(O, LSE, dQ, dK, dV)`) and optionally write a Schema-3 verification record JSON locally. |
| `sleek verify-port --ref PATH --port PATH [--ref-backend local\|modal:B200\|modal:B300] [--port-backend ...] [--spec PATH] [--modal-max-usd 0.50] [--dry-run-plan] [--shape S] [--dtype D] [--probe-suite adversarial\|standard\|full] [--atol A] [--rtol R] [--max-ulp U] [--static-only\|--live] [--max-stack 0] [--strict] [--markdown-out MD] [--record-out JSON] [--json]` | Audit cross-card or external-kernel port equivalence across static PTX lint/fingerprints/stack checks and NaN-safe byte-exact SHA-256 adversarial probes (normal, signed zeros, subnormals, wide range, optional non-finite), supporting local or Modal `B200`/`B300` backends and declarative `--spec` manifests. |
| `sleek bench PROGRAM [--backend local\|modal:B200\|modal:B300] [--pin K=V] [--use-tuned] [--backward\|--fwd-bwd] [--bench-dims K=V,...] [--reps 40] [--warmup 10] [--no-cuda-graph] [--max-usd 0.50] [--dry-run]` | Time `PROGRAM` (or its 3-kernel `--backward` / 4-stage `--fwd-bwd` pipeline with per-phase `fwd`/`bwd` breakdown) from its compact `.so` bundle using CUDA Graph replay (`graph_iters=5`, bootstrap 95% CIs; `--no-cuda-graph` for direct stream timing) on local GPU or Modal. |
| `sleek compare BASE [CAND] [--backend local\|modal:B200\|modal:B300] [--targets sm_100f,sm_103f] [--backward] [--bench-dims K=V,...] [--base-pin K=V] [--cand-pin K=V] [--dims K=V,...] [--reps 40] [--no-cuda-graph] [--no-interleaved] [--dry-run]` | Parallel-compile and preflight both kernels (or 3-kernel `--backward` pipelines) on CPU, then A/B compare them interleaved (`A/B/B/A` CUDA graphs with 95% CIs) inside **ONE** container — including mixed-target portable vs native comparisons (`--targets sm_100f,sm_103f` on `modal:B300`, with automatic `sm_103f -> sm_103a` resolution for block-scaled FP4/MXFP8). |
| `sleek batch SPEC.json [--backend local\|modal:B200\|modal:B300] [--jobs 4] [--ref-kernel NAME] [--no-cuda-graph] [--max-usd 0.50] [--dry-run]` | Compile a JSON sweep of kernels/shapes/pins in parallel on CPU and run the entire batch in **ONE** container. |
| `sleek tune PROGRAM [--backend local\|modal:B200\|modal:B300] [--pin K=V] [--backward] [--bench-dims K=V,...] [--nondet-dq] [--max-candidates 6] [--jobs 4] [--reps 30] [--no-cuda-graph] [--no-interleaved] [--no-save] [--dry-run]` | CPU-pruned, single-container interleaved CUDA-graphed schedule autotuner across GEMM (including SM10x TMA-multicast clusters `(2, 2)` / `(2, 4)`), Grouped GEMM, Attention (forward & 3-kernel `--backward`), and Norm/Row families: enumerates legal `code`-class schedules, compiles in parallel on CPU, drops spills and duplicate PTX for `$0.00`, times every unique survivor interleaved with 95% CIs in **ONE** container, and saves winning pins to `$SLEEK_HOME/cache/tune/` (reuse with `--use-tuned`). |
| `sleek init {gemm\|fused\|attention\|external\|autograd} PATH [--force]` | Scaffold a ready-to-run `@kernel` GEMM+epilogue, fused row-wise norm, Tier-1 `AttentionVariant`, Tier-3 `ExternalKernel.from_cute`, or zero-PyTorch static-slab `ag.Trainer` starter file. |
| `sleek cache [list\|path\|prune] [--keep-days N\|--all] [--json]` | Inspect the local content-addressed AOT `.so` cache or prune old entries. |
| `sleek spend [--ledger PATH] [--max-usd 0.50] [--recent 10] [--json]` | Summarize cumulative Modal GPU spend, per-GPU breakdown, and remaining cap from `$SLEEK_HOME/modal_ledger.md`. |
| `sleek serve MODEL_DIR [--host 127.0.0.1] [--port 8000] [--weights-dtype bf16\|nvfp4\|nf4] [--dual-die] [--api-key KEY]` | Start the zero-PyTorch, pure-stdlib OpenAI-compatible SSE serving server (`GET /health`, `GET /v1/models`, `GET /metrics`, `POST /v1/completions`, `POST /v1/chat/completions`) backed by `ContinuousBatchEngine` and single-`CUDAGraph` paged decode. |
| `sleek synthesize FAMILY [--target sm_100f\|sm_103f\|sm_107f] [--json]` | Run the 4-stage offline schedule synthesizer (resource-conservation pruning, uncapped Peled-POR, CPU `ptxas` `0 B` spill + `sleek-ptx` gate + `ptx_norm` dedup, optional silicon timing). |
| `sleek skills [list\|path\|install] [--claude\|--all] [--global] [--dest DIR] [--skill NAME] [--force] [--dry-run] [--json]` | List, locate, or install Sleek's 7 bundled Agent Skills (`sleek-quickstart`, `sleek-ptx`, `sleek-kernels`, `sleek-autograd-runtime`, `sleek-perf-profiling`, `sleek-modal-preflight`, `sleek-adversarial-review`) into `.agents/skills/` (default), `.claude/skills/`, or both. |

### Environment Variables

| Variable | Effect |
|---|---|
| `SLEEK_HOME` | Relocates all Sleek caches (`cache/aot/`, `dsl/build/`, `modal_ledger.md`, `records/`). Defaults to `~/.cache/sleek`. |
| `SLEEK_DSL_BUILD` | Overrides the DSL build directory directly. |
| `SLEEK_MODAL_MAX_USD` | Default hard USD spend cap for `--backend modal:...` when `--max-usd` is omitted (default `$0.50`). |
| `SLEEK_CPU_LIMIT` | Optional ceiling on parallel CPU worker processes during multi-program checks. |
| `SLEEK_ROOT` | Overrides the catalog/locks/baselines root directory. |
| `SLEEK_AOT_OFFLINE` | Set to `1` to load precompiled relocatable `.so` artifacts from `$SLEEK_HOME/cache/aot/<target>/` by `(program_hash, plan_hash)` with zero compiler/CUDA toolkit required (raises an error on cache miss). |
| `SLEEK_PTX_CUBIN_CACHE` | Directory path for caching precompiled pure-PTX `.cubin` + stats `.json` files used by `sleek.compile_ptx_to_cubin`. |
| `SLEEK_PTX_OFFLINE` | Set to `1` to load pure-PTX cubins exclusively from `SLEEK_PTX_CUBIN_CACHE` without invoking `ptxas` (raises on cache miss). |
| `SLEEK_PTXAS_ACF` | Path to a CompileIQ Advanced Controls File (`.acf`) forwarded to `ptxas --apply-controls=...`; its SHA-256 is folded into cache keys and toolchain provenance (missing paths fail loudly). |
| `SLEEK_LINEINFO` | Set to `1` during kernel compilation to forward `CUTE_DSL_LINEINFO=1` for Nsight Compute (`ncu`) SASS/PTX source-line correlation. |
| `SLEEK_DSL_BLOCK` | Optional comma-separated module names blocked from import (for example `SLEEK_DSL_BLOCK=torch` to assert zero PyTorch imports in CI or showcases). |

## `sleek-ptx`

| Command | Summary |
|---|---|
| `sleek-ptx check FILE... [--max-stack 0] [--pdl-entry-wait] [--pdl-expected] [--inductor-cache DIR] [--anti-hack] [--strict] [--baseline LOCK.json] [--write-baseline LOCK.json] [--json\|--sarif]` | Unified CI gate accepting `.ptx`, `.cubin`, `.o`, `.so`, or TorchInductor cache directories: runs all 26 `SLK-*` rules (`fence_lint`, PDL, ISA, `STACK <= max-stack`), and optional PTX fingerprint lockfile drift checks; supports OASIS SARIF 2.1.0 output (`--sarif`) for GitHub inline PR annotations and `--strict` to promote advisory diagnostics to failures. |
| `sleek-ptx lint FILE.ptx... [--strict] [--rules ID,...] [--pdl-entry-wait] [--pdl-expected] [--anti-hack] [--json\|--sarif]` | Run static PTX proxy-fence, `cp.async`/`mbarrier` count, `tcgen05` TMEM lifecycle, Blackwell ISA, and PDL rules (`--strict` escalates `advice` rules to errors; `--sarif` emits SARIF 2.1.0). |
| `sleek-ptx rules [--category fence\|counts\|tcgen05\|pdl\|isa\|spill] [--json]` | List all 26 stable `SLK-*` static verification rules with default severities, hardware contracts, and fix guidance. |
| `sleek-ptx mcp` | Start the pure-stdlib JSON-RPC 2.0 MCP server over stdio exposing `ptx_check`, `ptx_lint`, `ptx_rules`, `ptx_fingerprint`, and `ptx_pdl_lint` to MCP clients and IDEs. |
| `sleek-ptx fingerprint FILE.ptx... [--json]` | Emit per-function instruction class counts and `raw`, `norm`, and `bag` structural hashes. |
| `sleek-ptx diff A B [--limit 25]` | Show the multiset difference of normalised instructions between two PTX files or directories. |
| `sleek-ptx sass FILE... [--no-sass] [--symbols] [--json]` | Report embedded device ELF register counts, stack spill bytes, SASS opcode mix, and optional CUDA 13.5 ELF symbols. |
| `sleek-ptx symbols FILE... [--json]` | Dump human-readable CUDA 13.5+ device ELF symbols via `cuobjdump --dump-elf-symbols`. |

See [PTX checks](../ptx/index.md) and online documentation at [ologan.com/docs/ptx/](https://ologan.com/docs/ptx/) and [ologan.com/docs/ptx-rules/](https://ologan.com/docs/ptx-rules/) for full rule definitions and CI examples.
