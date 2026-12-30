# sleek-ptx

Static Blackwell PTX verifier, SARIF 2.1.0 CI gate, and structural fingerprinter in the Python standard library only.
Part of Sleek; usable on its own on the PTX or compiled device objects (`.cubin`, `.o`, `.so`, `.fatbin`) of any GPU kernel.

```bash
pip install sleek-ptx
```

## Commands

- **`sleek-ptx check`** (`--sarif`, `--strict`, `--max-stack N`, `--pdl-entry-wait`, `--pdl-expected`, `--inductor-cache DIR`, `--anti-hack`, `--baseline LOCK.json`, `--write-baseline LOCK.json`, `--json`):
  unified CI gate accepting `.ptx`, `.cubin`, `.o`, `.so`, and TorchInductor cache directories. Auto-extracts embedded PTX via `cuobjdump -ptx`
  for binary objects, runs 27 proxy-fence/mbarrier/tcgen05/PDL/ISA lint rules, enforces `STACK <= --max-stack` (default `0` B),
  optionally checks PTX fingerprint drift against a baseline lockfile, and emits OASIS SARIF 2.1.0 (`--sarif`) for
  GitHub Code Scanning inline PR annotations.
- **`sleek-ptx rules`** (`--category fence|counts|tcgen05|pdl|isa|spill`, `--json`):
  lists all 27 stable `SLK-*` static verification rules with default severities (`error` vs `advice`), hardware
  contracts, and actionable fix guidance.
- **`sleek-ptx mcp`**:
  starts a pure-stdlib JSON-RPC 2.0 MCP server over stdio exposing `ptx_check`, `ptx_lint`, `ptx_rules`,
  `ptx_fingerprint`, and `ptx_pdl_lint` to MCP clients and IDEs.
- **`sleek-ptx lint`** (`--sarif`, `--strict`, `--rules ID,...`, `--pdl-entry-wait`, `--pdl-expected`, `--anti-hack`, `--json`):
  checks PTX files for shared-memory proxy fences (`fence.proxy.async`), `cp.async` and 1-D `cp.async.bulk` tile
  lifecycles, provable `mbarrier` `expect_tx` byte and `mbarrier.init` arrival counts, Blackwell `tcgen05` / TMEM
  lifecycle rules (including elected-lane CFG projection and `cta_group::2` `.cluster` alignment), Blackwell ISA/target
  traps (`SLK-ISA-*`), and Programmatic Dependent Launch (`griddepcontrol`) ordering (opt-in `--pdl-entry-wait` /
  `--pdl-expected`, plus Python API `sleek_ptx.pdl_lint_text()`). Verdict per file: `PASS`, `FAIL`, or `VACUOUS`.
- **`sleek-ptx fingerprint`**: three hashes per function — exact text (`raw`), normalised names and registers (`norm`),
  and multiset of instructions (`bag`) — so a renamed or renumbered build matches while a semantic change does not.
  `sleek-ptx diff A B` shows the normalised instructions that differ.
- **`sleek-ptx sass`** (`--no-sass`, `--symbols`, `--json`):
  registers, local-memory stack spills, and SASS instruction counts of the device code in a `.o`, `.so`, or `.cubin`
  (needs `cuobjdump` and `nvdisasm`).
- **`sleek-ptx symbols`** (`--json`):
  dumps human-readable CUDA 13.5+ embedded device ELF symbol tables via `cuobjdump --dump-elf-symbols`.

## 27-Rule `SLK-*` Catalog

| Category | Rule IDs | Default Severity | What it checks |
|---|---|---|---|
| `fence` | `SLK-FENCE-001`, `SLK-FENCE-003` .. `SLK-FENCE-006` | `error` | `fence.proxy.async` before stage release/refill and bulk TMA stores, plain `cp.async` / 1-D bulk lifecycle, empty-barrier release pairing, bidirectional SMEM proxy fence, dynamic tensormap proxy fence |
| `fence` | `SLK-FENCE-002` | `advice` (`error` with `--strict`) | `bar.warp.sync` between `fence.proxy.async` and elected-lane stage release |
| `counts` | `SLK-COUNT-001`, `SLK-COUNT-002`, `SLK-MBAR-001`, `SLK-BAR-001`, `SLK-BAR-002` | `error` | Provable `mbarrier.arrive.expect_tx` byte counts and `mbarrier.init` arrival counts, zero-count/un-elected barrier issue, named barrier thread-count/divergence traps, loop back-edge SMEM WAR races |
| `tcgen05` | `SLK-TCGEN05-001` .. `004`, `006`, `008`, `009` | `error` | TMEM `alloc`/`relinquish`/`dealloc` pairing, multi-warp sync, `cta_group::{1,2}` & `.cluster` alignment, TMEM column bounds, elected-lane `tcgen05.commit`, epilogue TMA proxy fence, `fence.mbarrier_init.release.cluster`, `wait::st`, TMEM `cp`/MMA WAR hazard |
| `tcgen05` | `SLK-TCGEN05-005`, `SLK-TCGEN05-007` | `advice` (`error` with `--strict`) | `tcgen05.wait::ld` ordering after `tcgen05.ld` and `tcgen05.fence::{after,before}_thread_sync` around cross-warp TMEM transfer ops |
| `pdl` | `SLK-PDL-001`, `SLK-PDL-002`, `SLK-PDL-003` | `error` | Unpredicated `griddepcontrol.wait` dominating global reads (`001`), preceding `griddepcontrol.launch_dependents` (`002`), and primary global store drain before `launch_dependents` (`003`) |
| `isa` | `SLK-ISA-001` | `error` | Blackwell target-family ISA mismatch, cutlass spill hazard, or missing expected PDL under `--pdl-expected` |
| `spill` | `SLK-SPILL-001` | `error` | Device ELF local-memory stack spill `STACK > --max-stack` (default `0` B) |
| `agent` | `SLK-AGENT-001`, `SLK-AGENT-002` | `error` (opt-in `--anti-hack`) | Stub/no-op global writes (`001`) and `%clock`/`%globaltimer`-dependent control flow or store predicates (`002`) |

```console
$ sleek-ptx check kernel.ptx --strict
[check] kernel.ptx: PASS (lint=pass pdl=inactive stack=n/a norm=2ff37b5d81623f63 errors=0 advice=0)

$ sleek-ptx check kernel.cubin --max-stack 0 --baseline ptx.lock.json --sarif > results.sarif
```

Exit status: `0` ok; `1` a `lint` or `check` verdict is `FAIL`; `2` a usage error, an unreadable file, or a missing CUDA tool.

## GitHub Actions CI Integration (SARIF 2.1.0)

Use the reusable composite action (`.github/actions/sleek-ptx-check`) to gate `.ptx`, `.cubin`, `.o`, or `.so` artifacts in CI and upload OASIS SARIF 2.1.0 inline annotations to GitHub Code Scanning:

```yaml
permissions: { contents: read, security-events: write }
jobs:
  ptx-check:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: ologan/sleek/.github/actions/sleek-ptx-check@main
        with:
          files: "build/**/*.ptx"
          max-stack: "0"
          upload-sarif: "true"
```

Optional inputs include `strict`, `pdl-entry-wait`, `rules`, `baseline`, `sarif-file`, `python-version`, and `sleek-ptx-version` (pin a PyPI release or set `local` to install `./packages/sleek-ptx`). Outputs expose `verdict`, `sarif-path`, and `findings-count` alongside a `$GITHUB_STEP_SUMMARY` Markdown table.

To reproduce the zero-GPU 27-rule empirical corpus audit (clean Blackwell PTX corpus, paired unfenced race controls, advice vs `--strict` separation, SARIF 2.1.0 validation, and throughput), run `python scripts/run_ptx_corpus_audit.py --check` (`results/benchmarks/ptx_corpus_audit.json`).

The lint is a static pattern and CFG check on PTX, not a full hardware proof: full rule contracts, failing/fixed PTX
examples, CI recipes, and the Python API are documented at [ologan.com/docs/ptx-rules/](https://ologan.com/docs/ptx-rules/)
and [ologan.com/docs/ptx/](https://ologan.com/docs/ptx/) (and `docs/ptx/` in the repository).

Licence: BSD-3-Clause.
