# sleek-ptx

Checks of the PTX of compiled GPU kernels, in the Python standard library only. Part of Sleek; usable on its own,
on the PTX of any kernel.

```bash
pip install sleek-ptx
```

- **`sleek-ptx lint`**: is the shared-memory synchronisation in order? Refilled stages released only after a
  `fence.proxy.async` on every path; `cp.async` groups committed, waited and ordered before they are read; 1-D bulk
  copies armed and waited; mbarrier byte and arrival counts, where they can be proven; the tensor-memory (`tcgen05`)
  lifecycle rules of Blackwell. Verdict per file: `PASS`, `FAIL` (and what is missing, where) or `VACUOUS`.
- **`sleek-ptx fingerprint`**: three hashes per function, from the exact text (`raw`) through names and registers
  normalised (`norm`) to the multiset of instructions (`bag`): a renamed or renumbered build matches, a changed one
  does not. `sleek-ptx diff A B` shows the instructions that differ.
- **`sleek-ptx sass`**: registers, stack and SASS instruction counts of the device code in a `.o`, `.so` or `.cubin`
  (needs `cuobjdump` and `nvdisasm`).

```console
$ sleek-ptx lint kernel.ptx
[lint] kernel.ptx: kernel: refills 1, empty barriers 1, releases 1, fenced 1, fence+warp-sync 1
[lint] kernel.ptx: PASS
```

Exit status: 0 ok; 1 a lint verdict is `FAIL`; 2 a usage error, an unreadable file or a missing CUDA tool.

The lint is a pattern check on PTX, not a proof: what it checks, what it cannot see and the Python API are described
in the documentation at [ologan.com/docs/ptx/](https://ologan.com/docs/ptx/) (and `docs/ptx/index.md` in the repository).

Licence: BSD-3-Clause.
