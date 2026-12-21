# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Unit tests for PTX ISA 9.5 fingerprinting, sync_restrict linting, and CUDA 13.5 ELF symbol parsing."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from sleek_ptx import fingerprint, inspect_object, inspect_symbols, lint_text, parse_elf_symbols
from sleek_ptx.__main__ import main as cli_main

PTX95_SAMPLE = """\
.version 9.5
.target sm_120a
.address_size 64
.visible .entry ptx95_probe(.param .u64 out, .param .f32 phase) {
    .reg .u64 %rd<4>;
    .reg .u32 %r<4>;
    .reg .f32 %f<4>;
    .reg .b16 %h<3>;
    .reg .b128 %q<3>;
    ld.param.u64 %rd0, [out];
    ld.param.f32 %f0, [phase];
    mov.u32 %r0, %smid;
    mov.u32 %r1, %locality_domain_id;
    mov.u32 %r2, %locality_domain_supplemental_sm;
    sin.approx.2pi.ftz.f32 %f1, %f0;
    cos.approx.2pi.ftz.f32 %f2, %f0;
    mov.b16 %h0, 0;
    mov.b16 %h1, 1;
    atom.cas.relaxed.gpu.b16 %h2, [%rd0], %h0, %h1;
    mov.b128 %q0, {0, 0};
    mov.b128 %q1, {1, 2};
    atom.cas.relaxed.gpu.b128 %q2, [%rd0], %q0, %q1;
    cp.async.bulk.wait_group.sync_restrict::proxy::async 0;
    st.global.f32 [%rd0], %f1;
    st.global.f32 [%rd0+4], %f2;
    st.global.u32 [%rd0+8], %r0;
    st.global.u32 [%rd0+12], %r1;
    st.global.u32 [%rd0+16], %r2;
    ret;
}
"""

CUOBJDUMP_135_SAMPLE = """\

symbols:
FUNC          GLOBAL  DEFAULT    ENTRY                                ptx95_probe
OBJECT        WEAK    DEFAULT    -                                 U  .nv.reservedSmem.offset0
NOTYPE        WEAK    DEFAULT    RESERVED_SHARED                      __nv_reservedSMEM_offset_0_alias
"""


def test_ptx95_fingerprint_classes_and_sregs(tmp_path: Path):
    p = tmp_path / "probe.ptx"
    p.write_text(PTX95_SAMPLE, encoding="utf-8")
    fp = fingerprint(str(p))
    assert "ptx95_probe" in fp
    entry = fp["ptx95_probe"]
    assert entry["classes"]["trig.2pi"] == 2
    assert entry["classes"]["atom"] == 2
    assert entry["sregs"]["smid"] == 1
    assert entry["sregs"]["locality_domain_id"] == 1
    assert entry["sregs"]["locality_domain_supplemental_sm"] == 1


def test_ptx95_fence_lint_telemetry():
    reps = lint_text(PTX95_SAMPLE)
    assert len(reps) == 1
    ptx95 = reps[0]["ptx95"]
    assert ptx95["bulk_wait_sync_restrict"] == 1
    assert ptx95["locality_sregs"] == 2


def test_parse_elf_symbols_cuda135_table():
    syms = parse_elf_symbols(CUOBJDUMP_135_SAMPLE)
    assert len(syms) == 3
    assert syms[0] == {
        "type": "FUNC",
        "bind": "GLOBAL",
        "visibility": "DEFAULT",
        "section": "ENTRY",
        "flag": "",
        "name": "ptx95_probe",
    }
    assert syms[1]["name"] == ".nv.reservedSmem.offset0"
    assert syms[1]["flag"] == "U"
    assert syms[2]["section"] == "RESERVED_SHARED"


def test_inspect_symbols_real_cubin_and_cli(tmp_path: Path, capsys):
    ptxas = shutil.which("ptxas")
    cuobjdump = shutil.which("cuobjdump")
    if not ptxas or not cuobjdump:
        pytest.skip("ptxas or cuobjdump not installed")
    ptx_path = tmp_path / "probe.ptx"
    cubin_path = tmp_path / "probe.cubin"
    ptx_path.write_text(PTX95_SAMPLE, encoding="utf-8")
    subprocess.run([ptxas, "-arch=sm_120a", str(ptx_path), "-o", str(cubin_path)], check=True)

    rep = inspect_symbols(cubin_path)
    assert rep["device_elfs"] == 1
    assert "ptx95_probe" in rep["entry_kernels"]
    assert rep["symbol_count"] >= 1

    obj_rep = inspect_object(cubin_path, with_sass=False, with_symbols=True)
    assert any(s["name"] == "ptx95_probe" for s in obj_rep["cubins"][0]["symbols"])

    rc = cli_main(["symbols", str(cubin_path), "--json"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "ptx95_probe" in out
