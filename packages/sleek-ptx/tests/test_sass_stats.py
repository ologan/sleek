# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""The SASS inspector: parsing the CUDA tools' output, and a kernel assembled from ``data/bulk_ring.ptx``.

The tool tests need ``ptxas``, ``cuobjdump`` and ``nvdisasm`` on PATH (and ``fatbinary`` for the embedded case); they
skip without them.
"""
from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest

from sleek_ptx import sass_stats

RING = Path(__file__).parent / "data" / "bulk_ring.ptx"
TOOLS = ("ptxas", "cuobjdump", "nvdisasm")
needs_tools = pytest.mark.skipif(not all(shutil.which(t) for t in TOOLS), reason="needs ptxas, cuobjdump and nvdisasm")


def test_parse_resource_usage_and_sass_pure():
    res_txt = """
Resource usage:
 Common:
  GLOBAL:0
 Function k_demo:
  REG:41 STACK:0 SHARED:1024 LOCAL:0 CONSTANT[0]:1504
"""
    funcs = sass_stats._parse_resource_usage(res_txt)
    assert len(funcs) == 1
    assert funcs[0]["reg"] == 41
    assert funcs[0]["stack"] == 0

    sass_txt = """
        /*0000*/                   UTCHMMA.16816.BF16 ;
        /*0010*/         @P0       ELECT P1, RZ, PT ;
        /*0020*/                   LDTM.16dp256bit.x4 R4 ;
        /*0030*/                   SYNCS.ARRIVE.TRANS64 ;
        /*0040*/                   FENCE.VIEW.ASYNC.S ;
"""
    s = sass_stats._parse_sass(sass_txt)
    assert s["total_instructions"] == 5
    assert s["tracked"]["UTCHMMA"] == 1
    assert s["tracked"]["ELECT"] == 1
    assert s["tracked"]["LDTM"] == 1
    assert s["tracked"]["SYNCS"] == 1
    assert s["tracked"]["FENCE"] == 1


def _cubin(tmp_path):
    out = tmp_path / "bulk_ring.cubin"
    subprocess.run(["ptxas", "-arch=sm_120a", str(RING), "-o", str(out)], check=True)
    return out


def _ptxas_release():
    m = re.search(r"release (\d+\.\d+)", subprocess.run(["ptxas", "--version"], capture_output=True, text=True).stdout)
    return m.group(1) if m else None


@needs_tools
def test_a_cubin_agrees_with_cuobjdump_and_holds_the_kernels_instructions(tmp_path):
    cubin = _cubin(tmp_path)
    rep = sass_stats.inspect_object(cubin, with_sass=True)
    usage = subprocess.run(["cuobjdump", "--dump-resource-usage", str(cubin)], capture_output=True, text=True).stdout
    assert rep["device_elfs"] == 1
    assert rep["max_reg"] == max(int(x) for x in re.findall(r"REG:(\d+)", usage))
    assert rep["max_stack"] == max(int(x) for x in re.findall(r"STACK:(\d+)", usage)) == 0
    t = rep["tracked"]
    assert rep["total_instructions"] > 0
    assert t["ELECT"] >= 1 and t["SYNCS"] >= 1 and t["FENCE"] >= 1 and t["BAR"] >= 1     # elect, mbarrier, fences
    assert t["UTCHMMA"] == t["UTMALDG"] == t["LDTM"] == 0                                 # no tcgen05, no tensor copy
    if _ptxas_release() == "13.2":                       # the exact counts of one assembler version
        assert (rep["max_reg"], rep["total_instructions"], t["SYNCS"], t["FENCE"], t["ELECT"]) == (25, 200, 21, 2, 1)


@needs_tools
@pytest.mark.skipif(not shutil.which("fatbinary"), reason="needs fatbinary")
def test_a_device_elf_embedded_in_a_container_is_found(tmp_path):
    cubin = _cubin(tmp_path)
    fat = tmp_path / "bulk_ring.fatbin"
    subprocess.run(["fatbinary", f"--create={fat}", f"--image3=kind=elf,sm=120a,file={cubin}"], check=True)
    direct = sass_stats.inspect_object(cubin, with_sass=True)
    found = sass_stats.inspect_object(fat, with_sass=True)
    keys = ("device_elfs", "max_reg", "max_stack", "total_instructions", "tracked")
    assert {k: found[k] for k in keys} == {k: direct[k] for k in keys}


def test_an_object_without_device_code_is_refused(tmp_path):
    p = tmp_path / "host.o"
    p.write_bytes(b"\x7fELF" + bytes(60))
    with pytest.raises(RuntimeError, match="no embedded CUDA device ELF"):
        sass_stats.inspect_object(p)
