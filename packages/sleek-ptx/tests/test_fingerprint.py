# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""The PTX fingerprint: what each hash ignores and what it sees, and the key of a compiled module.

A verification record is found by its module's (norm, bag), so the properties below are what keeps a record valid
across a rename and what makes it stale when the code changes.
"""
import os
import textwrap
from pathlib import Path

import pytest

from sleek_ptx import bag_diff, fingerprint, module_fingerprint

HERE = os.path.join(os.path.dirname(__file__), "data")
RING = os.path.join(HERE, "bulk_ring.ptx")
TWO = os.path.join(HERE, "bulk_two_phase.ptx")


def fp_of(tmp_path, text, name="k.ptx"):
    p = tmp_path / name
    p.write_text(text, encoding="utf-8")
    (only,) = fingerprint(str(p)).values()
    return only


def test_the_fixture_fingerprints_are_frozen():
    """A change to the normalisation moves every record's key: these must only change on purpose."""
    assert module_fingerprint(TWO) == ("017a7fe2e6e6ac51", "06bee3045b04a77a")
    assert module_fingerprint(RING) == ("2ff37b5d81623f63", "fa3b8acadc14cdcc")
    two = fingerprint(TWO)["bulk_two_phase"]
    assert (two["kind"], two["total"], two["hash_raw"]) == ("entry", 74, "b5721d1f88c52443")
    assert two["mbarrier_ops"] == {"mbarrier.arrive.expect_tx.shared.b64": 2, "mbarrier.init.shared.b64": 1,
                                   "mbarrier.try_wait.parity.shared::cta.b64": 2}


def test_a_renamed_kernel_keeps_norm_and_bag(tmp_path):
    text = Path(RING).read_text()
    a = fp_of(tmp_path, text, "a.ptx")
    b = fp_of(tmp_path, text.replace("bulk_ring", "tile_ring"), "b.ptx")
    assert "bulk_ring" not in (tmp_path / "b.ptx").read_text()
    assert (a["hash_norm"], a["hash_bag"]) == (b["hash_norm"], b["hash_bag"])
    assert a["hash_raw"] != b["hash_raw"]


def test_renumbered_registers_and_labels_keep_norm(tmp_path):
    text = Path(RING).read_text()
    a = fp_of(tmp_path, text, "a.ptx")
    renamed = text.replace("%r33", "%r95").replace("$L__issued", "$L__copies_issued")
    b = fp_of(tmp_path, renamed, "b.ptx")
    assert (a["hash_norm"], a["hash_bag"]) == (b["hash_norm"], b["hash_bag"]) and a["hash_raw"] != b["hash_raw"]


def test_a_changed_constant_moves_norm_and_bag(tmp_path):
    """Literals are kept: they carry tile sizes and byte counts."""
    text = Path(RING).read_text()
    a = fp_of(tmp_path, text, "a.ptx")
    b = fp_of(tmp_path, text.replace("[%r20], 4112;", "[%r20], 4096;"), "b.ptx")
    assert a["hash_norm"] != b["hash_norm"] and a["hash_bag"] != b["hash_bag"]


def test_reordered_instructions_keep_bag_and_move_norm(tmp_path):
    """Registers are numbered by first use, so the swap is of a fence and the instruction after it."""
    text = Path(RING).read_text()
    one, two = "\tfence.proxy.async.shared::cta;\n", "\tsetp.ne.s32 \t%p11, %r4, 0;\n"
    assert text.count(one + two) == 1
    a = fp_of(tmp_path, text, "a.ptx")
    b = fp_of(tmp_path, text.replace(one + two, two + one), "b.ptx")
    assert a["hash_bag"] == b["hash_bag"] and a["hash_norm"] != b["hash_norm"]


def test_bag_diff_names_the_changed_instruction():
    only_a, only_b = bag_diff(TWO, RING, return_counts=True)
    assert sum(only_a.values()) > 0 and sum(only_b.values()) > 0
    same_a, same_b = bag_diff(RING, RING, return_counts=True)
    assert not same_a and not same_b


# --- the key of a module: one entry, several entries, several files -----------------------------------------------------

_ENTRY_A = textwrap.dedent("""\
    .version 8.8
    .target sm_120a
    .address_size 64
    .visible .entry merge0(.param .u64 p0)
    {
        .reg .u64 %rd<2>;
        ld.param.u64 %rd0, [p0];
        st.global.u32 [%rd0], 1;
        ret;
    }
""")

_ENTRY_B1 = textwrap.dedent("""\
    .visible .entry body_ema(.param .u64 p0)
    {
        .reg .u64 %rd<2>;
        ld.param.u64 %rd0, [p0];
        st.global.u32 [%rd0], 11;
        ret;
    }
""")

_ENTRY_B2 = textwrap.dedent("""\
    .visible .entry body_norm(.param .u64 p0)
    {
        .reg .u64 %rd<2>;
        ld.param.u64 %rd0, [p0];
        st.global.u32 [%rd0], 22;
        ret;
    }
""")


def test_single_entry_keeps_exact_present_hash(tmp_path):
    p = tmp_path / "single.ptx"
    p.write_text(_ENTRY_A, encoding="utf-8")
    direct = next(iter(fingerprint(str(p)).values()))
    assert module_fingerprint(p) == (direct["hash_norm"], direct["hash_bag"])


def test_multi_entry_in_one_file_distinguishes_secondary_kernel(tmp_path):
    keys = []
    for name, second in (("head_ema", _ENTRY_B1), ("head_norm", _ENTRY_B2)):
        p = tmp_path / f"{name}.ptx"
        p.write_text(_ENTRY_A + "\n" + second, encoding="utf-8")
        assert sum(f["kind"] == "entry" for f in fingerprint(str(p)).values()) == 2
        keys.append(module_fingerprint(p))
    assert keys[0][0] != keys[1][0] and keys[0][1] != keys[1][1]


def test_multi_ptx_files_all_covered(tmp_path):
    keys = []
    for name, second in (("mod_a", _ENTRY_B1), ("mod_b", _ENTRY_B2)):
        d = tmp_path / name
        d.mkdir()
        (d / "00_merge.ptx").write_text(_ENTRY_A, encoding="utf-8")
        (d / "01_main.ptx").write_text(".version 8.8\n.target sm_120a\n.address_size 64\n" + second, encoding="utf-8")
        keys.append(module_fingerprint(d / "00_merge.ptx", d / "01_main.ptx"))
        assert module_fingerprint(d / "01_main.ptx", d / "00_merge.ptx") == keys[-1]      # order does not matter
    assert keys[0][0] != keys[1][0] and keys[0][1] != keys[1][1]


def test_a_module_without_a_kernel_entry_is_refused(tmp_path):
    p = tmp_path / "funcs.ptx"
    p.write_text(_ENTRY_A.replace(".visible .entry", ".visible .func"), encoding="utf-8")
    with pytest.raises(ValueError, match="no kernel entry"):
        module_fingerprint(p)
