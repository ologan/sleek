# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Tests for ``SLK-PTX-001..004`` DSL-first PTX-usage rules and ``sleek-ptx`` artifact bridge."""
from __future__ import annotations

from pathlib import Path

from sleek.lint import LintConfig, check, check_source

_CLEAN_RING_PTX = """\
.version 8.8
.target sm_120a
.address_size 64
.visible .entry k_ring(.param .u64 p0)
{
    .reg .b32 %r<16>;
    .reg .b64 %rd<8>;
    .reg .pred %p<4>;
    mov.u32 %r1, 0;
    mov.u32 %r2, 64;
L_loop:
    mbarrier.try_wait.parity.shared::cta.b64 %p1, [%r2], %r1;
    mbarrier.arrive.expect_tx.shared::cta.b64 %rd2, [%r1], 16384;
    cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%r3], [%rd1, {%r4, %r5}], [%r1];
    mbarrier.try_wait.parity.shared::cta.b64 %p2, [%r1], %r1;
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%r6, %r7, %r8, %r9}, [%r3];
    fence.proxy.async.shared::cta;
    bar.warp.sync 0xffffffff;
    mbarrier.arrive.shared::cta.b64 %rd3, [%r2];
    ret;
}
"""


def test_slk_ptx_001_user_warns_internal_errors():
    src = 'PTX = ".visible .entry my_k(\\n    .param .u64 p\\n) { ret; }"\n'
    uf = check_source(src, filename="mod/custom.py", profile="user")
    p1_u = [f for f in uf if f["rule_id"] == "SLK-PTX-001"]
    assert p1_u and p1_u[0]["severity"] == "warning"

    inf = check_source(src, filename="mod/custom.py", profile="internal")
    p1_i = [f for f in inf if f["rule_id"] == "SLK-PTX-001"]
    assert p1_i and p1_i[0]["severity"] == "error"

    # Raw PTX compile APIs also trigger SLK-PTX-001
    api_src = "cubin = compile_ptx_to_cubin(ptx, target='sm_100f')\n"
    api_f = check_source(api_src, filename="mod/caller.py", profile="user")
    assert any(f["rule_id"] == "SLK-PTX-001" and f["severity"] == "warning" for f in api_f)

    # Allowlisted file passes SLK-PTX-001
    cfg = LintConfig(profile="internal", raw_ptx_allowlist=("mod/allowed.py",))
    af = check_source(src, filename="mod/allowed.py", config=cfg)
    assert not any(f["rule_id"] == "SLK-PTX-001" for f in af)


def test_slk_ptx_002_inline_ptx_distinguished_from_001():
    src = 'inline_ptx("elect.sync %p0, 0xffffffff;")\n'
    # Off in user profile
    assert not check_source(src, filename="mod/op.py", profile="user")
    # Warning in internal outside allowlist
    inf = check_source(src, filename="mod/op.py", profile="internal")
    assert {f["rule_id"] for f in inf} == {"SLK-PTX-002"}
    assert inf[0]["severity"] == "warning"
    # Suppressed inside inline-ptx-allowlist
    cfg = LintConfig(profile="internal", inline_ptx_allowlist=("mod/emit/**",))
    assert not check_source(src, filename="mod/emit/intrinsics.py", config=cfg)


def test_slk_ptx_003_justification_and_stale_pure_ptx_label():
    # Missing justification on SLK-PTX-001 ignore
    src_no_reason = 'PTX = ".visible .entry k() { ret; }"  # sleek: ignore[SLK-PTX-001]\n'
    f1 = check_source(src_no_reason, filename="mod/a.py", profile="internal")
    assert any(f["rule_id"] == "SLK-PTX-003" for f in f1)

    # With hardware reason -> clean
    src_ok = 'PTX = ".visible .entry k() { ret; }"  # sleek: ignore[SLK-PTX-001] -- driver JIT extern func\n'
    f2 = check_source(src_ok, filename="mod/a.py", profile="internal")
    assert not any(f["rule_id"] in {"SLK-PTX-001", "SLK-PTX-003"} for f in f2)

    # Stale "pure-PTX" docstring on zero-PTX module
    src_stale = '"""Pure-PTX Layer-2 kernel."""\nx = 1\n'
    f3 = check_source(src_stale, filename="mod/b.py", profile="internal")
    assert any(f["rule_id"] == "SLK-PTX-003" for f in f3)

    # Negated phrasing is ignored (no false positive)
    src_neg = '"""Migrated from pure-PTX to CuTe DSL."""\nx = 1\n'
    f4 = check_source(src_neg, filename="mod/c.py", profile="internal")
    assert not any(f["rule_id"] == "SLK-PTX-003" for f in f4)


def test_slk_ptx_004_hand_authored_fragment_strings():
    frag = 'def emit_frag():\n    return "mov.u32 %r1, 0; add.u32 %r2, %r1, 4;"\n'
    uf = check_source(frag, filename="mod/frag.py", profile="user")
    assert any(f["rule_id"] == "SLK-PTX-004" and f["severity"] == "warning" for f in uf)
    inf = check_source(frag, filename="mod/frag.py", profile="internal")
    assert any(f["rule_id"] == "SLK-PTX-004" and f["severity"] == "error" for f in inf)

    # inline_ptx arguments belong to SLK-PTX-002, never SLK-PTX-004
    ok_inline = 'inline_ptx("mov.u32 %r1, 0; add.u32 %r2, %r1, 4;")\n'
    f_in = check_source(ok_inline, filename="mod/frag.py", profile="user")
    assert not any(f["rule_id"] == "SLK-PTX-004" for f in f_in)


def test_ptx_bridge_delegates_to_sleek_ptx(tmp_path: Path):
    good = tmp_path / "good.ptx"
    good.write_text(_CLEAN_RING_PTX, encoding="utf-8")
    r_good = check([good], profile="user", no_cache=True)
    assert r_good["ok"] is True

    bad = tmp_path / "bad.ptx"
    bad.write_text(_CLEAN_RING_PTX.replace("    fence.proxy.async.shared::cta;\n", ""), encoding="utf-8")
    r_bad = check([bad], profile="user", no_cache=True)
    assert r_bad["ok"] is False
    assert any(f["rule_id"] == "SLK-FENCE-001" for f in r_bad["findings"])

    # Inline // sleek: ignore[...] suppresses advice rules in .ptx
    adv = tmp_path / "adv.ptx"
    adv.write_text(
        _CLEAN_RING_PTX.replace(
            "    bar.warp.sync 0xffffffff;\n",
            "    // sleek: ignore[SLK-FENCE-002] -- single-warp test\n",
        ),
        encoding="utf-8",
    )
    r_adv = check([adv], profile="user", no_cache=True)
    assert r_adv["ok"] is True
