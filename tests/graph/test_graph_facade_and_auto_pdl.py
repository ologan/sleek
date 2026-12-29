# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Pure-CPU tests for ``sleek.graph`` facades (``capture``, ``while_``, ``if_``) and fail-closed ``upgrade_pdl='auto'``."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import sleek.graph as sg
from sleek.graph.parameterized import (
    ParameterizedGraph,
    _inspect_kernel_pdl_safety,
    _RecordedOp,
    verify_pdl_safe_ops,
    verify_pdl_safe_ptx,
)

# Minimal synthetic PTX snippets for static PDL verifier tests (never executed).
_PTX_GOOD = """
.version 8.8
.target sm_100a
.address_size 64
.visible .entry k_ok(.param .u64 p_in, .param .u64 p_out) {
    .reg .u64 %rd<4>;
    .reg .f32 %f<2>;
    griddepcontrol.wait;
    ld.param.u64 %rd1, [p_in];
    ld.param.u64 %rd2, [p_out];
    ld.global.f32 %f1, [%rd1];
    st.global.f32 [%rd2], %f1;
    griddepcontrol.launch_dependents;
    ret;
}
"""

_PTX_MISSING_WAIT = """
.version 8.8
.target sm_100a
.address_size 64
.visible .entry k_nowait(.param .u64 p_in, .param .u64 p_out) {
    .reg .u64 %rd<4>;
    .reg .f32 %f<2>;
    ld.param.u64 %rd1, [p_in];
    ld.param.u64 %rd2, [p_out];
    ld.global.f32 %f1, [%rd1];
    st.global.f32 [%rd2], %f1;
    griddepcontrol.launch_dependents;
    ret;
}
"""

_PTX_INACTIVE = """
.version 8.8
.target sm_100a
.address_size 64
.visible .entry k_plain(.param .u64 p_in, .param .u64 p_out) {
    .reg .u64 %rd<4>;
    .reg .f32 %f<2>;
    ld.param.u64 %rd1, [p_in];
    ld.param.u64 %rd2, [p_out];
    ld.global.f32 %f1, [%rd1];
    st.global.f32 [%rd2], %f1;
    ret;
}
"""

_PTX_EARLY_LAUNCH = """
.version 8.8
.target sm_100a
.address_size 64
.visible .entry k_early(.param .u64 p_in, .param .u64 p_out) {
    .reg .u64 %rd<4>;
    .reg .f32 %f<2>;
    griddepcontrol.wait;
    ld.param.u64 %rd1, [p_in];
    ld.param.u64 %rd2, [p_out];
    ld.global.f32 %f1, [%rd1];
    griddepcontrol.launch_dependents;
    st.global.f32 [%rd2], %f1;
    ret;
}
"""


def test_graph_lazy_exports_stay_stdlib_only():
    repo_py = str(Path(__file__).resolve().parents[2] / "python")
    ptx_py = str(Path(__file__).resolve().parents[2] / "packages" / "sleek-ptx" / "src")
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([repo_py, ptx_py, env.get("PYTHONPATH", "")])
    code = (
        "import json, sys, sleek.graph as sg;"
        "mods = sorted(sys.modules);"
        "assert all(k in sg.__all__ for k in ('capture', 'while_', 'if_', 'select_while_strategy', 'IfElseGraphRunner'));"
        "print(json.dumps(mods))"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, env=env)
    loaded = set(json.loads(proc.stdout))
    for banned in ("torch", "cutlass", "sleek.cuda", "sleek._native"):
        assert not any(m == banned or m.startswith(banned + ".") for m in loaded), banned


def test_verify_pdl_safe_ptx_fail_closed():
    ok, msg = verify_pdl_safe_ptx(_PTX_GOOD)
    assert ok, msg

    ok_nw, msg_nw = verify_pdl_safe_ptx(_PTX_MISSING_WAIT)
    assert not ok_nw and "fail" in msg_nw.lower(), msg_nw

    ok_in, msg_in = verify_pdl_safe_ptx(_PTX_INACTIVE)
    assert not ok_in and "inactive" in msg_in.lower(), msg_in

    ok_el, msg_el = verify_pdl_safe_ptx(_PTX_EARLY_LAUNCH)
    assert not ok_el and "launch_dependents" in msg_el, msg_el

    ok_em, _ = verify_pdl_safe_ptx("")
    assert not ok_em

    # Mixed active + inactive .entry functions MUST fail closed!
    mixed_ptx = _PTX_GOOD + "\n" + _PTX_INACTIVE.replace(".version 8.8", "").replace(".target sm_100a", "").replace(".address_size 64", "")
    ok_mix, msg_mix = verify_pdl_safe_ptx(mixed_ptx)
    assert not ok_mix and "inactive" in msg_mix.lower(), msg_mix

    # Comments containing fake .entry should not break or trick verification
    ok_cmt, msg_cmt = verify_pdl_safe_ptx(_PTX_GOOD + "\n/* .entry fake_one() { ret; } */\n")
    assert ok_cmt, msg_cmt


def test_inspect_kernel_and_ops_fail_closed():
    k_good = SimpleNamespace(name="k_good", ptx=_PTX_GOOD)
    k_bad = SimpleNamespace(name="k_bad", ptx=_PTX_MISSING_WAIT)
    k_lint_ok = SimpleNamespace(
        name="k_lint_ok",
        lint={"pdl_lint": "pass", "pdl_entry_wait_ok": True, "drain_violations": []},
    )
    k_lint_incomplete = SimpleNamespace(name="k_lint_inc", lint={"pdl_lint": "pass"})
    k_lint_no_drain = SimpleNamespace(name="k_lint_nd", lint={"pdl_lint": "pass", "pdl_entry_wait_ok": True})
    k_bare_flag = SimpleNamespace(name="k_bare", pdl_safe=True)
    k_lint_fail = SimpleNamespace(name="k_lint_fail", lint={"pdl_lint": "fail"})
    k_lint_inact = SimpleNamespace(name="k_lint_inact", lint={"pdl_lint": "inactive"})
    k_unknown = SimpleNamespace(name="k_unknown")

    assert _inspect_kernel_pdl_safety(k_good)[0] is True
    assert _inspect_kernel_pdl_safety(k_good, pdl_hint=False)[0] is False
    assert _inspect_kernel_pdl_safety(k_bad)[0] is False
    assert _inspect_kernel_pdl_safety(k_lint_ok)[0] is True
    assert _inspect_kernel_pdl_safety(k_lint_incomplete)[0] is False
    assert _inspect_kernel_pdl_safety(k_lint_no_drain)[0] is False
    assert _inspect_kernel_pdl_safety(k_bare_flag)[0] is False
    assert _inspect_kernel_pdl_safety(k_lint_fail)[0] is False
    assert _inspect_kernel_pdl_safety(k_lint_inact)[0] is False
    assert _inspect_kernel_pdl_safety(k_unknown)[0] is False

    op_ok = _RecordedOp(0, "tier1_kernel", "a", lambda: None, lambda n, c: [], pdl_verified=True)
    op_ok2 = _RecordedOp(1, "tier2_compiled", "b", lambda: None, lambda n, c: [], pdl_verified=True)
    op_bad = _RecordedOp(2, "tier1_kernel", "c", lambda: None, lambda n, c: [], pdl_verified=False, pdl_reason="no wait")
    op_unk = _RecordedOp(3, "tier1_copy", "cp", lambda: None, lambda n, c: [], pdl_verified=None)

    assert verify_pdl_safe_ops([op_ok, op_ok2]) == (True, [])
    safe_mix, reasons_mix = verify_pdl_safe_ops([op_ok, op_bad])
    assert not safe_mix and any("no wait" in r for r in reasons_mix)
    safe_unk, reasons_unk = verify_pdl_safe_ops([op_ok, op_unk])
    assert not safe_unk and any("unverified" in r for r in reasons_unk)
    safe_empty, _ = verify_pdl_safe_ops([])
    assert not safe_empty


def test_parameterized_graph_upgrade_pdl_validation():
    pg_auto = ParameterizedGraph(lambda t, x: x, upgrade_pdl="auto", name="pdl_auto")
    assert pg_auto.upgrade_pdl == "auto"
    assert pg_auto.to_dict()["upgrade_pdl"] == "auto"

    pg_true = ParameterizedGraph(lambda t, x: x, upgrade_pdl=True, name="pdl_true")
    assert pg_true.upgrade_pdl is True

    pg_false = ParameterizedGraph(lambda t, x: x, upgrade_pdl=False, name="pdl_false")
    assert pg_false.upgrade_pdl is False

    with pytest.raises(ValueError, match="upgrade_pdl"):
        ParameterizedGraph(lambda t, x: x, upgrade_pdl="maybe")


def test_facade_capture_dynamic_and_select_while_strategy():
    # dynamic capture returns ParameterizedGraph without needing GPU
    pg = sg.capture(lambda t, x: x, dynamic={0: (0,)}, upgrade_pdl="auto", name="cap_dyn")
    assert isinstance(pg, ParameterizedGraph)
    assert pg.dynamic_dims == {0: (0,)}
    assert pg.upgrade_pdl == "auto"

    with pytest.raises(ValueError, match="sample tensor args"):
        sg.capture(lambda t, x: x, object(), dynamic={0: (0,)})
    with pytest.raises(TypeError, match="dynamic="):
        sg.capture(lambda t, x: x, dynamic="bad")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="callable"):
        sg.capture(123)  # type: ignore[arg-type]

    fake_dev = SimpleNamespace(data_ptr=lambda: 0x1000)
    assert sg.select_while_strategy(None, object(), max_iters=4) == "countdown"
    assert sg.select_while_strategy(fake_dev, object(), max_iters=4) == "predicate"
    assert sg.select_while_strategy(None, object(), max_iters=4, continue_flag=fake_dev) == "predicate"
    assert sg.select_while_strategy(None, object(), max_iters=4, cur_tok=fake_dev) == "decode"
    assert sg.select_while_strategy(fake_dev, (object(), object()), max_iters=4) == "pingpong"
    assert sg.select_while_strategy(None, object(), max_iters=4, delta=fake_dev, progress=fake_dev) == "budgeted"
    assert sg.select_while_strategy(None, object(), max_iters=4, strategy="countdown") == "countdown"

    with pytest.raises(ValueError, match="both delta= and progress="):
        sg.select_while_strategy(None, object(), max_iters=4, delta=fake_dev)
    with pytest.raises(TypeError, match="Python callables"):
        sg.select_while_strategy(lambda: True, object(), max_iters=4)
    with pytest.raises(ValueError, match="strategy must be"):
        sg.select_while_strategy(None, object(), max_iters=4, strategy="invalid")
    with pytest.raises(ValueError, match="max_iters"):
        sg.select_while_strategy(None, object(), max_iters=-1)
    with pytest.raises(ValueError, match="max_iters"):
        sg.select_while_strategy(None, object(), max_iters=True)

    with pytest.raises(ValueError, match="strategy='countdown'"):
        sg.select_while_strategy(fake_dev, object(), max_iters=4, strategy="countdown")
    with pytest.raises(TypeError, match="data_ptr"):
        sg.if_(object(), object())
