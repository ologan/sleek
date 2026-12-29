# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Pure-CPU, torch-free tests for ``sleek.bisect`` and ``sleek._cli.bisect``."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pytest

from sleek import bisect as _bisect
from sleek._cli import bisect as _cli_bisect
from sleek.graph import Block, StepGraph


def _make_chain(diverge_at: int | None = None, *, contract_tag: str = "v1") -> tuple[StepGraph, object]:
    g = StepGraph("chain")
    g.declare("x", (8,), "float32", persistent=True)
    for i in range(6):
        g.declare(f"h{i}", (8,), "float32")
    for i in range(6):
        in_name = "x" if i == 0 else f"h{i - 1}"
        out_name = f"h{i}"

        def _fwd(ctx, _in=in_name, _out=out_name, _i=i):
            arr = ctx[_in] + np.float32(1.0)
            if diverge_at is not None and _i == diverge_at:
                arr = arr.copy()
                arr[3] = np.nextafter(arr[3], np.float32(1e9))
                arr[5] = np.float32("nan")
            ctx[_out] = arr

        g.add_block(
            Block(
                name=f"layer_{i}",
                inputs=(in_name,),
                outputs=(out_name,),
                forward_fn=_fwd,
                kind="linear",
                contracts=(contract_tag if i == 4 else "v1",),
            )
        )
    return g, g.plan_slabs()


def test_bisect_step_graph_exact_and_first_divergence(tmp_path: Path):
    inp = {"x": np.arange(8, dtype=np.float32)}
    ga, pa = _make_chain(None, contract_tag="v1")
    gb_same, pb_same = _make_chain(None, contract_tag="v1")
    rep_ok = _bisect.bisect((ga, pa), (gb_same, pb_same), inp, label_a="sm_120a", label_b="sm_100f")
    assert rep_ok.exact_match
    assert rep_ok.first_diff_index is None
    assert "EXACT MATCH" in rep_ok.explain()

    gb_bad, pb_bad = _make_chain(4, contract_tag="v2")
    rep = _bisect.bisect(
        (ga, pa),
        (gb_bad, pb_bad),
        inp,
        label_a="commit_a",
        label_b="commit_b",
        save_dir=tmp_path,
        binary_search=True,
    )
    assert not rep.exact_match
    assert rep.first_diff_index == 4
    assert rep.matched_nodes == 4
    assert rep.first_diff is not None
    assert rep.first_diff.name == "layer_4"
    assert rep.first_diff.bit_diff_count == 2
    assert rep.first_diff.max_ulp == 1
    assert rep.first_diff.nan_mismatch == 1
    assert "contracts" in rep.plan_diffs
    assert rep.input_digest_match is True
    assert rep.search_steps < 6
    txt = rep.explain()
    assert "first_diff_index : 4" in txt and "max_ulp=1" in txt and "nan_mismatch=1" in txt

    # Saved snapshots reload identically
    reloaded = _bisect.compare_snapshots(tmp_path / "snap_a.npz", tmp_path / "snap_b.npz", binary_search=False)
    assert reloaded.first_diff_index == 4 and reloaded.first_diff.bit_diff_count == 2


def test_bisect_digest_only_and_inplace_isolation():
    inp = {"x": np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)}

    def node_a(ctx):
        ctx["x"] += 1.0
        return {"y": ctx["x"].copy()}

    def node_b(ctx):
        ctx["x"] += 1.0
        return {"y": ctx["x"].copy()}

    rep = _bisect.bisect([("n0", node_a)], [("n0", node_b)], inp, save_bits=False)
    assert rep.exact_match
    # Original caller array was not mutated
    np.testing.assert_array_equal(inp["x"], np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32))


def test_bisect_cli_snapshot_compare_and_run(tmp_path: Path, capsys):
    mod_a = tmp_path / "run_a.py"
    mod_b = tmp_path / "run_b.py"
    mod_a.write_text(
        "import numpy as np\n"
        "def run(inputs):\n"
        "    x = inputs['x']\n"
        "    return [('n0', x + 1), ('n1', x + 2), ('n2', x + 3)]\n",
        encoding="utf-8",
    )
    mod_b.write_text(
        "import numpy as np\n"
        "def run(inputs):\n"
        "    x = inputs['x']\n"
        "    bad = x + 2\n"
        "    bad[0] += 0.5\n"
        "    return [('n0', x + 1), ('n1', bad), ('n2', bad + 1)]\n",
        encoding="utf-8",
    )
    in_path = tmp_path / "inputs.npz"
    np.savez(in_path, x=np.arange(4, dtype=np.float32))
    snap_a = tmp_path / "a.npz"
    snap_b = tmp_path / "b.npz"

    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd")
    _cli_bisect.add_bisect_subparser(sub)

    assert _cli_bisect.cmd_bisect(parser.parse_args(["bisect", "snapshot", f"{mod_a}::run", "--inputs", str(in_path), "--out", str(snap_a)])) == 0
    assert _cli_bisect.cmd_bisect(parser.parse_args(["bisect", "snapshot", f"{mod_b}::run", "--inputs", str(in_path), "--out", str(snap_b)])) == 0
    capsys.readouterr()

    rc = _cli_bisect.cmd_bisect(parser.parse_args(["bisect", "compare", str(snap_a), str(snap_b), "--json"]))
    assert rc == 1
    out = json.loads(capsys.readouterr().out)
    assert out["first_diff_index"] == 1
    assert out["first_diff"]["name"] == "n1"
    assert out["first_diff"]["max_abs"] == pytest.approx(0.5)

    rc_run = _cli_bisect.cmd_bisect(parser.parse_args(["bisect", "run", f"{mod_a}::run", f"{mod_b}::run", "--inputs", str(in_path), "--json"]))
    assert rc_run == 1
    out_run = json.loads(capsys.readouterr().out)
    assert out_run["first_diff_index"] == 1


def test_bisect_branched_dag_non_monotone_nodes():
    """Prefix-hash binary search must find node 1 even when independent branch node 2 matches."""
    a_ok = np.array([1.0, 2.0], dtype=np.float32)
    b_bad1 = np.array([1.0, 9.0], dtype=np.float32)
    b_bad3 = np.array([5.0, 2.0], dtype=np.float32)

    snap_a = _bisect.snapshot(
        {"n0": a_ok, "n1": a_ok, "n2": a_ok, "n3": a_ok, "n4": a_ok},
        inputs={"x": a_ok},
        name="a",
    )
    # n0 matches, n1 diverges, independent n2 MATCHES, n3 diverges, n4 diverges.
    # Node-wise binary search sees mid=2 matching and falsely jumps to 3; prefix hashes MUST return 1.
    snap_b = _bisect.snapshot(
        {"n0": a_ok, "n1": b_bad1, "n2": a_ok, "n3": b_bad3, "n4": b_bad3},
        inputs={"x": a_ok},
        name="b",
    )
    rep = _bisect.compare_snapshots(snap_a, snap_b, binary_search=True)
    assert not rep.exact_match
    assert rep.first_diff_index == 1
    assert rep.first_diff is not None and rep.first_diff.name == "n1"
    assert rep.first_diff.bit_diff_count == 1


def test_bisect_tuple_inplace_isolation_and_index_mismatch():
    arr = np.array([1.0, 2.0, 3.0], dtype=np.float32)

    def run_a(inp):
        inp[0][0] = 99.0  # in-place mutation inside tuple must NOT leak to run_b
        return [("n0", inp[0].copy())]

    def run_b(inp):
        return [("n0", inp[0].copy())]

    rep = _bisect.bisect(run_a, run_b, (arr,))
    assert not rep.exact_match
    assert rep.first_diff_index == 0
    assert rep.first_diff is not None and rep.first_diff.bit_diff_count == 1
    assert float(arr[0]) == 1.0

    # Index-only mismatch returns kind='index_mismatch' instead of raising AssertionError
    sn_a = _bisect.snapshot({"n0": np.ones(2, np.float32)}, name="a")
    sn_b = _bisect.Snapshot(
        version=sn_a.version,
        name="b",
        target="",
        metadata={},
        inputs_digest=sn_a.inputs_digest,
        input_names=sn_a.input_names,
        nodes=(
            _bisect.NodeRecord(
                index=7,
                name=sn_a.nodes[0].name,
                phase=sn_a.nodes[0].phase,
                output_names=sn_a.nodes[0].output_names,
                digests=sn_a.nodes[0].digests,
                dtypes=sn_a.nodes[0].dtypes,
                shapes=sn_a.nodes[0].shapes,
                nbytes=sn_a.nodes[0].nbytes,
            ),
        ),
    )
    rep_idx = _bisect.compare_snapshots(sn_a, sn_b, binary_search=True)
    assert not rep_idx.exact_match
    assert rep_idx.first_diff is not None and rep_idx.first_diff.kind == "index_mismatch"


