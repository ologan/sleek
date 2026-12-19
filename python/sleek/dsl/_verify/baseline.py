# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Baselines: the generator's own GPU-verified output is the regression reference.

  python -m sleek.dsl check  [NAME ...]           CPU: compile, fingerprint, lint; compare with baselines/
  python -m sleek.dsl build  [NAME ...]           CPU: the same without the comparison
  python -m sleek.dsl update NAME ... --why TEXT  CPU build, GPU verification (runner hook), then rewrite the
                                             baselines that passed -- only those
  python -m sleek.dsl rebind NAME ... --why TEXT  CPU: the plan hash changed but the PTX did not -- carry the
                                             verification over (refused unless bag and norm both equal)

A baseline (``baselines/<name>.json``) holds the PTX fingerprint of the kernel entry (``bag`` and
``norm``: sleek/dsl/_tools/ptx_fingerprint.py), the plan hash, the fence lint of the kernel and of its
unfenced control (sleek/dsl/_tools/fence_lint.py), what verified it (the check's text and per-shape
results, the date, the device, the content hash of the generator's source) and why it was written.
``check`` fails on a changed fingerprint or a failed lint requirement; the only way to accept a new
fingerprint is ``update``, which verifies on the GPU first and refuses to write a baseline whose check
failed, whose kernel the lint does not pass, or whose unfenced control the lint does not fail (the lint
is the shipping requirement: [ev:fence-lint]).
"""
import datetime
import glob
import hashlib
import json
import os
import subprocess
import sys
import time

from .._core.paths import BASELINES, BUILD, ROOT, baselines_of, source_hash


def _parallel(cmds, jobs):
    procs, fails = [], []
    for tag, cmd in cmds:
        while len([p for p in procs if p[1].poll() is None]) >= jobs:
            time.sleep(0.05)
        procs.append((tag, subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                            env={**os.environ, "CUDA_VISIBLE_DEVICES": "",
                                                 "PYTHONDONTWRITEBYTECODE": "1"})))
    for tag, p in procs:
        _, e = p.communicate()
        if p.returncode:
            fails.append((tag, [ln for ln in e.splitlines() if "rror" in ln][-3:]))
    return fails


def default_jobs():
    """Respect the environment CPU allocation when set, else cap at 7."""
    n = os.environ.get("SLEEK_CPU_LIMIT", "").strip()
    if n.isdigit() and int(n) >= 1:
        return int(n)
    return min(7, os.cpu_count() or 4)


def cap_jobs_to_env(jobs: int) -> int:
    """Cap requested worker budget to the active environment CPU allocation when set."""
    budget = max(1, int(jobs))
    n = os.environ.get("SLEEK_CPU_LIMIT", "").strip()
    if n.isdigit() and int(n) >= 1:
        return min(budget, int(n))
    return budget


def split_target_jobs(n_targets: int, jobs: int) -> tuple[int, list[int]]:
    """Split total CPU job budget across multiple targets without oversubscribing."""
    budget = cap_jobs_to_env(jobs)
    n_t = max(1, int(n_targets))
    conc = min(n_t, budget)
    if conc == n_t:
        base, rem = divmod(budget, conc)
        return conc, [base + (1 if i < rem else 0) for i in range(n_t)]
    return conc, [1] * n_t


def sub_env_for_target_jobs(target_jobs: int) -> dict[str, str]:
    """Build child environment for a target-sliced check subprocess."""
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1"}
    if env.get("SLEEK_CPU_LIMIT", "").strip().isdigit():
        env["SLEEK_CPU_LIMIT"] = str(max(1, int(target_jobs)))
    return env


def build(cat, names, jobs=None, siblings=False, out=BUILD, fresh_rebuild=False, return_reasons=False):
    """Compile every program whose emitted module / plan / toolchain changed (and its unfenced control;
    with ``siblings`` also the sibling kernel of each program whose check uses the exact mode) in a
    persistent parallel worker pool (LPT longest-module-first), fingerprint, lint, and write each manifest.
    Pass ``fresh_rebuild=True`` (``--fresh``) to bypass incremental module-hash reuse.
    Returns ({name: fingerprint and lint}, [failed tags])."""
    from .._core.artefacts import artefacts
    from .._core.paths import locks_of
    from .._core.plan.core import make_plan
    from .._device import manifest
    from .._device.compile import compile_batch, fingerprint_and_lint, ptx_of, toolchain_signature
    from .._oracle.interp import apply_rewrites, exact_reproducible, plan_order, sibling
    os.makedirs(out, exist_ok=True)
    if jobs is None:
        jobs = default_jobs()
    cur_tc = toolchain_signature()
    ld = locks_of(cat)

    def _file_sha(path):
        if not os.path.exists(path):
            return None
        with open(path, "rb") as fh:
            return hashlib.sha256(fh.read()).hexdigest()

    def _is_fresh(name, plan_hash, mod_sha, target, has_ctrl=False, ctl_sha=None):
        if fresh_rebuild:
            return False
        mf = os.path.join(out, name + ".meta.json")
        if not os.path.exists(mf):
            return False
        if ptx_of(out, name, control=False) is None:
            return False
        if has_ctrl and ptx_of(out, name, control=True) is None:
            return False
        try:
            m = json.load(open(mf))
        except (OSError, ValueError):
            return False
        if m.get("plan") != plan_hash:
            return False
        if m.get("target") and m.get("target") != target:
            return False
        if m.get("toolchain") and m.get("toolchain") != cur_tc:
            return False
        recorded_sha = m.get("module_sha256")
        if recorded_sha is not None:
            if recorded_sha != mod_sha:
                return False
        else:
            # Backwards-compatible upgrade for pre-.meta.json: compare emitted.py on disk.
            if _file_sha(os.path.join(out, name + ".py")) != mod_sha:
                return False
        if has_ctrl and ctl_sha is not None:
            rec_ctl = m.get("ctl_module_sha256")
            if rec_ctl is not None:
                if rec_ctl != ctl_sha:
                    return False
            elif _file_sha(os.path.join(out, name + "_ctl.py")) != ctl_sha:
                return False
        if recorded_sha is None or (has_ctrl and ctl_sha is not None and m.get("ctl_module_sha256") is None):
            m["module_sha256"] = mod_sha
            if has_ctrl and ctl_sha is not None:
                m["ctl_module_sha256"] = ctl_sha
            m.setdefault("target", target)
            m.setdefault("toolchain", cur_tc)
            try:
                json.dump(m, open(mf, "w"), indent=1)
            except OSError:
                pass
        return True

    # Schedule heaviest emitted modules first (LPT) to avoid long single-core tail waits.
    weighted = []
    ctl_shas = {}
    cached_progs = {}
    req_pdl_map = {}
    for n in names:
        p = cat.program(n)
        cached_progs[n] = p
        art = artefacts(p, lock_dir=ld, check_lock=True)
        pl = art.plan
        abi = manifest.program_abi(p)
        gemm = abi.is_gemm     # true GEMM/chained-GEMM kernels only (excludes data-flow model_ops GEMV)
        req_pdl_map[n] = (pl.get("model.pdl") is True or pl.get("attn.pdl") is True)
        mod_sha = hashlib.sha256(art.module.encode("utf-8")).hexdigest()
        target = getattr(p, "target", "sm_120a")
        fam = pl.get("family", abi.family)
        from .._core.graph.program import opaque_lowp_spec as _opaque_lowp_spec
        has_ctrl = (
            gemm
            or (fam == "grouped_gemm" and int(pl.get("grouped_gemm.stages", 1)) > 1)
            or (fam == "attention" and (
                pl.get("attn.op") == "prefill_tc"
                or _opaque_lowp_spec(p) is not None
            ))
        )
        ctl_sha = None
        if has_ctrl:
            if gemm:
                p_ctl = cat.program(n)
                p_ctl.pin({"recipe.release_fence": False}, "the unfenced control: the fence lint must fail it")
                ctl_sha = hashlib.sha256(artefacts(p_ctl, lock_dir=ld, check_lock=False).module.encode("utf-8")).hexdigest()
            else:
                ctl_sha = mod_sha
            ctl_shas[n] = ctl_sha
        need_main = not _is_fresh(n, pl.hash(), mod_sha, target, has_ctrl=has_ctrl, ctl_sha=ctl_sha)
        need_sib = False
        if siblings and gemm and exact_reproducible(apply_rewrites(p, pl), plan_order(pl))[0]:
            s = sibling(p)
            s_art = artefacts(s, lock_dir=ld, check_lock=False)
            s_sha = hashlib.sha256(s_art.module.encode("utf-8")).hexdigest()
            need_sib = not _is_fresh(s.name, s_art.plan.hash(), s_sha, getattr(s, "target", target))
        if not (need_main or need_sib):
            continue
        # Weight by emitted module size (plus GEMM bonus) so giant multi-kernel modules start at t=0.
        w = len(art.module) + (20000 if gemm else 0)
        if need_main:
            weighted.append((-w, (n, cat.__file__, n, out, False, False, True)))
            if has_ctrl:
                weighted.append((-(w - 1), (n + " control", cat.__file__, n, out, True, False, False)))
        if need_sib:
            weighted.append((-(w - 2), (n + " sibling", cat.__file__, n, out, False, True, False)))
    weighted.sort(key=lambda x: x[0])
    tasks = [t for _, t in weighted]
    fails = compile_batch(tasks, jobs, fresh=fresh_rebuild)
    fail_reasons: dict[str, str] = {}
    for tag, err in fails:
        err_s = " | ".join(str(x) for x in err) if isinstance(err, (list, tuple)) else str(err)
        fail_reasons[tag] = err_s
        base_tag = tag.split(" ", 1)[0]
        if base_tag not in fail_reasons:
            fail_reasons[base_tag] = err_s
        print(f"[build] {tag}: COMPILE FAILED {err}", flush=True)
    failed = {t for t, _ in fails}
    fp_work = []
    metas = {}
    for n in names:
        mf = os.path.join(out, n + ".meta.json")
        if n in failed:
            continue
        if not os.path.exists(mf):
            failed.add(n)
            fail_reasons.setdefault(n, "missing meta.json after build")
            continue
        meta = json.load(open(mf))
        if n in ctl_shas and meta.get("ctl_module_sha256") != ctl_shas[n]:
            meta["ctl_module_sha256"] = ctl_shas[n]
            try:
                json.dump(meta, open(mf, "w"), indent=1)
            except OSError:
                pass
        metas[n] = meta
        fp_work.append((out, n, req_pdl_map.get(n, False)))

    fp_map = {}
    if jobs > 1 and len(fp_work) >= 16:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=min(jobs, len(fp_work))) as ex:
            for n, fp in ex.map(_fp_lint_one, fp_work, chunksize=8):
                fp_map[n] = fp
    else:
        for item in fp_work:
            n, fp = _fp_lint_one(item)
            fp_map[n] = fp

    built = {}
    for n in names:
        fp = fp_map.get(n)
        if fp is None:
            if n not in failed:
                failed.add(n)
                fail_reasons.setdefault(n, "missing PTX after build")
            continue
        meta = metas[n]
        prog = cached_progs[n]
        m = manifest.write(prog, meta, fp, out)
        built[n] = {**fp, "plan": meta["plan"], "numeric_hash": m["numeric_hash"], "family": manifest.program_abi(prog).family}
        print(f"[build] {n}: norm {fp['norm']} bag {fp['bag']} plan {meta['plan']} lint {fp['lint'].upper()} "
              f"({fp['fenced']}/{fp['releases']} releases fenced, {fp['fence_and_warp_sync']} with the warp sync); "
              f"control {fp['control_lint'].upper()}", flush=True)
    if return_reasons:
        return built, sorted(failed), fail_reasons
    return built, sorted(failed)


def _fp_lint_one(args):
    out, n, req_pdl = args
    from .._device.compile import fingerprint_and_lint
    return n, fingerprint_and_lint(out, n, require_pdl_entry_wait=req_pdl)


def _lint_record(cur):
    """The baseline's lint record; a kernel without a product also records whether its PTX is free of asynchronous
    shared-memory traffic."""
    rec = {k: cur[k] for k in ("lint", "control_lint", "releases", "fenced", "fence_and_warp_sync")}
    if cur.get("family", "gemm") != "gemm":
        rec.update(family=cur["family"], async_free=cur.get("async_free", False))
    if cur.get("tcgen05"):
        rec["tcgen05"] = dict(cur["tcgen05"])
    return rec


def lint_ok(cur):
    """A kernel ships only if the fence lint passes it and fails its unfenced control (a GEMM kernel), or finds nothing
    to fence in a kernel without a product."""
    from .._tools.fence_lint import lint_accepts
    return lint_accepts(cur["lint"], cur.get("control_lint"), cur.get("releases", 0), cur.get("family", "gemm"),
                        cur.get("async_free", False))


def load_baseline(name, base=BASELINES, target="sm_120a"):
    """Load committed C5 baseline from ``<base>/<target>/<name>.json`` (never falls back across catalogs)."""
    from . import records as _rec
    p = _rec.record_path(base, name, target)
    if p.exists():
        return json.load(open(p, encoding="utf-8"))
    # Legacy flat path fallback only within the SAME base directory (never to Sleek's BASELINES)
    flat = os.path.join(base, name + ".json")
    if os.path.exists(flat):
        return json.load(open(flat, encoding="utf-8"))
    return None


def _toolchain_info() -> dict[str, str]:
    """Snapshot of the active compiler/driver toolchain for Schema-3 baseline provenance."""
    from . import records as _rec
    return _rec.collect_toolchain()


def check_target_compile(cat, names, target, *, jobs=None, out=None, fresh_rebuild=False, pin=False):
    """Plan, emit, compile, fingerprint, and lint all non-refusing programs for ``target``.

    When ``target`` lacks ``warp_mma_f16bf16`` (e.g. ``sm_100f``), asserts ``warp_mma == 0`` (and checks
    compiled PTX for zero ``mma.sync`` instructions). When ``pin=True``, writes CPU-only fingerprint pins
    under ``pins/<target>/<name>.pin.json`` and plan locks under ``locks/<target>/<name>.lock.json``.
    """
    from .._core.base import TARGETS, EmitError
    from .._core.emit.sm12x.gemm import emit as _emit
    from .._core.paths import lock_path_for, locks_of, numeric_lock_path_for, pins_of
    from .._core.plan.core import make_plan
    from .._core.target_rules import evaluate_target_rules
    from .._device.compile import compile_batch, fingerprint_and_lint
    from . import records as _rec

    tgt = TARGETS[target]
    out_dir = out or os.path.join(BUILD, f"target_{target}")
    os.makedirs(out_dir, exist_ok=True)
    jobs = jobs or default_jobs()
    t0 = time.monotonic()

    refused, unsupported, warp_mma, tcgen05, non_mma = [], [], [], [], []
    refused_rule_counts: dict[str, int] = {}
    refused_sole_unlock: dict[str, int] = {}
    weighted_compile_jobs = []
    req_pdl_map = {}
    plans_by_name = {}
    lock_fail = []
    ldir = locks_of(cat)
    pdir = pins_of(cat)
    bdir = baselines_of(cat)
    for n in names:
        p = cat.program(n)
        p.target = target
        try:
            plan = make_plan(p)
            code = _emit(p, plan)
        except EmitError as exc:
            if exc.code in ("E-ARCH", "E-TARGET"):
                refused.append(n)
                rs = evaluate_target_rules(p, tgt)
                rids = [r.rule for r in rs] if rs else [f"plan_{exc.code.lower().replace('-', '_')}"]
                for rid in rids:
                    refused_rule_counts[rid] = refused_rule_counts.get(rid, 0) + 1
                if len(rids) == 1:
                    refused_sole_unlock[rids[0]] = refused_sole_unlock.get(rids[0], 0) + 1
                continue
            raise
        if not pin:
            nlp = numeric_lock_path_for(ldir, n)
            if os.path.exists(nlp):
                try:
                    plan.check_numeric_lock(json.load(open(nlp, encoding="utf-8")))
                except EmitError as exc:
                    lock_fail.append((n, str(exc)))
            lp = lock_path_for(ldir, n, target)
            if os.path.exists(lp):
                try:
                    plan.check_schedule_lock(json.load(open(lp, encoding="utf-8")))
                except EmitError as exc:
                    lock_fail.append((n, str(exc)))
        plans_by_name[n] = plan
        code_body = "\n".join(ln for ln in code.splitlines() if not ln.lstrip().startswith("#"))
        u_tc = "tcgen05" in code_body or str(plan.get("mma_op", "")).startswith("tcgen05")
        u_bs = "MmaMXF8Op" in code_body or "MmaMXF4Op" in code_body or "MmaMXF4NVF4Op" in code_body
        u_bf = ("MmaF16BF16Op" in code_body or "mma.sync" in code_body) and not u_bs
        if (u_bs and not tgt.has("warp_mma_blockscaled")) or (u_bf and not tgt.has("warp_mma_f16bf16")) or (u_tc and not tgt.has("tcgen05")):
            unsupported.append(n)
        elif u_tc:
            tcgen05.append(n)
        elif u_bf or u_bs:
            warp_mma.append(n)
        else:
            non_mma.append(n)

        mod_path = os.path.join(out_dir, f"{n}.py")
        sha = hashlib.sha256(code.encode("utf-8")).hexdigest()
        meta_path = os.path.join(out_dir, f"{n}.meta.json")
        need_build = fresh_rebuild
        if not need_build:
            if not os.path.exists(meta_path):
                need_build = True
            else:
                try:
                    m = json.load(open(meta_path))
                    if m.get("module_sha256") != sha or m.get("target") != target:
                        need_build = True
                except (OSError, ValueError):
                    need_build = True
        need_ctrl = u_tc
        fam = str(plan.get("family") or "")
        w = len(code)
        if u_tc:
            w += 40000
        if fam in ("radix_sort", "segmented_radix_sort"):
            w += 30000
        if fam == "attention" and ("lowp" in n or "attn_lowp" in code_body or u_tc):
            w += 50000
        if need_build:
            weighted_compile_jobs.append((-w, (n, cat.__file__, n, out_dir, False, False, not pin, target)))
        if need_ctrl:
            from .._device.compile import ptx_of as _ptx_of
            if fresh_rebuild or need_build or _ptx_of(out_dir, n, control=True) is None:
                weighted_compile_jobs.append((-(w - 1), (n + " control", cat.__file__, n, out_dir, True, False, False, target)))
        req_pdl_map[n] = bool(plan.get("pdl") or plan.get("model.pdl") or plan.get("attn.pdl"))

    weighted_compile_jobs.sort(key=lambda x: x[0])
    compile_jobs = [t for _, t in weighted_compile_jobs]
    failed = []
    if compile_jobs:
        fails = compile_batch(compile_jobs, jobs=jobs, target=target, fresh=fresh_rebuild)
        for tag, err in fails:
            failed.append((tag, err))

    # Fingerprint, lint, check baseline reachability, and optionally pin every compiled program for target
    lint_fail = []
    ptx_warp_mma = []
    baseline_fail = []
    no_record = []
    pinned_n = 0
    src_h = source_hash()
    tc_info = _toolchain_info()
    _rec.invalidate_cache()
    failed_names = {fn for fn, _ in failed}
    tcgen05_set = set(tcgen05)
    check_order = [n for n in (warp_mma + tcgen05 + non_mma) if n not in failed_names]
    fp_work = [(out_dir, n, req_pdl_map.get(n, False)) for n in check_order]
    fp_map = {}
    if jobs > 1 and len(fp_work) >= 4:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=min(jobs, len(fp_work))) as ex:
            csz = max(1, min(8, len(fp_work) // max(1, jobs)))
            for n, fp in ex.map(_fp_lint_one, fp_work, chunksize=csz):
                fp_map[n] = fp
    else:
        for item in fp_work:
            n, fp = _fp_lint_one(item)
            fp_map[n] = fp
    for n in check_order:
        fp = fp_map.get(n)
        if fp is None:
            failed.append((n, "missing PTX"))
            continue
        if fp["lint"] == "fail":
            lint_fail.append((n, fp["lint"]))
            continue
        if n in tcgen05_set and fp.get("control_lint") != "fail":
            lint_fail.append((n, f"tcgen05 control_lint={fp.get('control_lint')!r} (expected 'fail')"))
            continue
        if not tgt.has("warp_mma_f16bf16"):
            ptx_dir = os.path.join(out_dir, f"{n}.ptx")
            if os.path.isdir(ptx_dir):
                for fn in sorted(os.listdir(ptx_dir)):
                    if fn.endswith(".ptx"):
                        txt = open(os.path.join(ptx_dir, fn), encoding="utf-8", errors="replace").read()
                        if "mma.sync" in txt:
                            ptx_warp_mma.append(n)
                            break
        if not pin:
            bp = _rec.record_path(bdir, n, target)
            if bp.exists():
                req_c = tuple(plans_by_name[n].get("contracts") or ())
                nh = plans_by_name[n].numeric_hash()
                if _rec.find_verified(fp["norm"], fp["bag"], target, [bdir], required_contracts=req_c, numeric_hash=nh) is None:
                    rec = json.load(open(bp, encoding="utf-8"))
                    baseline_fail.append(
                        f"{n}: built ({fp['norm']}, {fp['bag']}, nh={nh}) != record ({rec.get('norm')}, {rec.get('bag')}, nh={rec.get('numeric_hash')})"
                    )
            else:
                no_record.append(n)
        if pin:
            pl = plans_by_name[n]
            nlp = numeric_lock_path_for(ldir, n)
            os.makedirs(os.path.dirname(nlp), exist_ok=True)
            json.dump(pl.numeric_plan().lock_dict(), open(nlp, "w"), indent=1, sort_keys=True)
            lp = lock_path_for(ldir, n, target)
            os.makedirs(os.path.dirname(lp), exist_ok=True)
            json.dump(pl.schedule_lock_dict(), open(lp, "w"), indent=1, sort_keys=True)
            _rec.write_pin_record(
                pdir,
                program=n,
                target=target,
                norm=fp["norm"],
                bag=fp["bag"],
                plan=pl.hash(),
                program_core=str(pl.get("program.core", "")),
                lint=fp["lint"],
                control_lint=fp.get("control_lint", "not built"),
                toolchain=tc_info,
                source=src_h,
            )
            pinned_n += 1

    dt = time.monotonic() - t0
    warp_ok = (len(warp_mma) == 0 and len(ptx_warp_mma) == 0) if not tgt.has("warp_mma_f16bf16") else True
    ok = (not unsupported) and (not failed) and (not lint_fail) and (not lock_fail) and (not baseline_fail) and warp_ok
    extra = f" pinned={pinned_n}" if pin else ""
    if ptx_warp_mma:
        extra += f" ptx_warp_mma={len(ptx_warp_mma)}"
    if lock_fail:
        extra += f" lock_fail={len(lock_fail)}"
    if baseline_fail:
        extra += f" baseline_fail={len(baseline_fail)}"
    n_not_counted = _rec.count_not_counted_records(bdir, target=target)
    print(
        f"[check:{target}] {'PASS' if ok else 'FAIL'} ({dt:.1f}s): "
        f"refused={len(refused)} unsupported={len(unsupported)} warp_mma={len(warp_mma)} "
        f"tcgen05={len(tcgen05)} non_mma={len(non_mma)} compile_failed={len(failed)} lint_fail={len(lint_fail)} "
        f"not_counted={n_not_counted} no_record={len(no_record)}{extra}",
        flush=True,
    )
    if no_record:
        print(f"  [no-record:{target}] ({len(no_record)}): {', '.join(sorted(no_record))}", flush=True)
    if refused_rule_counts:
        parts = [
            f"{rid}={cnt} (sole_unlock={refused_sole_unlock.get(rid, 0)})"
            for rid, cnt in sorted(refused_rule_counts.items(), key=lambda kv: (-kv[1], kv[0]))
        ]
        print(f"  [refusals:{target}] {', '.join(parts)}", flush=True)
    if failed:
        for fn, fe in failed[:10]:
            print(f"  [compile-fail:{target}] {fn}: {str(fe)[:160]}", flush=True)
    if lock_fail:
        for fn, le in lock_fail[:10]:
            print(f"  [lock-fail:{target}] {fn}: {le[:160]}", flush=True)
    if baseline_fail:
        for be in baseline_fail[:10]:
            print(f"  [baseline-fail:{target}] {be}", flush=True)
    if ptx_warp_mma:
        print(f"  [warp-mma-violation:{target}] {ptx_warp_mma[:10]}", flush=True)
    return ok


def check(cat, names, jobs=None, fresh_rebuild=False, target="sm_120a"):
    from .._core.base import EmitError
    from .._core.plan.core import make_plan
    from . import records as _rec
    run_names = []
    refused_names = []
    for n in names:
        p = cat.program(n)
        p.target = target
        try:
            make_plan(p)
        except EmitError as exc:
            if exc.code in ("E-ARCH", "E-TARGET"):
                refused_names.append((n, exc.code))
                continue
            raise
        run_names.append(n)
    for n, code in refused_names:
        print(f"[check] {n}: REFUSED ({code} on {target})", flush=True)
    built, failed = build(cat, run_names, jobs, fresh_rebuild=fresh_rebuild)
    ok = not failed
    src = source_hash()
    base = baselines_of(cat)
    cur_tc = _toolchain_info()
    tc_warned = False
    for n in run_names:
        cur = built.get(n)
        if cur is None:
            print(f"[check] {n}: NOT BUILT", flush=True)
            ok = False
            continue
        req_c = tuple(getattr(cat.program(n), "contracts", ()) or ())
        hit = _rec.find_verified(cur["norm"], cur["bag"], target, [base], required_contracts=req_c)
        b = hit[1] if hit is not None else load_baseline(n, base, target=target)
        if b is None:
            print(f"[check] {n}: NO BASELINE ({target}; python -m sleek.dsl update {n} --why ...)", flush=True)
            ok = False
            continue
        b_tc = b.get("toolchain") or b.get("verified", {}).get("toolchain")
        if b_tc and cur_tc and not tc_warned:
            diffs = {k: (b_tc.get(k), cur_tc.get(k)) for k in ("cutlass_dsl", "ptxas") if b_tc.get(k) and cur_tc.get(k) and b_tc.get(k) != cur_tc.get(k)}
            if diffs:
                print(f"[check] WARNING: running toolchain differs from baseline ({diffs})", flush=True)
                tc_warned = True
        same = (b["bag"], b["norm"]) == (cur["bag"], cur["norm"]) and b.get("target", target) == target
        ok &= same and lint_ok(cur)
        extra = "" if b["plan"] == cur["plan"] else f" (plan {b['plan']} -> {cur['plan']})"
        vs = b["verified"].get("source")
        extra += "; verified on this source" if vs == src else f"; verified on source {vs} (now {src})"
        if not lint_ok(cur):
            extra += f"; LINT REQUIREMENT FAILS (kernel {cur['lint']}, control {cur['control_lint']})"
        print(f"[check] {n}: {'EQUAL' if same else 'DIFFERENT'} norm {cur['norm']} bag {cur['bag']}{extra}"
              + ("" if same else f"; baseline norm {b['norm']} bag {b['bag']}"), flush=True)
    n_not_counted = _rec.count_not_counted_records(base, target=target)
    print(f"[check] {'PASS' if ok else 'FAIL'} (not_counted={n_not_counted})", flush=True)
    return ok


def write_baselines(names, built, res, why, log, stamp, base=BASELINES, history=None, target="sm_120a", probes_by_name=None):
    """Rewrite Schema-3 baselines at ``<base>/<target>/<name>.json`` whose GPU check and fence lint passed."""
    from . import records as _rec
    written = 0
    tc = _toolchain_info()
    for n in names:
        r, cur = res.get(n), built.get(n)
        if not _rec.result_ran_and_passed(r) or cur is None:
            why_skip = "not run on this card" if (r and r.get("status") == "not_run_on_card") else ("missing" if not r else "failed")
            print(f"[update] {n}: NOT WRITTEN -- check {why_skip} ({log})", flush=True)
            continue
        if not lint_ok(cur):
            print(f"[update] {n}: NOT WRITTEN -- the lint must pass the kernel and fail its unfenced control "
                  f"(kernel {cur['lint']}, control {cur['control_lint']})", flush=True)
            continue
        path = _rec.record_path(base, n, target)
        old = load_baseline(n, base, target=target)
        hist = list((history or {}).get(n, [])) or list((old or {}).get("history", []))
        if old is not None:
            hist.append(f"{old['verified']['date']}: norm {old['norm']} bag {old['bag']}, plan {old['plan']}: "
                        f"{old['verified']['check']}")
        pr_list = (probes_by_name or {}).get(n)
        if pr_list is None and old is not None and (old.get("norm"), old.get("bag")) == (cur["norm"], cur["bag"]):
            pr_list = old.get("probes") or []
        csum = r.get("contract_summary")
        if csum is not None:
            rec = _rec.make_contract_record(
                program=n,
                target=target,
                norm=cur["norm"],
                bag=cur["bag"],
                plan=cur["plan"],
                contracts=csum["contracts"],
                domain=csum["domain"],
                verified_statements=csum["verified_statements"],
                probe_classes=csum["probe_classes"],
                lint=_lint_record(cur),
                device=r.get("device", ""),
                toolchain=tc,
                why=why,
                source=source_hash(),
                date=stamp,
                log=log,
                check=r["check"],
                detail=r.get("detail"),
                history=hist,
                probes=pr_list,
                numeric_hash=str(cur.get("numeric_hash") or ""),
            )
        else:
            rec = _rec.make_record(
                program=n,
                target=target,
                norm=cur["norm"],
                bag=cur["bag"],
                plan=cur["plan"],
                lint=_lint_record(cur),
                oracle=r["check"],
                device=r.get("device", ""),
                toolchain=tc,
                why=why,
                detail=r.get("detail"),
                log=log,
                source=source_hash(),
                date=stamp,
                history=hist,
                probes=pr_list,
                numeric_hash=str(cur.get("numeric_hash") or ""),
            )
            bstats = r.get("bound_stats") or {}
            if isinstance(bstats.get("unbounded_by_output"), dict):
                rec["verified"]["unbounded_by_output"] = {k: int(v) for k, v in sorted(bstats["unbounded_by_output"].items())}
            mnf_map = bstats.get("matched_nonfinite_by_output")
            rec["verified"]["matched_nonfinite_by_output"] = (
                {k: int(v) for k, v in sorted(mnf_map.items())} if isinstance(mnf_map, dict) else {}
            )
        _rec.write_record(path, rec)
        written += 1
        print(f"[update] {n}: WRITTEN norm {cur['norm']} ({r['check']})", flush=True)
    return written


def record_run(log_path, base=BASELINES):
    """Keep a verification run with the baselines: its harness lines (``[verify] ...``; the runner's own
    output and tracebacks are left out) and its JSON results, as baselines/runs/<name>.log / .json.
    Returns the record's path relative to the package root."""
    runs = os.path.join(base, "runs")
    os.makedirs(runs, exist_ok=True)
    name = os.path.splitext(os.path.basename(log_path))[0]
    lines = [ln for ln in open(log_path, errors="replace") if ln.startswith("[verify]")]
    open(os.path.join(runs, name + ".log"), "w").writelines(lines)
    js = os.path.splitext(log_path)[0] + ".json"
    if os.path.exists(js):
        open(os.path.join(runs, name + ".json"), "w").write(open(js).read())
    return os.path.relpath(os.path.join(runs, name + ".log"), ROOT if base == BASELINES else base)


def _compute_probes_for_built(cat, names, built, *, out=BUILD):
    """Compute canonical seeded probe digests for freshly built desk kernels.

    Runs in a short child process via ``python -m sleek.remote.probe_exec`` so ``sleek.dsl._verify``
    keeps strictly downward imports and the parent ``update`` process opens no CUDA context.
    """
    import subprocess
    import sys
    import tempfile

    want = [n for n in names if n in built]
    if not want:
        return {}
    cat_file = getattr(cat, "__file__", None)
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
        out_json = tf.name
    try:
        cmd = [sys.executable, "-m", "sleek.remote.probe_exec", "--build-dir", str(out), "--out-json", out_json]
        if cat_file:
            cmd += ["--catalog", str(cat_file)]
        cmd += want
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"probe computation failed:\n{r.stderr}\n{r.stdout}")
        return json.loads(open(out_json, encoding="utf-8").read())
    finally:
        try:
            os.unlink(out_json)
        except OSError:
            pass


def update(cat, names, why, jobs=None, adapter=None, history=None):
    from .._core.plan.core import make_plan as _make_plan
    from .._core.plan.schema import check_no_diagnostic_fields as _check_no_diag
    if hasattr(cat, "program"):
        for n in names:
            _prog = cat.program(n)
            try:
                _pl = _make_plan(_prog)
            except Exception:
                continue
            _check_no_diag(_pl, prog_name=n, where=getattr(_prog, "where", None))
    from .harness import verify_programs
    base = baselines_of(cat)
    built, _ = build(cat, names, jobs, siblings=True)
    res = verify_programs(names, catalog=cat, adapter=adapter, jobs=jobs, built=built, allow_record_drift=True)
    stamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    logs = sorted(glob.glob(os.path.join(BUILD, "verify_*.log")))
    log = record_run(logs[-1], base=base) if logs else ""
    from .records import result_ran_and_passed as _result_ran_and_passed
    passing = [n for n in names if _result_ran_and_passed(res.get(n)) and built.get(n) is not None and lint_ok(built[n])]
    probes_map = _compute_probes_for_built(cat, passing, built, out=BUILD) if passing else {}
    return write_baselines(names, built, res, why, log, stamp, base=base, history=history, probes_by_name=probes_map) == len(names)


def record_production_from_results(
    cat,
    results_path,
    *,
    target="sm_100f",
    build_dir=None,
    why="remote Modal verification",
    base=None,
):
    """Single harness command to write production Schema-3 records from a remote verification JSON.

    Accepts JSON with ``programs`` / ``verifies`` / ``kernels`` entries, validates live build PTX + lint,
    and writes exclusively via ``records.write_production_record`` (inheriting desk classes, never upgrading).
    """
    from .._device.compile import fingerprint_and_lint
    from . import records as _rec

    base_dir = base or baselines_of(cat)
    bdir = build_dir or os.path.join(BUILD, f"target_{target}")
    data = json.loads(open(results_path, encoding="utf-8").read())
    hw = data.get("hardware") or {}
    remote_drivers = {
        "nvidia_driver": str(hw.get("nvidia_driver") or ""),
        "cuda_driver": str(hw.get("cuda_driver_api") or hw.get("driver_version") or ""),
    }
    device_name = str(hw.get("device_name") or target)
    card_tag = "b300" if "B300" in device_name.upper() else ("b200" if "B200" in device_name.upper() else target)

    by_prog: dict[str, list[dict]] = {}
    for row in data.get("verifies", []) or data.get("kernels", []) or []:
        nm = str(row.get("name") or row.get("program") or "")
        if nm:
            by_prog.setdefault(nm, []).append(row)

    written = 0
    for nm, rows in sorted(by_prog.items()):
        if not all(r.get("status") == "ok" and r.get("digest_match", r.get("oracle_pass", False)) for r in rows):
            print(f"[record-production] {nm}: SKIP (not all rows ok + digest_match)", flush=True)
            continue
        meta_p = os.path.join(bdir, f"{nm}.meta.json")
        if not os.path.exists(meta_p):
            print(f"[record-production] {nm}: SKIP (missing {meta_p})", flush=True)
            continue
        meta = json.load(open(meta_p, encoding="utf-8"))
        from .._core.plan.core import make_plan as _make_plan
        from .._device.manifest import program_abi
        prog = cat.program(nm)
        prog.target = target
        pl = _make_plan(prog)
        fp = fingerprint_and_lint(bdir, nm)
        if fp is None:
            print(f"[record-production] {nm}: SKIP (missing PTX in {bdir})", flush=True)
            continue
        cur = {**fp, "plan": meta["plan"], "family": program_abi(prog).family}
        if not lint_ok(cur):
            print(f"[record-production] {nm}: REFUSED (lint={cur['lint']}, control={cur['control_lint']})", flush=True)
            continue
        probes = [
            {
                "shape_tag": r.get("shape_tag", "default"),
                "shapes": r.get("dims") or r.get("shapes") or {},
                "input_digest": str(r.get("input_digest") or ""),
                "output_digest": str(r.get("got_digest") or r.get("digest") or ""),
            }
            for r in rows
        ]
        desk_missing = not _rec.record_path(base_dir, nm, "sm_120a").is_file()
        target_only = False
        if desk_missing:
            from .._core.base import EmitError as _EmitError
            from .._core.plan.core import make_plan as _make_plan
            p_chk = cat.program(nm)
            p_chk.target = "sm_120a"
            try:
                _make_plan(p_chk)
            except _EmitError as _e:
                if _e.code == "E-ARCH":
                    target_only = True
        # Merge same_digest_as and verified_on with any existing production record for the same (norm, bag);
        # preserve old summary in history when replacing a stale/older (norm, bag).
        existing_same: list[str] = [] if target_only else ["sm_120a"]
        existing_verified_on: list[str] = []
        history: list[str] = []
        old_p = _rec.record_path(base_dir, nm, target)
        if old_p.is_file():
            old_rec = json.loads(old_p.read_text(encoding="utf-8"))
            history = list(old_rec.get("history") or [])
            if (old_rec.get("norm"), old_rec.get("bag")) == (fp["norm"], fp["bag"]):
                for s in old_rec.get("same_digest_as") or []:
                    if s not in existing_same:
                        existing_same.append(s)
                for c in old_rec.get("verified_on") or []:
                    if c not in existing_verified_on:
                        existing_verified_on.append(c)
            else:
                old_dt = (old_rec.get("verified") or {}).get("date", "")
                old_line = f"{old_dt} {old_rec.get('norm')}/{old_rec.get('bag')} same_digest_as={old_rec.get('same_digest_as', [])} ({old_rec.get('why', '')})"
                if old_line not in history:
                    history.append(old_line)
        if card_tag not in existing_same:
            existing_same.append(card_tag)
        if card_tag in ("b200", "b300") and card_tag not in existing_verified_on:
            existing_verified_on.append(card_tag)
        det = _rec.is_deterministic_program(prog, None)
        _rec.write_production_record(
            base_dir,
            program=nm,
            target=target,
            norm=fp["norm"],
            bag=fp["bag"],
            plan=meta["plan"],
            lint=_lint_record(cur),
            oracle=(
                f"Modal {device_name} float64 oracle + exact replay ({len(rows)}/{len(rows)} shapes; {target}-only)"
                if target_only else
                f"Modal {device_name} bit-exact vs sm_120a ({len(rows)}/{len(rows)} shapes)"
            ),
            device=device_name,
            why=why,
            probes=probes,
            same_digest_as=existing_same if det else [],
            remote_class="bound" if target_only else ("exact" if det else "bound"),
            remote_drivers=remote_drivers,
            detail={"results_file": os.path.basename(str(results_path)), "shapes_verified": len(rows), "hardware": hw},
            source=source_hash(),
            deterministic=det,
            verified_on=existing_verified_on or None,
            history=history,
            allow_no_desk=target_only,
            numeric_hash=pl.numeric_hash(),
        )
        written += 1
        print(f"[record-production] {nm}: WRITTEN {target} norm={fp['norm']} ({len(rows)} shapes)", flush=True)
    return written


def rebind(cat, names, why, jobs=None, target="sm_120a"):
    """A plan-only change (a renamed field, a reworded reason that changes a value): the compiled kernel
    is the same, so the baseline's verification carries over.  Refused for any program whose PTX
    differs."""
    from . import records as _rec
    base = baselines_of(cat)
    if target != "sm_120a":
        from .._core.plan.core import make_plan
        from .._device.compile import compile_batch, fingerprint_and_lint
        out_dir = os.path.join(BUILD, f"target_{target}")
        os.makedirs(out_dir, exist_ok=True)
        cjobs = []
        plans = {}
        for n in names:
            p = cat.program(n)
            p.target = target
            pl = make_plan(p)
            plans[n] = pl
            cjobs.append((n, cat.__file__, n, out_dir, False, False, True, target))
            if str(pl.get("mma_op", "")).startswith("tcgen05"):
                cjobs.append((n + " control", cat.__file__, n, out_dir, True, False, False, target))
        failed = [lbl for lbl, _ in compile_batch(cjobs, jobs=jobs or default_jobs(), target=target)]
        built = {}
        for n in names:
            if n in failed:
                continue
            pl = plans[n]
            req_pdl = bool(pl.get("pdl") or pl.get("model.pdl") or pl.get("attn.pdl"))
            cur = fingerprint_and_lint(out_dir, n, require_pdl_entry_wait=req_pdl)
            cur["plan"] = pl.hash()
            cur["numeric_hash"] = pl.numeric_hash()
            cur["family"] = pl.get("family", "gemm")
            built[n] = cur
    else:
        built, failed = build(cat, names, jobs)
    ok = not failed
    for n in names:
        b, cur = load_baseline(n, base, target=target), built.get(n)
        if b is None or cur is None or (b["bag"], b["norm"]) != (cur["bag"], cur["norm"]):
            print(f"[rebind] {n} ({target}): REFUSED -- {'no baseline' if b is None else 'not built' if cur is None else 'the PTX changed'}"
                  "; use update (GPU verification)", flush=True)
            ok = False
            continue
        if not lint_ok(cur):
            print(f"[rebind] {n} ({target}): REFUSED -- the lint must pass the kernel and fail its control", flush=True)
            ok = False
            continue
        b.setdefault("history", []).append(f"rebound: plan {b['plan']} -> {cur['plan']}, PTX equal: {why}")
        b["lint"] = _lint_record(cur)
        b["plan"] = cur["plan"]
        if cur.get("numeric_hash"):
            b["numeric_hash"] = cur["numeric_hash"]
        b["schema"] = _rec.RECORD_SCHEMA
        b["target"] = target
        _rec.write_record(_rec.record_path(base, n, target), b)
        print(f"[rebind] {n} ({target}): plan -> {cur['plan']}, PTX equal (norm {cur['norm']})", flush=True)
    return ok
