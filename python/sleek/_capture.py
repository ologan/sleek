# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Graph captures in progress (`sleek.cuda.graph`), so that the graph being captured keeps alive what its work
touches. The DLPack exchange table notes every Sleek tensor handed to a kernel, in native code; Sleek's own
device copies and fills, and `PreparedCall`s, note themselves here.

Also tracks a zero-overhead (outside capture) thread-local stack of captured kernel launches for fail-closed
``CUDAGraph.pdl_audit()`` verification.
"""
import threading
from typing import Any

from . import _native

depth = 0                      # captures in progress in this process, any thread (a fast check for the callers)
keep = _native.capture_keep    # keep(*objs): keep objs alive with this thread's capture, if it has one

_AUDIT_TLS = threading.local()
_AUDIT_LOCK = threading.Lock()
_audit_depth = 0               # active audit scopes in this process (fast single-int guard)


def eval_pdl_lint_dict(lint: Any, *, missing_reason: str = "no pdl_lint metadata") -> tuple[bool, str]:
    """Strict fail-closed PDL safety verdict for an AOT / PTX lint metadata dictionary.

    Requires:
      - ``lint`` is a dict containing ``"pdl_lint" == "pass"`` (case-insensitive);
      - zero ``violations`` / ``pdl_violations`` / ``drain_violations`` / ``inactive_entries``
        (checking ``drain_violations`` strictly before any ``pdl_drain_ok`` flag);
      - if ``entry_wait_ok`` / ``pdl_entry_wait_ok`` / ``pdl_drain_ok`` is present, it is ``True``;
      - explicit entry-wait proof via ``pdl_entry_wait_ok is True``, ``entry_wait_ok is True``,
        or a non-bool integer ``pdl_wait_count >= 1``.
    """
    if not isinstance(lint, dict) or "pdl_lint" not in lint:
        return (False, missing_reason)
    verdict = str(lint.get("pdl_lint") or "inactive").strip().lower()
    if verdict != "pass":
        return (False, f"pdl_lint={verdict}")
    if lint.get("violations") or lint.get("pdl_violations"):
        return (False, "lint reports PDL entry violations")
    if lint.get("drain_violations"):
        return (False, "lint reports SLK-PDL-003 drain violations")
    if lint.get("inactive_entries"):
        return (False, "lint reports PDL-inactive entries")
    if "entry_wait_ok" in lint and lint["entry_wait_ok"] is not True:
        return (False, "lint entry_wait_ok is not True")
    if "pdl_entry_wait_ok" in lint and lint["pdl_entry_wait_ok"] is not True:
        return (False, "lint pdl_entry_wait_ok is not True")
    if "pdl_drain_ok" in lint and lint["pdl_drain_ok"] is not True:
        return (False, "lint pdl_drain_ok is not True")
    has_wait_count = False
    if "pdl_wait_count" in lint:
        raw_waits = lint["pdl_wait_count"]
        if not (isinstance(raw_waits, int) and not isinstance(raw_waits, bool) and raw_waits >= 1):
            return (False, "lint pdl_wait_count must be an int >= 1")
        has_wait_count = True
    has_entry_wait_flag = (lint.get("pdl_entry_wait_ok") is True) or (lint.get("entry_wait_ok") is True)
    if not (has_entry_wait_flag or has_wait_count):
        return (False, "lint missing entry-wait proof (pdl_entry_wait_ok=True or pdl_wait_count>=1)")
    return (True, "")


def pdl_verdict_for_cobject(cobj: Any, artifact: Any = None) -> tuple[bool, str]:
    """Fail-closed PDL audit verdict for a CuTe AOT ``_CObject`` (or explicit ``AotArtifact``)."""
    art = artifact if artifact is not None else getattr(cobj, "_aot_artifact", None)
    lint = getattr(art, "lint", None) if art is not None else None
    return eval_pdl_lint_dict(lint, missing_reason="no pdl_lint metadata")


def begin_capture_audit(*, capture_id: int | None = None) -> list[tuple[str, bool, str]]:
    """Push a new per-capture kernel launch audit frame on the current thread."""
    global _audit_depth
    log: list[tuple[str, bool, str]] = []
    stack = getattr(_AUDIT_TLS, "stack", None)
    if stack is None:
        stack = []
        _AUDIT_TLS.stack = stack
    stack.append((capture_id, log))
    with _AUDIT_LOCK:
        _audit_depth += 1
    return log


def end_capture_audit() -> tuple[tuple[str, bool, str], ...]:
    """Pop and return the active capture kernel launch audit log on the current thread."""
    global _audit_depth
    stack = getattr(_AUDIT_TLS, "stack", None)
    if not stack:
        return ()
    _cap_id, log = stack.pop()
    with _AUDIT_LOCK:
        if _audit_depth > 0:
            _audit_depth -= 1
    return tuple(log)


def record_kernel_launch(
    name: str,
    *,
    pdl_safe: bool,
    reason: str = "",
    stream_handle: int | None = None,
) -> None:
    """Record one captured kernel launch ``(name, pdl_safe, reason)`` on the current thread.

    Strictly zero-cost outside active capture audit scopes (single integer check). When the
    active capture frame carries a CUDA driver ``capture_id``, verifies via
    ``_native.stream_capture_id(stream_handle)`` that the launch targets a stream belonging to
    that capture session (ignoring unrelated eager launches on non-capturing streams while
    still recording event-forked multi-stream capture launches).
    """
    if _audit_depth == 0:
        return
    stack = getattr(_AUDIT_TLS, "stack", None)
    if not stack:
        return
    top_cap_id, top_log = stack[-1]
    if top_cap_id is None:
        top_log.append((str(name), bool(pdl_safe), str(reason)))
        return
    try:
        launch_cap_id = _native.stream_capture_id(None if stream_handle is None else int(stream_handle))
    except (RuntimeError, ValueError):
        launch_cap_id = None
    if launch_cap_id is None:
        return
    if launch_cap_id == top_cap_id:
        top_log.append((str(name), bool(pdl_safe), str(reason)))
        return
    for frame_cap_id, frame_log in reversed(stack[:-1]):
        if frame_cap_id == launch_cap_id:
            frame_log.append((str(name), bool(pdl_safe), str(reason)))
            return
