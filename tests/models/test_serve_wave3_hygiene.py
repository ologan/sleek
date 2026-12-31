# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Wave-3 hygiene & sibling-bugfix tests for ``sleek.models.serve``, ``_attn_cute``, and ``transformer``.

Covers:
  1. ``SamplingSlotSnapshot`` frozen dataclass validation and bit-exact FP32 ``inv_temp`` round-trip.
  2. ``GpuSamplingState.{snapshot_slot,restore_slot,compact_slot}``, ``snapshot_state(..., stream=...)``
     synchronization ordering, and ``CaptureError`` guards.
  3. ``SlotStateProtocol`` runtime-checkable compliance for ``GpuSamplingState`` and custom states.
  4. ``CausalLM.capture_decode_graph`` / ``capture_decode_while_graph`` ``n_splits`` graph-key isolation.
  5. ``ContinuousBatchEngine.close()`` idempotent release of all active KV blocks on early exit.
  6. ``sleek.models._attn_cute`` ``max.NaN.f32`` PTX emission and ``0 B`` local/stack spill audit.
  7. Live GPU non-default-stream ``snapshot_slot``/``restore_slot``/``compact_slot`` RNG continuity
     and ``_attn_cute`` NaN propagation across all 4 non-paged Blackwell attention kernels.
"""
from __future__ import annotations

import inspect
import re
from dataclasses import FrozenInstanceError
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

import sleek
from sleek import CaptureError
from sleek._aot import dsl_ptx_for
from sleek.models import _attn_cute as attn_cute, serve as sv
from sleek.models.serve import _engine as engine_mod, _sampling_state as ss_mod
from sleek.models.serve._workspace import RequestState
from sleek.models.transformer import CausalLM, InferenceWorkspace
from sleek.paged_kv import BlockAllocator
from sleek.ptx import resolve_target
from sleek.quant import bf16_u16_to_f32, f32_to_bf16_u16
from sleek_ptx import lint_text, pdl_lint_text


def _to_bf16_gpu(arr_f32: np.ndarray) -> sleek.Tensor:
    u16 = f32_to_bf16_u16(np.ascontiguousarray(arr_f32, dtype=np.float32))
    return sleek.from_numpy(u16).to("cuda").view(sleek.bfloat16)


def _bf16_to_f32(t: sleek.Tensor) -> np.ndarray:
    u16 = t.view(sleek.uint16).cpu().numpy().copy()
    return bf16_u16_to_f32(u16)


# ---------------------------------------------------------------------------
# 1. CPU: SamplingSlotSnapshot, snapshot_slot / restore_slot / compact_slot
# ---------------------------------------------------------------------------


def test_sampling_slot_snapshot_validation_and_bit_exact_roundtrip() -> None:
    assert "SamplingSlotSnapshot" in sv.__all__
    assert "SamplingSlotSnapshot" in ss_mod.__all__
    assert sv.SamplingSlotSnapshot is ss_mod.SamplingSlotSnapshot

    snap0 = sv.SamplingSlotSnapshot(seed=42, step=7, inv_temp=1.0, top_p=0.95, top_k=32)
    with pytest.raises(FrozenInstanceError):
        snap0.step = 8  # type: ignore[misc]

    # Bit-exact FP32 inv_temp round-trip across tricky non-dyadic temperatures and greedy T=0.0
    st = sv.GpuSamplingState(max_batch=8, device="cpu")
    cases = [
        (0.0, 1.0, 1, 0, 0),
        (0.3, 0.9, 40, 0x11223344, 5),
        (0.7, 0.95, 0, 0xDEADBEEF, 19),
        (1.0, 1.0, 128, 0xFFFFFFFF, 1024),
        (1.3, 0.85, 64, 77, 3),
        (1.0e-3, 0.5, 16, 999, 12),
        (1.0e3, 0.99, 0, 123456, 88),
    ]
    for idx, (temp, tp, tk, seed, step) in enumerate(cases):
        st.init_slot(idx, temperature=temp, top_p=tp, top_k=tk, seed=seed, initial_step=step)
        bits_before = int(st.inv_temp_dev[idx : idx + 1].cpu().numpy().view(np.uint32)[0])
        tp_bits_before = int(st.top_p_dev[idx : idx + 1].cpu().numpy().view(np.uint32)[0])
        snap = st.snapshot_slot(idx)
        assert snap.step == step
        assert snap.seed == (0 if temp == 0.0 else seed)
        assert snap.top_k == (1 if temp == 0.0 else tk)

        st.zero_range(idx, idx + 1)
        st.restore_slot(idx, snap)
        bits_after = int(st.inv_temp_dev[idx : idx + 1].cpu().numpy().view(np.uint32)[0])
        tp_bits_after = int(st.top_p_dev[idx : idx + 1].cpu().numpy().view(np.uint32)[0])
        assert bits_after == bits_before
        assert tp_bits_after == tp_bits_before
        assert st.snapshot_slot(idx) == snap

    # Greedy slot with non-zero step preserves exact step across snapshot/restore
    greedy_snap = sv.SamplingSlotSnapshot(seed=0, step=17, inv_temp=0.0, top_p=1.0, top_k=1)
    st.restore_slot(7, greedy_snap)
    assert st.snapshot_slot(7) == greedy_snap

    # Manual FP64 construction normalizes to FP32 so snapshot_slot(0) == snap holds directly
    manual_snap = sv.SamplingSlotSnapshot(seed=1234, step=9, inv_temp=1.0 / 0.7, top_p=0.95, top_k=40)
    assert manual_snap.inv_temp == float(np.float32(1.0 / 0.7))
    assert manual_snap.top_p == float(np.float32(0.95))
    st.restore_slot(0, manual_snap)
    assert st.snapshot_slot(0) == manual_snap

    # init_slot & validate_sampling_params reject FP32 subnormal top_p underflow consistently
    with pytest.raises(ValueError, match="top_p"):
        st.init_slot(0, temperature=1.0, top_p=1.0e-45, top_k=0, seed=1)
    with pytest.raises(ValueError, match="top_p"):
        sv.validate_sampling_params(temperature=1.0, top_p=1.0e-45)
    with pytest.raises(ValueError, match="top_p"):
        sv.GpuSamplingConfig(temperature=1.0, top_p=1.0e-45)

    # Invalid SamplingSlotSnapshot field values fail loudly
    for bad_kw in (
        {"seed": True},
        {"seed": -1},
        {"seed": 0x100000000},
        {"step": True},
        {"step": -1},
        {"step": 0x80000000},
        {"inv_temp": True},
        {"inv_temp": -0.5},
        {"inv_temp": float("nan")},
        {"inv_temp": float("inf")},
        {"inv_temp": 1.0e45},
        {"inv_temp": 1.0e-45},
        {"top_p": True},
        {"top_p": 0.0},
        {"top_p": -0.2},
        {"top_p": 1.01},
        {"top_p": float("nan")},
        {"top_p": 1.0e-45},
        {"top_k": True},
        {"top_k": -1},
        {"top_k": 0x80000000},
    ):
        kw: dict[str, Any] = {"seed": 1, "step": 0, "inv_temp": 1.0, "top_p": 0.9, "top_k": 0}
        kw.update(bad_kw)
        with pytest.raises(ValueError):
            sv.SamplingSlotSnapshot(**kw)

    # restore_slot type, bounds, and tampered snapshot validation
    for bad_snap in (None, {"seed": 0}, (0, 0, 0.0, 1.0, 1)):
        with pytest.raises(TypeError, match="SamplingSlotSnapshot"):
            st.restore_slot(0, bad_snap)  # type: ignore[arg-type]

    for bad_slot in (-1, 8, True):
        with pytest.raises(ValueError, match="slot_idx"):
            st.snapshot_slot(bad_slot)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="slot_idx"):
            st.restore_slot(bad_slot, greedy_snap)  # type: ignore[arg-type]

    tampered = object.__new__(sv.SamplingSlotSnapshot)
    object.__setattr__(tampered, "seed", 1)
    object.__setattr__(tampered, "step", -5)
    object.__setattr__(tampered, "inv_temp", 1.0)
    object.__setattr__(tampered, "top_p", 1.0)
    object.__setattr__(tampered, "top_k", 0)
    with pytest.raises(ValueError, match="step"):
        st.restore_slot(0, tampered)


def test_compact_slot_semantics_and_bounds_cpu() -> None:
    st = sv.GpuSamplingState(max_batch=4, device="cpu")
    st.init_slot(0, temperature=0.5, top_p=0.9, top_k=10, seed=100, initial_step=1)
    st.init_slot(1, temperature=0.7, top_p=0.8, top_k=20, seed=200, initial_step=2)
    st.init_slot(2, temperature=0.9, top_p=0.7, top_k=30, seed=300, initial_step=3)
    st.init_slot(3, temperature=1.1, top_p=0.6, top_k=40, seed=400, initial_step=4)

    snap0 = st.snapshot_slot(0)
    snap2 = st.snapshot_slot(2)
    snap3 = st.snapshot_slot(3)
    zero_snap = sv.SamplingSlotSnapshot(seed=0, step=0, inv_temp=0.0, top_p=1.0, top_k=1)

    # victim < last: move last -> victim, zero last
    st.compact_slot(1, 3)
    assert st.snapshot_slot(0) == snap0
    assert st.snapshot_slot(1) == snap3
    assert st.snapshot_slot(2) == snap2
    assert st.snapshot_slot(3) == zero_snap

    # victim == last: zero last only, earlier slots untouched
    st.compact_slot(2, 2)
    assert st.snapshot_slot(0) == snap0
    assert st.snapshot_slot(1) == snap3
    assert st.snapshot_slot(2) == zero_snap

    # Single-slot edge case (max_batch == 1)
    st1 = sv.GpuSamplingState(max_batch=1, device="cpu")
    st1.init_slot(0, temperature=0.8, top_p=0.9, top_k=5, seed=55, initial_step=9)
    st1.compact_slot(0, 0)
    assert st1.snapshot_slot(0) == zero_snap

    # Bounds and ordering validation
    for v_idx, l_idx in ((-1, 0), (0, 4), (3, 1), (True, 1), (0, True)):
        with pytest.raises(ValueError):
            st.compact_slot(v_idx, l_idx)  # type: ignore[arg-type]


def test_snapshot_capture_error_and_stream_sync_ordering_cpu(monkeypatch) -> None:
    st = sv.GpuSamplingState(max_batch=3, device="cpu")
    st.init_slot(0, temperature=0.8, top_p=0.9, top_k=16, seed=77, initial_step=4)
    snap = st.snapshot_slot(0)

    # CaptureError guard for snapshot_slot, snapshot_state, restore_slot, restore_state, and init_slot
    saved_state = st.snapshot_state(2)
    monkeypatch.setattr(sleek._capture, "depth", 1)
    with pytest.raises(CaptureError, match="snapshot_slot"):
        st.snapshot_slot(0)
    with pytest.raises(CaptureError, match="snapshot_state"):
        st.snapshot_state(2)
    with pytest.raises(CaptureError, match="restore_slot"):
        st.restore_slot(0, snap)
    with pytest.raises(CaptureError, match="restore_state"):
        st.restore_state(saved_state)
    with pytest.raises(CaptureError, match="init_slot"):
        st.init_slot(0, temperature=0.8)
    monkeypatch.setattr(sleek._capture, "depth", 0)

    # restore_state bounds & shape consistency validation
    empty_saved = {k: v[:0] for k, v in saved_state.items()}
    with pytest.raises(ValueError, match="seed_dev"):
        st.restore_state(empty_saved)
    too_big_saved = {k: np.concatenate([v, v]) for k, v in saved_state.items()}  # len 4 > max_batch=3
    with pytest.raises(ValueError, match="seed_dev"):
        st.restore_state(too_big_saved)
    bad_shape_saved = dict(saved_state)
    bad_shape_saved["step_dev"] = saved_state["step_dev"][:1]
    with pytest.raises(ValueError, match="step_dev"):
        st.restore_state(bad_shape_saved)

    # Verify CUDA stream synchronization happens BEFORE D2H readback in both snapshot_slot & snapshot_state
    events: list[str] = []

    class _FakeStream:
        def synchronize(self) -> None:
            events.append("sync")

    fake_stream = _FakeStream()
    orig_stream_cm = st._stream_cm

    class _RecordingCM:
        def __enter__(self) -> None:
            events.append("enter_d2h")

        def __exit__(self, *_exc: object) -> None:
            events.append("exit_d2h")

    import sleek.ptx as sleek_ptx_mod

    monkeypatch.setattr(st, "_is_cuda", True)
    monkeypatch.setattr(sleek_ptx_mod, "resolve_stream", lambda ref=None, stream=None: stream)
    monkeypatch.setattr(st, "_stream_cm", lambda s, ref=None: _RecordingCM())

    out_slot = st.snapshot_slot(0, stream=fake_stream)
    assert out_slot == snap
    assert events == ["sync", "enter_d2h", "exit_d2h"]

    events.clear()
    out_state = st.snapshot_state(2, stream=fake_stream)
    assert int(out_state["seed_dev"][0]) == 77
    assert int(out_state["step_dev"][0]) == 4
    assert events == ["sync", "enter_d2h", "exit_d2h"]

    # stream=None skips synchronize cleanly
    events.clear()
    assert st.snapshot_slot(0, stream=None) == snap
    assert events == ["enter_d2h", "exit_d2h"]
    monkeypatch.setattr(st, "_stream_cm", orig_stream_cm)


def test_slot_state_protocol_compliance_cpu() -> None:
    assert "SlotStateProtocol" in sv.__all__
    assert "SlotStateProtocol" in ss_mod.__all__
    assert sv.SlotStateProtocol is ss_mod.SlotStateProtocol

    st = sv.GpuSamplingState(max_batch=2, device="cpu")
    assert isinstance(st, sv.SlotStateProtocol)
    assert issubclass(sv.GpuSamplingState, sv.SlotStateProtocol)

    required_methods = (
        "cache_key",
        "move_slot",
        "zero_range",
        "snapshot_state",
        "restore_state",
        "snapshot_slot",
        "restore_slot",
    )

    # PEP 544: all 6 stream-taking methods on SlotStateProtocol declare keyword-only `*, stream=None`
    for m_name in ("move_slot", "zero_range", "snapshot_state", "restore_state", "snapshot_slot", "restore_slot"):
        param = inspect.signature(getattr(sv.SlotStateProtocol, m_name)).parameters["stream"]
        assert param.kind is inspect.Parameter.KEYWORD_ONLY, f"{m_name}.stream must be KEYWORD_ONLY"

    class _CompleteCustomState:
        def cache_key(self) -> tuple[Any, ...]:
            return ("custom",)

        def move_slot(self, src: int, dst: int, *, stream: Any = None) -> None:
            pass

        def zero_range(self, start: int, end: int, *, stream: Any = None) -> None:
            pass

        def snapshot_state(self, eff_b: int, *, stream: Any = None) -> Any:
            return {}

        def restore_state(self, saved: Any, *, stream: Any = None) -> None:
            pass

        def snapshot_slot(self, slot_idx: int, *, stream: Any = None) -> Any:
            return None

        def restore_slot(self, slot_idx: int, snap: Any, *, stream: Any = None) -> None:
            pass

    assert isinstance(_CompleteCustomState(), sv.SlotStateProtocol)

    # Removing any single required method fails SlotStateProtocol check
    for omitted in required_methods:
        ns = {m: getattr(_CompleteCustomState, m) for m in required_methods if m != omitted}
        partial_cls = type(f"_Missing_{omitted}", (), ns)
        assert not isinstance(partial_cls(), sv.SlotStateProtocol), f"Should fail when missing {omitted}"


# ---------------------------------------------------------------------------
# 2. CPU: CausalLM n_splits Graph-Key Isolation & ContinuousBatchEngine.close()
# ---------------------------------------------------------------------------


def test_causal_lm_decode_graph_keys_include_n_splits_cpu(monkeypatch) -> None:
    # Verify type annotation on InferenceWorkspace._graph_cache includes (n_splits, po_ptr, pml_ptr)
    ann = InferenceWorkspace.__annotations__["_graph_cache"]
    assert "tuple[int, int, bool, bool, int, int, int]" in str(ann)

    class _FakeGraph:
        def __init__(self) -> None:
            self.uploaded = False

        def upload(self, _stream: Any) -> None:
            self.uploaded = True

    class _FakeCM:
        def __enter__(self) -> None:
            pass

        def __exit__(self, *_exc: object) -> None:
            pass

    class _FakeStream:
        def synchronize(self) -> None:
            pass

    class _FakeDevArr:
        def __init__(self, val: int) -> None:
            self._arr = np.array([val], dtype=np.int32)

        def cpu(self) -> "_FakeDevArr":
            return self

        def numpy(self) -> np.ndarray:
            return self._arr

        def copy_(self, src: Any) -> None:
            self._arr[...] = np.asarray(src.cpu().numpy(), dtype=np.int32)

    class _FakeBuf:
        def __init__(self, shape: tuple[int, ...], ptr: int) -> None:
            self.shape = shape
            self._ptr = ptr

        def data_ptr(self) -> int:
            return self._ptr

    hq, hd = 4, 64
    lm = object.__new__(CausalLM)
    lm.weights = SimpleNamespace(generation=11)  # type: ignore[assignment]
    lm.cfg = SimpleNamespace(
        has_qkv_bias=False,
        qk_norm=None,
        num_attention_heads=hq,
        head_dim=hd,
    )  # type: ignore[assignment]
    lm._resolve_pdl = lambda use_pdl: bool(use_pdl)  # type: ignore[method-assign]
    decode_calls: list[tuple[int, int, int]] = []

    def _fake_decode_step(ws_arg: Any, *, use_fused: bool = True, use_pdl: bool | None = None) -> None:
        decode_calls.append(lm._validate_decode_splits(ws_arg))

    lm.decode_step = _fake_decode_step  # type: ignore[method-assign]

    po_a = _FakeBuf((hq * 16, hd), 0x1000)
    pml_a = _FakeBuf((hq * 16, 2), 0x2000)
    po_b = _FakeBuf((hq * 16, hd), 0x3000)
    pml_b = _FakeBuf((hq * 16, 2), 0x4000)
    ws = SimpleNamespace(
        generation=22,
        n_splits=8,
        part_o=po_a,
        part_ml=pml_a,
        pos_dev=_FakeDevArr(5),
        cur_tok=_FakeDevArr(7),
        _graph_cache={},
        _while_graph_cache={},
    )
    stream = _FakeStream()

    monkeypatch.setattr(sleek.cuda, "CUDAGraph", _FakeGraph)
    monkeypatch.setattr(sleek.cuda, "stream", lambda _s: _FakeCM())
    monkeypatch.setattr(sleek.cuda, "graph", lambda _g, stream=None: _FakeCM())
    monkeypatch.setattr(sleek.cuda, "graph_capabilities", lambda: {"pdl_edges": False})

    g8_a = lm.capture_decode_graph(ws, stream, use_fused=True, use_pdl=False)  # type: ignore[arg-type]
    g8_b = lm.capture_decode_graph(ws, stream, use_fused=True, use_pdl=False)  # type: ignore[arg-type]
    assert g8_a is g8_b
    assert (11, 22, True, False, 8, 0x1000, 0x2000) in ws._graph_cache
    assert decode_calls == [(8, 0x1000, 0x2000), (8, 0x1000, 0x2000)]

    # Changing ws.n_splits WITHOUT bumping ws.generation must produce a distinct graph key and recapture!
    ws.n_splits = 16
    g16 = lm.capture_decode_graph(ws, stream, use_fused=True, use_pdl=False)  # type: ignore[arg-type]
    assert g16 is not g8_a
    assert (11, 22, True, False, 16, 0x1000, 0x2000) in ws._graph_cache

    # Reallocating part_o/part_ml at the SAME n_splits must ALSO produce a distinct graph key!
    ws.part_o = po_b
    ws.part_ml = pml_b
    g16_realloc = lm.capture_decode_graph(ws, stream, use_fused=True, use_pdl=False)  # type: ignore[arg-type]
    assert g16_realloc is not g16
    assert (11, 22, True, False, 16, 0x3000, 0x4000) in ws._graph_cache

    # Pure-integer capture-safe validation rejects invalid n_splits and undersized/missing part_o/part_ml
    for bad_ns in (0, -1, True):
        ws.n_splits = bad_ns
        with pytest.raises(ValueError, match="n_splits"):
            lm._validate_decode_splits(ws)  # type: ignore[arg-type]
    ws.n_splits = 32  # needs 4*32=128 rows, buffers have 64
    with pytest.raises(ValueError, match="part_o"):
        lm._validate_decode_splits(ws)  # type: ignore[arg-type]
    ws.n_splits = 16
    ws.part_o = None
    with pytest.raises(ValueError, match="part_o"):
        lm._validate_decode_splits(ws)  # type: ignore[arg-type]
    ws.part_o = po_a
    ws.part_ml = _FakeBuf((hq * 8, 2), 0x5000)
    with pytest.raises(ValueError, match="part_ml"):
        lm._validate_decode_splits(ws)  # type: ignore[arg-type]
    ws.part_ml = pml_a

    # Same n_splits + pointer isolation for capture_decode_while_graph
    import sleek.graph.conditional as cond_mod

    while_built: list[tuple[Any, tuple[int, ...]]] = []

    def _fake_build_while(g_step: Any, *, cur_tok: Any, eos_ids: tuple[int, ...], stream: Any) -> object:
        tok = object()
        while_built.append((g_step, eos_ids))
        return tok

    monkeypatch.setattr(cond_mod, "build_decode_while_graph", _fake_build_while)

    ws.n_splits = 8
    r8_a = lm.capture_decode_while_graph(ws, stream, eos_ids=(2,), use_fused=True, use_pdl=False)  # type: ignore[arg-type]
    r8_b = lm.capture_decode_while_graph(ws, stream, eos_ids=(2,), use_fused=True, use_pdl=False)  # type: ignore[arg-type]
    assert r8_a is r8_b
    assert (11, 22, True, False, 8, 0x1000, 0x2000, (2,)) in ws._while_graph_cache

    ws.n_splits = 16
    r16 = lm.capture_decode_while_graph(ws, stream, eos_ids=(2,), use_fused=True, use_pdl=False)  # type: ignore[arg-type]
    assert r16 is not r8_a
    assert (11, 22, True, False, 16, 0x1000, 0x2000, (2,)) in ws._while_graph_cache

    ws.part_o = po_b
    ws.part_ml = pml_b
    r16_realloc = lm.capture_decode_while_graph(ws, stream, eos_ids=(2,), use_fused=True, use_pdl=False)  # type: ignore[arg-type]
    assert r16_realloc is not r16
    assert (11, 22, True, False, 16, 0x3000, 0x4000, (2,)) in ws._while_graph_cache
    assert len(while_built) == 3
    assert while_built[0][0] is g8_a
    assert while_built[1][0] is g16
    assert while_built[2][0] is g16_realloc


def test_continuous_batch_engine_close_releases_all_blocks_idempotent_cpu() -> None:
    def _make_engine(*, graph_reset_error: bool = False):
        alloc = BlockAllocator(num_blocks=16, block_size=16)
        b0 = alloc.allocate(3)
        b1 = alloc.allocate(2)
        prefix_toks = list(range(1, 33))
        alloc.cache_prefix_blocks(prefix_toks, b0[:2])
        shared, matched = alloc.acquire_prefix(prefix_toks)
        assert matched == 32
        priv = alloc.allocate(1)

        req0 = RequestState(request_id=0, prompt_ids=list(range(1, 41)), max_new_tokens=8, blocks=list(b0), status="decoding")
        req1 = RequestState(request_id=1, prompt_ids=[2] * 20, max_new_tokens=8, blocks=list(b1), status="prefilling")
        req2 = RequestState(
            request_id=2, prompt_ids=list(range(1, 41)), max_new_tokens=8, blocks=list(shared + priv), status="decoding"
        )
        req3 = RequestState(request_id=3, prompt_ids=[3] * 16, max_new_tokens=4, blocks=[], status="waiting")

        class _FakeGraph:
            def __init__(self) -> None:
                self.reset_calls = 0

            def reset(self) -> None:
                self.reset_calls += 1
                if graph_reset_error:
                    raise RuntimeError("simulated graph reset error")

        eng = object.__new__(engine_mod.ContinuousBatchEngine)
        eng.ws = SimpleNamespace(allocator=alloc)  # type: ignore[assignment]
        eng._decode_graph = _FakeGraph()  # type: ignore[assignment]
        eng._requests = {0: req0, 1: req1, 2: req2, 3: req3}
        eng._waiting = [3]
        eng._prefilling = [1]
        eng._decoding = [0, 2]
        return eng, alloc, eng._decode_graph

    # 1. Context-manager early exit (even on exception) releases 100% of active blocks
    eng, alloc, fg = _make_engine()
    assert alloc.stats()["active_blocks"] == 6
    with pytest.raises(RuntimeError, match="early abort"):
        with eng:
            raise RuntimeError("early abort")
    assert alloc.stats()["active_blocks"] == 0
    assert alloc.stats()["available_blocks"] == 16
    assert not eng.has_pending_work()
    assert eng._requests == {}
    assert eng._decode_graph is None
    assert fg.reset_calls == 1

    # 2. Calling close() again is completely idempotent (no double-release, no second graph reset)
    eng.close()
    assert alloc.stats()["active_blocks"] == 0
    assert fg.reset_calls == 1

    # 3. Even if _decode_graph.reset() raises, finally: still releases all active KV blocks
    eng_err, alloc_err, fg_err = _make_engine(graph_reset_error=True)
    assert alloc_err.stats()["active_blocks"] == 6
    with pytest.raises(RuntimeError, match="simulated graph reset error"):
        eng_err.close()
    assert alloc_err.stats()["active_blocks"] == 0
    assert alloc_err.stats()["available_blocks"] == 16
    assert not eng_err.has_pending_work()
    assert fg_err.reset_calls == 1

    # 4. Partially initialized engine (missing ws / _requests) does not crash on close()
    partial = object.__new__(engine_mod.ContinuousBatchEngine)
    partial.close()


# ---------------------------------------------------------------------------
# 3. Compile Audit: _attn_cute.py max.NaN.f32 PTX & 0 B Spills
# ---------------------------------------------------------------------------


@pytest.mark.compile
@pytest.mark.parametrize("target", ["sm_120a", "sm_100f"])
@pytest.mark.parametrize("pdl", [True, False])
def test_attn_cute_max_nan_f32_ptx_and_zero_spills(target: str, pdl: bool, tmp_path) -> None:
    bare_max_re = re.compile(r"\bmax\.f32\b")
    ordered_f32_cmp_re = re.compile(r"\bsetp\.(?:gt|leu)\.f32\b")
    arts = attn_cute.precompile_attention_kernels(target, pdl=pdl, cache_dir=tmp_path, max_workers=1)
    assert len(arts) == 6
    max_using = [a for a in arts if "kv_write" not in a.name]
    assert len(max_using) == 5

    for art in max_using:
        assert isinstance(art.stack_bytes, int) and not isinstance(art.stack_bytes, bool) and art.stack_bytes == 0, (
            f"{target}/{art.name} pdl={pdl}: stack_bytes={art.stack_bytes}"
        )

        ptx_src = dsl_ptx_for(art)
        assert "max.NaN.f32" in ptx_src, f"{target}/{art.name} pdl={pdl}: missing max.NaN.f32 in PTX"
        assert not bare_max_re.search(ptx_src), (
            f"{target}/{art.name} pdl={pdl}: found bare NaN-swallowing max.f32 in PTX"
        )
        assert not ordered_f32_cmp_re.search(ptx_src), (
            f"{target}/{art.name} pdl={pdl}: found NaN-swallowing setp.gt/leu.f32 in PTX"
        )

        pdl_rep = pdl_lint_text(ptx_src)
        if pdl:
            assert pdl_rep.get("verdict") == "pass", f"{target}/{art.name}: pdl_lint failed: {pdl_rep}"
        else:
            assert pdl_rep.get("verdict") == "inactive", f"{target}/{art.name}: pdl_lint unexpected: {pdl_rep}"
        for rep in lint_text(ptx_src):
            for sub_key in ("mbar_elect", "barriers", "pdl", "tcgen05", "isa", "anti_hack", "cp_async", "bulk"):
                viols = rep.get(sub_key, {}).get("violations", [])
                assert not viols, f"{target}/{art.name} pdl={pdl} {sub_key}: {viols}"


# ---------------------------------------------------------------------------
# 4. Live GPU: Non-default Stream RNG Continuity & _attn_cute NaN Propagation
# ---------------------------------------------------------------------------


@pytest.mark.gpu
def test_gpu_sampling_slot_snapshot_restore_rng_continuity_non_default_stream() -> None:
    if not sleek.cuda.is_available():
        pytest.skip("CUDA required")
    target = str(resolve_target(None))
    V, N1, N2 = 1024, 8, 12
    N_TOT = N1 + N2
    temp, top_p, top_k, seed = 0.7, 0.92, 64, 0xCAFEBABE

    rng = np.random.default_rng(2026)
    row_logits = rng.normal(0.0, 1.5, size=(V,)).astype(np.float32)
    d_lg_1 = _to_bf16_gpu(row_logits[None, :])
    d_lg_4 = _to_bf16_gpu(np.repeat(row_logits[None, :], 4, axis=0))

    side = sleek.cuda.Stream()

    # Reference uninterrupted trajectory on slot 0 (non-default stream)
    st_ref = sv.GpuSamplingState(max_batch=1, device="cuda", target=target)
    st_ref.ensure_compiled(stream=side, pdl=True)
    st_ref.init_slot(0, temperature=temp, top_p=top_p, top_k=top_k, seed=seed, initial_step=0, stream=side)
    c_ref = sleek.zeros((1,), dtype=sleek.int32, device="cuda")
    p_ref = sleek.zeros((1,), dtype=sleek.int32, device="cuda")
    o_ref = sleek.zeros((1, N_TOT), dtype=sleek.int32, device="cuda")
    for _ in range(N_TOT):
        st_ref(d_lg_1, c_ref, p_ref, o_ref, 1, max_out=N_TOT, advance_pos=1, stream=side, pdl=True)
    side.synchronize()
    expected_tokens = o_ref[0, :N_TOT].cpu().numpy().copy()

    # Preempted + compacted + restored trajectory on non-default stream (NO manual sync before snapshot!)
    st = sv.GpuSamplingState(max_batch=4, device="cuda", target=target)
    st.ensure_compiled(stream=side, pdl=True)
    st.init_slot(0, temperature=0.9, top_p=0.95, top_k=32, seed=111, initial_step=0, stream=side)
    st.init_slot(1, temperature=0.0, top_p=1.0, top_k=1, seed=0, initial_step=0, stream=side)
    st.init_slot(2, temperature=temp, top_p=top_p, top_k=top_k, seed=seed, initial_step=0, stream=side)
    st.init_slot(3, temperature=1.2, top_p=0.85, top_k=16, seed=333, initial_step=5, stream=side)

    c4 = sleek.zeros((4,), dtype=sleek.int32, device="cuda")
    p4 = sleek.zeros((4,), dtype=sleek.int32, device="cuda")
    o4 = sleek.zeros((4, N_TOT), dtype=sleek.int32, device="cuda")

    for _ in range(N1):
        st(d_lg_4, c4, p4, o4, 4, max_out=N_TOT, advance_pos=1, stream=side, pdl=True)

    # snapshot_slot & snapshot_state must synchronize `side` automatically before D2H
    snap_slot2 = st.snapshot_slot(2, stream=side)
    snap_slot3_before = st.snapshot_slot(3, stream=side)
    full_snap = st.snapshot_state(4, stream=side)

    assert snap_slot2.seed == seed
    assert snap_slot2.step == N1
    assert int(np.float32(snap_slot2.inv_temp).view(np.uint32)) == int(
        np.float32(1.0 / temp).view(np.uint32)
    )
    assert int(full_snap["step_dev"][2]) == N1
    assert int(full_snap["step_dev"][3]) == 5 + N1
    prefix_tokens = o4[2, :N1].cpu().numpy().copy()

    # Compact victim slot 2 using last slot 3; verify slot 2 gets slot 3 and slot 3 resets to greedy zero
    st.compact_slot(2, 3, stream=side)
    assert st.snapshot_slot(2, stream=side) == snap_slot3_before
    assert st.snapshot_slot(3, stream=side) == sv.SamplingSlotSnapshot(
        seed=0, step=0, inv_temp=0.0, top_p=1.0, top_k=1
    )

    # Restore preempted request into a DIFFERENT slot (slot 1) and finish remaining N2 steps on `side`
    st.init_slot(1, temperature=1.5, top_p=0.5, top_k=3, seed=99999, initial_step=99, stream=side)
    st.restore_slot(1, snap_slot2, stream=side)
    assert st.snapshot_slot(1, stream=side) == snap_slot2

    c_res = sleek.zeros((2,), dtype=sleek.int32, device="cuda")
    p_res = sleek.from_numpy(np.array([0, N1], dtype=np.int32)).to("cuda")
    o_res = sleek.zeros((2, N_TOT), dtype=sleek.int32, device="cuda")
    for _ in range(N2):
        st(d_lg_4[:2], c_res, p_res, o_res, 2, max_out=N_TOT, advance_pos=1, stream=side, pdl=True)
    side.synchronize()

    suffix_tokens = o_res[1, N1:N_TOT].cpu().numpy().copy()
    combined = np.concatenate([prefix_tokens, suffix_tokens])
    np.testing.assert_array_equal(combined, expected_tokens)
    assert st.snapshot_slot(1, stream=side).step == N_TOT

    # Verify live CUDA Graph CaptureError guards on snapshot_slot / snapshot_state / restore_slot
    g = sleek.cuda.CUDAGraph()
    with pytest.raises(CaptureError):
        with sleek.cuda.stream(side), sleek.cuda.graph(g, stream=side):
            st.snapshot_slot(0, stream=side)
    g2 = sleek.cuda.CUDAGraph()
    with pytest.raises(CaptureError):
        with sleek.cuda.stream(side), sleek.cuda.graph(g2, stream=side):
            st.snapshot_state(2, stream=side)
    g3 = sleek.cuda.CUDAGraph()
    with pytest.raises(CaptureError):
        with sleek.cuda.stream(side), sleek.cuda.graph(g3, stream=side):
            st.restore_slot(0, snap_slot2, stream=side)


@pytest.mark.gpu
@pytest.mark.parametrize("head_dim", [64, 128])
def test_gpu_attn_cute_nan_propagation_all_four_kernels(head_dim: int) -> None:
    if not sleek.cuda.is_available():
        pytest.skip("CUDA required")
    rng = np.random.default_rng(4200 + head_dim)
    hq, hkv, max_seq = 4, 2, 32

    # 1. gqa_decode_fused: (a) finite prefix + NaN current K, (b) S=1 single-token NaN Q
    q_np = rng.normal(0.0, 0.5, size=(1, hq * head_dim)).astype(np.float32)
    kc_np = rng.normal(0.0, 0.5, size=(max_seq, hkv * head_dim)).astype(np.float32)
    vc_np = rng.normal(0.0, 0.5, size=(max_seq, hkv * head_dim)).astype(np.float32)
    kcur_np = rng.normal(0.0, 0.5, size=(1, hkv * head_dim)).astype(np.float32)
    vcur_np = rng.normal(0.0, 0.5, size=(1, hkv * head_dim)).astype(np.float32)
    # Inject NaN in KV head 0 only (corrupts Q heads 0, 1; Q heads 2, 3 remain finite!)
    kcur_np[0, 3] = np.nan

    out_f = sleek.zeros((1, hq * head_dim), dtype=sleek.bfloat16, device="cuda")
    pos_15 = sleek.from_numpy(np.array([15], dtype=np.int32)).to("cuda")
    attn_cute.gqa_decode_fused(
        _to_bf16_gpu(q_np),
        _to_bf16_gpu(kcur_np),
        _to_bf16_gpu(vcur_np),
        _to_bf16_gpu(kc_np),
        _to_bf16_gpu(vc_np),
        pos_15,
        out_f,
        num_heads=hq,
        num_kv_heads=hkv,
        head_dim=head_dim,
    )
    sleek.cuda.synchronize()
    of_arr = _bf16_to_f32(out_f).reshape(hq, head_dim)
    assert np.all(np.isnan(of_arr[:2])), f"decode_fused HD={head_dim} swallowed NaN in k_cur"
    assert np.all(np.isfinite(of_arr[2:])), f"decode_fused HD={head_dim} corrupted clean heads"

    # Single-token (pos=0) NaN Q must propagate NaN through subwarp merge (not become 0.0!)
    q_nan_np = q_np.copy()
    q_nan_np[0, :head_dim] = np.nan  # Q head 0 only
    kcur_clean = rng.normal(0.0, 0.5, size=(1, hkv * head_dim)).astype(np.float32)
    out_f1 = sleek.zeros((1, hq * head_dim), dtype=sleek.bfloat16, device="cuda")
    pos_0 = sleek.from_numpy(np.array([0], dtype=np.int32)).to("cuda")
    attn_cute.gqa_decode_fused(
        _to_bf16_gpu(q_nan_np),
        _to_bf16_gpu(kcur_clean),
        _to_bf16_gpu(vcur_np),
        _to_bf16_gpu(kc_np),
        _to_bf16_gpu(vc_np),
        pos_0,
        out_f1,
        num_heads=hq,
        num_kv_heads=hkv,
        head_dim=head_dim,
    )
    sleek.cuda.synchronize()
    of1_arr = _bf16_to_f32(out_f1).reshape(hq, head_dim)
    assert np.all(np.isnan(of1_arr[0])), f"decode_fused S=1 HD={head_dim} swallowed NaN Q"
    assert np.all(np.isfinite(of1_arr[1:])), f"decode_fused S=1 HD={head_dim} corrupted clean heads"

    # 2. gqa_decode_split_merge: (a) finite splits + 1 NaN K token, (b) S=1 NaN Q
    ns = 4
    kc_nan = kc_np.copy()
    kc_nan[13, 5] = np.nan  # KV head 0 at token 13 (last split)
    part_o = sleek.empty((hq * ns, head_dim), dtype=sleek.float32, device="cuda")
    part_ml = sleek.empty((hq * ns, 2), dtype=sleek.float32, device="cuda")
    out_s = sleek.zeros((1, hq * head_dim), dtype=sleek.bfloat16, device="cuda")
    attn_cute.gqa_decode_split_merge(
        _to_bf16_gpu(q_np),
        _to_bf16_gpu(kc_nan),
        _to_bf16_gpu(vc_np),
        pos_15,
        part_o,
        part_ml,
        out_s,
        num_heads=hq,
        num_kv_heads=hkv,
        head_dim=head_dim,
        n_splits=ns,
    )
    sleek.cuda.synchronize()
    os_arr = _bf16_to_f32(out_s).reshape(hq, head_dim)
    assert np.all(np.isnan(os_arr[:2])), f"decode_split_merge HD={head_dim} swallowed NaN in K"
    assert np.all(np.isfinite(os_arr[2:])), f"decode_split_merge HD={head_dim} corrupted clean heads"

    out_s1 = sleek.zeros((1, hq * head_dim), dtype=sleek.bfloat16, device="cuda")
    attn_cute.gqa_decode_split_merge(
        _to_bf16_gpu(q_nan_np),
        _to_bf16_gpu(kc_np),
        _to_bf16_gpu(vc_np),
        pos_0,
        part_o,
        part_ml,
        out_s1,
        num_heads=hq,
        num_kv_heads=hkv,
        head_dim=head_dim,
        n_splits=ns,
    )
    sleek.cuda.synchronize()
    os1_arr = _bf16_to_f32(out_s1).reshape(hq, head_dim)
    assert np.all(np.isnan(os1_arr[0])), f"decode_split_merge S=1 HD={head_dim} swallowed NaN Q"
    assert np.all(np.isfinite(os1_arr[1:])), f"decode_split_merge S=1 HD={head_dim} corrupted clean heads"

    # 3. gqa_prefill_launch: token 2 K has NaN in KV head 0 -> rows 0..1 finite, rows 2..3 NaN for Q heads 0..1
    T = 4
    q_pf = rng.normal(0.0, 0.5, size=(T, hq * head_dim)).astype(np.float32)
    kc_pf = kc_np[:T].copy()
    vc_pf = vc_np[:T].copy()
    kc_pf[2, 7] = np.nan
    out_pf = sleek.zeros((T, hq * head_dim), dtype=sleek.bfloat16, device="cuda")
    attn_cute.gqa_prefill_launch(
        _to_bf16_gpu(q_pf),
        _to_bf16_gpu(kc_pf),
        _to_bf16_gpu(vc_pf),
        out_pf,
        num_heads=hq,
        num_kv_heads=hkv,
        head_dim=head_dim,
        q_offset=0,
    )
    sleek.cuda.synchronize()
    opf_arr = _bf16_to_f32(out_pf).reshape(T, hq, head_dim)
    assert np.all(np.isfinite(opf_arr[:2, :, :])), f"prefill HD={head_dim} leaked future NaN across causal mask"
    assert np.all(np.isnan(opf_arr[2:, :2, :])), f"prefill HD={head_dim} swallowed NaN in K"
    assert np.all(np.isfinite(opf_arr[2:, 2:, :])), f"prefill HD={head_dim} corrupted clean KV head"

    # 4. kv_len == 0 (pos_dev = -1) must return exact finite 0.0 (not NaN) in decode_fused & decode_split_merge
    pos_neg = sleek.from_numpy(np.array([-1], dtype=np.int32)).to("cuda")
    out_f0 = sleek.full((1, hq * head_dim), 1.0, dtype=sleek.bfloat16, device="cuda")
    attn_cute.gqa_decode_fused(
        _to_bf16_gpu(q_np),
        _to_bf16_gpu(kcur_clean),
        _to_bf16_gpu(vcur_np),
        _to_bf16_gpu(kc_np),
        _to_bf16_gpu(vc_np),
        pos_neg,
        out_f0,
        num_heads=hq,
        num_kv_heads=hkv,
        head_dim=head_dim,
    )
    out_s0 = sleek.full((1, hq * head_dim), 1.0, dtype=sleek.bfloat16, device="cuda")
    attn_cute.gqa_decode_split_merge(
        _to_bf16_gpu(q_np),
        _to_bf16_gpu(kc_np),
        _to_bf16_gpu(vc_np),
        pos_neg,
        part_o,
        part_ml,
        out_s0,
        num_heads=hq,
        num_kv_heads=hkv,
        head_dim=head_dim,
        n_splits=ns,
    )
    sleek.cuda.synchronize()
    np.testing.assert_array_equal(_bf16_to_f32(out_f0), np.zeros((1, hq * head_dim), dtype=np.float32))
    np.testing.assert_array_equal(_bf16_to_f32(out_s0), np.zeros((1, hq * head_dim), dtype=np.float32))

    # 5. Direct decode_merge check: fl=NaN with finite fm and finite part_o must propagate NaN via rcp(NaN)=NaN
    target = str(resolve_target(None))
    po_m_np = np.ones((hq * ns, head_dim), dtype=np.float32)
    pml_m_np = np.zeros((hq * ns, 2), dtype=np.float32)
    pml_m_np[:, 0] = -np.inf
    pml_m_np[:, 1] = 0.0
    # Head 0: split 0 has finite fm=0.5, fl=NaN (and finite part_o=1.0) -> must output NaN
    pml_m_np[0, 0] = 0.5
    pml_m_np[0, 1] = np.nan
    # Head 1: split 0 has finite fm=0.5, fl=2.0 -> must output 0.5
    pml_m_np[ns, 0] = 0.5
    pml_m_np[ns, 1] = 2.0
    # Heads 2..3: all splits empty (fl=0.0) -> must output exact 0.0
    po_m = sleek.from_numpy(po_m_np).to("cuda")
    pml_m = sleek.from_numpy(pml_m_np).to("cuda")
    out_m = sleek.full((1, hq * head_dim), 3.0, dtype=sleek.bfloat16, device="cuda")
    r_merge = attn_cute._get_runner(
        ("gqa_decode_merge", target, True),
        "make_gqa_decode_merge_kernel",
        {"pdl": True},
        "sleek_attn_gqa_decode_merge",
        target,
    )
    r_merge.launch(
        None,
        (po_m, pml_m, out_m),
        int(po_m.data_ptr()),
        int(pml_m.data_ptr()),
        int(out_m.data_ptr()),
        hq,
        head_dim,
        ns,
        1,
        hq,
        1,
    )
    sleek.cuda.synchronize()
    om_arr = _bf16_to_f32(out_m).reshape(hq, head_dim)
    assert np.all(np.isnan(om_arr[0])), f"decode_merge HD={head_dim} swallowed fl=NaN with finite part_o"
    np.testing.assert_allclose(om_arr[1], 0.5, atol=1e-2, rtol=0.0)
    np.testing.assert_array_equal(om_arr[2:], np.zeros((hq - 2, head_dim), dtype=np.float32))
