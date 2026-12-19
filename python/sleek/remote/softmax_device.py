# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Device hardware approximation helpers:
  1. ``DeviceApproxOps``: runs the active GPU's exact hardware ``ex2.approx.ftz.f32`` and
     ``lg2.approx.ftz.f32`` instructions on any FP32 array (torch-free).
  2. ``compile_row_softmax_harness``: compiles ``emit_single_thread_row_softmax`` into a
     standalone global-memory harness kernel (zero warp primitives) so the exact softmax code
     used by SM100/SM103 ``tcgen05`` attention can be verified bit-for-bit on an SM120 GPU.
"""
from __future__ import annotations

import hashlib
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from sleek.dsl._core.emit.sm12x.gemm import _W as Writer
from sleek.dsl._core.emit.softmax_helpers import emit_ptx_float_helpers, emit_single_thread_row_softmax
from sleek.dsl._core.softmax_order import LN2_F32, LOG2_E_F32, SoftmaxOrder


def _compile_standalone_cute(source: str, mod_name: str, out_dir: Path, *, target: str = "sm_120a") -> Path:
    """Compile a standalone CuTe DSL module (defining ``make_kernel()``) to ``.so`` in a fresh subprocess."""
    out_dir.mkdir(parents=True, exist_ok=True)
    so_path = out_dir / f"{mod_name}.so"
    if so_path.exists():
        return so_path
    py_path = out_dir / f"{mod_name}.py"
    py_path.write_text(source, encoding="utf-8")
    driver = f"""
import importlib.util, os, sys
from pathlib import Path
os.environ["CUTE_DSL_ARCH"] = {target!r}
import cutlass
import cutlass.cute as cute
import cuda.bindings.driver as cuda
spec = importlib.util.spec_from_file_location({mod_name!r}, {str(py_path)!r})
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
host_fn = mod.make_kernel()
compiled = cute.compile(host_fn, *mod.sample_args(), options="--enable-tvm-ffi")
compiled.export_to_c({str(out_dir / (mod_name + '.o'))!r}, function_name={mod_name!r})
"""
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    r = subprocess.run([sys.executable, "-c", driver], capture_output=True, text=True, env=env)
    if r.returncode != 0:
        raise RuntimeError(f"compile {mod_name} failed:\n{r.stderr}\n{r.stdout}")
    from ..kernels import _link
    if not _link(out_dir / f"{mod_name}.o", so_path):
        raise RuntimeError(f"link {mod_name} failed")
    return so_path


def _approx_ops_source() -> str:
    w = Writer()
    w("import cuda.bindings.driver as cuda")
    w("import cutlass")
    w("import cutlass.cute as cute")
    w("")
    emit_ptx_float_helpers(w)
    w("def make_kernel():")
    with w.block():
        w("@cute.kernel")
        w("def kernel(x: cute.Tensor, out_ex2: cute.Tensor, out_lg2: cute.Tensor, n: cutlass.Int32):")
        with w.block():
            w("I32 = cutlass.Int32")
            w("tid, _, _ = cute.arch.thread_idx()")
            w("bid, _, _ = cute.arch.block_idx()")
            w("idx = bid * I32(128) + tid")
            w("if idx < n:")
            with w.block():
                w("v = x[idx]")
                w("out_ex2[idx] = _ex2_hw(v)")
                w("out_lg2[idx] = _lg2_hw(v)")
        w("")
        w("@cute.jit")
        w("def host(x: cute.Tensor, out_ex2: cute.Tensor, out_lg2: cute.Tensor, n: cutlass.Int32, stream: cuda.CUstream):")
        with w.block():
            w("I32 = cutlass.Int32")
            w("blocks = (n + I32(127)) // I32(128)")
            w("if blocks > I32(0):")
            with w.block():
                w("kernel(x, out_ex2, out_lg2, n).launch(grid=[blocks, 1, 1], block=[128, 1, 1], stream=stream)")
        w("return host")
    w("")
    w("def sample_args():")
    with w.block():
        w("from cutlass.cute.runtime import make_fake_tensor, make_fake_stream")
        w("n = cute.sym_int()")
        w("t = make_fake_tensor(cutlass.Float32, (n,), stride=(1,), assumed_align=16)")
        w("return (t, t, t, cutlass.Int32(0), make_fake_stream(use_tvm_ffi_env_stream=True))")
    return "\n".join(w.lines) + "\n"


def _load_tvm_ffi_fn(so_path: Path, mod_name: str):
    import ctypes

    import tvm_ffi

    from ..kernels import _runtime_libraries
    for p in _runtime_libraries():
        ctypes.CDLL(p, mode=ctypes.RTLD_GLOBAL)
    mod = tvm_ffi.load_module(str(so_path))
    return mod[mod_name]


class DeviceApproxOps:
    """Replays exact GPU hardware ``ex2.approx.ftz.f32`` and ``lg2.approx.ftz.f32`` via Sleek."""

    def __init__(self, *, cache_dir: Path | None = None, target: str = "sm_120a"):
        cdir = Path(cache_dir) if cache_dir is not None else Path(tempfile.gettempdir()) / "sleek_r26_approx_ops"
        src = _approx_ops_source()
        h = hashlib.sha256((target + ":" + src).encode()).hexdigest()[:12]
        mod_name = f"approx_ops_{target}_{h}"
        so_p = _compile_standalone_cute(src, mod_name, cdir, target=target)
        self._fn = _load_tvm_ffi_fn(so_p, mod_name)
        self._ex2_cache: dict[int, float] = {}
        self._lg2_cache: dict[int, float] = {}

    def _run_batch(self, arr_f32: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        import sleek
        flat = np.ascontiguousarray(arr_f32, dtype=np.float32).reshape(-1)
        n = int(flat.size)
        if n == 0:
            return np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32)
        x_d = sleek.from_numpy(flat).to("cuda")
        e_d = sleek.empty((n,), dtype=sleek.float32, device="cuda")
        l_d = sleek.empty((n,), dtype=sleek.float32, device="cuda")
        self._fn(x_d, e_d, l_d, n)
        sleek.cuda.synchronize()
        return e_d.to("cpu").numpy(), l_d.to("cpu").numpy()

    def ex2(self, arr: np.ndarray) -> np.ndarray:
        a = np.asarray(arr, dtype=np.float32)
        u32 = a.view(np.uint32).reshape(-1)
        missing = [int(b) for b in set(u32.tolist()) if int(b) not in self._ex2_cache]
        if missing:
            inp = np.array(missing, dtype=np.uint32).view(np.float32)
            ev, lv = self._run_batch(inp)
            for b, e_val, l_val in zip(missing, ev.tolist(), lv.tolist(), strict=True):
                self._ex2_cache[b] = e_val
                self._lg2_cache[b] = l_val
        out = np.array([self._ex2_cache[int(b)] for b in u32.tolist()], dtype=np.float32)
        return out.reshape(a.shape)

    def lg2(self, arr: np.ndarray) -> np.ndarray:
        a = np.asarray(arr, dtype=np.float32)
        u32 = a.view(np.uint32).reshape(-1)
        missing = [int(b) for b in set(u32.tolist()) if int(b) not in self._lg2_cache]
        if missing:
            inp = np.array(missing, dtype=np.uint32).view(np.float32)
            ev, lv = self._run_batch(inp)
            for b, e_val, l_val in zip(missing, ev.tolist(), lv.tolist(), strict=True):
                self._ex2_cache[b] = e_val
                self._lg2_cache[b] = l_val
        out = np.array([self._lg2_cache[int(b)] for b in u32.tolist()], dtype=np.float32)
        return out.reshape(a.shape)


def _row_softmax_harness_source(order: SoftmaxOrder, head_dim: int = 16) -> str:
    """Standalone global-memory harness exercising ``emit_single_thread_row_softmax`` on SM120."""
    bc = order.block
    w = Writer()
    w("import cuda.bindings.driver as cuda")
    w("import cutlass")
    w("import cutlass.cute as cute")
    w("")
    w(f"LOG2_E = {LOG2_E_F32!r}")
    w(f"LN2 = {LN2_F32!r}")
    w("")
    emit_ptx_float_helpers(w)
    emit_single_thread_row_softmax(w, order)
    w("def make_kernel():")
    with w.block():
        w("@cute.kernel")
        w("def kernel(scores_in: cute.Tensor, p_out: cute.Tensor, rhos_out: cute.Tensor, lse_out: cute.Tensor, denom_out: cute.Tensor, o_out: cute.Tensor, n_rows: cutlass.Int32, n_blocks: cutlass.Int32, scale: cutlass.Float32):")
        with w.block():
            w("F32 = cutlass.Float32")
            w("I32 = cutlass.Int32")
            w("tid, _, _ = cute.arch.thread_idx()")
            w("bid, _, _ = cute.arch.block_idx()")
            w("row = bid * I32(64) + tid")
            w("if row < n_rows:")
            with w.block():
                w(f"row_s = cute.make_rmem_tensor(({bc},), F32)")
                w(f"row_p = cute.make_rmem_tensor(({bc},), F32)")
                w(f"o_reg = cute.make_rmem_tensor(({head_dim},), F32)")
                w("o_reg.fill(F32(0.0))")
                w("m_cur = F32(-F32.inf)")
                w("d_cur = F32(0.0)")
                w("log2_scale = _mul_rn(scale, F32(LOG2_E))")
                w("for b in range(n_blocks):")
                with w.block():
                    w(f"base = (row * n_blocks + b) * I32({bc})")
                    w(f"for c in cutlass.range_constexpr({bc}):")
                    with w.block():
                        w("row_s[c] = scores_in[base + I32(c)]")
                    w("m_cur, d_cur, rho, do_rescale = _row_softmax_block(row_s, row_p, m_cur, d_cur, log2_scale)")
                    w("if do_rescale:")
                    with w.block():
                        w(f"for d in cutlass.range_constexpr({head_dim}):")
                        with w.block():
                            w("o_reg[d] = _mul_rn(o_reg[d], rho)")
                    # Synthetic exact accumulation of row_p[d] into o_reg[d] to test finish_o path too
                    w(f"for d in cutlass.range_constexpr({head_dim}):")
                    with w.block():
                        w("o_reg[d] = _add_rn(o_reg[d], row_p[d])")
                    w("rhos_out[row * n_blocks + b] = rho")
                    w(f"for c in cutlass.range_constexpr({bc}):")
                    with w.block():
                        w("p_out[base + I32(c)] = row_p[c]")
                w("denom_out[row] = d_cur")
                w("lse_out[row] = _row_softmax_finish_lse(m_cur, d_cur, log2_scale)")
                w(f"_row_softmax_finish_o(o_reg, d_cur, {head_dim})")
                w(f"for d in cutlass.range_constexpr({head_dim}):")
                with w.block():
                    w(f"o_out[row * I32({head_dim}) + I32(d)] = o_reg[d]")
        w("")
        w("@cute.jit")
        w("def host(scores_in: cute.Tensor, p_out: cute.Tensor, rhos_out: cute.Tensor, lse_out: cute.Tensor, denom_out: cute.Tensor, o_out: cute.Tensor, n_rows: cutlass.Int32, n_blocks: cutlass.Int32, scale: cutlass.Float32, stream: cuda.CUstream):")
        with w.block():
            w("I32 = cutlass.Int32")
            w("blocks = (n_rows + I32(63)) // I32(64)")
            w("if blocks > I32(0):")
            with w.block():
                w("kernel(scores_in, p_out, rhos_out, lse_out, denom_out, o_out, n_rows, n_blocks, scale).launch(grid=[blocks, 1, 1], block=[64, 1, 1], stream=stream)")
        w("return host")
    w("")
    w("def sample_args():")
    with w.block():
        w("from cutlass.cute.runtime import make_fake_tensor, make_fake_stream")
        w("n0, n1, n2, n3 = cute.sym_int(), cute.sym_int(), cute.sym_int(), cute.sym_int()")
        w("t0 = make_fake_tensor(cutlass.Float32, (n0,), stride=(1,), assumed_align=16)")
        w("t1 = make_fake_tensor(cutlass.Float32, (n1,), stride=(1,), assumed_align=16)")
        w("t2 = make_fake_tensor(cutlass.Float32, (n2,), stride=(1,), assumed_align=16)")
        w("t3 = make_fake_tensor(cutlass.Float32, (n3,), stride=(1,), assumed_align=16)")
        w("return (t0, t0, t1, t2, t2, t3, cutlass.Int32(0), cutlass.Int32(0), cutlass.Float32(1.0), make_fake_stream(use_tvm_ffi_env_stream=True))")
    return "\n".join(w.lines) + "\n"


def run_row_softmax_harness(
    score_blocks_f32: np.ndarray,
    *,
    order: SoftmaxOrder,
    scale: float = 1.0,
    head_dim: int = 16,
    cache_dir: Path | None = None,
    target: str = "sm_120a",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run the compiled single-thread row-softmax harness on GPU and return ``(p_blocks, rhos, lse, denom, o_out)``."""
    import sleek

    R, n_blocks, bc = score_blocks_f32.shape
    assert bc == order.block
    cdir = Path(cache_dir) if cache_dir is not None else Path(tempfile.gettempdir()) / "sleek_r26_row_softmax"
    src = _row_softmax_harness_source(order, head_dim=head_dim)
    h = hashlib.sha256((target + ":" + src).encode()).hexdigest()[:12]
    mod_name = f"row_softmax_harness_{target}_{h}"
    so_p = _compile_standalone_cute(src, mod_name, cdir, target=target)
    fn = _load_tvm_ffi_fn(so_p, mod_name)

    s_flat = np.ascontiguousarray(score_blocks_f32, dtype=np.float32).reshape(-1)
    s_d = sleek.from_numpy(s_flat).to("cuda")
    p_d = sleek.empty((s_flat.size,), dtype=sleek.float32, device="cuda")
    r_d = sleek.empty((R * n_blocks,), dtype=sleek.float32, device="cuda")
    l_d = sleek.empty((R,), dtype=sleek.float32, device="cuda")
    d_d = sleek.empty((R,), dtype=sleek.float32, device="cuda")
    o_d = sleek.empty((R * head_dim,), dtype=sleek.float32, device="cuda")
    fn(s_d, p_d, r_d, l_d, d_d, o_d, int(R), int(n_blocks), float(scale))
    sleek.cuda.synchronize()
    return (
        p_d.to("cpu").numpy().reshape(R, n_blocks, bc),
        r_d.to("cpu").numpy().reshape(R, n_blocks),
        l_d.to("cpu").numpy(),
        d_d.to("cpu").numpy(),
        o_d.to("cpu").numpy().reshape(R, head_dim),
    )
