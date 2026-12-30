# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Unified ``sleek.kernel(...)`` handle for both DSL programs and external CuTe DSL kernels.

Examples:
    # 1. Shipped or consumer-catalog DSL program
    k = sleek.kernel("rms_norm")
    k = sleek.kernel("my_op", catalog=sleek.dsl.Catalog("/path/to/catalog.py"))
    plan = k.plan(target="sm_100f")
    k(x=x, w=w, y=y)

    # 2. Hand-written external CuTe DSL kernel (Sleek runs probe + reference -> class="exact" | "bound")
    k = sleek.kernel(
        name="ext_axpby_f32",
        external=compile_fn,
        reference=np_reference_fn,
        probe=make_probe_fn,
        contract=decl,
    )
    build, record_path = k.verify(record_dir=...)
    k(x=x, y=y, out=out, alpha=1.5, n=8192)
"""
from __future__ import annotations

import copy
import hashlib
import tempfile
from pathlib import Path
from typing import Any, Callable


def _sha256_arrays(arrays: dict[str, Any]) -> str:
    import numpy as np
    h = hashlib.sha256()
    for key in sorted(arrays):
        v = arrays[key]
        h.update(str(key).encode("utf-8"))
        if isinstance(v, np.ndarray):
            arr = np.ascontiguousarray(v)
            h.update(str(arr.dtype).encode("utf-8"))
            h.update(str(arr.shape).encode("utf-8"))
            h.update(arr.tobytes())
        else:
            h.update(repr(v).encode("utf-8"))
    return h.hexdigest()[:24]


def _bitwise_diff_count(got, want) -> int:
    import numpy as np
    g = np.ascontiguousarray(got)
    w = np.ascontiguousarray(want, dtype=g.dtype)
    if g.shape != w.shape:
        raise ValueError(f"shape mismatch: got {g.shape}, expected {w.shape}")
    uv = {1: np.uint8, 2: np.uint16, 4: np.uint32, 8: np.uint64}.get(g.dtype.itemsize)
    if uv is not None:
        return int((g.view(uv) != w.view(uv)).sum())
    return int((g != w).sum())


class DSLKernelHandle:
    """Unified handle wrapping a Sleek DSL catalog program or Program object."""

    def __init__(self, program: Any, *, catalog: Any = None):
        if isinstance(program, str):
            self.name = program
            self._program_obj = None
        else:
            self.name = str(getattr(program, "name", "dsl_program"))
            self._program_obj = program
        self.catalog = catalog
        self._hosted = None

    def _get_program(self, target: str | None = None, dims: dict[str, int] | None = None):
        if self._program_obj is not None:
            # Never mutate the caller's Program object when planning/explaining for another target or dims.
            prog = copy.copy(self._program_obj)
            if hasattr(prog, "size_hints") and prog.size_hints is not None:
                prog.size_hints = dict(prog.size_hints)
        else:
            from sleek.dsl._core.catalog import load_catalog
            cat = load_catalog(self.catalog)
            prog = cat.program(self.name)
        if target is not None:
            prog.target = str(target)
        if dims:
            if not isinstance(dims, dict):
                raise TypeError(f"dims must be a dict[str, int], got {type(dims).__name__}")
            import dataclasses
            hints = dict(prog.graph.size_hints)
            for k, v in dims.items():
                hints[str(k)] = int(v)
            prog.graph = dataclasses.replace(
                prog.graph,
                size_hints=tuple((k, hints[k]) for k in sorted(hints)),
            )
        return prog

    def plan(self, *, target: str | None = None, dims: dict[str, int] | None = None):
        """Return the deterministic ``Plan`` for ``target`` (CPU-only, no GPU needed)."""
        from sleek.dsl._core.plan.core import make_plan
        prog = self._get_program(target=target, dims=dims)
        return make_plan(prog)

    def explain(self, *, target: str | None = None, dims: dict[str, int] | None = None) -> str:
        """Return the human-readable plan explanation for ``target``."""
        from sleek.dsl._core.explain import explain as _explain
        return _explain(self._get_program(target=target, dims=dims))

    def verify(self, *, check_fn=None, check_summary: str = "local verification"):
        """Verify this DSL program on the active GPU via Sleek's torch-free oracle and write a Schema-3 record."""
        from .. import hosted
        cat_arg = str(self.catalog) if self.catalog is not None else None
        self._hosted = hosted.verify_local_kernel(
            self.name, cat_arg, check_fn=check_fn, check_summary=check_summary
        )
        return self._hosted

    def _load(self):
        if self._hosted is None:
            if self._program_obj is not None and self.catalog is None:
                import importlib

                _compile_mod = importlib.import_module("sleek._compile")
                self._hosted = _compile_mod.compile(self._program_obj)
            else:
                from .. import hosted
                self._hosted = hosted.kernel(self.name, catalog=self.catalog)
        return self._hosted

    def load(self, stream: int | Any | None = None) -> DSLKernelHandle:
        """Eagerly load this kernel handle's AOT module onto the active GPU device (no-op on CPU-only hosts)."""
        from .. import _native, cuda as _cuda_mod
        from .._errors import CaptureError
        from .._hosted_launch import _stream_handle_or_none

        if _cuda_mod.is_capturing():
            raise CaptureError(
                f"sleek.kernel({self.name!r}): cannot load AOT .so during CUDA Graph capture; "
                "call .load() outside sleek.cuda.graph(...)"
            )
        if stream is not None:
            _stream_handle_or_none(stream)
        if _native.device_count() <= 0:
            if self._hosted is not None and hasattr(self._hosted, "load"):
                self._hosted.load(stream=stream)
            return self
        h = self._load()
        if hasattr(h, "load"):
            h.load(stream=stream)
        return self

    @property
    def record_class(self) -> str:
        return getattr(self._load(), "record_class", "bound")

    @property
    def identity(self):
        return self._load().identity

    @property
    def key(self):
        return self._load().key

    def refusal(self, **dims):
        return self._load().refusal(**dims)

    def prepare(self, raster: str = "N", **tensors):
        return self._load().prepare(raster=raster, **tensors)

    def __call__(self, raster: str = "N", *, stream: int | None = None, **tensors):
        return self._load()(raster=raster, stream=stream, **tensors)

    def __repr__(self) -> str:
        return f"sleek.kernel({self.name!r}, catalog={self.catalog!r})"



    def inspect(self, *, target: str | None = None, **kwargs):
        """Inspect static register/stack spills and PTX fence lint for this kernel."""
        from .._aot import compile_program_aot
        from ..dsl.inspect import inspect_artifact
        from ..target import resolve_target

        eff = str(resolve_target(target))
        art = compile_program_aot(self._get_program(target=eff), target=eff)
        return inspect_artifact(art, target=eff, **kwargs)

    def bind(self, *args, **kwargs):
        """Bind arguments for low-overhead repeated launches (delegates to ``.prepare(...)``)."""
        return self._load().prepare(*args, **kwargs)

    def bench(self, *args, **kwargs):
        """Benchmark this kernel using ``sleek.timing.compare``."""
        from ..timing import compare
        return compare({getattr(self, "name", "kernel"): lambda: self(*args, **kwargs)})

    def check(self, reference: Callable, *args, **kwargs):
        """Verify this kernel against a NumPy reference callable."""
        got = self(*args, **kwargs)
        want = reference(*args, **kwargs)
        if hasattr(got, "is_cuda") and got.is_cuda:
            got = got.cpu().numpy()
        if hasattr(want, "is_cuda") and want.is_cuda:
            want = want.cpu().numpy()
        return _bitwise_diff_count(got, want)


class ExternalKernelHandle:
    """Unified handle wrapping a hand-written external CuTe DSL kernel with Sleek-run verification."""

    def __init__(
        self,
        *,
        name: str,
        external: Callable,
        target: str | None = None,
        reference: Callable | None = None,
        probe: Callable | None = None,
        contract: Any = None,
        rtol: float = 0.0,
        atol: float = 0.0,
        family: str = "external",
        symbol: str | None = None,
        control: Callable | None = None,
        oracle_fn: Callable | None = None,
        record_dirs: list[str | Path] | None = None,
    ):
        from ..dsl import external as _ext
        from ..dsl._verify import records as _rec

        self.name = str(name)
        self.target = str(target or _rec.active_device_arch() or "sm_120a")
        self.reference = reference
        self.probe = probe
        self.contract = contract
        self.rtol = float(rtol)
        self.atol = float(atol)
        self.family = str(family)
        self._user_oracle_fn = oracle_fn
        self._record_dirs: list[Path] = [Path(d) for d in (record_dirs or ())]
        self._build: Any = None
        self._record_path: Path | None = None
        self._temp_dir: tempfile.TemporaryDirectory | None = None
        self._ext = _ext.ExternalKernel(
            self.name,
            external,
            target=self.target,
            contract=contract,
            symbol=symbol,
            oracle_fn=self._sleek_oracle if (reference is not None and probe is not None) else oracle_fn,
            control_compile_fn=control,
            family=self.family,
        )

    def _sleek_oracle(self, build) -> dict[str, Any]:
        """Run probe -> GPU kernel -> reference -> Sleek-owned comparison (exact or bound)."""
        import numpy as np

        from ..dsl._verify import _cuda

        if build.compiled is None:
            raise RuntimeError(f"sleek.kernel({self.name!r}): compile_fn must return a callable 'compiled' entry")
        pr = self.probe()
        if not (isinstance(pr, tuple) and len(pr) == 2):
            raise ValueError(f"sleek.kernel({self.name!r}): probe() must return (inputs_dict, output_specs_dict)")
        raw_inputs, raw_outputs = pr

        host_inputs: dict[str, Any] = {}
        call_kwargs: dict[str, Any] = {}
        shapes: dict[str, list[int]] = {}
        for k, v in raw_inputs.items():
            if isinstance(v, np.ndarray):
                host_inputs[k] = np.ascontiguousarray(v)
                call_kwargs[k] = _cuda.from_np(v)
                shapes[k] = [int(x) for x in v.shape]
            elif isinstance(v, tuple) and len(v) == 2 and isinstance(v[0], np.ndarray) and isinstance(v[1], str):
                arr, dtn = v
                host_inputs[k] = np.ascontiguousarray(arr)
                call_kwargs[k] = _cuda.from_np(arr, dtn)
                shapes[k] = [int(x) for x in arr.shape]
            elif hasattr(v, "is_cuda") and v.is_cuda:
                host_inputs[k] = _cuda.to_np(v)
                call_kwargs[k] = v
                shapes[k] = [int(x) for x in v.shape]
            else:
                host_inputs[k] = v
                call_kwargs[k] = v

        out_tensors: dict[str, Any] = {}
        out_dtypes: dict[str, str] = {}
        for k, spec in raw_outputs.items():
            if hasattr(spec, "is_cuda") and spec.is_cuda:
                out_tensors[k] = spec
                out_dtypes[k] = str(spec.dtype)
            elif isinstance(spec, tuple) and len(spec) == 2:
                sh, dtn = spec
                out_tensors[k] = _cuda.zeros(sh, str(dtn))
                out_dtypes[k] = str(dtn)
            else:
                raise ValueError(
                    f"sleek.kernel({self.name!r}): output spec {k!r} must be (shape, dtype_name) or a CUDA sleek.Tensor"
                )
            call_kwargs[k] = out_tensors[k]
            shapes[k] = [int(x) for x in out_tensors[k].shape]

        build.compiled(**call_kwargs)
        _cuda.synchronize()

        got_map = {k: _cuda.to_np(t) for k, t in out_tensors.items()}
        ref_raw = self.reference(**host_inputs)
        if isinstance(ref_raw, dict):
            ref_map = ref_raw
        elif len(out_tensors) == 1:
            ref_map = {next(iter(out_tensors)): ref_raw}
        else:
            raise ValueError(
                f"sleek.kernel({self.name!r}): reference() must return a dict matching output keys {list(out_tensors)}"
            )

        exact_mode = (self.rtol == 0.0 and self.atol == 0.0)
        max_abs_err = 0.0
        for k in out_tensors:
            if k not in ref_map:
                raise ValueError(f"sleek.kernel({self.name!r}): reference() missing output {k!r}")
            g = got_map[k]
            w = np.asarray(ref_map[k])
            if exact_mode:
                diffs = _bitwise_diff_count(g, w)
                if diffs != 0:
                    err = float(np.max(np.abs(g.astype(np.float64) - w.astype(np.float64)))) if g.size else 0.0
                    raise AssertionError(
                        f"sleek.kernel({self.name!r}): exact oracle mismatch on {k!r} ({diffs} diffs, max_abs_err={err})"
                    )
            else:
                err = float(np.max(np.abs(g.astype(np.float64) - w.astype(np.float64)))) if g.size else 0.0
                max_abs_err = max(max_abs_err, err)
                if not np.allclose(g, w, rtol=self.rtol, atol=self.atol, equal_nan=True):
                    raise AssertionError(
                        f"sleek.kernel({self.name!r}): bound oracle mismatch on {k!r} "
                        f"(max_abs_err={err}, rtol={self.rtol}, atol={self.atol})"
                    )

        in_digest = _sha256_arrays(host_inputs)
        out_digest = _sha256_arrays(got_map)
        cls = "exact" if exact_mode else "bound"
        oracle_str = (
            f"sleek.kernel reference oracle PASS ({cls}: 0 diffs)"
            if exact_mode
            else f"sleek.kernel reference oracle PASS ({cls}: max_abs_err={max_abs_err:.3e}, rtol={self.rtol}, atol={self.atol})"
        )
        return {
            "oracle": oracle_str,
            "class": cls,
            "shapes": shapes,
            "detail": {"max_abs_err": max_abs_err, "oracle_mode": cls},
            "probes": [{"seed": 0, "shapes": shapes, "input_digest": in_digest, "output_digest": out_digest}],
        }

    def plan(self, *, target: str | None = None, dims: dict[str, int] | None = None) -> dict[str, Any]:
        """Inspect target, family, and declared contract for this external kernel."""
        return {
            "name": self.name,
            "kind": "external",
            "target": str(target or self.target),
            "family": self.family,
            "has_reference": self.reference is not None and self.probe is not None,
            "expected_class": (
                "exact" if (self.reference is not None and self.probe is not None and self.rtol == 0.0 and self.atol == 0.0)
                else ("bound" if (self.reference is not None and self.probe is not None) else "attested")
            ),
            "contract": self.contract.key if self.contract is not None else None,
        }

    def build(self, out_dir: str | Path | None = None):
        if out_dir is None:
            if self._temp_dir is None:
                self._temp_dir = tempfile.TemporaryDirectory(prefix=f"sleek_ext_{self.name}_")
            out_dir = Path(self._temp_dir.name)
        self._build = self._ext.build(out_dir)
        return self._build

    def verify(
        self,
        out_dir: str | Path | None = None,
        *,
        record_dir: str | Path | None = None,
        require_lint: bool = True,
        why: str = "sleek.kernel verification",
        deterministic: bool = True,
    ):
        """Compile, lint, run Sleek-owned reference comparison (or user attestation), and write a Schema-3 record."""
        if out_dir is None:
            if self._temp_dir is None:
                self._temp_dir = tempfile.TemporaryDirectory(prefix=f"sleek_ext_{self.name}_")
            out_dir = Path(self._temp_dir.name)
        rec_class = None
        if self.reference is not None and self.probe is not None:
            rec_class = "exact" if (self.rtol == 0.0 and self.atol == 0.0) else "bound"
        else:
            rec_class = "attested"
        b, rpath = self._ext.verify(
            out_dir,
            record_dir=record_dir,
            require_lint=require_lint,
            why=why,
            deterministic=deterministic,
            record_class=rec_class,
        )
        self._build = b
        self._record_path = rpath
        rdir = Path(record_dir) if record_dir else (Path(out_dir) / "records")
        if rdir not in self._record_dirs:
            self._record_dirs.insert(0, rdir)
        return b, rpath

    def __call__(self, *args, **kwargs):
        from ..dsl.external import VerificationError
        if self._build is None:
            raise VerificationError(
                f"sleek.kernel({self.name!r}): call .verify() before launching an external kernel"
            )
        return self._ext.launch(self._build, self._record_dirs, *args, **kwargs)

    def __repr__(self) -> str:
        return f"sleek.kernel(external={self.name!r}, target={self.target!r})"


def kernel(
    program: Any = None,
    *,
    catalog: Any = None,
    external: Callable | None = None,
    name: str | None = None,
    reference: Callable | None = None,
    probe: Callable | None = None,
    contract: Any = None,
    target: str | None = None,
    rtol: float = 0.0,
    atol: float = 0.0,
    family: str = "external",
    symbol: str | None = None,
    control: Callable | None = None,
    oracle_fn: Callable | None = None,
    record_dirs: list[str | Path] | None = None,
):
    """Unified Sleek kernel entry point for DSL programs and external CuTe DSL kernels.

    Pass either a DSL program/name (``sleek.kernel("rms_norm")``) OR an external compiler callable
    (``sleek.kernel(external=compile_fn, name=..., reference=..., probe=...)``).
    """
    if external is not None:
        if program is not None and name is None and isinstance(program, str):
            name = program
        kname = name or getattr(external, "__name__", "external_kernel")
        return ExternalKernelHandle(
            name=kname,
            external=external,
            target=target,
            reference=reference,
            probe=probe,
            contract=contract,
            rtol=rtol,
            atol=atol,
            family=family,
            symbol=symbol,
            control=control,
            oracle_fn=oracle_fn,
            record_dirs=record_dirs,
        )
    if program is None:
        raise TypeError("sleek.kernel() requires either a DSL program/name or external=compile_fn")
    return DSLKernelHandle(program, catalog=catalog)


__all__ = ["kernel", "DSLKernelHandle", "ExternalKernelHandle"]
