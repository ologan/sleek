# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""`PreparedCall`: a compiled kernel bound to its arguments once, launched many times.

`PreparedCall(fn, *args)` keeps the arguments; `p()` launches `fn(*args)` on the current stream. For a TVM-FFI
function (what the CuTe DSL compiles with `--enable-tvm-ffi`) the arguments are
converted to TVM-FFI objects at bind time (tensors through DLPack: the same memory, no copy; tuples to arrays), so a
call skips the per-argument conversion and the caller's Python; each call sets TVM-FFI's environment stream to
Sleek's current stream and restores it afterwards. The object exposes no DSL or TVM-FFI type: a kernel
pack can back the same interface later.

The bound tensors must stay what they were at bind time (same memory, shapes and strides); the object keeps them
alive, and a graph that captures a launch keeps the object alive. Not thread-safe: one thread launches a given
PreparedCall at a time.

`guard=(registration, {argument name: value})` binds a registered kernel's declaration
(`sleek.dsl.external`): at bind time, once, every extent rule and host precondition it states is checked against
the arguments, and a violation raises `PreconditionError` (naming the rule and the declaration's reason) before the
object exists. A graph replay runs no Python, so it pays nothing. The declaration's device preconditions (they read
device data and synchronise) run before each launch only with SLEEK_DEBUG_PRECONDITIONS=1, and not inside a capture
(`CaptureError`: a capture cannot synchronise; turn the setting off or check outside the capture).
"""
from . import _capture, _native

__all__ = ["PreparedCall"]

_KDL_CUDA = 2
_TESTED = "apache-tvm-ffi 0.1.14.post1"
_hook = None


def _stream_hook():
    """TVM-FFI's environment-stream setter, checked once: `PreparedCall` relies on this private TVM-FFI function
    (`tvm_ffi.core._env_set_current_stream(device_type, device_id, stream) -> previous`), the one TVM-FFI's own
    torch integration uses. Checked on first use rather than at `import sleek` (importing TVM-FFI costs ~0.2 s):
    present, and a set followed by a get returns what was set. Raises a clear error otherwise."""
    global _hook
    if _hook is None:
        import tvm_ffi
        core = getattr(tvm_ffi, "core", None)
        set_s, get_s = getattr(core, "_env_set_current_stream", None), getattr(core, "_env_get_current_stream", None)
        ver = getattr(tvm_ffi, "__version__", "?")
        if set_s is None or get_s is None:
            raise RuntimeError(f"sleek.PreparedCall needs TVM-FFI's environment-stream hook "
                               f"(tvm_ffi.core._env_set_current_stream and _env_get_current_stream), which TVM-FFI "
                               f"{ver} does not have; Sleek is tested with {_TESTED}")
        probe = 0x5EE1
        prev = set_s(_KDL_CUDA, 0, probe)
        try:
            ok = get_s(_KDL_CUDA, 0) == probe
        finally:
            set_s(_KDL_CUDA, 0, prev)
        if not ok:
            raise RuntimeError(f"TVM-FFI {ver}'s environment-stream hook does not return the stream it was given; "
                               f"sleek.PreparedCall cannot set the launch stream (tested with {_TESTED})")
        _hook = set_s
    return _hook


class PreparedCall:
    __slots__ = ("_fn", "_args", "_keep", "_set_stream", "launches", "_guard")

    def __init__(self, fn, *args, guard=None):
        self._fn, self._keep = fn, args
        self._set_stream = None
        self.launches = 0
        self._guard = None
        if guard is not None:
            from .dsl.external import check_launch
            reg, bound = guard
            env = check_launch(reg, bound, device=False)          # once: a violation leaves no object
            if any(p.where == "device" for p in reg.preconditions):
                self._guard = (reg, env)
        try:
            import tvm_ffi
        except ImportError:
            tvm_ffi = None
        if tvm_ffi is not None and isinstance(fn, tvm_ffi.Function):
            self._args = tuple(a if a is None or isinstance(a, (bool, int, float, str)) else tvm_ffi.convert(a)
                               for a in args)
            self._set_stream = _stream_hook()
        else:
            self._args = args

    def __call__(self):
        self.launches += 1
        if self._guard is not None:
            self._device_checks()
        if _capture.depth:
            _capture.keep(self)
        set_stream = self._set_stream
        if set_stream is None:
            return self._fn(*self._args)
        prev = set_stream(_KDL_CUDA, 0, _native.current_stream_handle())
        try:
            return self._fn(*self._args)
        finally:
            set_stream(_KDL_CUDA, 0, prev)

    def _device_checks(self):
        from .dsl.external import check_device, debug_preconditions
        if not debug_preconditions():
            return
        if _capture.depth:
            from ._errors import CaptureError
            raise CaptureError("SLEEK_DEBUG_PRECONDITIONS=1: a device precondition check synchronises, which a graph "
                               "capture cannot do; turn the setting off for the capture or check outside it")
        check_device(*self._guard)
