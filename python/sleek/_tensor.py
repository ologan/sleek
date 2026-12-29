# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""The tensor: one handle for device memory (Sleek storage) and host memory (a NumPy array, maybe pinned).

Metadata is stored at creation, so reading it costs an attribute load. Views share their base's storage and its
in-place version counter. There is no maths: an operation on a device tensor without a kernel raises
`NoKernelError`; host maths is NumPy on `numpy()`.
"""
import ctypes

import numpy as np

from . import _capture, _native, memory_plan as _memory_plan
from ._dtype import (
    CPU,
    CUDA,
    META,
    by_name as _dtype_by_name,
    dtype as _dtype_cls,
    from_dl,
    from_numpy_dtype,
    parse_device,
)
from ._errors import CaptureError, NoKernelError

_int = int
_DEV_CPU, _DEV_CUDA, _DEV_CUDA_HOST = 1, 2, 3
_DL_FLAG_READ_ONLY = 1 << 0
_DL_FLAG_IS_COPIED = 1 << 1
_STAGED_MIN = 8 << 20  # bytes: pageable host -> device copies from this size go through the staging pool


def _contig_strides(shape):
    st, acc = [], 1
    for s in reversed(shape):
        st.append(acc)
        acc *= s if s > 1 else 1
    return tuple(reversed(st))


def _numel(shape):
    n = 1
    for s in shape:
        n *= s
    return n


def _is_contig(shape, strides):
    if 0 in shape:
        return True
    acc = 1
    for s, st in zip(reversed(shape), reversed(strides), strict=True):
        if s != 1:
            if st != acc:
                return False
            acc *= s
    return True


class _Base:
    """What views of one allocation share: the storage (or root array) and the in-place version counter."""
    __slots__ = ("storage", "array", "version", "__weakref__")

    def __init__(self, storage, array=None):
        self.storage = storage
        self.array = array
        self.version = 0

    def data_ptr(self):
        if self.storage is not None:
            return self.storage.ptr
        if self.array is None:
            return 0  # meta
        return self.array.__array_interface__["data"][0]

    def nbytes(self):
        if self.storage is not None:
            return self.storage.nbytes
        return 0 if self.array is None else self.array.nbytes


class Tensor:
    __slots__ = ("_base", "_np", "_ptr", "shape", "_strides", "dtype", "device", "is_cuda", "ndim", "_numel",
                 "_contig", "_dl", "_ro", "__weakref__")

    # ------------------------------------------------------------------ construction (internal)
    @classmethod
    def _cuda(cls, base, ptr, shape, strides, dt, ro=False):
        t = object.__new__(cls)
        t._base, t._np, t._ptr = base, None, ptr
        t.shape, t._strides, t.dtype = shape, strides, dt
        t.device, t.is_cuda, t.ndim = CUDA, True, len(shape)
        t._numel = _numel(shape)
        t._contig = None
        t._dl = None
        t._ro = bool(ro)
        return t

    @classmethod
    def _meta(cls, base, ptr, shape, strides, dt, ro=False):
        t = Tensor._cuda(base, ptr, shape, strides, dt, ro=ro)
        t.device, t.is_cuda = META, False
        return t

    @classmethod
    def _host(cls, base, arr, dt, ro=None):
        t = object.__new__(cls)
        t._base, t._np = base, arr
        t._ptr = arr.__array_interface__["data"][0]
        t.shape = arr.shape
        isz = arr.itemsize
        t._strides = tuple(s // isz for s in arr.strides) if arr.size else _contig_strides(arr.shape)
        t.dtype, t.device, t.is_cuda, t.ndim = dt, CPU, False, arr.ndim
        t._numel = arr.size
        t._contig = None
        t._dl = None
        t._ro = (not arr.flags.writeable) if ro is None else bool(ro)
        if t._ro and arr.flags.writeable:
            arr.flags.writeable = False
        return t

    def _view(self, shape, strides, offset_elems=0, dt=None):
        """A view of the same memory: shape, strides (elements of `dt`), offset (elements of `dt`)."""
        dt = dt or self.dtype
        shape, strides = tuple(shape), tuple(strides)
        if self.is_cuda:
            return Tensor._cuda(self._base, self._ptr + offset_elems * dt.itemsize, shape, strides, dt, ro=self._ro)
        if self._np is None:  # meta
            return Tensor._meta(self._base, self._ptr + offset_elems * dt.itemsize, shape, strides, dt, ro=self._ro)
        arr = _host_array(self._ptr + offset_elems * dt.itemsize, shape, strides, dt, self._base,
                          not self._ro and self._np.flags.writeable)
        return Tensor._host(self._base, arr, dt, ro=self._ro)

    @classmethod
    def _from_storage(cls, storage, shape, strides, dt, ro=False):
        """Wrap an already-allocated native CUDA ``Storage`` into a ``Tensor`` (post-launch wrapping)."""
        return cls._cuda(_Base(storage), storage.ptr, tuple(shape), tuple(strides), dt, ro=ro)

    @property
    def is_readonly(self):
        return self._ro

    @property
    def address_pinned(self):
        """True when this tensor's storage is pinned (`StaticAddress`) for NCCL/NVSHMEM/RDMA safety."""
        st = self._base.storage
        return bool(getattr(st, "address_pinned", False)) if st is not None else False

    def pin_address(self):
        """Permanently mark this CUDA tensor's storage `StaticAddress` / `AddressPinned`.

        Pinned buffers are excluded from pointer rewriting in ``sleek.graph.ParameterizedGraph``.
        """
        st = self._base.storage
        if not self.is_cuda or st is None or not hasattr(st, "pin_address"):
            raise RuntimeError("pin_address() requires a CUDA tensor backed by Sleek device storage")
        st.pin_address()
        return self

    @property
    def locality_domain(self) -> int | None:
        """Requested CUDA 13.5 locality domain ID for this tensor's storage, or ``None`` if unlocalized."""
        st = self._base.storage
        return getattr(st, "locality_domain", None) if st is not None else None

    @property
    def driver_locality_domain(self) -> int:
        """Live driver ``CU_POINTER_ATTRIBUTE_LOCALITY_DOMAIN_ORDINAL`` (``-1`` if unlocalized or single-domain)."""
        if not self.is_cuda or self._ptr == 0:
            return -1
        st = self._base.storage
        if st is not None and hasattr(st, "driver_locality_domain"):
            return int(st.driver_locality_domain())
        return int(_native.pointer_locality_domain(self._ptr))

    # ------------------------------------------------------------------ metadata
    def dim(self):
        return self.ndim

    def numel(self):
        return self._numel

    def stride(self, dim=None):
        if dim is None:
            return self._strides
        return self._strides[dim]

    def data_ptr(self):
        return self._ptr

    def element_size(self):
        return self.dtype.itemsize

    def _storage_offset(self):
        return (self._ptr - self._base.data_ptr()) // self.dtype.itemsize

    def is_contiguous(self, memory_format=None):
        c = self._contig
        if c is None:
            c = self._contig = _is_contig(self.shape, self._strides)
        return c

    def untyped_storage(self):
        return self._base

    @property
    def _version(self):
        return self._base.version

    def _is_pinned(self):
        st = self._base.storage
        return (not self.is_cuda) and st is not None and st.is_pinned

    def __repr__(self):
        return f"sleek.Tensor(shape={tuple(self.shape)}, dtype={self.dtype.name}, device={self.device})"

    def __bool__(self):
        if self.is_cuda:
            raise TypeError(
                "bool(sleek.Tensor) is disallowed on CUDA tensors (would require a hidden device-to-host sync "
                "or hide shape bugs); call .cpu().item() explicitly outside CUDA graphs or use a kernel"
            )
        if self.device is META:
            raise TypeError("bool(sleek.Tensor) is not defined on meta tensors")
        if self._numel != 1:
            raise RuntimeError(f"bool value of a sleek.Tensor with {self._numel} elements is ambiguous")
        return bool(self.item())

    # ------------------------------------------------------------------ views
    def view(self, *args):
        if len(args) == 1 and isinstance(args[0], _dtype_cls):
            return self._view_dtype(args[0])
        shape = args[0] if len(args) == 1 and isinstance(args[0], (tuple, list)) else args
        shape = _infer(tuple(_int(s) for s in shape), self._numel)
        st = _view_strides(self.shape, self._strides, shape)
        if st is None:
            raise RuntimeError(
                f"view of shape {shape} is not possible for strides {self._strides}. "
                "Fix: call sleek.ops.copy_strided(x) or x.contiguous() first"
            )
        return self._view(shape, st)

    def _view_dtype(self, dt):
        a, b = self.dtype.itemsize, dt.itemsize
        if a == b:
            return self._view(self.shape, self._strides, 0, dt) if self._np is None else \
                Tensor._host(self._base, self._np.view(dt.np), dt)
        if not self.shape or self._strides[-1] != 1:
            raise RuntimeError("a dtype view of another size needs a unit last stride")
        last = self.shape[-1] * a
        if last % b:
            raise RuntimeError(f"last dimension of {last} bytes is not a multiple of {b}")
        shape = self.shape[:-1] + (last // b,)
        strides = tuple(s * a // b for s in self._strides[:-1]) + (1,)
        if any((s * a) % b for s in self._strides[:-1]):
            raise RuntimeError("strides are not a multiple of the new element size")
        if self._np is None:
            return self._view(shape, strides, 0, dt)
        return Tensor._host(self._base, self._np.view(dt.np), dt)

    def reshape(self, *args):
        shape = args[0] if len(args) == 1 and isinstance(args[0], (tuple, list)) else args
        shape = _infer(tuple(_int(s) for s in shape), self._numel)
        st = _view_strides(self.shape, self._strides, shape)
        if st is not None:
            return self._view(shape, st)
        if self.is_cuda:
            raise NoKernelError(
                "reshape would copy a device tensor (no implicit strided-copy kernel). "
                "Fix: call sleek.ops.copy_strided(x) or x.contiguous() first"
            )
        arr = np.ascontiguousarray(self._np).reshape(shape)
        return Tensor._host(_Base(None, arr), arr, self.dtype)

    def as_strided(self, size, stride, storage_offset=None):
        size, stride = tuple(_int(s) for s in size), tuple(_int(s) for s in stride)
        off = self._storage_offset() if storage_offset is None else _int(storage_offset)
        delta = off - self._storage_offset()
        return self._view(size, stride, delta)

    def transpose(self, d0, d1):
        n = self.ndim
        d0, d1 = d0 % n, d1 % n
        sh, st = list(self.shape), list(self._strides)
        sh[d0], sh[d1], st[d0], st[d1] = sh[d1], sh[d0], st[d1], st[d0]
        return self._view(sh, st)

    def permute(self, *dims):
        dims = dims[0] if len(dims) == 1 and isinstance(dims[0], (tuple, list)) else dims
        n = self.ndim
        dims = [d % n for d in dims]
        return self._view([self.shape[d] for d in dims], [self._strides[d] for d in dims])

    @property
    def T(self):
        if self.ndim < 2:
            return self
        return self.permute(*reversed(range(self.ndim)))

    @property
    def mT(self):
        return self.transpose(-2, -1)

    def unsqueeze(self, d):
        n = self.ndim + 1
        d %= n
        sh, st = list(self.shape), list(self._strides)
        inner = st[d] * sh[d] if d < len(sh) else 1
        sh.insert(d, 1)
        st.insert(d, inner)
        return self._view(sh, st)

    def _select(self, d, i):
        d %= self.ndim
        n = self.shape[d]
        if not -n <= i < n:
            raise IndexError(f"index {i} out of range for dimension {d} of size {n}")
        i %= n
        sh = self.shape[:d] + self.shape[d + 1:]
        st = self._strides[:d] + self._strides[d + 1:]
        return self._view(sh, st, i * self._strides[d])

    def _narrow(self, d, start, length):
        d %= self.ndim
        sh = list(self.shape)
        sh[d] = length
        return self._view(sh, self._strides, start * self._strides[d])

    def unbind(self, d=0):
        return tuple(self._select(d, i) for i in range(self.shape[d % self.ndim]))

    def split(self, split_size, dim=0):
        dim %= self.ndim
        n = self.shape[dim]
        sizes = [split_size] * (n // split_size) + ([n % split_size] if n % split_size else []) \
            if isinstance(split_size, _int) else list(split_size)
        out, start = [], 0
        for s in sizes:
            out.append(self._narrow(dim, start, s))
            start += s
        return tuple(out)

    def detach(self):
        return self

    def __getitem__(self, idx):
        if not isinstance(idx, tuple):
            idx = (idx,)
        if any(isinstance(i, (Tensor, list, np.ndarray, type(True))) for i in idx):
            raise NoKernelError(
                "advanced indexing (gather) has no implicit kernel",
                hint="use basic slices or call sleek.ops.gather_rows(x, indices)",
            )
        n_ell = sum(1 for i in idx if i is Ellipsis)
        if n_ell > 1:
            raise IndexError("an index can only have a single ellipsis")
        consumed = sum(1 for i in idx if i is not None and i is not Ellipsis)
        if consumed > self.ndim:
            raise IndexError(f"too many indices for a tensor of dimension {self.ndim}")
        if n_ell:
            k = idx.index(Ellipsis)
            idx = idx[:k] + (slice(None),) * (self.ndim - consumed) + idx[k + 1:]
        sh, st, off, d = [], [], 0, 0
        for i in idx:
            if i is None:  # as torch: unsqueeze before the following dims are indexed
                sh.append(1)
                st.append(self._strides[d] * self.shape[d] if d < self.ndim else 1)
                continue
            size, stride = self.shape[d], self._strides[d]
            if isinstance(i, slice):
                start, stop, step = i.indices(size)
                if step <= 0:
                    raise ValueError("slice steps must be positive")
                length = max(0, (stop - start + step - 1) // step)
                sh.append(length)
                st.append(stride * step)
                off += start * stride if length else 0
            else:
                i = i.__index__()
                if not -size <= i < size:
                    raise IndexError(f"index {i} is out of bounds for dimension {d} with size {size}")
                off += (i % size) * stride
            d += 1
        sh += list(self.shape[d:])
        st += list(self._strides[d:])
        return self._view(sh, st, off)

    # ------------------------------------------------------------------ copies
    def copy_(self, src, non_blocking=False):
        if self._ro:
            raise ValueError("cannot mutate a read-only tensor via copy_()")
        if not isinstance(src, Tensor):
            raise TypeError(f"copy_ needs a sleek.Tensor, got {type(src).__name__}")
        _copy(self, src, non_blocking)
        self._base.version += 1
        return self

    def clone(self, memory_format=None):
        out = empty(self.shape, dtype=self.dtype, device=self.device)
        _copy(out, self, False)
        return out

    def contiguous(self, memory_format=None):
        if self.is_contiguous():
            return self
        return self.clone()

    def cpu(self):
        if not self.is_cuda:
            return self
        if _capture.depth:
            raise CaptureError(
                "cannot copy a CUDA tensor to host via cpu() during CUDA graph capture; "
                "move host reads outside sleek.cuda.graph(...) or use pinned memory with non_blocking=True"
            )
        out = empty(self.shape, dtype=self.dtype, device=CPU)
        _copy(out, self, False)
        return out

    def to(self, *args, device=None, dtype=None, non_blocking=False, copy=False):
        for a in args:
            if isinstance(a, _dtype_cls):
                dtype = a
            elif isinstance(a, Tensor):
                device, dtype = a.device, a.dtype
            else:
                device = a
        dev = self.device if device is None else parse_device(device)
        dt = self.dtype if dtype is None else dtype
        if dev is self.device and dt is self.dtype and not copy:
            return self
        if dt is not self.dtype:
            if self.is_cuda or dev is CUDA:
                if not self.is_cuda and dev is CUDA:
                    return self.to(dtype=dt).to(CUDA, non_blocking=non_blocking)
                raise NoKernelError(
                    f"dtype conversion {self.dtype.name} -> {dt.name} on the device has no implicit kernel. "
                    f"Fix: call sleek.ops.cast(x, sleek.{dt.name}) or convert on the host via x.cpu().to(sleek.{dt.name})"
                )
            arr = _host_convert(self._np, self.dtype, dt)
            return Tensor._host(_Base(None, arr), arr, dt)
        out = empty(self.shape, dtype=dt, device=dev)
        _copy(out, self, non_blocking)
        return out

    def float(self):
        return self.to(dtype=_dtypes().float32)

    def double(self):
        return self.to(dtype=_dtypes().float64)

    def pin_memory(self):
        if self.is_cuda:
            raise RuntimeError(
                "cannot pin a CUDA tensor. Fix: call x.cpu().pin_memory() on a host tensor instead"
            )
        if self._is_pinned():
            return self
        out = empty(self.shape, dtype=self.dtype, device=CPU, pin_memory=True)
        out._np[...] = self._np
        return out

    def numpy(self, force=False, *, dtype=None):
        if self.is_cuda:
            if not force:
                raise TypeError(
                    "can't convert a CUDA tensor to NumPy. Fix: copy it to the host first with x.cpu().numpy()"
                )
            arr = self.cpu()._np
        else:
            arr = self._np
        if dtype is None:
            return arr
        if self.dtype.name == "bfloat16":
            from ._dtype import bf16_u16_to_f32
            return bf16_u16_to_f32(arr).astype(dtype, copy=False)
        return arr.astype(dtype, copy=False)

    def tolist(self):
        return _values(self.cpu()._np, self.dtype).tolist()

    def item(self):
        if self._numel != 1:
            raise RuntimeError(f"a tensor with {self._numel} elements cannot be converted to a scalar")
        return _values(self.cpu()._np, self.dtype).reshape(()).item()

    def zero_(self):
        if self._ro:
            raise ValueError("cannot mutate a read-only tensor via zero_()")
        _fill(self, 0)
        self._base.version += 1
        return self

    def fill_(self, value):
        if self._ro:
            raise ValueError("cannot mutate a read-only tensor via fill_()")
        if isinstance(value, Tensor):
            value = value.item()
        _fill(self, value)
        self._base.version += 1
        return self

    # ------------------------------------------------------------------ interchange
    def _dl_dev_type(self):
        if self.is_cuda:
            return _DEV_CUDA
        return _DEV_CUDA_HOST if self._is_pinned() else _DEV_CPU

    def _make_dl(self, dev_type=None):
        default_dt = self._dl_dev_type()
        if dev_type is None or dev_type == default_dt:
            dl = self._dl
            if dl is None:
                dl = self._dl = _native.DLMeta(self._ptr, self.shape, self._strides, self.dtype.dl, default_dt)
            return dl
        return _native.DLMeta(self._ptr, self.shape, self._strides, self.dtype.dl, dev_type)

    def __dlpack__(self, stream=None, max_version=None, dl_device=None, copy=None):
        if _planned(self):
            raise BufferError("a planned tensor (sleek.memory_plan) has no memory to export")
        if self.device is META:
            raise BufferError("a meta tensor has no memory to export")
        versioned = max_version is not None and max_version[0] >= 1
        src = self
        copied = False
        export_dev = None

        if dl_device is not None:
            if not isinstance(dl_device, (tuple, list)) or len(dl_device) != 2:
                raise BufferError(f"invalid dl_device {dl_device!r}")
            req_type, req_id = int(dl_device[0]), int(dl_device[1])
            cuda_id = int(_native.primary_device_ordinal())
            valid_id = cuda_id if req_type == _DEV_CUDA else 0
            if req_type not in (_DEV_CPU, _DEV_CUDA, _DEV_CUDA_HOST) or req_id != valid_id:
                raise BufferError(
                    f"unsupported dl_device {(req_type, req_id)!r}; "
                    f"sleek supports CPU(1,0), CUDA(2,{cuda_id}), CUDAHost(3,0)"
                )
            cur_type = self._dl_dev_type()
            same_mem = (req_type == cur_type) or (req_type == _DEV_CPU and cur_type == _DEV_CUDA_HOST)
            if same_mem:
                export_dev = req_type
            else:
                if copy is False:
                    raise BufferError(f"dl_device={(req_type, req_id)} requires a copy from device type {cur_type}, but copy=False")
                if req_type == _DEV_CUDA:
                    src = self.to(CUDA)
                elif req_type == _DEV_CUDA_HOST:
                    src = self.cpu().pin_memory()
                else:
                    src = self.cpu()
                copied = True
                export_dev = req_type

        if copy is True and not copied:
            if export_dev == _DEV_CUDA_HOST and not src.is_cuda:
                out = empty(src.shape, dtype=src.dtype, device=CPU, pin_memory=True)
                out._np[...] = src._np
                src = out
            else:
                src = src.clone()
            copied = True

        if src._ro and not versioned:
            raise BufferError(
                "cannot export a read-only tensor via legacy DLPack (< 1.0) without dropping the read-only flag; "
                "pass max_version=(1, 0) or higher, or copy=True"
            )

        if src.is_cuda and stream != -1:
            # Array API / DLPack CUDA stream semantics:
            #   stream=-1         -> no synchronization
            #   stream=None or 1  -> legacy default stream (handle 0)
            #   stream=2          -> per-thread default stream (CU_STREAM_PER_THREAD = 2)
            #   stream>2          -> explicit consumer CUDA stream pointer
            cur = _native.current_stream()
            consumer = 0 if (stream is None or stream == 1) else int(stream)
            if consumer != cur.handle:
                ev = _native.Event(False)
                ev.record(cur)
                _native.Stream.external(consumer).wait_event(ev)

        flags = 0
        if copied:
            flags |= _DL_FLAG_IS_COPIED
        if src._ro:
            flags |= _DL_FLAG_READ_ONLY
        return _native.export_capsule(src, src._make_dl(export_dev), versioned, flags)

    def __dlpack_device__(self):
        if _planned(self):
            raise BufferError("a planned tensor (sleek.memory_plan) has no memory to export")
        if self.device is META:
            raise BufferError("a meta tensor has no memory to export")
        dev_type = self._dl_dev_type()
        dev_id = int(_native.primary_device_ordinal()) if dev_type == _DEV_CUDA else 0
        return (dev_type, dev_id)



Tensor.__dlpack_c_exchange_api__ = _native.exchange_api_capsule()


def _host_array(ptr, shape, strides, dt, keep, writeable=True):
    """A NumPy array over host memory at `ptr` (shape, element strides), keeping `keep` alive."""
    if _numel(shape) == 0:
        return np.empty(shape, dtype=dt.np)
    isz = dt.itemsize
    if any(st < 0 for st in strides):
        raise ValueError("negative strides are not supported")
    nbytes = sum((s - 1) * st for s, st in zip(shape, strides, strict=True)) * isz + isz
    buf = (ctypes.c_uint8 * nbytes).from_address(ptr)
    buf._keep = keep
    arr = np.ndarray(shape, dtype=dt.np, buffer=buf, strides=tuple(st * isz for st in strides))
    if not writeable:
        arr.flags.writeable = False
    return arr


def _infer(shape, numel):
    if -1 in shape:
        known = _numel([s for s in shape if s != -1])
        if shape.count(-1) > 1 or known == 0 or numel % known:
            raise RuntimeError(f"shape {shape} is invalid for {numel} elements")
        shape = tuple(numel // known if s == -1 else s for s in shape)
    if _numel(shape) != numel:
        raise RuntimeError(f"shape {shape} is invalid for input of size {numel}")
    return shape


def _view_strides(old_shape, old_strides, new_shape):
    """Strides for viewing (old_shape, old_strides) as new_shape without a copy, or None (torch's rule)."""
    if _numel(old_shape) == 0:
        return _contig_strides(new_shape)
    # drop size-1 dims, group the old dims into contiguous chunks, map new dims onto chunks
    old = [(s, st) for s, st in zip(old_shape, old_strides, strict=True) if s != 1]
    n_new = len(new_shape)
    new_strides = [0] * n_new
    chunks = []
    i = 0
    while i < len(old):
        size = old[i][0]
        j = i
        while j + 1 < len(old) and old[j][1] == old[j + 1][1] * old[j + 1][0]:
            j += 1
            size *= old[j][0]
        chunks.append((size, old[j][1]))  # (chunk numel, stride of its innermost dim)
        i = j + 1
    # assign new dims (outer to inner) to chunks
    ci = 0
    pos = 0
    while pos < n_new:
        if new_shape[pos] == 1:
            pos += 1
            continue
        if ci >= len(chunks):
            return None
        csize, cstride = chunks[ci]
        acc = 1
        group = []
        while pos < n_new and acc < csize:
            acc *= new_shape[pos]
            group.append(pos)
            pos += 1
        if acc != csize:
            return None
        st = cstride
        for g in reversed(group):
            new_strides[g] = st
            st *= new_shape[g]
        ci += 1
    if ci != len(chunks):
        return None
    # size-1 dims: torch gives them the stride of the next dim times its size
    for k in range(n_new - 1, -1, -1):
        if new_shape[k] == 1:
            new_strides[k] = new_strides[k + 1] * new_shape[k + 1] if k + 1 < n_new else 1
    return tuple(new_strides)


# ---------------------------------------------------------------------------------------------- factories
def _shape_arg(size):
    if len(size) == 1 and isinstance(size[0], (tuple, list)):
        size = size[0]
    return tuple(_int(s) for s in size)


def _pinned_array(nbytes, npd, shape):
    st = _native.pinned_storage(nbytes)
    buf = (ctypes.c_uint8 * max(nbytes, 1)).from_address(st.ptr)
    buf._keep = st
    arr = np.frombuffer(buf, dtype=npd, count=_numel(shape)).reshape(shape)
    return st, arr


def _planned(t):
    """A planned CUDA allocation (sleek.memory_plan): its storage is a PlannedStorage, its address is not memory."""
    return t.is_cuda and type(t._base.storage) is _memory_plan.PlannedStorage


def _shadow_host(t):
    """A host tensor over a planned tensor's region of its allocation's shadow (memory_plan.PlannedStorage.shadow)."""
    st = t._base.storage
    sh = st.shadow()
    arr = _host_array(sh.ctypes.data + (t._ptr - st.ptr), t.shape, t._strides, t.dtype, sh)
    return Tensor._host(_Base(None, arr), arr, t.dtype)


def empty(*size, dtype=None, device=None, pin_memory=False, address_pinned=False, locality_domain=None):
    from . import float32
    dt = dtype or float32
    shape = _shape_arg(size)
    dev = parse_device(device)
    plan = _memory_plan.active()
    if plan is not None and dev is CUDA:   # planning (sleek.memory_plan): a CUDA tensor without storage
        st = plan._request(_numel(shape) * dt.itemsize, shape, dt)
        return Tensor._cuda(_Base(st), st.ptr, shape, _contig_strides(shape), dt)
    if plan is not None and pin_memory:    # pinned host memory needs CUDA: ordinary host memory while planning
        plan.pinned_bytes += _numel(shape) * dt.itemsize
        arr = np.empty(shape, dtype=dt.np)
        return Tensor._host(_Base(None, arr), arr, dt)
    if dev is CUDA:
        nbytes = _numel(shape) * dt.itemsize
        if locality_domain is not None:
            from . import cuda as _cuda

            pool = _cuda.localized_mempool(int(locality_domain))
            st = _native.device_storage_in_pool(nbytes, pool._p, bool(address_pinned))
        else:
            st = _native.device_storage(nbytes, bool(address_pinned))
        return Tensor._cuda(_Base(st), st.ptr, shape, _contig_strides(shape), dt)
    if dev is META:
        return Tensor._meta(_Base(None), 0, shape, _contig_strides(shape), dt)
    if pin_memory:
        st, arr = _pinned_array(_numel(shape) * dt.itemsize, dt.np, shape)
        return Tensor._host(_Base(st, arr), arr, dt)
    arr = np.empty(shape, dtype=dt.np)
    return Tensor._host(_Base(None, arr), arr, dt)


def zeros(*size, dtype=None, device=None, pin_memory=False, address_pinned=False, locality_domain=None):
    t = empty(*size, dtype=dtype, device=device, pin_memory=pin_memory, address_pinned=address_pinned,
              locality_domain=locality_domain)
    return t.zero_()


def full(size, fill_value, dtype=None, device=None, address_pinned=False, locality_domain=None):
    from . import float32, int64
    if dtype is None:
        dtype = int64 if isinstance(fill_value, _int) and not isinstance(fill_value, type(True)) else float32
    return empty(size, dtype=dtype, device=device, address_pinned=address_pinned,
                 locality_domain=locality_domain).fill_(fill_value)


def empty_like(t, dtype=None, device=None, pin_memory=False, address_pinned=False, locality_domain=None):
    eff_loc = t.locality_domain if (locality_domain is None and device is None and t.is_cuda) else locality_domain
    return empty(t.shape, dtype=dtype or t.dtype, device=t.device if device is None else device,
                 pin_memory=pin_memory, address_pinned=address_pinned, locality_domain=eff_loc)


def from_numpy(arr):
    if not isinstance(arr, np.ndarray):
        raise TypeError("from_numpy needs a NumPy array. Fix: convert via np.asarray(x) first")
    dt = from_numpy_dtype(arr.dtype)
    return Tensor._host(_Base(None, arr), arr, dt)


def tensor(data, dtype=None, device=None):
    if isinstance(data, Tensor):
        raise TypeError("tensor(Tensor): refusing implicit copy. Fix: use x.clone() or x.to(device=...)")
    if dtype is None:
        arr = np.array(data)
        if arr.dtype == np.float64:
            arr = arr.astype(np.float32)
        dt = from_numpy_dtype(arr.dtype)
    elif not dtype.native:
        if dtype.name == "bfloat16":
            from ._dtype import f32_to_bf16_u16
            arr = f32_to_bf16_u16(np.asarray(data, dtype=np.float32))
            dt = dtype
        else:
            raise TypeError(
                f"tensor(): {dtype.name} has no NumPy type; encode raw bits explicitly "
                f"(e.g. via sleek.quant or a uint8 view)"
            )
    else:
        arr = np.array(data, dtype=dtype.np)
        dt = dtype
    t = Tensor._host(_Base(None, arr), arr, dt)
    return t.to(parse_device(device)) if device is not None else t


def _from_foreign_cuda_ptr(ptr: int, shape, dtype, owner, *, address_pinned: bool = True) -> Tensor:
    """Create a zero-copy CUDA ``Tensor`` over an externally managed device pointer, keeping ``owner`` alive.

    Supports ``CUDAGraph`` capture, ``DLPack`` export, and ``address_pinned=True`` (``StaticAddress``).
    """
    ptr_int = _int(ptr)
    if ptr_int < 0:
        raise ValueError(f"_from_foreign_cuda_ptr: device pointer must be non-negative, got {ptr_int}")
    shape_t = tuple(_int(s) for s in shape)
    if any(s < 0 for s in shape_t):
        raise ValueError(f"_from_foreign_cuda_ptr: shape dimensions must be non-negative, got {shape_t}")
    dt = dtype if isinstance(dtype, _dtype_cls) else _dtype_by_name(dtype)
    nbytes = _numel(shape_t) * dt.itemsize
    if nbytes > 0 and ptr_int == 0:
        raise ValueError("_from_foreign_cuda_ptr: non-empty CUDA view requires a non-null device pointer")
    st = _native.foreign_device_storage(ptr_int, nbytes, owner, bool(address_pinned))
    return Tensor._cuda(_Base(st), ptr_int, shape_t, _contig_strides(shape_t), dt)


def from_dlpack(obj, *, readonly=None):
    """Zero-copy import of a DLPack producer (torch tensors included). The producer's memory stays alive.

    When ``readonly`` is ``None`` (default), Sleek honours any producer ``DLPACK_FLAG_BITMASK_READ_ONLY`` flag and
    also marks tensors with ``getattr(obj, "requires_grad", False)`` read-only so in-place writes cannot silently
    bypass PyTorch's autograd version counter. Pass ``readonly=True`` to force a read-only view, or
    ``readonly=False`` to opt into writing a writable producer buffer (producer-read-only buffers still refuse).
    """
    torch_requires_grad = bool(getattr(obj, "requires_grad", False))
    if hasattr(obj, "__dlpack__"):
        dev = obj.__dlpack_device__()[0] if hasattr(obj, "__dlpack_device__") else _DEV_CUDA
        kw = {"max_version": (1, 3)}
        if dev == _DEV_CUDA:
            kw["stream"] = _native.current_stream().handle or 1
        try:
            cap = obj.__dlpack__(**kw)
        except TypeError:
            kw.pop("max_version")
            cap = obj.__dlpack__(**kw)
    else:
        cap = obj
    t = _from_capsule(cap)
    if readonly is False and t._ro:
        raise ValueError(
            "from_dlpack(readonly=False): cannot drop the read-only flag on a DLPack buffer exported as read-only "
            "by its producer; copy the tensor first"
        )
    if readonly is True or (readonly is None and torch_requires_grad):
        t._ro = True
        if t._np is not None and t._np.flags.writeable:
            t._np.flags.writeable = False
    return t


def _from_capsule(cap):
    st, ptr, shape, strides, dl, devtype, devid, ro = _native.import_capsule(cap)
    shape, strides = tuple(shape), tuple(strides)
    # Canonical DLPack 1.3 FP4 (code=17, bits=4, lanes=1): map packed even-width innermost dim to float4_e2m1fn_x2.
    if tuple(dl) == (17, 4, 1):
        if not shape or shape[-1] % 2 != 0 or strides[-1] != 1 or any(s % 2 != 0 for s in strides[:-1]):
            raise BufferError(f"canonical FP4 DLPack import requires contiguous even innermost dim, got shape={shape} strides={strides}")
        dt = from_dl((17, 4, 2))
        shape = shape[:-1] + (shape[-1] // 2,)
        strides = tuple(s // 2 for s in strides[:-1]) + (1,)
    else:
        dt = from_dl(dl)
    if devtype == _DEV_CUDA:
        return Tensor._cuda(_Base(st), ptr, shape, strides, dt, ro=ro)
    if devtype in (_DEV_CPU, _DEV_CUDA_HOST):
        base = _Base(st)
        arr = _host_array(ptr, shape, strides, dt, base, not ro)
        base.array = arr
        return Tensor._host(base, arr, dt, ro=ro)
    raise BufferError(f"DLPack device type {devtype} is not supported")


_native.set_tensor_factory(_from_capsule)


# ---------------------------------------------------------------------------------------------- copy engine
def _layout2d(t):
    """(rows, row_bytes, pitch_bytes) when t's elements are `rows` runs of contiguous bytes at one pitch (a
    contiguous tensor is one row; with a non-unit innermost stride every element is a row), else None."""
    isz = t.dtype.itemsize
    if t.is_contiguous():
        n = t._numel * isz
        return (1, n, n)
    dims = [(s, st) for s, st in zip(t.shape, t._strides, strict=True) if s != 1]
    run, j = 1, len(dims) - 1
    while j >= 0 and dims[j][1] == run:  # the innermost contiguous run
        run *= dims[j][0]
        j -= 1
    if j < 0:
        return (1, run * isz, run * isz)
    rows, pitch = dims[j][0], dims[j][1]
    k = j - 1
    while k >= 0 and dims[k][1] == dims[k + 1][1] * dims[k + 1][0]:  # outer dims: one even sequence of rows
        rows *= dims[k][0]
        k -= 1
    if k >= 0 or pitch < run:
        return None
    return (rows, run * isz, pitch * isz)


def _copy(dst, src, non_blocking):
    if dst.device is META or src.device is META:
        if src.device is META and dst.device is not META:
            raise NotImplementedError("cannot copy out of a meta tensor (it has no data)")
        if dst.shape != src.shape and src._numel != 1:
            raise ValueError(f"copy_: shapes {tuple(dst.shape)} and {tuple(src.shape)} differ (no broadcasting)")
        return
    if _planned(dst) or _planned(src):   # planning: copies act on the allocations' host shadows
        d = _shadow_host(dst) if _planned(dst) else dst
        s = _shadow_host(src) if _planned(src) else src
        if d.is_cuda or s.is_cuda:
            raise NotImplementedError("a copy between a planned and an allocated CUDA tensor")
        return _copy(d, s, non_blocking)
    if dst.shape != src.shape:
        if src._numel == 1:  # torch broadcasts; a one-element source is a fill
            _fill(dst, src.item())
            return
        raise ValueError(f"copy_: shapes {tuple(dst.shape)} and {tuple(src.shape)} differ (no broadcasting)")
    if dst._numel == 0:
        return
    if dst.dtype is not src.dtype:
        if dst.is_cuda or src.is_cuda:
            raise NoKernelError(
                f"copy_ {src.dtype.name} -> {dst.dtype.name} with a device tensor has no implicit conversion kernel. "
                f"Fix: call sleek.ops.cast(src, sleek.{dst.dtype.name}, out=dst) or convert on host with NumPy"
            )
        dst._np[...] = _host_convert(src._np, src.dtype, dst.dtype)
        return
    if not dst.is_cuda and not src.is_cuda:
        dst._np[...] = src._np
        return
    host_side = None
    if not src.is_cuda:
        host_side = src
    elif not dst.is_cuda:
        host_side = dst
    # a non-contiguous host side goes through a contiguous host buffer (a host copy, not maths)
    if host_side is src and not src.is_contiguous():
        src = Tensor._host(_Base(None, None), np.ascontiguousarray(src._np), src.dtype)
    if host_side is dst and not dst.is_contiguous():
        tmp = empty(dst.shape, dtype=dst.dtype, device=CPU)
        _copy(tmp, src, False)
        dst._np[...] = tmp._np
        return
    if _capture.depth:
        _capture.keep(dst, src)
    pageable = host_side is not None and not host_side._is_pinned()
    sync = host_side is not None and (not non_blocking or pageable)
    if _capture.depth and sync:
        raise CaptureError(
            "cannot perform synchronous host/device copy during CUDA graph capture; "
            "move host transfers outside sleek.cuda.graph(...) or use pinned host memory with non_blocking=True"
        )
    if dst.is_contiguous() and src.is_contiguous():
        n = dst._numel * dst.dtype.itemsize
        if pageable and host_side is src and n >= _STAGED_MIN:
            # large pageable host -> device: through a reused page-locked staging pool, CPU copies overlapped with
            # the DMA (the driver's own pageable path runs at ~1 GB/s here)
            _native.host_to_device(src._ptr, dst._ptr, n)
            return
        _native.memcpy(dst._ptr, src._ptr, n, sync)
        return
    a, b = _layout2d(dst), _layout2d(src)
    if a is not None and b is not None and a[0] != b[0]:
        # a contiguous side can be cut into the other side's rows
        if a[0] == 1 and a[1] == b[0] * b[1]:
            a = (b[0], b[1], b[1])
        elif b[0] == 1 and b[1] == a[0] * a[1]:
            b = (a[0], a[1], a[1])
    if a is not None and b is not None and a[0] == b[0] and a[1] == b[1]:
        _native.memcpy2d(dst._ptr, a[2], (not dst.is_cuda) and pageable, src._ptr, b[2],
                         (not src.is_cuda) and pageable, a[1], a[0], sync)
        return
    raise NoKernelError(
        f"copy_ between layouts {tuple(src._strides)} -> {tuple(dst._strides)} (shape {tuple(dst.shape)}) "
        f"on the device has no implicit strided-copy kernel (only contiguous and 2-D pitched copies are built in). "
        f"Fix: call sleek.ops.copy_strided(src, out=dst)"
    )


def _bits(value, dt):
    """The fill pattern of `value` in `dt` as an unsigned integer of the element's width."""
    if dt.native:
        return int(np.array(value, dtype=dt.np).reshape(1).view(f"u{dt.itemsize}")[0])
    if dt.name == "bfloat16":
        u = int(np.array(value, dtype=np.float32).reshape(1).view(np.uint32)[0])
        if (u & 0x7F800000) == 0x7F800000 and (u & 0x7FFFFF):
            return 0x7FC0
        return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) & 0xFFFF
    if value == 0:
        return 0
    raise NoKernelError(f"fill_ of {dt.name} with {value!r}: no encoder for this type; fill raw bits via a uint8 view")


def _fill(t, value):
    if t._numel == 0 or t.device is META:
        return
    if _planned(t):          # planning: the allocation's host shadow
        return _fill(_shadow_host(t), value)
    bits = _bits(value, t.dtype)
    if not t.is_cuda:
        if t.dtype.native:
            t._np[...] = value
        else:
            t._np[...] = np.array(bits, dtype=t.dtype.np)
        return
    if _capture.depth:
        _capture.keep(t)
    isz = t.dtype.itemsize
    if isz == 8:
        lo, hi = bits & 0xFFFFFFFF, bits >> 32
        if lo == hi and t.is_contiguous():
            _native.memset(t._ptr, lo, 4, t._numel * 2)
            return
        if t.is_contiguous():  # an 8-byte pattern: a host-staged copy
            if _capture.depth:
                raise CaptureError(
                    "fill_ with an 8-byte non-repeating pattern requires a synchronous host-staged copy "
                    "which is disallowed during CUDA graph capture; pre-fill before sleek.cuda.graph(...)"
                )
            host = np.full(t._numel, bits, dtype=np.uint64)
            _native.memcpy(t._ptr, host.__array_interface__["data"][0], host.nbytes, True)
            return
        raise NoKernelError("fill_ of a strided 8-byte tensor on the device has no kernel")
    if t.is_contiguous():
        _native.memset(t._ptr, bits, isz, t._numel)
        return
    lay = _layout2d(t)
    if lay is not None:
        _native.memset2d(t._ptr, lay[2], bits, isz, lay[1] // isz, lay[0])
        return
    raise NoKernelError(f"fill_ of layout {tuple(t._strides)} on the device has no kernel")


def _dtypes():
    from . import _dtype
    return _dtype


def _host_convert(arr, src, dst):
    """Host dtype conversion (NumPy), with BF16 rounded to nearest even as on the GPU."""
    if src.native and dst.native:
        return arr.astype(dst.np)
    if dst.name == "bfloat16" and src.native and src.is_floating_point:
        u = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
        r = ((u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)).astype(np.uint16)
        nan = (u & np.uint32(0x7F800000)) == np.uint32(0x7F800000)
        nan &= (u & np.uint32(0x7FFFFF)) != 0
        return np.where(nan, np.uint16(0x7FC0), r).reshape(arr.shape)
    if src.name == "bfloat16" and dst.native:
        return (arr.astype(np.uint32) << np.uint32(16)).view(np.float32).astype(dst.np)
    raise TypeError(f"host conversion {src.name} -> {dst.name} is not provided (NumPy holds raw bits)")


# ---------------------------------------------------------------------------------------------- host values
_FP8_TABLES = {}


def _fp8_table(name):
    tab = _FP8_TABLES.get(name)
    if tab is None:
        b = np.arange(256, dtype=np.uint32)
        if name == "float8_e8m0fnu":
            tab = np.where(b == 255, np.nan, np.ldexp(1.0, b.astype(np.int64) - 127))
        else:
            ebits, mbits, bias = (4, 3, 7) if name == "float8_e4m3fn" else (5, 2, 15)
            sign = np.where(b >> 7, -1.0, 1.0)
            e = (b >> mbits) & ((1 << ebits) - 1)
            m = b & ((1 << mbits) - 1)
            sub = np.ldexp(m / (1 << mbits), 1 - bias)
            norm = np.ldexp(1 + m / (1 << mbits), e.astype(np.int64) - bias)
            tab = sign * np.where(e == 0, sub, norm)
            if name == "float8_e4m3fn":
                tab = np.where((b & 0x7F) == 0x7F, np.nan, tab)
            else:
                tab = np.where(e == 31, np.where(m == 0, sign * np.inf, np.nan), tab)
        _FP8_TABLES[name] = tab
    return tab


def _values(arr, dt):
    """Host values (for tolist/item): raw bit types decoded to float."""
    if dt.native:
        return arr
    if dt.name == "bfloat16":
        return (arr.astype(np.uint32) << 16).view(np.float32)
    if dt.name.startswith("float8"):
        return _fp8_table(dt.name)[arr]
    raise TypeError(f"no host values for {dt.name}")
