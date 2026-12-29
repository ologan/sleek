# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""`sleek.arena`: parameter arenas.

A `Layout` places named regions, in ordered groups, in one element space: each region's extent is its element count
rounded up to `align` elements, regions follow each other in the order given, and each group is one contiguous element
range (`span`). An alias is a second name for a region (tied weights). An `Arena` holds one zero-filled contiguous 1-D
storage per role (a role is a name and a dtype: say FP32 masters, BF16 shadows, gradients), all with the same element
offsets, and a table of named views per role (reshaped slices, never copies; an alias is the very same object as its
region's view).

Two phases, one constructor: `Arena(layout, roles)` on the `meta` device (the default) has shapes, dtypes and offsets but
no memory, for checks and sizing before anything is allocated; `Arena(layout, roles, "cuda")` (or `"cpu"`) allocates, with
the very same offsets. Padding (the tail of a region's extent) starts and stays zero: nothing here writes it.

No optimiser and no initialisation policy: what the roles mean, and what goes in them, is the caller's. Host-only at import.
"""
import math
import types
from dataclasses import dataclass

from .._dtype import dtype as _dtype, parse_device
from .._native import VmmArena
from .._tensor import Tensor, zeros

__all__ = ["Layout", "Region", "Arena", "VmmArena"]

_VECTOR = 16  # bytes: every region of every role starts on a 16-byte boundary (vector access)


@dataclass(frozen=True)
class Region:
    """One named region of a layout: its shape (contiguous, row-major), its element offset (the same in every role of
    an arena), its extent (elements including padding, which is only after the last element) and its group."""
    name: str
    shape: tuple
    offset: int
    extent: int
    group: str

    @property
    def numel(self) -> int:
        return math.prod(self.shape)

    @property
    def padding(self) -> int:
        return self.extent - self.numel


def _positive_int(v):
    return type(v) is int and v > 0


class Layout:
    """`Layout(groups, *, align=64, aliases=None)`: `groups` is a sequence of `(group, [(name, shape), ...])`. Regions are
    placed in the order given, each at a multiple of `align` elements (a positive multiple of 8); `aliases` maps a second
    name to a region's name. Raises `ValueError` on a malformed group, name, shape, alignment or alias.

    `regions` (in physical order), `total` (elements), `align`, `aliases` (alias -> region name), `groups` (group -> its
    regions, in order), `region(name)` (alias-resolved), `span(group)` (its element range [lo, hi), padding included)."""
    __slots__ = ("regions", "total", "align", "aliases", "groups", "_by_name", "_spans")

    def __init__(self, groups, *, align=64, aliases=None):
        if not _positive_int(align) or align % 8:
            raise ValueError(f"align must be a positive multiple of 8, got {align!r}")
        if isinstance(groups, (str, bytes)) or not isinstance(groups, (list, tuple)):
            raise ValueError(f"groups must be a sequence of (group, [(name, shape), ...]), got {type(groups).__name__}")
        regions, by_name, spans, members, offset = [], {}, {}, {}, 0
        for item in groups:
            if not isinstance(item, (list, tuple)) or len(item) != 2:
                raise ValueError(f"a group must be (group, [(name, shape), ...]), got {item!r:.80}")
            group, entries = item
            if not isinstance(group, str) or not group:
                raise ValueError(f"a group name must be a non-empty string, got {group!r}")
            if group in spans:
                raise ValueError(f"group {group!r} appears twice")
            if isinstance(entries, (str, bytes)) or not isinstance(entries, (list, tuple)):
                raise ValueError(f"group {group!r}: regions must be a sequence of (name, shape)")
            lo, mine = offset, []
            for entry in entries:
                if not isinstance(entry, (list, tuple)) or len(entry) != 2:
                    raise ValueError(f"group {group!r}: a region must be (name, shape), got {entry!r:.80}")
                name, shape = entry
                if not isinstance(name, str) or not name:
                    raise ValueError(f"group {group!r}: a region name must be a non-empty string, got {name!r}")
                if name in by_name:
                    raise ValueError(f"region {name!r} appears twice")
                if not isinstance(shape, (list, tuple)) or not all(_positive_int(d) for d in shape):
                    raise ValueError(f"region {name!r}: shape must be a sequence of positive ints, got {shape!r}")
                shape = tuple(shape)
                n = math.prod(shape)
                r = Region(name, shape, offset, -(-n // align) * align, group)
                regions.append(r)
                mine.append(r)
                by_name[name] = r
                offset += r.extent
            spans[group] = (lo, offset)
            members[group] = tuple(mine)
        table = {}
        for alias, owner in dict(aliases or {}).items():
            if not isinstance(alias, str) or not alias or alias in by_name:
                raise ValueError(f"alias {alias!r} must be a new non-empty name, not a region's")
            if owner not in by_name:
                raise ValueError(f"alias {alias!r} names {owner!r}, which is not a region")
            table[alias] = owner
        set_ = object.__setattr__
        set_(self, "regions", tuple(regions))
        set_(self, "total", offset)
        set_(self, "align", align)
        set_(self, "aliases", types.MappingProxyType(table))
        set_(self, "groups", types.MappingProxyType(members))
        set_(self, "_by_name", by_name)
        set_(self, "_spans", spans)

    def __setattr__(self, name, value):
        raise AttributeError("a Layout is immutable")

    def __getstate__(self):
        return (
            self.regions,
            self.total,
            self.align,
            dict(self.aliases),
            {k: tuple(v) for k, v in self.groups.items()},
            dict(self._by_name),
            dict(self._spans),
        )

    def __setstate__(self, state):
        regions, total, align, aliases, groups, by_name, spans = state
        set_ = object.__setattr__
        set_(self, "regions", tuple(regions))
        set_(self, "total", total)
        set_(self, "align", align)
        set_(self, "aliases", types.MappingProxyType(dict(aliases)))
        set_(self, "groups", types.MappingProxyType({k: tuple(v) for k, v in groups.items()}))
        set_(self, "_by_name", dict(by_name))
        set_(self, "_spans", dict(spans))

    def region(self, name) -> Region:
        """The region `name` names, directly or through an alias; `KeyError` for any other name."""
        try:
            return self._by_name[self.aliases.get(name, name)]
        except KeyError:
            raise KeyError(f"unknown region {name!r}") from None

    def span(self, group) -> tuple:
        """The contiguous element range [lo, hi) of `group`'s regions, padding included; `KeyError` for an unknown group."""
        try:
            return self._spans[group]
        except KeyError:
            raise KeyError(f"unknown group {group!r}") from None

    def __repr__(self):
        return (f"Layout({len(self.regions)} regions in {len(self.groups)} groups, total={self.total}, "
                f"align={self.align}, aliases={dict(self.aliases)})")


class Arena:
    """`Arena(layout, roles, device="meta")`: one zero-filled contiguous 1-D storage of `layout.total` elements per role
    (`roles` maps a role's name to its dtype, in allocation order), and per role a table of views by offset.

    On `meta` nothing is allocated (every storage's address is 0, views carry their offsets); on `"cpu"` or `"cuda"` the
    same layout is allocated. Raises `ValueError`, naming the role, when `layout.align` elements of a role's dtype are not
    a multiple of 16 bytes (its regions could not all start on a 16-byte boundary).

    `layout`, `roles` (role -> dtype), `device`, `storage(role)`, `view(role, name)` (alias-resolved), `views(role)`
    (the role's table itself: region and alias names -> views; `validate` checks it), `validate()`."""

    def __init__(self, layout, roles, device="meta", *, locality_domain=None):
        if not isinstance(layout, Layout):
            raise TypeError(f"layout must be a sleek.arena.Layout, got {type(layout).__name__}")
        if not hasattr(roles, "items") or not roles:
            raise ValueError("roles must be a non-empty mapping of role name -> dtype")
        if locality_domain is not None and (not isinstance(locality_domain, int) or isinstance(locality_domain, bool) or not (0 <= locality_domain <= 255)):
            raise ValueError(f"locality_domain must be an int in 0..255 or None, got {locality_domain!r}")
        roles = dict(roles)
        for role, dt in roles.items():
            if not isinstance(role, str) or not role:
                raise ValueError(f"a role name must be a non-empty string, got {role!r}")
            if not isinstance(dt, _dtype):
                raise ValueError(f"role {role!r}: dtype must be a sleek dtype, got {dt!r}")
            if (layout.align * dt.itemsize) % _VECTOR:
                raise ValueError(f"role {role!r}: {layout.align} elements of {dt.name} are {layout.align * dt.itemsize} "
                                 f"bytes, not a multiple of {_VECTOR}: regions could not all start 16-byte aligned "
                                 "(raise the layout's align)")
        self.layout = layout
        self.roles = types.MappingProxyType(roles)
        self.device = parse_device(device)
        self.locality_domain = locality_domain
        self._storage, self._views = {}, {}
        for role, dt in roles.items():
            arena = self._storage[role] = zeros(layout.total, dtype=dt, device=self.device,
                                                locality_domain=locality_domain)
            table = {r.name: arena[r.offset:r.offset + r.numel].view(r.shape) for r in layout.regions}
            for alias, owner in layout.aliases.items():
                table[alias] = table[owner]
            self._views[role] = table

    def _role(self, table, role):
        try:
            return table[role]
        except KeyError:
            raise KeyError(f"unknown role {role!r}") from None

    def storage(self, role) -> Tensor:
        """The role's whole 1-D storage."""
        return self._role(self._storage, role)

    def views(self, role) -> dict:
        """The role's view table itself (region and alias names -> views), not a copy."""
        return self._role(self._views, role)

    def view(self, role, name) -> Tensor:
        """The view of region (or alias) `name` in `role`."""
        table = self.views(role)
        try:
            return table[name]
        except KeyError:
            raise KeyError(f"unknown region {name!r}") from None

    def validate(self) -> None:
        """Every storage is contiguous 1-D of its role's dtype and the layout's length on the arena's device, 16-byte
        aligned; regions are in order, in bounds and aligned; every view is exactly its region of its role's storage
        (address, shape, dtype, device, contiguity), 16-byte aligned; an alias is its region's very view; each table holds
        exactly the regions and aliases. On `meta`, addresses are offsets from 0. Raises `ValueError` naming the role
        (and the region)."""
        lay, n = self.layout, self.layout.total
        for role, dt in self.roles.items():
            t = self._storage.get(role)
            if (not isinstance(t, Tensor) or t.dtype != dt or t.dim() != 1 or not t.is_contiguous()
                    or t.numel() != n):
                raise ValueError(f"{role}: expected contiguous 1-D {dt.name}[{n}]")
            if t.device != self.device:
                raise ValueError(f"{role}: expected the arena's device {self.device}, got {t.device}")
            if t.data_ptr() % _VECTOR:
                raise ValueError(f"{role}: base address {t.data_ptr():#x} is not 16-byte aligned")
        end = 0
        for r in lay.regions:
            if r.offset < end or r.offset + r.extent > n or r.offset % lay.align:
                raise ValueError(f"{r.name}: offset/extent out of order, out of bounds, or misaligned")
            end = r.offset + r.extent
        names = {r.name for r in lay.regions} | set(lay.aliases)
        for role in self.roles:
            base, table = self._storage[role], self._views.get(role)
            if not isinstance(table, dict):
                raise ValueError(f"{role}: views do not match the layout's regions and aliases")
            for r in lay.regions:
                view = table.get(r.name)
                expected = base.data_ptr() + r.offset * base.element_size()
                if (not isinstance(view, Tensor) or view.data_ptr() != expected or not view.is_contiguous()
                        or view.shape != r.shape or view.dtype != base.dtype or view.device != base.device):
                    raise ValueError(f"{role}:{r.name} view is not the intended arena region")
                if view.data_ptr() % _VECTOR:
                    raise ValueError(f"{role}:{r.name} is not 16-byte aligned")
            for alias, owner in lay.aliases.items():
                if table.get(alias) is not table.get(owner):
                    raise ValueError(f"{role}:{alias} must alias {owner}")
            if set(table) != names:
                raise ValueError(f"{role}: views do not match the layout's regions and aliases")

    def __repr__(self):
        roles = ", ".join(f"{r}: {d.name}" for r, d in self.roles.items())
        return f"Arena({self.layout!r}, {{{roles}}}, device={self.device})"
