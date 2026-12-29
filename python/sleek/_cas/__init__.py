# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Unified Layer-2 two-level content-addressed store (``sleek._cas``).

Pure stdlib implementation:
  - Level 1: ``logical_key -> (ptx_norm_sha, l2_key, metadata)``
  - Level 2: ``level2_key(ptx_norm_sha, ptxas_flags, max_regs, fmad, target, ptxas_ver, ...) -> blobs``
  - Blobs: immutable SHA-256 files under ``blobs/<sha[:2]>/<sha>``
  - Tiers: local directory, Modal Volume (mounted or CLI fallback), HTTP/S3 via stdlib ``urllib``
"""
from __future__ import annotations

from ._store import (
    CAS_L1_SCHEMA,
    CAS_L2_SCHEMA,
    CAS_MANIFEST_SCHEMA,
    CasStore,
    cas_enabled,
    default_cas_root,
    extract_ptxas_flags_profile,
    legacy_cache_summary,
    level2_key,
    load_build_times,
    normalize_ptx_for_cas,
    ptx_norm_sha256,
    record_build_time,
)
from ._tiers import (
    HttpS3Tier,
    LocalDirTier,
    ModalVolumeTier,
    RemoteTier,
    pull_from_tier,
    push_to_tier,
    tier_from_uri,
)

__all__ = [
    "CAS_L1_SCHEMA",
    "CAS_L2_SCHEMA",
    "CAS_MANIFEST_SCHEMA",
    "CasStore",
    "HttpS3Tier",
    "LocalDirTier",
    "ModalVolumeTier",
    "RemoteTier",
    "cas_enabled",
    "default_cas_root",
    "extract_ptxas_flags_profile",
    "legacy_cache_summary",
    "level2_key",
    "load_build_times",
    "normalize_ptx_for_cas",
    "ptx_norm_sha256",
    "pull_from_tier",
    "push_to_tier",
    "record_build_time",
    "tier_from_uri",
]
