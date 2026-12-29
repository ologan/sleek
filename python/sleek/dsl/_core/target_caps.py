# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Empirically probed Blackwell / Vera Rubin / Thor PTX instruction capability table.

Blackwell targets (``sm_100a``, ``sm_103a``, ``sm_100f``, ``sm_103f``, ``sm_120a``, ``sm_121a``)
and compile-only next-generation targets (Vera Rubin ``sm_107a``/``sm_107f`` and Thor
``sm_110a``/``sm_110f``) are empirically probed against ``ptxas 13.5.79`` (PTX ISA 9.5) and
``nvidia-cutlass-dsl 4.9.1``. Pure-Python stdlib data (zero subprocess or cutlass imports).
Rows record ``"assembles"`` (NOT ``"works"`` on live hardware).
"""
from __future__ import annotations

CUTLASS_DSL_VERSION = "4.9.1"
PTXAS_VERSION = "13.5.79"
EMITTED_PTX_VERSION = "9.5"
PROBED_TARGETS = (
    "sm_100a",
    "sm_103a",
    "sm_100f",
    "sm_103f",
    "sm_107a",
    "sm_107f",
    "sm_110a",
    "sm_110f",
)

# form_key -> {'description': str, 'product_assembles': {target: bool}}
# Every sm_107a / sm_107f / sm_110a / sm_110f boolean below was empirically verified
# with `ptxas --gpu-name=<target>` (CUDA 13.5, V13.5.79, PTX .version 9.5).
CAPABILITY_TABLE: dict[str, dict] = {
    "tcgen05_mma_bf16_1cta": {
        "description": "tcgen05.mma.cta_group::1.kind::f16 (BF16/F16 dense 1CTA)",
        "product_assembles": {
            "sm_100a": True, "sm_103a": True, "sm_100f": True, "sm_103f": True,
            "sm_107a": True, "sm_107f": True, "sm_110a": True, "sm_110f": True,
        },
    },
    "tcgen05_mma_bf16_2cta": {
        "description": "tcgen05.mma.cta_group::2.kind::f16 (BF16/F16 dense 2CTA)",
        "product_assembles": {
            "sm_100a": True, "sm_103a": True, "sm_100f": True, "sm_103f": True,
            "sm_107a": True, "sm_107f": True, "sm_110a": True, "sm_110f": True,
        },
    },
    "tcgen05_mma_f8f6f4_1cta": {
        "description": "tcgen05.mma.cta_group::1.kind::f8f6f4 (FP8/FP6/FP4 1CTA)",
        "product_assembles": {
            "sm_100a": True, "sm_103a": True, "sm_100f": True, "sm_103f": True,
            "sm_107a": True, "sm_107f": True, "sm_110a": True, "sm_110f": True,
        },
    },
    "tcgen05_mma_mxf8f6f4_1cta": {
        "description": "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale.scale_vec::1X (MXFP8/MXFP4 1CTA)",
        "product_assembles": {
            "sm_100a": True, "sm_103a": True, "sm_100f": False, "sm_103f": False,
            "sm_107a": True, "sm_107f": False, "sm_110a": True, "sm_110f": False,
        },
    },
    "tcgen05_mma_mxf4nvf4_1cta": {
        "description": "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.scale_vec::4X (NVFP4 K=64 1CTA)",
        "product_assembles": {
            "sm_100a": True, "sm_103a": True, "sm_100f": False, "sm_103f": False,
            "sm_107a": True, "sm_107f": False, "sm_110a": True, "sm_110f": False,
        },
    },
    "tcgen05_mma_mxf8f6f4_block32_1cta": {
        "description": "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale.block32 (MXFP8/MXFP4 portable block32 1CTA)",
        "product_assembles": {
            "sm_100a": True, "sm_103a": True, "sm_100f": True, "sm_103f": True,
            "sm_107a": True, "sm_107f": True, "sm_110a": True, "sm_110f": True,
        },
    },
    "tcgen05_mma_mxf8f6f4_block32_2cta": {
        "description": "tcgen05.mma.cta_group::2.kind::mxf8f6f4.block_scale.block32 (MXFP8/MXFP4 portable block32 2CTA)",
        "product_assembles": {
            "sm_100a": True, "sm_103a": True, "sm_100f": True, "sm_103f": True,
            "sm_107a": True, "sm_107f": True, "sm_110a": True, "sm_110f": True,
        },
    },
    "tcgen05_mma_mxf4nvf4_block16_1cta": {
        "description": "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16 (NVFP4 portable block16 1CTA; K=96 via idescE bit 31 on SM103)",
        "product_assembles": {
            "sm_100a": True, "sm_103a": True, "sm_100f": True, "sm_103f": True,
            "sm_107a": True, "sm_107f": True, "sm_110a": True, "sm_110f": True,
        },
    },
    "tcgen05_mma_mxf4nvf4_block16_2cta": {
        "description": "tcgen05.mma.cta_group::2.kind::mxf4nvf4.block_scale.block16 (NVFP4 portable block16 2CTA)",
        "product_assembles": {
            "sm_100a": True, "sm_103a": True, "sm_100f": True, "sm_103f": True,
            "sm_107a": True, "sm_107f": True, "sm_110a": True, "sm_110f": True,
        },
    },
    "tcgen05_mma_sm103_mxf4nvf4_k96_1cta": {
        "description": "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16 with idescE bit 31 (SM103/SM107 Ultra FP4 K=96 1CTA)",
        "product_assembles": {
            "sm_100a": False, "sm_103a": True, "sm_100f": False, "sm_103f": True,
            "sm_107a": True, "sm_107f": True, "sm_110a": False, "sm_110f": False,
        },
    },
    "tcgen05_mma_sm103_mxf4nvf4_k96_2cta": {
        "description": "tcgen05.mma.cta_group::2.kind::mxf4nvf4.block_scale.block16 with idescE bit 31 (SM103/SM107 Ultra FP4 K=96 2CTA)",
        "product_assembles": {
            "sm_100a": False, "sm_103a": True, "sm_100f": False, "sm_103f": True,
            "sm_107a": True, "sm_107f": True, "sm_110a": False, "sm_110f": False,
        },
    },
    "tcgen05_mma_mxf4nvf4_block32_1cta": {
        "description": "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block32 (MXFP4 portable block32 1CTA)",
        "product_assembles": {
            "sm_100a": True, "sm_103a": True, "sm_100f": True, "sm_103f": True,
            "sm_107a": True, "sm_107f": True, "sm_110a": True, "sm_110f": True,
        },
    },
    "tcgen05_mma_mxf4nvf4_block32_2cta": {
        "description": "tcgen05.mma.cta_group::2.kind::mxf4nvf4.block_scale.block32 (MXFP4 portable block32 2CTA)",
        "product_assembles": {
            "sm_100a": True, "sm_103a": True, "sm_100f": True, "sm_103f": True,
            "sm_107a": True, "sm_107f": True, "sm_110a": True, "sm_110f": True,
        },
    },
    "tcgen05_mma_i8_1cta": {
        "description": "tcgen05.mma.cta_group::1.kind::i8 (INT8 MMA — arch-specific sm_100a and sm_110a only)",
        "product_assembles": {
            "sm_100a": True, "sm_103a": False, "sm_100f": False, "sm_103f": False,
            "sm_107a": False, "sm_107f": False, "sm_110a": True, "sm_110f": False,
        },
    },
    "tcgen05_mma_i8_2cta": {
        "description": "tcgen05.mma.cta_group::2.kind::i8 (INT8 MMA 2CTA — arch-specific sm_100a and sm_110a only)",
        "product_assembles": {
            "sm_100a": True, "sm_103a": False, "sm_100f": False, "sm_103f": False,
            "sm_107a": False, "sm_107f": False, "sm_110a": True, "sm_110f": False,
        },
    },
    "tcgen05_ld_plain": {
        "description": "tcgen05.ld.sync.aligned.32x32b.x1.b32 (plain TMEM load)",
        "product_assembles": {
            "sm_100a": True, "sm_103a": True, "sm_100f": True, "sm_103f": True,
            "sm_107a": True, "sm_107f": True, "sm_110a": True, "sm_110f": True,
        },
    },
    "tcgen05_ld_red_max": {
        "description": "tcgen05.ld.red.sync.aligned.32x32b.x2.max.f32 (SM103 / SM107 / SM110 reducing TMEM load)",
        "product_assembles": {
            "sm_100a": False, "sm_103a": True, "sm_100f": False, "sm_103f": True,
            "sm_107a": True, "sm_107f": True, "sm_110a": True, "sm_110f": True,
        },
    },
    "tcgen05_st_plain": {
        "description": "tcgen05.st.sync.aligned.32x32b.x1.b32 (TMEM store)",
        "product_assembles": {
            "sm_100a": True, "sm_103a": True, "sm_100f": True, "sm_103f": True,
            "sm_107a": True, "sm_107f": True, "sm_110a": True, "sm_110f": True,
        },
    },
    "tcgen05_cp_1cta": {
        "description": "tcgen05.cp.cta_group::1.128x256b (SMEM->TMEM async copy 1CTA 128x256b)",
        "product_assembles": {
            "sm_100a": True, "sm_103a": True, "sm_100f": True, "sm_103f": True,
            "sm_107a": True, "sm_107f": True, "sm_110a": True, "sm_110f": True,
        },
    },
    "tcgen05_cp_128x256b_2cta": {
        "description": "tcgen05.cp.cta_group::2.128x256b (SMEM->TMEM async copy 2CTA 128x256b)",
        "product_assembles": {
            "sm_100a": True, "sm_103a": True, "sm_100f": True, "sm_103f": True,
            "sm_107a": True, "sm_107f": True, "sm_110a": True, "sm_110f": True,
        },
    },
    "tcgen05_cp_32x128b_warpx4_1cta": {
        "description": "tcgen05.cp.cta_group::1.32x128b.warpx4 (SMEM->TMEM scale-factor async copy 1CTA)",
        "product_assembles": {
            "sm_100a": True, "sm_103a": True, "sm_100f": True, "sm_103f": True,
            "sm_107a": True, "sm_107f": True, "sm_110a": True, "sm_110f": True,
        },
    },
    "tcgen05_cp_32x128b_warpx4_2cta": {
        "description": "tcgen05.cp.cta_group::2.32x128b.warpx4 (SMEM->TMEM scale-factor async copy 2CTA)",
        "product_assembles": {
            "sm_100a": True, "sm_103a": True, "sm_100f": True, "sm_103f": True,
            "sm_107a": True, "sm_107f": True, "sm_110a": True, "sm_110f": True,
        },
    },
    "tma_load_2d": {
        "description": "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes (TMA 2D load)",
        "product_assembles": {
            "sm_100a": True, "sm_103a": True, "sm_100f": True, "sm_103f": True,
            "sm_107a": True, "sm_107f": True, "sm_110a": True, "sm_110f": True,
        },
    },
    "tma_store_2d": {
        "description": "cp.async.bulk.tensor.2d.global.shared::cta.bulk_group (TMA 2D store)",
        "product_assembles": {
            "sm_100a": True, "sm_103a": True, "sm_100f": True, "sm_103f": True,
            "sm_107a": True, "sm_107f": True, "sm_110a": True, "sm_110f": True,
        },
    },
    "tma_reduce_add_2d": {
        "description": "cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group (TMA 2D global atomic add)",
        "product_assembles": {
            "sm_120a": True, "sm_121a": True,
            "sm_100a": True, "sm_103a": True, "sm_100f": True, "sm_103f": True,
            "sm_107a": True, "sm_107f": True, "sm_110a": True, "sm_110f": True,
        },
    },
    "tcgen05_wait_ld": {
        "description": "tcgen05.wait::ld.sync.aligned (TMEM load completion wait)",
        "product_assembles": {
            "sm_100a": True, "sm_103a": True, "sm_100f": True, "sm_103f": True,
            "sm_107a": True, "sm_107f": True, "sm_110a": True, "sm_110f": True,
        },
    },
    "tcgen05_wait_st": {
        "description": "tcgen05.wait::st.sync.aligned (TMEM store completion wait)",
        "product_assembles": {
            "sm_100a": True, "sm_103a": True, "sm_100f": True, "sm_103f": True,
            "sm_107a": True, "sm_107f": True, "sm_110a": True, "sm_110f": True,
        },
    },
    "clc_try_cancel": {
        "description": "clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes.b128 (CLC)",
        "product_assembles": {
            "sm_100a": True, "sm_103a": True, "sm_100f": True, "sm_103f": True,
            "sm_107a": True, "sm_107f": True, "sm_110a": True, "sm_110f": True,
        },
    },
    "pdl_wait": {
        "description": "griddepcontrol.wait (Blackwell PDL entry wait)",
        "product_assembles": {
            "sm_120a": True, "sm_121a": True,
            "sm_100a": True, "sm_103a": True, "sm_100f": True, "sm_103f": True,
            "sm_107a": True, "sm_107f": True, "sm_110a": True, "sm_110f": True,
        },
    },
    "pdl_launch": {
        "description": "griddepcontrol.launch_dependents (Blackwell PDL dependent launch)",
        "product_assembles": {
            "sm_120a": True, "sm_121a": True,
            "sm_100a": True, "sm_103a": True, "sm_100f": True, "sm_103f": True,
            "sm_107a": True, "sm_107f": True, "sm_110a": True, "sm_110f": True,
        },
    },
    "cvt_rs_bf16x2": {
        "description": "cvt.rs.bf16x2.f32 (hardware BF16 stochastic rounding; arch-specific sm_100a/sm_103a/sm_107a only)",
        "product_assembles": {
            "sm_120a": False, "sm_121a": False,
            "sm_100a": True, "sm_103a": True, "sm_100f": False, "sm_103f": False,
            "sm_107a": True, "sm_107f": False, "sm_110a": False, "sm_110f": False,
        },
    },
    "elect_sync": {
        "description": "elect.sync (single-lane election)",
        "product_assembles": {
            "sm_100a": True, "sm_103a": True, "sm_100f": True, "sm_103f": True,
            "sm_107a": True, "sm_107f": True, "sm_110a": True, "sm_110f": True,
        },
    },
    "redux_sync_f32_max": {
        "description": "redux.sync.max.f32 (datacenter float32 warp redux; sm_100*/sm_103*/sm_107* only, absent on sm_110*/sm_120*)",
        "product_assembles": {
            "sm_120a": False, "sm_121a": False,
            "sm_100a": True, "sm_103a": True, "sm_100f": True, "sm_103f": True,
            "sm_107a": True, "sm_107f": True, "sm_110a": False, "sm_110f": False,
        },
    },
    "setmaxnreg_inc": {
        "description": "setmaxnreg.inc.sync.aligned.u32 (dynamic warpgroup register reallocation)",
        "product_assembles": {
            "sm_100a": True, "sm_103a": True, "sm_100f": True, "sm_103f": True,
            "sm_107a": True, "sm_107f": True, "sm_110a": True, "sm_110f": True,
        },
    },
    "ptx95_trig_2pi": {
        "description": "sin.approx.2pi.ftz.f32 / cos.approx.2pi.ftz.f32 (PTX 9.5 cycle-based fast trig)",
        "product_assembles": {
            "sm_120a": True, "sm_121a": True,
            "sm_100a": True, "sm_103a": True, "sm_100f": True, "sm_103f": True,
            "sm_107a": True, "sm_107f": True, "sm_110a": True, "sm_110f": True,
        },
    },
    "ptx95_locality_sregs": {
        "description": "%locality_domain_id / %locality_domain_supplemental_sm (PTX 9.5 locality special registers)",
        "product_assembles": {
            "sm_120a": True, "sm_121a": True,
            "sm_100a": True, "sm_103a": True, "sm_100f": True, "sm_103f": True,
            "sm_107a": True, "sm_107f": True, "sm_110a": True, "sm_110f": True,
        },
    },
    "atom_b16": {
        "description": "atom.cas.<sem>.<scope>.b16 (PTX 9.5 2-byte atomic with explicit order/scope)",
        "product_assembles": {
            "sm_120a": True, "sm_121a": True,
            "sm_100a": True, "sm_103a": True, "sm_100f": True, "sm_103f": True,
            "sm_107a": True, "sm_107f": True, "sm_110a": True, "sm_110f": True,
        },
    },
    "atom_b128": {
        "description": "atom.{cas,exch}.<sem>.<scope>.b128 (PTX 9.5 16-byte atomic with explicit order/scope)",
        "product_assembles": {
            "sm_120a": True, "sm_121a": True,
            "sm_100a": True, "sm_103a": True, "sm_100f": True, "sm_103f": True,
            "sm_107a": True, "sm_107f": True, "sm_110a": True, "sm_110f": True,
        },
    },
    "cp_wait_sync_restrict": {
        "description": "cp.async.bulk.wait_group.sync_restrict::proxy::async (PTX 9.5 restricted async wait)",
        "product_assembles": {
            "sm_120a": True, "sm_121a": True,
            "sm_100a": True, "sm_103a": True, "sm_100f": True, "sm_103f": True,
            "sm_107a": True, "sm_107f": True, "sm_110a": True, "sm_110f": True,
        },
    },
    "trace_mark": {
        "description": "trace.mark <imm> (PTX 9.5 hardware trace marker; empirically sm_107a/sm_107f only under ptxas 13.5.79)",
        "product_assembles": {
            "sm_120a": False, "sm_121a": False,
            "sm_100a": False, "sm_103a": False, "sm_100f": False, "sm_103f": False,
            "sm_107a": True, "sm_107f": True, "sm_110a": False, "sm_110f": False,
        },
    },
}


def form_assembles(target: str, form: str) -> bool:
    """Return True iff the probed assembler/product compiler assembles ``form`` for ``target``."""
    row = CAPABILITY_TABLE.get(form)
    if row is None:
        return False
    return bool(row["product_assembles"].get(target, False))


def features_for_target(target: str) -> frozenset[str]:
    """Return the set of probed capability form keys that assemble for ``target``."""
    return frozenset(k for k, v in CAPABILITY_TABLE.items() if v["product_assembles"].get(target, False))
