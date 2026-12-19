# Showcase 7: Blackwell FlexAttention (`BlockMask` + `score_mod` + Deterministic Backward)

Demonstrates Sleek's 4-D `(B, H, T, D)` Blackwell FlexAttention across workstation (`sm_120a`) and datacenter (`sm_100f` B200 / `sm_103f` B300) GPUs with **0 B stack spills**, **static `fence_lint` PASS**, **float64 oracle proof**, and **bit-exact deterministic sparse `dQ` backward**.

## Five Workloads

1. **`dense_4d`** — 4-D batched causal GQA baseline.
2. **`doc_packed_unaligned`** — multi-document packed causal with unaligned `cu_seqlens` (CSR `BlockMask` skipping inter-document blocks + exact `doc_id` boundary masking).
3. **`prefix_lm_softcap`** — prefix-LM `BlockMask` (`mask_mod`) + `softcap=50.0` (bidirectional prefix + causal suffix).
4. **`block_sparse_75pct`** — 75%-sparse strided `BlockMask` showing true O(1) block-skipping speedups in both forward and deterministic backward.
5. **`head_bias_smod`** — custom symbolic `score_mod` consuming a captured per-head `head_bias[H_q]` tensor.

## Commands

```bash
# CPU AOT compile + static preflight (0 B stack, fence_lint) + float64 oracle ($0.00)
python showcases/07-flex-attention-blackwell/run.py --backend cpu --show-stats

# Local RTX 5070 Ti (sm_120a) live execution ($0.00)
python showcases/07-flex-attention-blackwell/run.py --backend local --show-stats

# Single-container batched Modal B200 / B300 forward + deterministic backward
python showcases/07-flex-attention-blackwell/run.py --backend modal:B200 --backward --show-stats
python showcases/07-flex-attention-blackwell/run.py --backend modal:B300 --backward --show-stats
```
