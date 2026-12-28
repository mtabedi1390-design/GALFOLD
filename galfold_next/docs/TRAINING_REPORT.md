# GALFOLD-NEXT Training Report

All numbers are generated from the run artifacts (`runs/*/run_summary.json`, `runs/*/history.jsonl`).

| Variant | Parameters | Epochs | Wall time (s) | s/epoch | Best val TV (prior-only) |
|---|---|---|---|---|---|
| baseline | 394,650 | 12 | 113 | 9.4 | 0.3963 |
| S | 2,511,443 | 12 | 216 | 18.0 | 0.4007 |
| M | 6,342,835 | 12 | 342 | 28.5 | 0.3997 |
| L | 13,528,387 | 40 | 3353 | 0.0 | 0.3200 |
| L_bkl005 | 13,528,387 | 40 | 3327 | 0.0 | 0.3190 |
| XL | 24,819,443 | 12 | 2277 | 189.8 | 0.3902 |

## Flagship (GNL-L) configuration

- AdamW, lr 3e-4, weight decay 1e-4, batch 8, cosine schedule
- 40 epochs, ~84 s/epoch on 2 CPU cores (3,353 s total)
- w_spatial=1, w_mass=1 (Huber on ln mass, delta 0.5), beta_kl=0.01 with 25% linear warmup, w_proj=0.5
- view dropout p=0.1; grad clip 5.0; early-stop patience 8
- seeds fixed (0); checkpoints: best_val.pt + resumable last.pt; history.jsonl per-evaluation records

## Loss-weight pilot (v-M, 5 epochs each)

| Config | best val TV | val mass | val proj MSE |
|---|---|---|---|
| w_proj=0.0, beta_kl=0.01 | 0.3969 | 0.1283 | 0.1872 |
| w_proj=0.5, beta_kl=0.01 | 0.3991 | 0.1272 | 0.1831 |
| w_proj=2.0, beta_kl=0.01 | 0.4017 | 0.1264 | 0.1834 |
| w_proj=0.5, beta_kl=0.003 | 0.3986 | 0.1257 | 0.1833 |

Selected: **w_proj=0.5, beta_kl=0.01** (projection term improves multi-view consistency ~2% at negligible TV cost).

## KL-calibration ablation

A 5x stronger variational term (beta_kl=0.05) was trained under the identical flagship configuration to probe the overconfidence finding (see EVALUATION_REPORT.md).
