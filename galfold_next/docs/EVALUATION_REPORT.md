# GALFOLD-NEXT Evaluation Report

Prior-only (deployable) metrics on the 96 unseen test galaxies, 8 latent draws. Generated from `eval/*/evaluation.json`.

| Model | TV | MAE | RMSE | mass err | mass dex | proj MSE | cov68 | cov95 | mass cov95 |
|---|---|---|---|---|---|---|---|---|---|
| baseline (394,650 params) | 0.4025 | 0.00002 | 0.00026 | 0.151 | 0.062 | 0.2215 | 0.0144 | 0.0235 | 0.594 |
| S (2,511,443 params) | 0.4049 | 0.00002 | 0.00025 | 0.075 | 0.034 | 0.1476 | 0.0032 | 0.0054 | 0.719 |
| M (6,342,835 params) | 0.4037 | 0.00002 | 0.00025 | 0.060 | 0.027 | 0.1429 | 0.0045 | 0.0075 | 0.708 |
| L (13,528,387 params) | 0.3300 | 0.00002 | 0.00023 | 0.050 | 0.021 | 0.1162 | 0.0097 | 0.0156 | 0.688 |
| L_bkl005 (13,528,387 params) | 0.3292 | 0.00002 | 0.00023 | 0.046 | 0.020 | 0.1149 | 0.0120 | 0.0195 | 0.573 |
| XL (24,819,443 params) | 0.3952 | 0.00002 | 0.00025 | 0.069 | 0.029 | 0.1411 | 0.0086 | 0.0140 | 0.812 |

## Flagship references

- mean-predictor TV: 0.4038 (mass err 0.406)
- posterior-assisted TV (diagnostic only, uses target summary): 0.3255
- mass conservation error: 1.07e-07 (by construction; verified)

## Binned generalization (flagship)

| Subset | n | TV | mass err |
|---|---|---|---|
| low_mass | 55 | 0.3298 | 0.040 |
| mid_mass | 37 | 0.3259 | 0.062 |
| high_mass | 4 | 0.3685 | 0.077 |
| compact | 48 | 0.3058 | 0.044 |
| extended | 48 | 0.3541 | 0.057 |

## Uncertainty calibration (honest finding)

Empirical voxel coverage 68/95 = 0.0097/0.0156 vs nominal 0.68/0.95: the latent-sampling uncertainty is severely overconfident. No calibration claim is made; the 5x-KL ablation result is reported in the main technical report.

## Robustness (flagship, test split, prior-only)

| Condition | TV | mass err | proj MSE |
|---|---|---|---|
| full_views | 0.3300 | 0.050 | 0.1162 |
| view3_missing | 0.3593 | 0.065 | 0.1340 |
| views23_missing | 0.4096 | 0.080 | 0.1773 |
| noise_5pct | 0.3299 | 0.051 | 0.1162 |
| noise_10pct | 0.3304 | 0.055 | 0.1168 |
| noise_30pct | 0.3316 | 0.082 | 0.1264 |
| psf_1px | 0.3334 | 0.134 | 0.1291 |
| missing1_plus_noise10 | 0.3594 | 0.069 | 0.1359 |

| 30% noise mass bin | n | TV |
|---|---|---|
| low | 55 | 0.3305 |
| mid | 37 | 0.3293 |
| high | 4 | 0.3703 |

## Scope

All results are simulation-derived (TNG50-1/DR2 cohort). No claim is made about real telescope observations. Inputs are particle-derived intrinsic mass projections (no dust, no PSF at training time).
