# 02 — Training and evaluation configuration

Schema: `galfold.canonical_training.run_config/v1`
Code: `scripts/train/canonical_pilot.py`, `TrainConfig` in `galfold.canonical_training`

## 1. Model configuration (pinned, not inherited)

| Field | Value | Why |
| --- | --- | --- |
| `out_vox` | 64 | canonical target grid; the 32 default is a research configuration |
| `image_size` | 100 | stored planes; no silent resize |
| `image_channels` | 10 | 5 bands + 5 availability planes |
| `width`, `fusion_channels`, `decoder_blocks` | 24, 32, 2 | Mission-4 audit of the actual code |
| `radial_bins` | 8 | unused by the V1 uncertainty head; kept so the summary layout stays expressible |
| `uncertainty` / `uncertainty_outputs` | `True` / `"total_mass"` | one supervised uncertainty (doc 01 §3) |
| `lambda_mass` | 1.0 | unchanged |
| `lambda_proj` | **0.0** | projection operator unverified; per-view coverage 86–91 % |
| parameters | **155 619** | 155 949 − 330 (the ten removed head outputs and biases) |

`v1_model_config()` raises on any other value of `out_vox`, `image_size`,
`image_channels`, `uncertainty_outputs` or `lambda_proj`, so a run cannot quietly adopt a
default. The adapter separately refuses `lambda_proj > 0` (Mission 4 guard, still
fail-closed).

## 2. Optimisation configuration (provisional, labelled)

| Field | Value | Status |
| --- | --- | --- |
| optimiser | AdamW, β = (0.9, 0.999), weight decay 1e-4 | PROVISIONAL (Mission 4 doc 07) |
| lr | 3e-4 → 3e-5, linear warm-up 200 updates then cosine | PROVISIONAL |
| batch | 2 galaxies × 8 accumulation steps (effective 16) | PROVISIONAL |
| epochs | 200 with early stopping (patience 25, min_delta 1e-3) on val median abs log-mass error | PROVISIONAL |
| clipping | global norm 1.0, applied once per window | PROVISIONAL |
| device / dtype | CPU, float32 | fixed by this sandbox |
| seed | 2027 | matches the split seed |

Scheduling is a pure function of the update index (`lr_scale`), applied after each
optimizer update; the LR used for an update is recorded in the history before the step.
A short accumulation window divides its loss by the number of micro-batches actually in
the window.

## 3. The prepared smoke experiment (not executed)

```
python scripts/train/canonical_pilot.py \
    --dataset /path/to/cohort128_tensors \
    --out /tmp/canonical_smoke \
    --preset smoke \
    --authorize-optimizer-steps
```

`--preset smoke` resolves to: 2 training galaxies, batch 1, accumulation 2, 1 epoch,
`max_updates=20`, eval every 10 updates. Expected artifacts: `run_config.json`,
`provenance.json`, `checkpoint.pt`, `train_summary.json`.

Without `--authorize-optimizer-steps` the CLI prints the resolved configuration and exits
**2** without touching the model; `--dry-run` performs one forward/backward and exits 0.

Recorded in `verification.json` as `prepared_command` with
`optimizer_steps_executed: 0`.

## 4. Evaluation protocol

`evaluate_partition(model, dataset, config, partition="val")` runs under `torch.no_grad()`,
restores the model's training mode, and returns per-galaxy rows plus aggregates:

| Field | Meaning |
| --- | --- |
| `log_mass_true`, `log_mass_pred` | natural log of in-domain mass (Msun) |
| `sigma_total` | the model's own total-mass log-sigma (V1 has exactly one) |
| `within_1sigma` | `|pred − true| ≤ sigma_total` |
| `retention` | in-domain mass fraction from the sample's diagnostics |
| `shape_tv` | total-variation/2 between predicted and true unit-sum distributions |
| aggregates | median and mass-weighted absolute log error, max error, median relative error, `mean_sigma_total`, `coverage_1sigma`, `median_shape_tv` |
| `retention_strata` | ≥ 95 %, 90–95 %, < 90 % (the high-loss tail must be visible) |

**Not run:** no test-partition evaluation and no per-galaxy result on real data, because
that requires an authorised run. The partition guard makes the omission structural, not a
matter of discipline.

## 5. Baselines (interfaces prepared, fitted only in tests)

| Baseline | Definition | State |
| --- | --- | --- |
| `ConstantMassBaseline` | training-set median in-domain mass for every galaxy | implemented, fitted in tests |
| `BandSumBaseline` | OLS in log space on per-band mean normalised flux summed over views | implemented, fitted in tests |
| `shuffled_target_control` | permutes targets within a batch | implemented, tested |
| `permuted_camera_control` | rotates the camera list against the view order | implemented, tested |

The baselines share the batcher, so they see exactly the galaxies the model may see. Their
numbers on the real cohort are for the authorised run.

## 6. Compute

Measured on this sandbox, CPU, batch 2 at the V1 configuration: ~4.3 s forward, ~8.8 s
backward (Mission 4). At batch 1 × accumulation 2 the smoke preset is 20 updates on two
galaxies: tens of minutes at most on CPU. No GPU is requested, reserved or used.
