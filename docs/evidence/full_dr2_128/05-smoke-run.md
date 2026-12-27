# 05 — The authorised 128³ smoke run (real data, twenty optimiser updates)

Authorisation: the owner's Mission 7 instruction for a two-galaxy, twenty-update smoke run. The
script refuses to step an optimiser without `--authorize-optimizer-steps`, and `Trainer.fit()`
refuses to run without `TrainConfig(authorize_run=True)`.

Command (from CI run `52179388112`, job `full_dr2_128_loader`):

```
python scripts/audit/full_dr2_smoke.py --dataset /tmp/full_dr2_128_tensors \
  --out docs/evidence/full_dr2_128 --checkpoints /tmp/full_dr2_128_checkpoints \
  --max-updates 20 --train-galaxies 2 --batch-size 1 --grad-accum 2 --val-galaxies 1 \
  --memory-limit-mb 16000 --authorize-optimizer-steps
```

## Acceptance table

| Criterion | Result |
| --- | --- |
| exactly the intended Train samples | 2 Train galaxies, `galaxies_seen [1, 2]`; Train partition 845 members, nothing else read |
| no Test read | `test_partition_read: false`; the batcher refuses the `test` partition by construction |
| finite losses and gradients | `finite_losses: true` for every micro-batch; `finite_history: true` for all 20 records |
| the updates really happen | `optimizer_steps 20` of 20 requested, `micro_batches 40`, `scheduler_steps 20`, weight checksums change |
| checkpoint written | `/tmp/full_dr2_128_checkpoints/checkpoint.pt`, 1 942 439 bytes, sha256 `7536ee906ad7272f2b369115967655a358f95365771632f47dfda3a9592937c6` |
| checkpoint reloaded with matching parameters | `reloaded_checksum_matches: true` against the trained model |
| correct resume provenance | `provenance_matches: true`; pins dataset `full_dr2`, `target_contract full-dr2-target/fov80-n128/v1`, `model_out_vox 128`, split sha256 `bf9db1ad…253c8`, normalisation `cohort128-preproc/asinh-robust/v1` |
| a 64³ checkpoint cannot load into the 128³ model | `refused_by_contract: true` — `model_config, target_contract` |
| hardware, precision, steps, elapsed, memory recorded | CPU-only, float32, 20 steps, 1 272.19 s, peak RSS 8 284 MB |
| validation genuinely exercised | yes — 1 validation galaxy (229933), evaluated at updates 10 and 20 |

`passed: true` in `smoke_report.json`.

## Training configuration and history

```
batch_size 1 · grad_accum 2 · effective batch 2 galaxies · steps_per_epoch 1 · epochs 20
lr 3e-4 with 5-update warmup, cosine to 3e-5 · clip_grad_norm 1.0 · weight_decay 1e-4
eval_every 10 · checkpoint_every 10 · seed 2029 · device cpu · dtype float32
limit_train_galaxies 2 · limit_val_galaxies 1
```

| update | train loss | lr | val median abs log-mass error |
| --- | --- | --- | --- |
| 1 | 366.83 | 6.0e-5 | — |
| 3 | 152.42 | 1.8e-4 | — |
| 5 | 30.43 | 3.0e-4 | — |
| 10 | 5.34 | 2.55e-4 | 25.35 |
| 15 | 4.45 | 1.23e-4 | — |
| 20 | 4.45 | 3.30e-5 | 24.59 |

The loss falls monotonically from 366.83 to 4.45 — the plumbing works, the optimiser steps in the
right direction, and nothing diverges. The validation error of ≈24.6 dex with
`median_relative_mass_error ≈ 1.0` says plainly that after twenty updates the model still
predicts ≈ zero mass: **this is a smoke test, not a scientific result.** Baselines fitted on the
same two galaxies (constant mass, log mass 26.33; band-sum, six coefficients) are recorded in the
same file for completeness, and are equally meaningless at this sample size — they are there so
that the full run has a like-for-like reference, not to be interpreted now.

## Memory guard

The measurement pass stops measuring a batch size once peak RSS passes half the configured limit,
and the smoke run refuses to start if the measured peak exceeds the limit, with
`blocked: "memory"`. Both events occurred during development and are visible in the logs of
earlier dispatches — on the 3 GB sandbox the run was killed by the OOM killer (exit 137) before
any optimiser step. On the 16 GB runner the run fits with ≈8.3 GB peak at micro-batch 1,
accumulation 2.

## Micro-batch and accumulation changes

None were needed on the runner at this configuration: batch 1 × accumulation 2 fits in 8.3 GB.
A batch-size-2 measurement was deliberately skipped by the guard rather than attempted, so
there is no claim that batch 2 fits.
