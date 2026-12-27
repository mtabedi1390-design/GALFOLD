# 05 — Verification results (no optimiser update)

Schema: `galfold.canonical_training.verification/v1`
Artifact: `verification.json`, produced by
`python scripts/audit/pipeline_verification.py --out docs/evidence/canonical_training_pipeline`

## 1. What was executed

| Step | Result |
| --- | --- |
| Contract-shaped dataset written and opened through the **real** `CanonicalDataset` | ok — manifest, normalisation, npz layout and loader validation are the production path; the split object is injected because the split hash is a contracted constant |
| Batch built through the adapter, **real V1 model** forward | ok — images `(1, 5, 10, 100, 100)`, target `(1, 1, 64, 64, 64)`, `log_sigma` `(1, 1)` |
| Backward | ok — 48 parameter tensors received gradients, **none missing**; gradient norm 2.10 × 10⁵ |
| Loop mechanics with injected no-op step | 2 updates, 4 micro-batches, 2 scheduler steps, **0 optimizer steps**, weights byte-identical |
| Checkpoint written, reloaded into a fresh model | round trip ok, 656 922 bytes, no warnings, counters restored |
| Refusals | test partition, unauthorised training, contract-mismatched checkpoint — all three raised |
| CLI dry-run on the on-disk dataset | exit 0, `weights_unchanged: true`, checksums equal |
| CLI without `--authorize-optimizer-steps` | exit 2, no checkpoint, no summary |

## 2. Parameter-integrity evidence

The same model instance is checksummed at four points in one process:

| Point | Checksum (prefix) |
| --- | --- |
| after construction | `ee8b0dea315e` |
| after forward + backward | `ee8b0dea315e` |
| after the two update windows (no-op step) | `ee8b0dea315e` |
| final | `ee8b0dea315e` |

The full checksum is `ee8b0dea315e8be6e03a7d4d33fc861f2e99bee0f9c3d6d7e937b08466d35ef3`.
It is **reproducible**: two independent runs, each seeding `torch`/NumPy/`random` with
2027 before the model is constructed, produced the same 64-hex-digit value.

`integrity.all_equal: true`, `optimizer_state_entries_after_verification: 0` — the
optimiser never accumulated state, which is the structural proof that no step ran.

## 3. Loop mechanics detail

| Quantity | Value |
| --- | --- |
| planned updates (1 window/epoch × 3 epochs) | 3 |
| updates executed (capped) | 2 |
| micro-batches | 4 |
| optimizer steps | **0** |
| scheduler steps | 2 |
| LR at update 1 → 2 | 1.5 × 10⁻⁴ → 3.0 × 10⁻⁴ (warm-up) |
| early-stopping state | best 23.41, bad_epochs 1 |

The LR sequence is the warm-up ramp starting from the 2-update warm-up window; it proves
"one LR change per optimizer update", not a tuned schedule.

## 4. Test suites

| Environment | Result |
| --- | --- |
| no torch (numpy 1.26.4, pandas, astropy, h5py, pyyaml) | **614 passed, 19 skipped** |
| torch 2.16.0 (CPU) | **894 passed, 4 skipped, 2 warnings** |

New file: `tests/test_canonical_training.py` — **41 tests** (13.3 s). Both warnings are
pre-existing and unrelated (`test_gcbpu` scalar conversion, `test_r1_experiment`).

Counts are per environment and are never added across CI jobs.

## 5. What these results do not show

* They do not show that the model learns: no optimiser step was executed, so the losses
  recorded in `verification.json` are random-initialisation values on synthetic images.
* They do not show that the pipeline runs on Cohort-128: the tensors are built in CI and
  were neither regenerated nor copied here.
* They do not show calibration, accuracy, or generalisation.

## 6. The authorised next action

```
python scripts/train/canonical_pilot.py \
    --dataset /path/to/cohort128_tensors \
    --out /tmp/canonical_smoke \
    --preset smoke \
    --authorize-optimizer-steps
```

Acceptance for that run: 20 updates complete, loss finite throughout, a checkpoint is
written and reloads with a matching parameter checksum, and `train_summary.json` records
the counters. Nothing in it is a scientific result.
