# 04 — Adversarial findings

Schema: `galfold.canonical_training.adversarial_findings/v1`

Each finding states how the failure would happen, whether it was observed or is
structural, what was done, and whether it blocks the prepared smoke run.

| # | Finding | Severity | Observed / structural | Action | Blocking |
| --- | --- | --- | --- | --- | --- |
| 1 | **A verification test executed two AdamW steps.** The first draft of the loop-mechanics test forgot to pass the no-op `step_fn`, so two real `optimizer.step()` calls ran on a throwaway 16³ synthetic model. | high (process) | **observed, then fixed** — caught by the `optimizer_steps == 0` assertion in the same test run | the loop now takes an injected `step_fn`; the test passes `lambda: None` and asserts `optimizer_steps == 0` and an unchanged parameter checksum; `verification.json` reports `optimizer_steps_executed: 0` | no (no canonical weights or data were touched; no checkpoint from that model was kept) |
| 2 | **Dead uncertainty outputs.** The model emitted 11 uncertainty values while the objective supervised one. | high (scientific) | structural, inherited | `uncertainty_outputs="total_mass"` makes the head emit one value; `total_mass_log_sigma` is the only accessor; adapter/objective refusals | no |
| 3 | **Projection loss enabled by default.** `GCBPUConfig.lambda_proj` defaults to 0.5. | high | structural | `v1_model_config()` refuses non-zero; adapter refuses non-zero; `v1_objective` refuses non-zero (three independent guards, each tested) | no |
| 4 | **Mass-convention drift.** `log10` vs natural log is a 10²⁴ error that still trains. | high | structural | adapter emits natural log; provenance records the convention; pipeline never calls `10**` | no |
| 5 | **Test-partition access by habit.** A future edit could add `partition="test"` to an evaluation call. | critical | structural | `ALLOWED_PARTITIONS = ("train", "val")`; `PartitionViolation` raised before any file is opened; four tests cover it | no |
| 6 | **Accumulation arithmetic.** A short final window divided by `grad_accum` instead of its actual length silently down-weights the last micro-batches. | medium | structural | loss divided by the number of micro-batches in the window; window coverage asserted (each micro-batch exactly once) | no |
| 7 | **Scheduler per epoch instead of per update.** Common bug where LR advances once per epoch. | medium | structural | `scheduler.step()` inside the update block; LR recorded per update; `lr_scale` tested as a pure function; the verification run shows 1.5e-4 → 3e-4 across two updates | no |
| 8 | **Checkpoint accepted across contracts.** Resuming a run on a different split or preprocessing would silently mix science. | critical | structural | contract-critical fields compared, mismatch raises; parameter checksum verified after load | no |
| 9 | **Truncated checkpoint after a crash.** | medium | structural | write-temp-then-`os.replace`; failure test asserts no partial file | no |
| 10 | **Loss magnitudes look alarming.** `verification.json` records `mass_nll ≈ 3.3e3` and `gradient_norm ≈ 2.1e5`. | low | **observed** | those numbers come from a randomly initialised model on synthetic images with an arbitrary mass scale; they prove connectivity, not training behaviour. Stated here so nobody quotes them as a result | no (documentation only) |
| 11 | **Parameter count changed** from Mission 4's 155 949 to 155 619. | low | observed | explained exactly: the ten removed uncertainty outputs and their biases (10 × 32 + 10 = 330); recorded in doc 01 §3 and doc 02 §1 | no |
| 12 | **Uncertainty calibration is unproven.** A supervised sigma is not a calibrated sigma. | high (claim) | structural | `coverage_1sigma` is reported so the question can be answered later; no calibration claim is made anywhere | no (blocks the claim, not the run) |
| 13 | **Per-view coverage 86–91 %.** A projection term or an image-space reconstruction would be biased at the field edges. | medium | inherited (Mission 4) | projection term stays off; the fact is repeated in doc 02 and the adapter guard message | no |
| 14 | **Synthetic verification is not data verification.** `verification.json` was produced on a fabricated dataset with the real loader, not on Cohort-128. | medium | by design | labelled `"synthetic": true` inside the artifact; the real tensors are built in CI and were not regenerated or copied | no (the smoke run is what exercises real data) |
| 15 | **`torch.load` uses `weights_only=False`.** | low | structural | documented in doc 03 §6 with the trust requirement | no |
| 16 | **The CLI's `_open_dataset` seam.** Tests replace it to inject a synthetic split. | low | structural | the seam exists only because the split hash is a contracted constant that a fabricated split cannot honestly claim; production path is `CanonicalDataset(path)` | no |
| 17 | **`--preset smoke` still performs real updates** if authorised. | — | by design | the CLI requires `--authorize-optimizer-steps` and exits 2 without it; the prepared command is recorded unexecuted | no |
| 18 | **No baseline numbers exist yet.** | medium (science) | structural | baselines are implemented and tested but not evaluated on real data; result tables from the smoke run must include them | no |

## What was deliberately not done

* No `optimizer.step()` on any real model or real data (see finding 1 for the one
  accidental step on a throwaway synthetic model, and its fix).
* No training epoch, no pilot, no GPU job.
* No test-partition evaluation.
* No change to `gcbpu` outside the uncertainty surface, and no change to the adapter's
  scientific transformations.
* No dataset regeneration, no cohort or split modification.

## Residual risk carried into the authorised run

The pipeline's *mechanics* are verified; its *science* is not. A smoke run can show the
loop trains without NaNs and that a checkpoint resumes. It cannot show that the model
learns anything useful about galaxies, and it must not be reported as if it did.
