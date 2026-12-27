# 01 — Pipeline architecture and the uncertainty decision

Schema: `galfold.canonical_training/v1`
Code: `src/galfold/canonical_training.py`, `scripts/train/canonical_pilot.py`

## 1. The path, and why each seam is where it is

```
CanonicalDataset(root)                        # contract: manifest, split sha, 64^3 target, MJy/sr
   │  .load(gid, partition) -> TensorSample   # refuses a partition mismatch, missing views, bad shape
   ▼
CanonicalBatcher                              # the only reader of samples
   │  • partition guard (train|val; test raises)
   │  • deterministic order = f(seed, epoch, partition)
   │  • final short batch kept, never dropped
   │  • accumulation windows, each micro-batch used once
   ▼
canonical_adapter.to_gcbpu_inputs             # existing Mission-4 bridge, unchanged
   │  • 5 contract cameras (basis from camera_frame, det +1)
   │  • delivered plane flipped exactly once
   │  • target_prob (unit sum) + natural-log total mass
   │  • metadata: in/out-of-domain mass, counts, contract versions, provenance
   ▼
GCBPUModel(out_vox=64, image_size=100, image_channels=10,
           uncertainty_outputs="total_mass", lambda_proj=0.0)
   ▼
v1_objective = shape_loss(prob, target_prob) + lambda_M * mass_log_normal_nll(
                   log_mass, target_log_mass, total_mass_log_sigma(log_sigma))
   ▼
Trainer: accumulation → clipping → optimizer.step (gated) → scheduler per update
         → validation (no grad) → early stopping → atomic checkpoint → verified resume
```

No scientific transformation is reimplemented: the adapter owns the camera basis, the
plane operator and the mass convention; `cohort_contract` owns the target; `gcbpu` owns
the model and the losses. The new code owns orchestration, batching, checkpointing and
the uncertainty surface.

## 2. Batching semantics (each one is tested)

| Situation | Behaviour | Test |
| --- | --- | --- |
| 89 train galaxies, batch 2 | 45 batches, last one has 1 galaxy | `test_partial_final_batch_is_kept` |
| accumulation 8 over 45 batches | windows of 8, last window of 5; every micro-batch used once | `test_accumulation_windows_cover_every_micro_batch_exactly_once` |
| loss scaling in a short window | divided by the number of micro-batches *actually* in that window, so a 5-batch window is not under-weighted | same |
| order | pure function of `(seed, epoch, partition)`; reproducible across processes | `test_order_is_deterministic_and_epoch_dependent` |
| cameras | one contracted list per batch, shared by all views; never re-derived per sample | `test_batch_carries_images_cameras_targets_and_metadata` |
| metadata | per-sample dict travels with the tensors (ids, partition, mass accounting, retention) | same |
| test partition | raises `PartitionViolation` before any file is opened | `test_batcher_refuses_the_test_partition`, `test_pipeline_never_reads_the_test_partition` |

The retention fraction used for stratified reporting comes from the sample's own
`target_diagnostics.out_of_domain_fraction` (falling back to the adapter's flat key), so a
galaxy's mass accounting is never recomputed from a different code path.

## 3. The uncertainty decision (the defect Mission 4 found, repaired here)

**Before.** `GCBPUModel` emitted `radial_bins + 3 = 11` uncertainty values per system
(a radial profile, `log_sigma_total`, and two axis-ratio sigmas). The objective supervised
exactly one of them. Eight values were therefore dead outputs: trained by nothing,
reported as if they meant something.

**Decision.** Version 1 supervises **one** uncertainty: the log standard deviation of the
**total in-domain stellar mass**, in natural-log space.

**Implementation** (minimal, opt-in, backwards compatible):

* `GCBPUConfig.uncertainty_outputs` ∈ {`"summary"`, `"total_mass"`}, default `"summary"`,
  so every existing caller and test is unchanged.
* `GCBPUConfig.uncertainty_width` reports the head width: 11 for `summary`, **1** for
  `total_mass`.
* `total_mass_log_sigma(log_sigma, radial_bins)` is the single accessor for the total-mass
  sigma in either layout; `gcbp_objective` now uses it, so the summary path cannot
  mis-index either.
* `v1_model_config()` pins `uncertainty_outputs="total_mass"` and `lambda_proj=0.0`, and
  refuses any other value.

**Consequences, stated rather than hidden:**

* The Version 1 model has **155 619** parameters instead of Mission 4's 155 949 — the
  difference is exactly the 10 removed output weights and their biases
  (10 × 32 + 10 = 330).
* `log_sigma` is `(B, 1)`. There is no radial-profile or axis-ratio uncertainty in the V1
  interface, and no code path can read one.
* No new target and no new loss was invented: the same Gaussian NLL on `log_mass` with a
  predicted sigma, floored at `exp(-6)` by `mass_log_normal_nll`.
* **No calibration claim is made.** Whether the sigma is calibrated can only be answered
  by an authorised evaluation on the 18 test galaxies. The pipeline reports
  `coverage_1sigma` so that the question is answerable, not to answer it now.

## 4. Mass convention

`target_log_mass = ln(in-domain mass in Msun)`; inversion is `exp`. The legacy pilot's
`log10`/`10**` pair is incompatible by a factor of ~10²⁴ and is not reachable from this
pipeline: the adapter emits the natural log, and `mass_convention()` is written into every
checkpoint.

## 5. Isolation guarantees

| Guarantee | Mechanism |
| --- | --- |
| Only the 89 training galaxies reach the optimiser | `CanonicalBatcher(partition="train")`; the trainer never constructs a batcher for anything else in `fit` |
| Only the 21 validation galaxies reach early stopping | `Trainer.evaluate("val")`; the test partition raises |
| The 18 test galaxies are untouched | `ALLOWED_PARTITIONS = ("train", "val")`; `PartitionViolation` before any load |
| Preprocessing is train-fitted and frozen | `CanonicalDataset` loads `normalization.json` through `load_normalization`, which fails closed on a wrong split hash or a non-train fit |
| The target domain cannot drift | `v1_model_config()` pins `out_vox=64`, `image_size=100`, `image_channels=10`; the adapter pins the target shape |

## 6. What the pipeline is not

It is not a new framework: it is one module plus one CLI on top of the audited pieces. It
does not touch `training.train_model` (which trains a different model on a different
dataset), it does not modify `pilot_dr2.py`, and it does not add a projection loss. The
prepared smoke experiment is the first authorised action it would take.
