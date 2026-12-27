# 07 — Training specification, Version 1 (provisional)

Schema: `galfold.training_specification/v1` — **status: provisional**, authorised for planning
only. No training was performed, no optimizer step was taken, no GPU was reserved.

Every value below is either (a) fixed by the data contract, (b) fixed by the audited model code,
or (c) explicitly labelled **PROVISIONAL** because it is a hyper-parameter that only a controlled
run can justify. The labels matter: a reviewer must be able to tell a contract from a guess.

## 1. Data contract

| Item | Value | Source |
| --- | --- | --- |
| Dataset | canonical Cohort-128, `CanonicalDataset(root)` | `cohort_contract` |
| Members | 89 train / 21 val / 18 test, seed 2027, split sha `cb7cd759…ffdbe` | doc 05 |
| Inputs per galaxy | 5 views × 5 bands, 100 × 100 px, MJy/sr → asinh + robust standardisation (train-fitted, `cohort128-preproc/asinh-robust/v1`) | doc 02 |
| Plane operator | delivered plane flipped once by the adapter into the documented frame | `canonical_adapter.undo_delivered_plane` |
| Target | in-domain stellar mass per voxel, 64³, Msun, raw (no log, no clipping, no renormalisation) | doc 01 |
| Target→tensor | `prob = mass / Σmass`; `target_log_mass = ln(Σmass)` | adapter, natural log |
| Model channels | `K = 5`, `C = 10` (5 bands + 5 availability planes) | adapter |
| Metadata required per sample | id, partition, in-domain/genuine/out-of-domain mass and fraction, particle counts, voxel spec, contract versions, provenance hashes (+ the dataset manifest hash, to close gap G1) | doc 05 |
| Batching | one galaxy per item; all five views of that galaxy in one item | shape of the data |
| Validation/test | never normalised with statistics fitted on them; never used to choose the target domain | doc 02, E |

## 2. Model contract

| Item | Value |
| --- | --- |
| Model | `GCBPUModel` from `src/galfold/gcbpu.py` |
| Configuration | `GCBPUConfig(out_vox=64, image_size=100, image_channels=10, width=24, fusion_channels=32, decoder_blocks=2, radial_bins=8, uncertainty=True, lambda_mass=1.0, lambda_proj=0.0)` — the adapter raises if `lambda_proj > 0` unless the caller opts in explicitly |
| Parameters | 155 949 trainable |
| Inputs | `images (B, 5, 10, 100, 100)`, `cameras` (5, from the contract), `available (B, 5)` |
| Outputs | `prob (B,1,64,64,64)` unit-sum, `log_mass (B,)` natural log, `log_sigma (B,11)`, `coverage (B,5)` |
| Geometry | cameras only as sampling coordinates; no view index; basis validated orthonormal, det +1 |
| Fusion | shared 1×1×1 projection then sum over views (permutation invariant) |
| Positivity | softmax over voxels; no ReLU, no clipping |
| Uncertainty | summary-level only (radial profile + 3 shape-scalar sigmas); **not** a voxel-wise error map |
| Determinism | fixed seeds, deterministic data order, CPU or single-GPU with deterministic kernels where available |

**Model identity is pinned.** `MultiviewCVAE3D` is *not* V1 (no camera input), and the legacy
`pilot_dr2.py` path is *not* V1 (different dataset, log10 mass, self-normalised images). A run
that uses either is a different experiment and must be labelled as such.

## 3. Optimisation specification

| Choice | Value | Rationale | Status |
| --- | --- | --- | --- |
| Optimiser | AdamW, β = (0.9, 0.999), weight decay 1e-4 | default for small conv/MLP hybrids; decoupled decay does not distort the KL-free objective | **PROVISIONAL** |
| Learning rate | 3e-4, cosine decay to 3e-5 | standard for ~1e6-parameter conv models at batch 2–4; must be re-justified by a pilot | **PROVISIONAL** |
| Batch size | 2 galaxies (gradient accumulation ×8 → effective 16) | 64³ volumes and 5 × 10 × 100² inputs; 2 fits comfortably in CPU memory (~2.6 GB peak measured) | **PROVISIONAL** |
| Epochs | 200 with early stopping on val in-domain mass NLL (patience 25) | 89 galaxies is small; early stopping is the only reliable regulariser available | **PROVISIONAL** |
| Warm-up | 200 steps linear | avoids a large first-step update on the decoder | **PROVISIONAL** |
| Gradient clipping | global norm 1.0 | standard, and cheap insurance against a single high-mass galaxy | **PROVISIONAL** |
| AMP | disabled for the loss reductions (FP32 softmax/mass), allowed for convolutions | `forward` already forces FP32 for softmax and mass reductions | contract |
| Weight init / seed | seed 2027 (same as the split) recorded in the checkpoint | reproducibility | fixed |
| Device | CPU for the smoke run; one GPU only for the controlled run, if authorised | no GPU is reserved by this document | fixed |

**No hyper-parameter is claimed to be optimal.** The labels are the point: nothing here has been
tuned on validation data, because tuning requires runs, and runs are not authorised.

## 4. Loss specification (inspected first, as required)

The existing objective is `gcbp_objective` in `src/galfold/gcbpu.py`:

```
L = L_shape + λ_M · L_mass (+ λ_proj · L_proj, only when observed mass images and cameras are supplied)
```

| Term | Implementation | Units | Status in V1 |
| --- | --- | --- | --- |
| `L_shape` | mean total-variation / 2 between unit-sum distributions; rejects inputs that are not unit-sum | dimensionless | **on**, weight 1.0 |
| `L_mass` | Gaussian NLL on `log_mass` with `exp(log_sigma)`, sigma floored at 1e-6 | nats per system | **on**, λ_M = 1.0 |
| `L_proj` | normalised squared error between projected *mass* and observed images | dimensionless | **off**, λ_proj = 0.0 |

**Why `L_proj` is off:** the projection operator is not verified against any observation
(doc 04, Q11); the observed maps are attenuated intensity in MJy/sr, not mass; and per-view
coverage is 86–91 %, so the term would be systematically biased wherever the field truncates the
cube (doc 02, G). It also normalises by the observed total, which is the wrong normalisation for
a partially covered field. Enabling it requires: an observation-space surrogate with its own
justification, per-view masks, and a test showing the operator recovers a known projection.
**No projection-consistency loss is introduced by this specification.**

Derived quantities that must not be added without a separate decision: an intensity→mass
regression term, a voxel-wise MSE on raw mass (dominated by the brightest voxels), a KL term (no
latent variable in V1), and any adversarial/perceptual term.

## 5. Evaluation protocol

**Fixed before any run.** All metrics are computed on the 18 test galaxies unless stated, using
in-domain truth only, with the target's own mass as the reference.

### 5.1 Aggregate metrics

| Metric | Definition | Why |
| --- | --- | --- |
| Median absolute log-mass error | `median |ln(Σpred) − ln(Σtrue_in)|` | robust to the mass tail; comparable across 4 orders of magnitude |
| Mass-weighted log error | weighted by in-domain mass | reports the error where the mass is |
| Per-galaxy relative mass error | `Σpred/Σtrue_in − 1` | interpretable, and shows the tail galaxies |
| Shape agreement | Pearson correlation of `prob` vs truth at ≥ 2.5 kpc (both smoothed), and radial-profile L1 | structure without pretending voxel-level recovery |
| Half-mass radius error | in kpc | converged quantity, quantised to ~1 kpc (doc 03) |
| Total-mass NLL with the model's own `log_sigma` | nats | is the stated uncertainty calibrated (PIT / coverage)? |
| Coverage of the 1σ interval | fraction of galaxies with `|ln Σpred − ln Σtrue| ≤ σ_total` | calibration, not accuracy |

### 5.2 Baselines (mandatory, otherwise the model has no referent)

1. **Constant mass** — predict the training-set median in-domain mass for every galaxy. Reported
   in the legacy pilot as `constant-baseline comparison`; must be recomputed under the canonical
   contract.
2. **Band-sum heuristic** — total observed flux per view (u…z) with a single global
   flux→mass coefficient fitted on train. Deliberately crude: it is the null hypothesis that the
   images carry a monotone mass signal that a linear map can extract.
3. **Shuffled-image control** — pair each galaxy's target with another galaxy's images.
   A model that does not degrade under this control is not using the images.
4. **Camera-scrambled control** — correct images, cameras rotated/permuted. A model that does not
   degrade is not using the geometry.
5. **MultiviewCVAE3D without cameras** (optional ablation) — quantifies what the camera
   conditioning is worth. Not V1; an ablation.

### 5.3 Reporting rules

* Report per-galaxy results in a table, not only aggregates; stratify by retention
  (≥ 95 %, 90–95 %, < 90 %) and name the four galaxies that lose more than 15 %.
* Never report training-set metrics as evidence of generalisation.
* Never report a voxel-wise correlation as "3D recovery".
* Report the `log_sigma` calibration separately from accuracy; a well-calibrated wrong model is
  still wrong.
* State the exact split hash, contract versions, checkpoint hash and dataset manifest hash with
  every result table.

## 6. Compute and execution plan (no reservation)

Measured on this sandbox, CPU only, 4 threads, batch of 2, 64³ / 100 px / 10 channels:

| Quantity | Measured |
| --- | --- |
| Forward | 4.25 s |
| Backward | 8.79 s |
| Step (forward + backward) | ≈ 13 s |
| Peak RSS | ≈ 2.6 GB |
| One epoch (89 galaxies, batch 2 → 45 steps) | ≈ 10 min |
| 200 epochs + validation | ≈ 35–40 h CPU |

Plan:

1. **Smoke run** (CPU, authorised scope): 2 galaxies, 20 steps, assert loss decreases and the
   checkpoint round-trips, then stop. This is the smallest run that exercises the loop.
2. **Pilot** (CPU or one GPU, requires authorisation): 89/21, 20 epochs, all baselines.
3. **Controlled run**: only after a pilot report is accepted, and only if the verdict in doc 08
   is upgraded. A GPU is not reserved; if one is used it is one device, single process.

Artifacts per run: checkpoint (`state_dict` + config + split sha + manifest sha + normalisation
version + adapter module hash), the per-galaxy result table, the loss history, and the exact
command line.

## 7. Deviations already known and accepted

* The training loop must be written: no canonical loop exists (doc 04, M1). The loop is specified
  here, not implemented, because implementing it under a "no training" mission invites it to be
  run.
* `MultiviewCVAE3D` cannot be trained by `training.train_model` with canonical tensors either, so
  the library loop is not silently reused.
* Preprocessing version is enforced globally, not per sample (doc 05, G1).

## 8. Conditions attached to this specification

1. `lambda_proj = 0.0` unless the projection operator is verified and masked per view.
2. Model identity pinned to `GCBPUModel`; any run with another model is a different experiment.
3. Split, normalisation and target contract hashes recorded in every checkpoint.
4. Baselines 1–4 computed for every reported result.
5. Per-galaxy results published, not only aggregates.
6. No claim of total stellar mass, unique 3D recovery, absolute orientation, or generalisation
   beyond the 18 test galaxies.
