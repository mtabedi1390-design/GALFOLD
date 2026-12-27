# 06 — Real-data verification (no optimizer update)

This document reports what was executed against **real DR2 products**, not against
synthetic fixtures. The synthetic suite remains as a regression net; it is not the evidence
here.

## 1. What was verified and how

`scripts/data/acquire_full_dr2.py verify` runs inside the dispatch job after acquisition,
with the torch extra installed and the real tensor artifact on disk:

1. Load the **real** `.npz` tensors through the contract-bound reader
   (`CC.CanonicalDataset(root, split=<present subset>, contract=<Full-DR2 contract>)`).
2. Build one train-partition batch with the real batcher (`CanonicalBatcher`).
3. Run the Version 1 model forward, compute `v1_objective`, run backward.
4. Record parameter checksums before and after, gradient norm, and per-galaxy mass
   conservation from the stored cube and metadata.

**No optimizer is constructed**, so `optimizer.step()` cannot occur; the job separately
asserts `optimizer_steps == 0` and refuses the run otherwise.

## 2. Result (run 52157891737, commit `6923caa` + evidence `59660e1`)

| Check | Result |
|---|---|
| `all_acquired_galaxies_in_contract` | true (30 real galaxies) |
| `batch_view_axis` | true — `images` is `(2, 5, 10, 100, 100)`: 5 views × (5 bands + 5 availability planes) |
| `batch_channel_axis_is_bands_plus_availability` | true |
| `batch_image_size` | true — 100 × 100 |
| `batch_target_voxels` | true — `(2, 1, 64, 64, 64)` |
| `forward_produced_finite_loss` | true — shape 0.8302, mass 685.60, total **686.43** |
| `backward_produced_all_gradients` | true — gradient norm **24 794.44** |
| `weights_unchanged` | true — checksum `f0f8c1d63ccc0c600006b4633059015f502093aa3741ac69aa2a1b4d1dcf53bb` before **and** after |
| `lambda_proj_zero` | true |
| `normalization_fit_on_train_only` | true (`fit_partitions = ["train"]`) |
| `normalization_owned_by_this_split` | true (`source_split_sha256 = bf9db1ad…`) |
| `target_mass_conserved` | true — residuals 1.49 × 10⁻⁹ and 6.71 × 10⁻¹⁰ (float32 storage) |
| `test_partition_untouched` | true — the batch is train-only |
| **passed** | **13 / 13** |

Model identity: `GCBPUModel` with **155 619** parameters, `out_vox = 64`,
`lambda_proj = 0`, mass-only uncertainty — i.e. the V1 model, unmodified.

The checksum above is the value this run produced; `GCBPUModel` initialises from the global
torch RNG, so the *value* differs between runs while the *equality before/after* is the
invariant that matters (mission 5 pinned its own seed for a reproducible number).

## 3. Defects this verification found (all fixed, all with tests)

The real data was not a formality: three defects were found only because the verification
ran against real products.

| # | Defect | Consequence | Fix |
|---|---|---|---|
| 1 | `fit_normalization` stamped the Cohort-128 split hash | the Full-DR2 reader correctly refused its own preprocessing artifact | signature carries `source_split_sha256` / `fit_partitions`; the orchestrator passes the Full-DR2 hash |
| 2 | the verification multiplied the cube's voxel sum by the voxel *volume* | a 95.3 % "mass deficit" on galaxies whose conservation residual is 10⁻¹⁵ | voxel values are already M☉ per voxel: total mass is the sum |
| 3 | the dispatch job installed no torch | the verify stage could not run at all | torch extra installed in that job, with a test asserting it |

Defect 2 is the kind of error that a synthetic fixture with a self-consistent fake unit
would never expose; it was caught by comparing against `in_domain_mass_msun` from the real
deposition.

## 4. What was deliberately not done

* No `optimizer.step()`, no optimizer object, no epoch, no learning-rate schedule, no GPU.
* No test-partition model evaluation and no model selection.
* No architecture, loss or target change.
* No claim that 30 verified galaxies validate the cohort: they validate the *pipeline* on
  real products. The cohort-level claims are in doc 03 (completeness) and doc 04 (domain).

## 5. Reproduce

```
python scripts/data/acquire_full_dr2.py verify \
  --evidence docs/evidence/full_tng50_dr2 --data /tmp/full_dr2_tensors
```

Requires the tensor artifact from a dispatch (it is not committed). Log:
`logs/verify.log`; machine-readable result: `verification.json`.
