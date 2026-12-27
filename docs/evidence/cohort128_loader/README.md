# Cohort-128 loader contract repair and canonical tensorisation

**Status:** delivered. Verdict **NOT READY** (Gate F `UNVERIFIED` on 3D camera
geometry); the data pipeline itself is repaired and the 128-galaxy tensor dataset was
built and validated in CI. Full narrative: `docs/COHORT128_LOADER_RESULT.md`.

This directory is written by
`scripts/data/build_canonical_tensors.py`, `scripts/data/validate_canonical_tensors.py`
and `scripts/audit/cohort128_readiness.py --loader` running in the
`cohort128_loader` CI job.

## What changed

| defect (forensic audit) | repair |
| --- | --- |
| loader re-split the cohort with `assign_splits(seed=2026)` | `galfold.cohort_contract.load_canonical_split` consumes the committed `split.json` (seed 2027, checksum `cb7cd759…ffdbe`) and fails closed on any mismatch; no regeneration path exists |
| target included wind-phase particles | the target is built from `GFM_StellarFormationTime > 0` only; wind mass is recorded separately |
| camera frames derived from particle angular momentum (oracle) | the five views use the published O1–O5 lines of sight plus the documented Phase-1 in-plane calibration; `geometry_verified` stays `false` and unresolved components stay declared |
| per-image log self-normalisation | train-only per-band `asinh` + robust centring, stored in `normalization.json`, applied unchanged to val/test, invertible to MJy/sr |
| galaxy-adaptive 32³ target box | one fixed 80 kpc cube centred on `SubhaloPos`, 64³ voxels of 1.25 kpc, CIC deposition, reported out-of-domain mass, no renormalisation |
| no delivered tensors | five `(5, 100, 100)` attenuated image tensors per galaxy plus one `(64, 64, 64)` mass cube, versioned and checksummed |

## Files

* `split_integration_audit.json` — the split the loader consumes, verified.
* `particle_target_audit.json` — mask, populations, units, conservation, per galaxy.
* `camera_contract_audit.json` — per-view lines of sight, provenance, unresolved items.
* `input_contract.json`, `target_contract.json` — the two units that must never mix.
* `normalization.json` — fitted preprocessing parameters (train only).
* `member_inventory.json` + `members/<galaxy_id>.json` — every archive member classified.
* `tensor_dataset_manifest.json`, `dataset_manifest.json` — schema versions and identity map.
* `tensor_validation.json`, `cpu_smoke_test.json` — CPU-only end-to-end validation.
* `leakage_audit.json`, `test_results.json`, `readiness_scorecard.json` — gates E/F/G.
* `tensor_build.log`, `tensor_validation.log`, `pytest_loader.log`, `readiness.log` — raw logs.

Tensor binaries are **not** committed; the CI job uploads them as the
`cohort128-canonical-tensors` artifact (14-day retention).

## Result

| Gate | Status | Notes |
| --- | --- | --- |
| A–D | PASS (carried) | not reopened by this mission |
| E — split integration | **PASS** 5/5 | committed split consumed, 89/21/18, checksum `cb7cd759…ffdbe`, reserved galaxies excluded, fail-closed |
| F — target / views / preprocessing | **UNVERIFIED** 6/7 | every loader defect repaired; the 3D camera geometry is not independently verified |
| G — leakage and reproducibility | **PASS** 4/4 | leakage test runs in ordinary CI; 37,632 archive members classified; 128/128 tensors validated |

Delivered dataset: 128 records, 640 view tensors, 150.0 MB total (median 1.15 MB per
galaxy); target `(64,64,64)` `Msun` on one fixed 80 kpc cube with exactly conservative
CIC deposition (max |residual| 7.8 × 10⁻¹⁵); images `(5,100,100)` attenuated
`u,g,r,i,z` in `MJy/sr`; normalization fitted on the 89 training galaxies only.

Tests: 575 cases, 558 passed, 17 skipped, 0 failed; eight mandatory contract tests
verified as executed, no skip covers a mandatory contract.

Runs:

| Run | Ref | Result |
| --- | --- | --- |
| `52101094718` | `c8b2777` (workflow_dispatch, `cohort_count=loader:128`) | success — built and validated the delivered dataset, committed `e16e68f` |
| `52091816517` | `e3dbc70` | success — built contract v1 and exposed the CIC boundary mass leak that v2 repairs |
| `52111256381` | `ae305d5` | success — ordinary CI (3.10 / 3.11 / 3.12 + torch job) on the report commit |

The tensor binaries are not in Git; they are the CI artifact
`cohort128-canonical-tensors` (14-day retention). A re-dispatch restores that artifact
and resumes from it.
