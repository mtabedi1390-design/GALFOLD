# GALFOLD — Project State

This document records the last known repository and research state. It is not live telemetry; verify the current commit, CI run, manifests, and TNG environment before relying on it.

Last updated: 12 December 2026  
Repository: `mtabedi1390-design/GALFOLD`

## Research objective

Determine which aspects of a galaxy's three-dimensional stellar structure can be inferred from incomplete two-dimensional observations. Keep geometric characterization, observational forward modeling, inverse inference, and physical interpretation distinct.

## Reference simulation object

The initial reference is TNG50-1, snapshot 99, subhalo 503987. The following values come from a previous audit and have not been re-established by a fresh production run in this update.

| Quantity | Previously audited value |
|---|---:|
| Genuine stellar particles | 1,073,719 PartType4 |
| Physical stellar mass | approximately 6.131254 × 10^10 Msun |
| Physical half-mass radius | approximately 3.225901924 kpc |
| Hubble parameter | 0.6774 |
| Box size | 35,000 ckpc/h |

Previously recorded center: [34467.65625, 21022.86914, 3303.83765] ckpc/h. Catalog and particle-sum masses differed by approximately 4.22 × 10^-8 in relative terms.

Canonical particle and CIC HDF5 products are external to Git. Verify their paths, hashes, manifests, units, and source identifiers in TNG Lab before reuse.

## Implemented software

- `scripts/analysis/compare_ellipsoidal_estimators.py`: A/B/C ellipsoidal estimator comparison and Variant A reproduction gate.
- `src/galfold/schema.py`: particle schema and provenance validation.
- `src/galfold/adapters/hdf5.py`: read-only adapter for the canonical GALFOLD catalog schema, not arbitrary raw TNG snapshots.
- `src/galfold/splits.py`: deterministic galaxy-level splits and overlap checks.
- `src/galfold/projection.py`: seeded intrinsic stellar-mass projection with crop/deposition accounting.
- `scripts/experiments/run_synthetic_projection_pilot.py`: synthetic Plummer pilot and manifest.
- `tests/`: estimator, schema, HDF5, split, and projection tests.

## Validation

The integrated `main` revision `659698e70b33cbe4d5ec674cd79ea49925496dea` passed GitHub Actions workflow run [48977269245](https://github.com/mtabedi1390-design/GALFOLD/actions/runs/48977269245). Each of Python 3.10, 3.11, and 3.12 passed 53 tests, package compilation, and wheel build.

This verifies the software suite on that commit. It does not verify the canonical TNG production gate, a trained model, realistic synthetic observations, or telescope data.

## Outstanding research work

1. Recheck the canonical HDF5 manifests and input identity in the authorized TNG environment.
2. Run the Variant A reproduction gate, then review before running B/C.
3. Establish and document a simple inverse-model baseline.
4. Add observational effects only with explicit assumptions and validation.
5. Evaluate on held-out galaxies and report uncertainty and failure cases.

## Runtime notes

A previous TNG Lab setup was reported at `/home/tnguser/sims.TNG/TNG50-1`, with project outputs under `/home/tnguser/galfold` and code under `/home/tnguser/galfold-code`. Verify current access, paths, quota, and environment. These notes do not imply that this session has remote execution access.

## Updating this record

When state changes, record the UTC date, commit SHA, evidence path or command, old and new values, and whether each value is measured, derived, or inferred. Preserve historical values rather than silently replacing them.
