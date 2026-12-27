# Training readiness evidence package (Mission 4)

**Verdict: `CONDITIONALLY READY — BLOCKERS REMAIN`** (one blocker: no canonical training loop).
Machine-readable: [`scorecard.json`](scorecard.json). Research-readiness mission: no training, no
optimizer step, no GPU reservation, no dataset regeneration.

| File | Contents |
| --- | --- |
| [`01_target_definition_v1.md`](01_target_definition_v1.md) | Version 1 target formally defined; independent reconciliation of 9.87 % / 27.25 % / 12 / 6 / 2; decision record (6 points); permitted and prohibited claims; mass-loss tail |
| [`02_input_target_contract_audit.md`](02_input_target_contract_audit.md) | Investigations A–H: intensity↔mass, dust/gas/DM, camera once, parity once, preprocessing leakage, five-view compatibility, per-view coverage (86–91 %), and cause attribution for intrinsic-vs-SKIRT differences |
| [`03_voxel_resolution_validation.md`](03_voxel_resolution_validation.md) | Independent 64³ re-check on synthetic galaxies (max conservation residual 3.45 × 10⁻¹⁵), smoothing and half-mass-radius caveats, proof that sub-voxel structure is not claimable |
| [`04_model_implementation_audit.md`](04_model_implementation_audit.md) | Twelve questions answered from source: V1 = `GCBPUModel`, 155 949 parameters, camera-as-sampling-coordinates, natural-log mass, no latent, summary uncertainty, seven findings |
| [`05_cohort_provenance_verification.md`](05_cohort_provenance_verification.md) | Split recomputed (seed 2027, 89/21/18, sha `cb7cd759…ffdbe`), 11/11 + 17/17 checks, no shared image across partitions, metadata exposure and its two gaps |
| [`06_test_and_ci_evidence.md`](06_test_and_ci_evidence.md) | `test_view_geometry.py` defect and fix, 3 regression tests, exact counts per environment (614/18 without torch, 853/4 with), mission-file counts and the 52-vs-53 reconciliation |
| [`07_training_specification_v1.md`](07_training_specification_v1.md) | Data, model, optimisation (all hyper-parameters labelled PROVISIONAL), loss (projection term off), evaluation with five baselines, compute plan |
| [`08_adversarial_review_and_verdict.md`](08_adversarial_review_and_verdict.md) | 18 failure classes with severity/evidence/consequence/action/blocking; the 10 READY conditions; blocker B1; final verdict |
| `scorecard.json` | The same conclusions as data |
| `mass_reconciliation.json` | 128 per-galaxy records: mass before clipping, in-domain, out-of-domain, fraction, particle counts, conservation residual |
| `split_verification.json`, `provenance_verification.json`, `metadata_exposure.json` | Every check, every recomputed hash, every violation list (all empty) |
| `resolution_recheck.json` | Per-case resolution diagnostics and the sub-voxel probe |
| `geometry_coverage.txt` | Per-view voxel coverage, views per voxel, never-covered voxels |
| `logs/` | Raw pytest summaries for both environments, skip inventory, per-file counts |

## Reproduce everything

```bash
python scripts/audit/training_readiness.py          # split, provenance, masses, metadata
python scripts/audit/resolution_recheck.py          # 64^3 re-validation (synthetic galaxies)
python -m pytest tests/test_view_geometry.py tests/test_canonical_adapter.py -q
```

`scripts/audit/training_readiness.py` reads only committed evidence and the contract module; it
regenerates every JSON in this directory except `resolution_recheck.json`, `geometry_coverage.txt`,
the logs and `scorecard.json`.

## What this package does not do

It does not train, tune, decide an architecture, regenerate a tensor, change a grid, change a
camera, or upgrade `geometry_verified` (still `false`). A successful audit is not permission to
train.
