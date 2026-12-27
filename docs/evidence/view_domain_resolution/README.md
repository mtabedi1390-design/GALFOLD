# View-contract closure, spatial-domain validation and resolution convergence

Mission 3 evidence package. This directory answers three questions about the Cohort-128 3D
target *before* any training authorization:

1. **What camera produced the five image views, and is the geometry we store the geometry that
   was published?**
2. **What part of each galaxy does the 80 kpc cube actually contain, and how does that volume
   relate to the 80 x 80 kpc image aperture?**
3. **Does 64 voxels per axis represent the stellar-mass distribution well enough to be the
   training target, or does the resolution have to change?**

Nothing here trains a model, instantiates an optimizer, or modifies the production dataset.

## Verdict

**CONDITIONALLY READY — SCOPE DECISION REQUIRED.** Eight of nine scorecard dimensions PASS;
independent physical camera verification is UNVERIFIED and `geometry_verified` stays `false`.
The condition is a definition decision (in-domain mass vs total stellar mass), not a technical
defect. Full report: `docs/VIEW_DOMAIN_RESOLUTION_RESULT.md`; proposal:
`training_preparation_proposal.md`.

## Reading order

| file | what it establishes |
| --- | --- |
| `view_source_provenance.json` | where each geometric quantity comes from: published, derived here, empirical, or unresolved |
| `camera_basis_audit.json` | the five bases reconstructed independently: orthonormality, handedness, determinant, inverse, signed LOS, pixel axes, cross-view relations, the 2D operator, and the label non-identifiability |
| `view_validation.json` | held-out check of the intrinsic projection against the delivered DR2 images for every view of every galaxy in the validation sample |
| `camera_contract_decision.json` | the two independent verdicts: `simulation_view_contract_verified` and `geometry_verified` |
| `domain_audit.json` | all-128 retention distribution, extreme galaxies, per-face loss, and the cube-versus-aperture correspondence per view |
| `resolution_study.json` | the pre-registered resolution sample and the 64/96/128 (+256 reference) comparison |
| `spatial_target_contract.json` | what the stored tensor is, in which frame, with which units, and how it maps to the five inputs |
| `schema_impact.json` | whether any contract version or dataset rebuild follows from the findings |
| `readiness_scorecard.json` | nine separate dimensions, each PASS / FAIL / UNVERIFIED |
| `training_preparation_proposal.md` | the proposal that a later mission may accept or reject; no training code |

Supporting material: `sample_selection.json` (fixed before any diagnostic), `run_log.json`
(per-galaxy acquisition log), `domain_resolution_raw_summary.json` (aggregates),
`input_target_consistency.json` (galaxy -> target -> five views -> basis -> mirror for all 128),
`vdr_*.log` (run logs), and the per-galaxy diagnostics, which are attached to the workflow run
as the `view-domain-resolution-per-galaxy` artifact rather than committed.

Scripts: `scripts/audit/view_geometry.py`, `spatial_domain.py`, `resolution_study.py`,
`input_target_consistency.py`, `view_domain_resolution_audit.py`.
Tests: `tests/test_view_geometry.py`, `tests/test_spatial_domain.py`,
`tests/test_resolution_study.py` (always-on CI, no skips).

## Reproducing

```
python scripts/audit/view_geometry.py --out docs/evidence/view_domain_resolution
python scripts/audit/input_target_consistency.py --out docs/evidence/view_domain_resolution
python scripts/audit/view_domain_resolution_audit.py --stage select --out docs/evidence/view_domain_resolution
python scripts/audit/view_domain_resolution_audit.py --stage raw --out docs/evidence/view_domain_resolution \
       --work /tmp/vdr_work
```

The raw stage needs `TNG_API_KEY` and network access to the TNG cutout and DR2 archive
endpoints, so it runs in CI (workflow dispatch with `cohort_count=vdr`), never on a laptop.

## Method notes that matter

- **The mirror is not a camera.** The delivered FITS plane is the documented projection
  composed with the 2D operator `[[-1, 0], [0, 1]]`, applied exactly once at ingestion. Its
  determinant is -1: it is a reflection, not a 3D rotation. It is never folded into a basis.
- **The labels are not parameters.** `2 axis x 2 parity x 72 rolls = 288` labels describe 144
  distinct 2D operations; no individual label is identifiable from an image. The old
  `roll_deg`/`parity_flip` fields are retained as `legacy_phase1_labels` with a status that
  says they are superseded.
- **No tuning.** The validation sample, the resolution sample and the reference subset were
  written to `sample_selection.json` before any diagnostic was computed, and no camera angle,
  sign, roll or matrix is fitted on any galaxy.
- **No renormalisation.** The stored tensor is the in-domain stellar mass in `Msun` per voxel.
  Mass outside the cube is reported, never redistributed, and the excluded fraction is never
  used to rescale the target.
- **Downsampling sums.** Comparing a coarse grid with a downsampled fine grid uses block sums
  of mass, never averages of density.
- **The 256-voxel reference is not ground truth.** It is a reference for convergence and is
  used only on a pre-declared subset.

## What this package does *not* claim

It does not claim unique 3D recovery from the five views, does not claim telescope or
observational validation, and does not establish the absolute handedness of the delivered image
plane against the physical sky. `geometry_verified` stays `false` for that reason.
