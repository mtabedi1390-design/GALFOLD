# Training-preparation proposal

**Status: proposal only.** Nothing in this document has been executed. No optimizer was
instantiated, no parameter was updated, no architecture was changed. This is the document a
later mission would have to accept, amend or reject before any training authorization.

It is written against the measured results in this directory: `domain_audit.json`,
`resolution_study.json`, `view_validation.json`, `camera_contract_decision.json`,
`spatial_target_contract.json`, `readiness_scorecard.json`.

## 1. What is being proposed

Prepare — not run — a training configuration for the existing GCBP-U image-to-volume model on
the frozen Cohort-128 dataset, using:

| element | value | changed by this mission |
| --- | --- | --- |
| input | 5 views x 5 SDSS bands, 100 x 100 at 0.8 kpc, attenuated, asinh + robust standardised | no |
| target | stellar mass per voxel, `Msun`, 64^3 over 80 kpc, centred on `SubhaloPos` | no |
| view contract | `cohort128-views/effective-operator-v2`, one 2D reflection applied once | metadata only |
| split | 89 / 21 / 18, seed 2027, membership sha256 `cb7cd759…ffdbe` | no |
| dataset | the existing canonical tensor dataset | no rebuild |

## 2. Decisions the owner must make before preparation starts

**D1 — target definition (blocking).** Adopt *in-domain stellar mass inside the 80 kpc cube* as
the official target, or authorize a domain study. The measured difference between the in-domain
mass and the total stellar mass is 9.87% of the cohort's stellar mass (mass-weighted) and up to
27.2% for individual galaxies. Recommendation: adopt the in-domain definition, forbid
total-mass claims, keep the per-sample loss in metadata. Do **not** enlarge the domain: the
images only cover 80 x 80 kpc, so a larger cube would create target mass that no input can see.

**D2 — central-density claims (advisory).** The 64^3 target smooths the central voxel by 19%
relative to a 128^3 deposition. Recommendation: evaluate reconstruction metrics on fields
smoothed to 2 kpc, where the grids agree to better than 1.5%, and state the smoothing in every
result.

## 3. Preparation work items (no training)

1. **Metadata, not data.** Add per-sample `out_of_domain_fraction`, `in_domain_mass_msun`,
   `genuine_mass_msun` and the domain flags (`gt_5pct`, `gt_10pct`, `gt_20pct`) to the dataset
   index. The arrays do not change.
2. **Metric definition.** Define the reconstruction metrics on the 2 kpc-smoothed field and in
   mass-weighted form; add a separate in-domain mass-accounting metric
   (`sum(prediction) / sum(target)`), which is exact by construction on the target side.
3. **View-contract plumbing.** Consume `cohort_contract.view_contract()` v2 and assert at load
   time that the image plane transform is applied exactly once; reject any loader that applies
   the mirror again.
4. **Stratified evaluation protocol.** Report metrics separately for the four loss bands and for
   the three partitions, with the reserved camera-audit galaxies untouched.
5. **Determinism record.** Fix seeds, record the dataset checksums and the view-contract
   version in every run record.
6. **No architecture change.** Parameter count, layer inventory and loss terms stay as they are;
   projection-based losses stay disabled.

## 4. Acceptance criteria for authorizing a *training run*

All of the following must hold, each independently checkable:

- **A1** scorecard dimensions A, B, D, E, F, G, H, I are PASS, and C is either UNVERIFIED with
  the explicit statement that no sky-orientation claim is made, or PASS with new evidence.
- **A2** D1 is resolved in writing.
- **A3** the dataset index carries the per-sample domain metadata of work item 1, and a check
  confirms it matches `domain_audit.json` for all 128 galaxies.
- **A4** the loader applies the effective image-plane operator exactly once, and a test fails if
  it is applied twice.
- **A5** metrics are defined on the 2 kpc-smoothed field and the in-domain mass ratio is reported
  alongside every reconstruction metric.
- **A6** the split is unchanged (89/21/18, seed 2027, membership sha256) and the reserved
  galaxies are absent.
- **A7** the full test suite passes with no skipped geometry, domain or resolution tests.

## 5. Stop conditions

Stop and return to evidence if any of these occur:

- **S1** any change to the target domain, voxel size, view basis or image-plane operator appears
  as a side effect of preparation.
- **S2** a metric improves because the target was renormalised per galaxy, because high-loss
  galaxies were dropped, or because the loss band definition changed after seeing results.
- **S3** the loader or the training code applies the mirror twice, or applies it to the target.
- **S4** any result is described as observational validation, independent telescope validation,
  or unique 3D recovery.
- **S5** a claim of absolute sky orientation appears while `geometry_verified` is false.
- **S6** the split, membership or reserved galaxies change.
- **S7** the production dataset is regenerated at a different resolution without a prior written
  justification that survives §2 of `resolution_study.json`.

## 6. What would change this proposal

- New evidence on the absolute handedness of the delivered plane (would move C and remove the
  caveat in A1).
- A decision to make central density the primary target (would reopen F and require the
  deposition-kernel study named in `resolution_study.json`, not an immediate 96^3 rebuild).
- A decision that the scientific target is total stellar mass (would require a domain study and
  a new target contract, and would invalidate D1's recommendation).
