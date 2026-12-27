# Mission 3 result — 3D view-contract closure, spatial-domain validation and resolution convergence

Evidence: `docs/evidence/view_domain_resolution/`. Source: `3892b5e` (job `view_domain_resolution`,
run `52126782618`, 20/20 galaxies acquired successfully). No training, no optimizer, no
architecture change, no production dataset regenerated, no `main` push.

## A. Verdict

**CONDITIONALLY READY — SCOPE DECISION REQUIRED.**

Eight of nine scorecard dimensions are PASS. Dimension C (independent physical camera
verification) is UNVERIFIED and stays that way: `geometry_verified` is `false`. The condition is
a scientific definition decision, not a technical defect: the stored target is the *in-domain*
stellar mass inside the 80 kpc cube, which differs from the galaxy's total stellar mass by
9.87% of the cohort's mass (mass-weighted) and by up to 27.2% for individual galaxies.

## B. What was done

- Reconstructed the five camera bases independently of the producer (`scripts/audit/view_geometry.py`),
  from the published observer angles only, and compared them with the shipped contract.
- Replaced the misleading v1 view metadata with `cohort128-views/effective-operator-v2`
  (additive, metadata only): `camera_forward`, basis rows `(pixel_x, pixel_y, forward)`,
  determinant, the effective 2D operator, and the old labels declared superseded.
- Wrote an independent domain auditor (`spatial_domain.py`) and a resolution auditor
  (`resolution_study.py`), plus a full input→target consistency auditor for all 128 galaxies.
- Fixed the sample (20 galaxies, `sample_selection.json`) *before* any diagnostic, then
  re-acquired 20 cutouts and 12 DR2 atlases and measured domain, aperture correspondence,
  resolution convergence and held-out view parity on them.
- 52 new always-on contract tests; CI job reachable through the existing `cohort_count=vdr`
  sentinel, no new workflow inputs.

## C. View contract (math + simulation side)

| quantity | result |
| --- | --- |
| bases orthonormal | deviation ≤ 1.2 × 10⁻¹⁶ |
| determinant | +1.000000 for all five |
| right-handed | `(pixel_x × pixel_y) · forward = +1` |
| inverse | round trip exact to 4 × 10⁻¹⁶ kpc |
| signed LOS | `forward = −observer`, `n·(−d) = 1` exactly |
| published relations | O1/O2/O3 pairwise 120.000°, O4/O5 180.000°, O1⊥O4, O2⊥O5 |
| O5 vs O4 | `B_O5 · B_O4ᵀ = diag(−1, +1, −1)` |
| image-plane operator | `[[-1,0],[0,1]]`, det **−1**, applied exactly once |
| labels | 288 labels → 144 operations; no label is identifiable |

The 2D reflection is kept strictly separate from the 3D basis: it is never folded into a
rotation, and applying it twice is provably the identity, so the pipeline applies it once.

Two states are reported separately and not merged:

- `simulation_view_contract_verified = true` — the contract is fully specified, independently
  reproduced, and its parity reproduces held-out delivered images (59 of 60 pairs).
- `geometry_verified = false` — absolute handedness against the sky, near/far sign, roll against
  north and WCS axis order remain unresolved. Orthonormality, correct transcription of the
  angles, the X-mirror reproducing DR2 maps, and same-simulation correlation are each explicitly
  *not* sufficient, so none of them was used to raise this flag.

Held-out validation (12 galaxies × 5 views, no tuning): median `corr_xmirror` 0.930 (range
0.445–0.9995), median `corr_direct` 0.789, mirror preferred in 98.3% of pairs; on the stored
100 × 100 plane the median is 0.934. The absolute magnitude is limited by physics — a dust-free
particle map against a dust-attenuated r-band image (central fraction 0.59 vs 0.29) — while the
same-pipeline cross-check already reaches `corr_xmirror ≥ 0.9999` with a mass ratio of 1.0000.
No observational validation is claimed.

## D. Spatial domain

All-128 retention (committed loader audit): median 0.32%, mean 1.76%, p75 1.15%, p95 7.89%,
max 27.25%; 34 galaxies lose >1%, 12 >5%, 6 >10%, 2 >20%.

Independent re-measurement on 20 freshly acquired cutouts reproduces every committed value to
1.8 × 10⁻¹⁵ — the retention is a property of the data, not of one code path.

Cause: **genuine physical extension.** Every sample galaxy has a 3D half-mass radius between 1.0
and 18.5 kpc, while the lost mass sits at 200–1340 kpc (distant halo and satellites). Per-face
losses are comparable on all six faces, as expected for a centred halo tail, and deposition
conserves mass to 7.8 × 10⁻¹⁵.

Candidates: A (80 kpc cube) retained; B (inscribed 40 kpc sphere) loses strictly more (median
3.1%) and has no observational motivation; C (truncated prism) rejected — it would invent a
line-of-sight depth that neither the observation nor the simulation defines.

Cube ↔ aperture correspondence (80 × 80 kpc, all depths): median 0.6–0.7% of aperture mass comes
from outside the cube, median 1.7–1.9% of cube mass projects outside the aperture, 86–91% of the
cube volume lies inside the aperture slab. The two supports correspond.

Treatment: keep the cube, treat the boundary as the validity mask, report per-sample loss, never
renormalise, never choose a per-galaxy domain, and never exclude the high-loss galaxies (that
would improve the statistic by deleting the most massive systems).

## E. Resolution

Pre-registered sample: 20 galaxies (mass 7.8 × 10⁹–8.2 × 10¹¹ M☉, retention 0–27%, all three
partitions), 64³/96³/128³ direct plus a 256³ reference on 4 galaxies.

- mass conserved at every grid (max residual 6.1 × 10⁻¹⁵);
- 2 kpc-smoothed difference from 128³: 0.85% median at 64³ (p95 15.1% unsmoothed, 1.43% vs 256³);
  from 128³ at 96³: 0.19%;
- 3D half-mass radius: identical to the finer grids for the median galaxy, worst case 1.7 kpc
  (one voxel) — the radius is quantised, not biased;
- axis ratio `b/a`: 0.929 at 64³, 0.929 at 96³, 0.929 at 128³ — converged;
- central voxel: 19% lower at 64³ than the 128³ value (CIC kernel scales with voxel size);
- occupancy: median 842k in-domain particles, 52% empty voxels at 64³ — empty means empty, not
  undersampled.

**Recommendation: keep 64³.** Mass is exact, structure is converged at 2 kpc, and the input
pixels (0.8 kpc with a ~1 kpc PSF) do not justify a finer target. Documented limits: no
sub-voxel central-density claim; if central density becomes primary, evaluate a sharper
deposition kernel at 64³ before considering 96³. No production dataset was regenerated.

## F. Target semantics

Stored array = stellar mass per voxel in `Msun`; density is derived as mass ÷ 1.953125 kpc³ and
never mixed with it. No transform on the target: zeros are physical, no clipping, no log, no
per-galaxy scaling; extent and units identical for all 128 galaxies and all five views. Target
mass equals the in-domain genuine stellar mass to within 1.1 × 10⁻⁸ relative (float32 storage;
median 1.4 × 10⁻⁹).

## G. Mapping audit

For all 128 galaxies: one target array per galaxy, shared by exactly five views, no cross-galaxy
target reuse, 25 contracted input cells per galaxy, no forbidden member, checksums present,
partitions matching the frozen split, mirror applied once. Problems: 0.

## H. Schema impact

View contract → v2, **metadata only**. Target contract, tensor schema, preprocessing and split
unchanged. No dataset rebuild, no overwrite. Diagnostic artifacts are marked as diagnostics and
are not a dataset.

## I. Tests

52 new contract tests (geometry 21, domain 18, resolution 14 — one file each), always on in
ordinary CI, no skips: orthonormality, handedness, inverse round trips, known projections, the
operator's involution and single application, label non-identifiability, forbidden
particle-derived orientation, per-face accounting, aperture geometry, sphere-inside-aperture,
block-sum downsampling, boundary conservation, determinism, non-divisible grid comparison.
Full suite: 610 passed, 17 skipped, 0 failed.

## J. What is still open

1. **D1 (owner decision):** adopt the in-domain target definition, or authorize a domain study.
2. **Dimension C:** absolute sky orientation remains unverified; no claim may depend on it.
3. **Central-density fidelity:** 19% peak bias at 64³; metrics must use 2 kpc smoothing.
4. **Stored-plane correlation at 100 px** is reported for future runs; the held-out measurement
   in this mission is at native 800 px.
5. The per-galaxy diagnostics live in the workflow artifact
   `view-domain-resolution-per-galaxy` (binaries are not committed); aggregates and the
   per-pair view-validation table are committed.
