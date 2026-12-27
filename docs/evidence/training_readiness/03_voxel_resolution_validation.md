# 03 — Independent re-validation of the 64³ target grid

Schema: `galfold.training_readiness.resolution_validation/v1`
Artifacts: `resolution_recheck.json` (this mission), `docs/evidence/view_domain_resolution/`
(mission 3, real particles), `scripts/audit/resolution_study.py` (shared implementation),
`tests/test_resolution_study.py` (14 tests).

## 1. What is being validated

The stored target is a 64³ cube of 1.25 kpc voxels (voxel volume 1.953125 kpc³) covering a fixed
80 kpc extent. The question is not memory or convenience; it is **which physical properties of a
galaxy survive 1.25 kpc voxels, and which must never be claimed**.

The raw target is unchanged by this document. Everything below is *evaluation-only*: smoothing
and block-summing exist to compare grids at one physical scale, never to define or alter a
target.

## 2. Two independent lines of evidence

| Line | Particles | Where it ran | Purpose |
| --- | --- | --- | --- |
| Mission 3 resolution study | the real Cohort-128 particles | CI, committed evidence | does the *actual* sample survive 64³ |
| This mission's re-check | synthetic galaxies with known analytic structure | local, `python scripts/audit/resolution_recheck.py` | are the invariants true in general, and can a reviewer falsify them |

The second line is deliberately synthetic. The real particles are assembled in CI from TNG
cutouts; regenerating them here is forbidden, and copying them into the repo is worse. Synthetic
galaxies with a known disc+bulge structure make the invariants falsifiable without touching a
single cohort artifact. Both lines use the **same public deposition contract**
(`cohort_contract.voxelise`), so a comparison can never be confounded by a different domain,
selection or kernel.

## 3. Protocol (reproducible)

```
python scripts/audit/resolution_recheck.py --galaxies 12
```

* 12 cases: masses 3 × 10⁸ – 1 × 10¹¹ Msun, exponential scale length 0.8–6 kpc, inclinations
  0°/30°/60°/85°, 200 000 particles each (80 % disc + 20 % Hernquist bulge), `default_rng(2027)`.
* Deposition: `cohort_contract.voxelise` at 64³ and 128³ — CIC, in-cube corner weights
  renormalised, out-of-cube mass excluded and reported.
* Comparison at a common physical scale: Gaussian smoothing in Fourier space to the coarser
  scale, then block **sum** (never an average of densities) onto the gcd-compatible grid.
* Diagnostics: total mass, relative conservation residual, radial profile, 3D half-mass radius,
  occupancy, raw and smoothed L1 differences, sub-voxel probe.

## 4. Results

| Invariant | Re-check (synthetic, 12 cases) | Real sample (mission 3, 20 galaxies) |
| --- | --- | --- |
| Mass conservation at 64³ | max relative residual **3.45 × 10⁻¹⁵**, median 1.77 × 10⁻¹⁶ | max **6.1 × 10⁻¹⁵**; all-128 loader audit **7.76 × 10⁻¹⁵** |
| Cross-galaxy consistency | residual within 3.5 × 10⁻¹⁵ for every mass, size and inclination | same |
| 64³ vs 128³, raw voxel L1 | max 5.87 % (expected to be poor; not a quality metric) | p95 15.1 % unsmoothed |
| 64³ vs 128³ after common-scale smoothing | median **1.42 %**, max **2.44 %** | 0.85 % median at 2 kpc smoothing |
| 3D half-mass radius | identical at 64³ and 128³ (see caveat) | identical for the median galaxy, worst case 1.7 kpc = one voxel |
| Axis ratio b/a | not measured here (mission 3: 0.929 at 64³, 96³ and 128³) | converged |
| Occupancy | — | median 842 k in-domain particles per galaxy; 52 % of voxels empty, and empty means empty (not undersampled) |

**Conclusion on the grid:** mass is exact, structure is converged at scales ≳ 2.5 kpc (two
voxels), and the delivered 0.8 kpc pixels with a ~1 kpc PSF do not justify a finer target. 64³
is defensible. 96³/128³ would add precision the input cannot supply.

## 5. Two methodological caveats found while re-checking

Both are recorded because they constrain what may be said, not because they change the target.

1. **The comparison smoother is sum-preserving but not sign-preserving.** A Fourier Gaussian on
   a unit impulse preserves the total to 2.2 × 10⁻¹⁶ but produces negative ringing down to
   −2.7 × 10⁻⁵ of the peak. Consequence: the smoother may be used to compare grids at a common
   scale, and must never be used to define a target, to enforce positivity, or inside a loss
   that assumes non-negative masses.
2. **The half-mass-radius estimator is quantised.** It is computed from radial bins of
   40 kpc / 24 = 1.667 kpc with linear interpolation, so the *exact* agreement of 0.0 between
   64³ and 128³ in the synthetic re-check is partly an artifact of shared bin edges. The
   honest statement is "agreement better than ~1 kpc", not "agreement to machine precision".
   Mission 3's worst case of 1.7 kpc (one voxel) is consistent with this.

## 6. Sub-voxel structure: not claimable, and here is the proof

The probe places 10⁹ Msun either (a) at the cube centre or (b) on a 4-point cross 0.156 kpc
away — both inside the same 1.25 kpc voxel. Deposited at 64³, the two arrangements give grids
whose maximum absolute difference is **0.0** (relative L1 0.0). They are indistinguishable by
construction, so:

* **claimable:** total in-domain mass; mass distribution at ≳ 2.5 kpc; half-mass radius to ~1 kpc;
  out-of-domain fraction and particle counts before/after clipping;
* **not claimable:** sub-voxel structure, sub-voxel central density, the profile inside 1.25 kpc,
  voxel-level agreement with a finer truth grid, anything about excluded particles.

Mission 3 additionally measured that the central voxel at 64³ is **19 % lower** than at 128³
because the CIC kernel scales with voxel size. That is a deposition property, not a galaxy
property, and it is another reason central density is not a Version-1 claim.

## 7. Verdict

**PASS.** 64³ with 1.25 kpc voxels is validated for a Version-1 target: exactly conservative,
consistent across galaxies and resolutions at the scales the input can support, with the
non-claimable properties enumerated rather than implied. No resolution change is proposed, and
no target was regenerated.
