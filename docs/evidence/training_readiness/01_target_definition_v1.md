# 01 — The Version 1 target, formally established

Schema: `galfold.training_readiness.target_definition/v1`
Evidence: `mass_reconciliation.json` (128 per-galaxy records), `tests/test_cohort_contract.py`,
`tests/test_view_geometry.py`, `docs/evidence/cohort128_loader/particle_target_audit.json`.

## 1. The decision

**Version 1 target = in-domain intrinsic stellar mass, per voxel, inside the canonical
80 × 80 × 80 kpc cube on a 64³ grid.**

| Element | Decision | Where it is enforced |
| --- | --- | --- |
| Particle selection | `PartType4` only, genuine stars only (`GFM_StellarFormationTime > 0`); wind-phase particles excluded by that time criterion, not by a separate flag | `cohort_contract.tensorise_particles` is called with SFT; 2 185 wind particles excluded across 128 galaxies |
| Centre | `SubhaloPos` from the TNG API; no centroid, no fallback, no per-galaxy recentring | `build_canonical_tensors.build_galaxy` raises when `SubhaloPos` is unavailable |
| Extent | fixed 80 kpc cube for every galaxy, never scaled by $r_{90}$ | `TargetContract.extent_kpc = 80.0` |
| Grid | 64³, voxel 1.25 kpc, voxel volume 1.953125 kpc³ | `TargetContract(n_vox=64)`; stored target shape 64³ float32 on all 128 galaxies |
| Unit | Msun **per voxel** | `TargetContract.unit = "Msun"`, `quantity = "stellar_mass_per_voxel"` |
| Density | derivable as `voxel_mass / 1.953125` kpc³; it never replaces the stored quantity | `report.density()` exists for reporting only |
| Out-of-cube mass | excluded, reported per galaxy, never folded back in | `voxelise` returns `out_of_domain_mass_msun`, `out_of_domain_fraction` |
| Renormalisation | never | `target_diagnostics.renormalised = false` on every galaxy; `test_voxelise_never_renormalises` |
| High-loss galaxies | never discarded; reported | all 128 members kept, tail reported below |
| Labelling | never called "total stellar mass" | contract docstrings, this document, and the loss/eval text below |

The target is *intrinsic*: it is deposited from particle masses, so it carries no dust
attenuation, no filter response and no line-of-sight integration. The images are
*attenuated* SKIRT maps in MJy/sr. The two are different physical quantities on purpose;
the model learns the mapping, it does not assume the target is observable.

## 2. Independent reconciliation of the reported figures

Recomputed from the 128 committed per-galaxy records by
`scripts/audit/training_readiness.py` — not copied from the mission-3 report.

| Quantity | Mission-3 claim | Recomputed | Agreement |
| --- | --- | --- | --- |
| Mass-weighted out-of-domain fraction | 9.87 % | **0.098703** (90.13 % retained) | exact |
| Maximum per-galaxy out-of-domain fraction | 27.25 % | **0.272492** (galaxy 229933) | exact |
| Galaxies losing > 5 % | 12 | **12** | exact |
| Galaxies losing > 10 % | 6 | **6** | exact |
| Galaxies losing > 20 % | 2 | **2** | exact |
| Median / mean / p95 out-of-domain fraction | — | **0.003194 / 0.017637 / 0.078887** | new |
| Genuine mass vs build record | — | max relative difference **0.0** over 128 | exact |
| `n_genuine` vs build record particle count | — | equal on 128/128 | exact |
| Out-of-domain fraction vs reconstruction `(genuine − target)/genuine` | — | max absolute difference **1.06 × 10⁻⁸** | float32 resolution |
| Deposition conservation residual | 7.76 × 10⁻¹⁵ | **7.7644198 × 10⁻¹⁵** | exact |
| Particles before / after clipping | — | 110 263 350 genuine, 2 185 wind excluded, in-domain count per galaxy in the JSON | new |

The `in_domain + out_of_domain − genuine` identity is zero to the last bit **by
construction** (`out = genuine − in`); it is reported for completeness, not as evidence.
The independent checks are the fraction reconstruction against the stored fraction, the
genuine mass against the build record, and the deposition residual.

### Tolerance, and why it is not a fudge

The stored target is float32. One voxel of ~10¹⁰ Msun carries ~6 × 10⁻⁸ relative
quantisation; a 262 144-voxel sum can accumulate to but not exceed ~10⁻⁶ relative.
The observed 1.06 × 10⁻⁸ is well inside that, and the conservation residual is
1e-15 because deposition is done in float64 *before* storage. Tolerance is therefore set
at **1 × 10⁻⁶ relative** for stored quantities and **1 × 10⁻¹² relative** for anything
computed in float64 inside one process.

### The tail (the part that must not be hidden)

| Galaxy | Partition | Lost | In-domain Msun | Genuine Msun | Genuine particles |
| --- | --- | --- | --- | --- | --- |
| 229933 | train | 27.25 % | 5.973 × 10¹¹ | 8.211 × 10¹¹ | 14 192 856 |
| 282779 | train | 26.27 % | 4.408 × 10¹¹ | 5.979 × 10¹¹ | 10 378 393 |
| 117251 | train | 18.33 % | 2.956 × 10¹¹ | 3.619 × 10¹¹ | 6 243 676 |
| 368843 | test | 15.78 % | 2.515 × 10¹¹ | 2.986 × 10¹¹ | 5 113 747 |
| 382215 | val | 11.75 % | 1.792 × 10¹¹ | 2.031 × 10¹¹ | 3 459 153 |
| 167394 | train | 10.72 % | 1.642 × 10¹¹ | 1.839 × 10¹¹ | 3 130 463 |

Both > 20 % galaxies are in **train**, one > 15 % galaxy is in **test**, one in **val**.
The in-domain target is therefore a *definitional* choice that costs 27 % of the stellar
mass of one training galaxy and 16 % of one test galaxy. It is defensible because the
target is well defined and exactly conserved; it would be indefensible if the retained
fraction were reported as if it were 100 %, or if the model were scored on total stellar
mass.

## 3. Decision record (six required points)

1. **What the target is.** In-domain intrinsic stellar mass per 1.25 kpc voxel in the
   fixed 80 kpc cube, 64³, Msun/voxel, centred on `SubhaloPos`, genuine `PartType4` only,
   wind excluded by formation time, out-of-cube mass excluded and accounted, never
   renormalised, density derivable but never substituted.
2. **Why this domain and not a larger one.** The domain is set by the delivered SKIRT
   images (80 kpc field of view) and by the published DR2 products. Enlarging it would
   require new renders, i.e. a different dataset, which this mission does not authorise.
   The cost is quantified: median 0.32 % mass lost, mass-weighted 9.87 %, tail 27.25 %.
3. **What Version 1 may claim.** Per-galaxy in-domain mass and its spatial distribution;
   mass-weighted retention of 90.13 % for the sample; per-galaxy retention with the tail
   reported; comparisons against the constant-mass and smoothed-baseline reconstructions
   defined in the training specification.
4. **What Version 1 may not claim.** Total stellar mass (it is a lower bound by
   construction, 9.87 % short on average and 27 % short in the worst case); completeness;
   unbiasedness; unique 3D recovery; sub-voxel structure; absolute sky orientation;
   telescope validation; population-level generalisation from 89 training galaxies.
5. **Which mission-3 claims this supersedes.** Condition D1 ("adopt an in-domain target")
   is now a formal definition with a decision record rather than an open condition. The
   mission-3 statement that 64³ "retains the mass distribution" stands only at scales
   ≥ ~2.5 kpc (see `03_voxel_resolution_validation.md`).
6. **Future larger-domain experiment.** If 80 kpc is to be challenged, the experiment is:
   re-render SKIRT at ≥ 160 kpc with the same camera contract, re-deposit the *same*
   particle catalogue at 64³ and 128³ over the larger box, and compare retention, radial
   profiles and reconstruction error at matched physical scales. It is a new dataset and
   a new mission, not a parameter change. Until then the two numbers that would justify
   moving (mass-weighted loss 9.87 %, worst case 27.25 %) stay as recorded.

## 4. Consequences that flow into the rest of the package

* Evaluation must be stratified by retention (≥ 95 %, 90–95 %, < 90 %).
* Any per-galaxy error metric on mass is an error on the **in-domain** mass; tests that
  compare against `total_stellar_mass_msun` would flatter the model by 9.87 % on average.
* The `GCBPUModel.volumes()` inverse (`prob × exp(log_mass)`) reproduces the in-domain
  mass exactly, which is why the adapter emits a natural-log total (see
  `04_model_implementation_audit.md`, Q8).
