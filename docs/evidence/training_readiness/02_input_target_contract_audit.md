# 02 — Input → target contract audit (A–H)

Schema: `galfold.training_readiness.input_target_audit/v1`
Evidence: `docs/evidence/cohort128_loader/input_contract.json`, `member_inventory.json`,
`leakage_audit.json`, `normalization.json`, `member_manifest` hashes, `docs/evidence/view_domain_resolution/`,
`geometry_coverage.txt`, `scripts/audit/view_domain_resolution_audit.py`, `scripts/audit/view_geometry.py`,
`tests/test_view_geometry.py` (24 tests), `tests/test_cohort128.py`.

## 0. What the inputs are

| Property | Value |
| --- | --- |
| Bands | `u, g, r, i, z` (SDSS), attenuated, channel order fixed `u,g,r,i,z` |
| Views | `O1…O5`, published SKIRT/TNG DR2 camera angles (Baes et al. 2024 A&A 683 A181, Table 1) |
| Quantity | surface brightness, **MJy/sr** — intensity, never mass |
| Native | 800 × 800 px, 0.1 kpc/px, 80 kpc field of view |
| Stored | 100 × 100 px, 0.8 kpc/px, 8 × 8 block **mean** (surface-brightness preserving) |
| Plane operator | `[[-1, 0], [0, 1]]` (det −1), applied at ingestion, exactly once |
| Normalisation | `asinh(x/scale)` then `(f − centre)/spread`, per band, fitted on **train only** (89 galaxies, 2 225 images), no clipping, non-finite → 0 before the transform |
| Target | in-domain intrinsic stellar mass per voxel, 80 kpc cube, 64³ (see doc 01) |

## A. Intensity is never converted into mass

**Question:** does anything in the pipeline treat image intensity as a mass, or derive a mass
from intensity?

**Method / evidence.**
* `input_contract.unit = "MJy/sr"`, `leakage_audit.intensity_never_mass` records the rule.
* `projection_loss` (the only place images meet a mass-like quantity) **rejects** images that
  look like probabilities or MJy/sr in an incompatible range, and normalises by the observed
  total; `project_mass` refuses intensity inputs by construction.
* The canonical dataset stores images and target in separate arrays; nothing multiplies an
  image by a mass factor anywhere in `cohort_contract`, `build_canonical_tensors` or the
  adapter. The adapter's availability plane is a constant, not a derived quantity.
* The loader's `model_input()` returns dimensionless normalised channels; the mass scale of
  the model output comes from the separate `log_mass` head, never from the images.

**Verdict: PASS.** No intensity→mass conversion exists. Two residual risks are recorded:
(a) the model may still *learn* a spurious intensity→mass regression, which is a scientific
risk handled in the adversarial review, not a contract violation; (b) `projection_loss`
compares a *mass* projection against an image, so it can only be used if an observation-space
surrogate is defined — which is exactly why it is disabled in Version 1 (doc 07).

## B. Dust, gas and dark matter are not mixed into the target

**Question:** does the target contain anything other than genuine stars, and does the input
mix components in a way that makes the target undefined?

**Method / evidence.**
* Target: `PartType4` only, `GFM_StellarFormationTime > 0`; wind-phase particles excluded by
  that criterion (2 185 across the cohort); no `PartType0/1/2/3` is opened by the builder.
* `leakage_audit.diagnostic_exclusions` and `member_inventory.counts_by_category` record every
  archive member and its class; the allowlist is the 25 canonical members
  (`O{1..5}_SDSS_{u,g,r,i,z}`); unclassified members are counted, never silently used.
* Dust enters the **input** as attenuation in the SKIRT radiative transfer — that is the
  physical content of the images, not a target component. The target stays intrinsic.
* No dark-matter target exists anywhere in the repository; `PartType1` is not read.

**Verdict: PASS.** The remaining asymmetry (intrinsic target vs attenuated input) is a
*physics* statement, not contamination, and it is the reason the mapping is non-trivial.

## C. The camera transform is applied exactly once

**Question:** is the world→camera transform applied once, or is it applied again downstream?

**Method / evidence.**
* `view_geometry.py` reconstructs the five bases independently from the published angles and
  compares them to `cohort_contract.camera_frame`; orthonormality deviation ≤ 1.2 × 10⁻¹⁶,
  determinant +1.000000 for all five, round-trip exact to 4 × 10⁻¹⁶ kpc.
* The stored tensor is the delivered plane. The adapter applies the plane operator **once**
  (`undo_delivered_plane`) and the model consumes camera geometry only as sampling
  coordinates (`CameraConditionedSampler`); there is no second rotation of the images and no
  rotation of the target.
* Regression tests: `test_documented_plane_geometry_is_recovered_after_one_flip` fails if the
  flip is applied zero or two times; `test_camera_views_come_from_the_contract_basis` fails if
  the basis is transposed or reflected.

**Verdict: PASS for the delivered-map frame.** The 59/60 held-out parity result establishes
that the *delivered* maps are reproduced; it does not establish absolute orientation (see F).

## D. Parity is applied exactly once

**Question:** is the image-plane reflection applied once, or folded into a rotation and lost?

**Method / evidence.**
* `input_contract.image_plane_transform = [[-1, 0], [0, 1]]`, `transform_applied_at =
  "ingestion, exactly once"`, det = −1, deliberately kept **out** of the 3D basis.
* 288 archive labels collapse to 144 distinct operations in the audit; no label is
  identifiable as "the parity bit", so parity cannot be re-derived per galaxy — which is why
  it is fixed once by contract.
* `undo_delivered_plane` is an involution with a test proving double application is the
  identity; the adapter documents that the model samples the documented frame.

**Verdict: PASS**, with the standing caveat that parity is a *convention* (detector
handedness), not a solved physical orientation.

## E. No preprocessing leakage

**Question:** can validation or test information reach the normalisation, the split, or the
target grid?

**Method / evidence.**
* `normalization.json`: `fit_partitions = ["train"]`, `training_galaxies_used = 89`,
  `validation_or_test_used = false`, `n_images_fitted = 2225` = 89 × 5 views × 5 bands —
  complete coverage of the training images and nothing else. `source_split_sha256` pins the
  split the statistics were computed under.
* `CanonicalDataset.model_input()` applies only those frozen numbers, loaded through
  `load_normalization()` which fails closed on a version or split-hash mismatch.
* `asinh` and the robust scaling are monotone and applied per band per image; there is no
  per-image renormalisation, no percentile clip fitted on the cohort, and no target-dependent
  transform.
* The split is galaxy-level with disjoint membership (doc 05); no image is shared between
  partitions (verified by hashing all 25 members per galaxy and checking for repeats).

**Verdict: PASS.** The one asymmetry worth naming: statistics were fitted on the training
*galaxies*, so the estimator is fixed before any val/test image is touched — correct — but the
same normalisation is then applied to val/test, which is the intended behaviour of a frozen
preprocessing contract.

## F. Five-view geometric compatibility

**Question:** are the five views mutually consistent under one world frame, so that a single
3D volume can explain all five?

**Method / evidence.**
* Published relations reproduced: O1/O2/O3 pairwise 120.000°, O4/O5 180.000°, O1⊥O4, O2⊥O5,
  `B_O5·B_O4ᵀ = diag(−1, +1, −1)` — the last is a *reflection relation between two view bases*,
  not an image-plane parity, and is reproduced within 1e-16.
* All five cameras share one cube, one centre (`SubhaloPos`), one field of view (80 kpc) and
  one pixel scale; the adapter builds them from the contract with `fov = 1.0` (half-width
  0.5 cube units = 40 kpc), verified by `test_field_of_view_maps_the_cube_onto_the_image_edges`.
* Held-out view parity: the X-mirror construction reproduces 59 of 60 held-out delivered
  pairs; median `corr_xmirror` 0.930 (0.445–0.9995) vs median `corr_direct` 0.789 on 12
  galaxies × 5 views with no tuning.

**Verdict: PASS (`simulation_view_contract_verified = true`).** What this does *not* prove is
stated in the next paragraph and in `geometry_verified`.

## G. Five-view coverage and the outside-cube footprint

**Question:** is every target voxel observed, and does any part of an image correspond to
material outside the cube?

**Method / evidence** (`geometry_coverage.txt`, computed from the 64³ voxel centres and the
five contracted cameras):

| View | Voxel centres inside the image | max \|u\| | max \|v\| |
| --- | --- | --- | --- |
| O1 | 89.03 % | 1.138 | 1.419 |
| O2 | 90.77 % | 1.259 | 1.169 |
| O3 | **86.05 %** | 1.365 | 1.389 |
| O4 | 90.73 % | 1.052 | 1.406 |
| O5 | 90.73 % | 1.052 | 1.406 |

* A tilted 80 kpc cube has a projected silhouette up to 80·√3/2 = 69.3 kpc, so **9.2–13.9 %**
  of voxel centres fall outside the 80 kpc image in a given view.
* Covered by all five views: **70.46 %**; covered by at least one: 99.89 %; **282 voxels
  (0.108 %) are covered by none**; mean views per voxel 4.473.
* The image is *finer* than the target grid (1.5625 pixels per voxel edge), so the 0.8 kpc →
  1.25 kpc step is a mild blur, not a resolution loss.
* Images contain emission from the whole 80 kpc line of sight; because the cube and the field
  of view coincide, no image pixel originates entirely outside the cube, but every pixel
  integrates over the full depth of the cube, including voxels far behind/in front of the
  plane a given voxel sits in.

**Verdict: PASS with a quantified limitation.** Coverage is not complete per view, and any
projection-consistency term must mask per view and must not be normalised by the observed
total alone. The 282 never-covered voxels are cube corners far from any galaxy; this module
measures geometry only and makes no mass claim about them.

## H. Distinguishing truncation, projection, dust, band, resampling, pixel and parity causes

**Question:** when the intrinsic target and a SKIRT image disagree, which cause is responsible?

| Cause | Established by | Can it explain the disagreement alone? |
| --- | --- | --- |
| **Truncation** (cube clipping) | 128-galaxy retention audit; lost mass sits at 200–1340 kpc in the halo/satellite tail, not at the galaxy body; per-face losses comparable on all six faces | No. It removes 0.32 % of mass in the median galaxy; the disagreement is at the centre, where nothing is truncated |
| **Projection** (LOS integration) | Central fraction 0.59 (particle map) vs 0.29 (attenuated r-band image) on the same galaxy; the cube is 80 kpc deep and every pixel integrates it | **Yes, in part.** This is the dominant geometric cause and cannot be removed without a 3D radiative-transfer observable |
| **Dust** | Attenuation is in the input by construction; the target is intrinsic | **Yes, in part**, and it is irreducible by design (it is the physics being learned, not an error) |
| **Band** | Five SDSS filters respond to different stellar populations; the target is bolometric mass | Yes, in part, and it is the reason five channels are kept rather than averaged |
| **Resampling** | 8 × 8 block mean, SB-preserving; verified as the only resampling step | No. It is conservative in surface brightness and cannot create a factor-2 central deficit |
| **Pixel scale** | 0.8 kpc/px vs 1.25 kpc voxels; the image is finer than the target | No. It blurs at ≲ 1 voxel |
| **Parity / handedness** | Image-plane operator det −1 applied once; X-mirror reproduces 98.3 % of held-out pairs | No for *matching*, and it cannot be invoked as an explanation of central-brightness differences |

**Verdict: PASS, with an explicit prohibition.** The mission-3 statement is preserved: a
disagreement between the intrinsic cube and the SKIRT maps must **not** be attributed to
camera geometry alone. The 59/60 parity result is evidence about delivered-map parity only.
The dominant causes are projection and dust, with band response third; truncation is
measurably small in the median galaxy and cannot explain central differences.

## Preserved flags

| Flag | Value | Why it stays |
| --- | --- | --- |
| `simulation_view_contract_verified` | **true** | contract fully specified, independently reproduced, 59/60 held-out delivered-map parity, 24 regression tests |
| `geometry_verified` | **false** | absolute handedness against the sky, near/far sign, roll against north and WCS axis order remain unresolved; orthonormality, correct angle transcription, X-mirror agreement and same-simulation correlation are each explicitly **not** sufficient |

No new evidence in this mission changes either flag, and this mission deliberately collected
none: probing orientation on Cohort-128 is forbidden, and the reserved camera-audit galaxies
must not be reused as an independent test.
