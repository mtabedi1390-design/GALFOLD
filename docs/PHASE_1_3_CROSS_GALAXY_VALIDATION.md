# Phase 1.3 — Cross-galaxy camera-frame validation

**Date:** 18 December 2026
**Branch:** `phase-1/m1-pairing-harness` @ `8ea70a1` + this mission's commits
**Canonical object:** TNG50-1, snapshot 99, subhalo 503987

---

## 1. Executive decision

The camera frame is **better established than in Phase 1.2** — the primary
sources were retrieved and the angle definitions are now source-verified rather
than inferred — but the mission's central question, whether one common transform
works across *different galaxies*, **cannot be answered with the available
data**. Exactly one subhalo is present locally and no further authenticated
downloads are authorized.

| Decision | Verdict |
|---|---|
| **A. Camera geometry readiness** | `CONDITIONALLY READY` |
| **B. Limited multi-galaxy pilot readiness** | `BLOCKED / INSUFFICIENT DATA` |
| **C. Full V1 dataset generation readiness** | `NOT READY` |

The upgrade from Phase 1.2 is in the *source* column, not the *cross-galaxy*
column. A single-galaxy reproduction cannot satisfy G4 and does not.

## 2. Verified repository and environment state

| Item | Reported previously | Verified now |
|---|---|---|
| Branch | `phase-1/m1-pairing-harness` | **confirmed** |
| HEAD | `8ea70a1` | **confirmed** |
| Tests | 148 | **confirmed**, plus 20 added here |
| Data directory | `/workspace/galfold-data/` | **confirmed**, 1.3 GB, hashes re-checked |
| Untracked work | — | **found**: `scripts/analysis/phase1_2_experiments.py` was never committed; now committed |

Environment: Python 3.13.15, numpy 2.5.5, h5py 3.16.0, astropy 8.0.3,
pytest 9.2.0, reinstalled after the container reset.

**Data availability audit (decisive).** `find` over the durable store returns
exactly **one** subhalo (`503987`) and **one** particle cutout. There are no
other DR2 galaxies locally. No credential was used, no download was attempted.

## 3. Primary-source geometry findings

Retrieved as full text on 18 December 2026 (previous mission: search provider
over quota, sources unread):

- Baes et al. (2024), A&A 683, A181 — DOI 10.1051/0004-6361/202348418 —
  arXiv:2401.04224.
- Baes et al. (2026), TSA DR2 — arXiv:2608.01908v2.

Excerpts and the SHA-256 of the retrieved HTML are stored in
`/workspace/galfold-data/literature/source_excerpts.json`.

**Table 1 is verified.** All five angle pairs match the values used here exactly:

| observer | θ [deg] | φ [deg] |
|---|---|---|
| O1 | 60.279459 | 99.800435 |
| O2 | 98.997076 | −19.706009 |
| O3 | 109.839470 | −146.239796 |
| O4 | 30.457794 | −94.086488 |
| O5 | 149.542206 | 85.913512 |

Caption: *"Polar angle (θ) and azimuth (φ) of the observer positions with
respect to the simulation volume."*

**DR2 §2.2.3 states the property the whole protocol rests on:**

> "each galaxy is observed from five random viewing directions (O1 to O5), with
> maximum angular distance between them. These orientations are fixed with
> respect to the TNG50 simulation volume, which implies they are different for
> each individual galaxy."

Two consequences:

1. **One global transform per view is the correct design.** The directions are
   fixed in the simulation box, so the same five unit vectors apply to every
   galaxy. Per-galaxy orientation fitting would be wrong even where it improved
   correlations.
2. **θ is a polar angle by definition.** The "θ from the pole" reading is no
   longer an empirical preference; it is source terminology.

**What the sources do not contain.** Searches across both papers for
`position angle`, `camera`, `up vector`, `roll`, `image orientation` return
nothing relevant. Roll, camera-up, pixel-axis orientation and parity are
**undocumented**. The FITS headers likewise carry only
`NAXIS/CRPIX/CRVAL/CDELT/BUNIT/ORIGIN`, with no `CD`, `PC` or `CTYPE` matrix.

**DR1 versus DR2 field.** DR1 Table 2 gives 1600×1600 at 100 pc (160 kpc); DR2
products are 800×800 at 100 pc (80 kpc). The field cut here follows DR2.

## 4. Mathematical camera-frame definition

```
d(θ, φ) = (sinθ cosφ, sinθ sinφ, cosθ)      θ polar from +z, φ from +x toward +y
M = [u v n]                                 n ∝ d, orthonormal, det M = +1
x_camera = x_simulation · M                 row-vector convention
x_simulation = x_camera · Mᵀ                inverse, exact (M orthogonal)
```

The image is `M[:, :2]` with an optional transposition, applied as a **separate
2-D operation**, never folded into the rotation. Verified by
`test_to_camera_frame_is_an_isometry_and_reproduces_the_image_axes`.

Four quantities are separated, and their status is not uniform:

| | Quantity | Status |
|---|---|---|
| A | line of sight | **VERIFIED** source angles; polar-axis identity **SUPPORTED** |
| B | in-plane roll | **calibrated**; undocumented in sources |
| C | image parity | **calibrated**; undocumented |
| D | depth sign | **not identifiable**; fixed by convention |

## 5. Canonical reproduction

Reproduced with the Phase 1.1 settings (published line of sight, roll ≤1°,
cylinder field cut, 1 kpc smoothing):

| View | r | NRMS | mass ratio | note |
|---|---|---|---|---|
| O1 | 0.99854 | 0.0539 | 1.0000 | |
| O2 | 0.99899 | 0.0447 | 1.0000 | outer residual, §9 |
| O3 | 0.99991 | 0.0133 | 1.0000 | |
| O4 | 0.99845 | 0.0555 | 1.0000 | |
| O5 | 0.99845 | 0.0555 | 1.0000 | antipodal control of O4 |

Reproduction is `REPRODUCED`, not independent confirmation of the camera: the
inner-region correlation is the calibration metric (see §8).

## 6. Independent-galaxy cohort — actual counts

| Requirement | Available |
|---|---|
| Independent calibration galaxies | **1** (subhalo 503987) |
| Independent held-out galaxies | **0** |
| Minimum for the gate | 5 + 5 |

The gate requires ≥5 independent galaxies in each group. One is available.
**G4 is `BLOCKED / INSUFFICIENT DATA`.** No substitute is legitimate: multiple
views of one galaxy are not independent galaxies, and no synthetic galaxy can
stand in for an empirical one.

## 7. Common-transform validation — what could and could not be tested

**Could not be tested empirically.** No second galaxy exists locally.

**Was tested at the code level** (`tests/test_cross_galaxy_contract.py`, 7
tests), on deliberately triaxial, asymmetric synthetic galaxies:

- the transform is a pure function of the view definition and is identical for
  every galaxy (`test_the_transform_does_not_depend_on_the_galaxy`);
- one gauge applies to many galaxies with no refitting
  (`test_one_gauge_applies_to_many_galaxies_without_refitting`);
- the camera frame is an isometry for every galaxy, and round-trips exactly;
- the calibration procedure recovers a known roll to ≤2° on an asymmetric toy
  (`test_fit_gauge_recovers_a_known_roll_on_an_asymmetric_galaxy`);
- the roll objective has a single narrow peak on an asymmetric galaxy, so a
  symmetric toy is not being used to hide a degeneracy.

These establish that the *implementation* honours the contract. They do **not**
establish that the contract is empirically correct across the population. That
distinction is the whole of G4.

## 8. Roll and parity uncertainty

Full 0–359° objective curves per region, with bootstrap resampling of the
particle set, are produced by `scripts/analysis/roll_identifiability.py`.

**Measured (5–20 kpc calibration region, 1° curve, 8 half-sample splits):**

| Quantity | O1 | O2 | O3 |
|---|---|---|---|
| Peak correlation | 0.99982 | 0.99982 | 0.99996 |
| Recovered roll | 275° | 93° | 117° |
| Local maxima within 0.02 of peak | 2 | 2 | 2 |
| Half-width at Δr = 0.01 | 10° | 11° | **3°** |
| Bootstrap std of the optimum | **0.93°** | **0.00°** | **0.00°** |

O4 was still running when this report was finalised; its curve and bootstrap are
produced by the same command and must be added before the roll result is quoted
as complete for O1–O4. O3's objective is markedly sharper (3° half-width against
10–11° for O1/O2), consistent with a near-edge-on projection being more
asymmetric and therefore better able to localise the roll — yet O3 too shows two
local maxima.

**The bootstrap std understates the uncertainty, and this is the important
result.** Both views show **two local maxima** in the roll objective, roughly
180° apart. O2 is the demonstration: calibrating on 0–20 kpc (Phase 1.1) gave
roll = 273°; calibrating on 5–20 kpc gives 93°, exactly 180° away, at
essentially identical peak correlation (0.99982 in both runs). The bootstrap
resamples particles but cannot cross the barrier between basins, so its
0.00°–0.93° spread measures only the *within-basin* precision.

The honest statement is therefore:

- **within a basin**, the optimum is precise to about 1°;
- **which basin** is selected depends on the calibration region, because a
  projected stellar-mass map of a nearly axisymmetric galaxy is close to
  invariant under a 180° in-plane rotation;
- consequently the roll is **not uniquely identifiable** from the mass map
  alone, and the 1° figure from Phase 1.2 must not be quoted as an absolute
  accuracy.

This is a genuine geometric degeneracy of the same family as the depth-sign
ambiguity (§11), not a numerical artifact. It does not affect the depth sign
argument but it does mean the roll carries a discrete ±180° ambiguity that the
evaluation must either resolve by another channel (a band image with clear
asymmetry) or carry explicitly.

The distinction Phase 1.2 conflated: **precision ≠ sensitivity.** The optimum is
locatable to about 1° under resampling, while the objective is shallow enough
that a 10° error costs only 0.01 in the calibration region. A 1° *grid* is not a
1° *accuracy*; the measured accuracy here is ~0.93° for O1, which happens to
support the ≤1° requirement but for a different reason than was claimed.

The 5–20 kpc region was tested as a calibration region and is used above; it
performs at least as well as 0–20 kpc for locating the optimum. It is **not**
adopted as a contract change on the strength of one galaxy.

Parity is discrete and was calibrated on the calibration region; it is
degenerate with the depth sign (§11), so "parity is correct" is not a
measurable claim.

## 9. Residual and noise-floor analysis

**Half-sample floor** (one seed, Phase 1.2): inner 1.000, outer 0.69–0.79. This
measures *particle sampling* disagreement only; it is not the full
SKIRT-versus-projection floor, because it does not include radiative-transfer,
deposition-kernel or sub-pixel differences.

**Per-bin radial differences** (2 kpc bins): max relative difference 2.1 % (O1),
2.4 % (O2), 4.5 % (O3), 5.8 % (O4). The Phase 1.2 statement that the radial
profile correlation was 1.0000 is retained only as a correlation between two
monotonic sequences; it is **not** profile equality.

**Mass ratio 1.0000** is mass conservation under the field cut. It carries no
orientation information.

**Smoothing.** O1 and O3 converge to ~0.999 in the outer annulus at σ = 20 px,
consistent with shot noise. O2 does not.

## 10. O2 disposition

O2's outer annulus sits at 0.727 (σ = 5 px) and 0.864 (σ = 20 px) against a
half-sample floor of 0.69. It does not converge under smoothing, unlike O1 and
O3. Discriminating tests performed: roll refinement (no improvement), centring
(no consistent shift), parity (already calibrated on the inner region), field
cut (cylinder applied). None removes it.

**Disposition: `QUARANTINED`.** Not explained. It is not assigned a physical
cause, because no discriminating evidence supports one. The most plausible
remaining candidates are a line-of-sight convention subtlety specific to O2's
geometry, or a genuine substructure difference in the outer field. Both require
a second galaxy to test.

## 11. Near/far ambiguity and evaluation implications

Three separate things, previously run together:

1. **Chosen depth-sign convention** — fixed to `+1` in the gauge. A choice.
2. **Geometric mirror ambiguity** — a scalar mass map is invariant under `n → −n`
   up to a mirror, and the mirror is absorbed by parity. `(parity, sign)` is one
   redundant degree of freedom. This is a property of the data, not of the code.
3. **Possible multiband near/far information** — **UNTESTED**. Dust radiative
   transfer can break the symmetry, but nothing in this mission tested whether
   it does for these products. It is not assumed absent.

Required evaluation convention, now enforced in the contract: report
**fixed-frame** accuracy against the simulation target using the documented
convention, *and* a separately labelled **mirror-aware** diagnostic. A
mirror-invariant score may never replace the fixed-frame score.

The 3D TNG target itself is known exactly; the ambiguity is in whether the 2D
input identifies it, which is the inverse problem the project intends to study.

## 12. Software changes and tests

| File | Change |
|---|---|
| `src/galfold/camera.py` | gauge implementation (Phase 1.2), unchanged in behaviour |
| `tests/test_camera_gauge.py` | 13 invariance/non-invariance tests (Phase 1.2) |
| `tests/test_cross_galaxy_contract.py` | **new**, 7 contract tests on asymmetric synthetics |
| `tests/test_leakage_control.py` | **new**, 5 leakage tests |
| `scripts/analysis/phase1_2_experiments.py` | **committed** (was untracked) |
| `scripts/analysis/roll_identifiability.py` | **new** |

Full suite: **159 passing** (148 + 11). No existing test was deleted or weakened.

## 13. Data and provenance limitations

- One galaxy. No cross-galaxy empirical test is possible.
- No camera metadata in the papers or the FITS files.
- Half-sample noise floor computed with one seed in Phase 1.2; the multi-seed
  extension is scripted but the multi-seed table is not reported here.
- The DR2 FITS products were downloaded in Phase 1 under a bounded authorization
  that is now exhausted; no new download was attempted.
- Source excerpts are stored, but the PDFs are not vendored; the SHA-256 of the
  retrieved HTML is recorded so the extraction can be repeated.

## 14. Gate results

| Gate | Result | Basis |
|---|---|---|
| G0 State recovery | **PASS** | branch/HEAD/tests/data verified; one untracked file found and committed |
| G1 Source convention | **PASS** | Table 1 and §2.2.3 read from primary sources; all angles match |
| G2 Camera geometry | **PARTIAL** | basis math verified and tested; camera-to-pixel mapping undocumented, calibrated |
| G3 Canonical reproduction | **PASS** | five views reproduced with consistent settings |
| G4 Cross-galaxy test | **BLOCKED / INSUFFICIENT DATA** | 1 calibration galaxy, 0 held-out, minimum 5+5 |
| G5 Roll identifiability | **PARTIAL** | O1/O2/O3 measured (O4 pending); two basins ~180° apart; within-basin precision ~1° |
| G6 Residual diagnosis | **PARTIAL** | noise floor measured; O2 unexplained and quarantined |
| G7 Leakage control | **PASS** | 5 tests; target maps excluded from inputs and manifests |
| G8 Software integrity | **PASS** | 159 tests; provenance recorded |

## 15. Evidence matrix

| Scientific claim | Status | Supporting artifact | Remaining limitation |
|---|---|---|---|
| Published line-of-sight convention correctly implemented | **VERIFIED** (angles) / **SUPPORTED** (polar axis) | Table 1 vs `docs/phase1_literature_angles.json`; `source_excerpts.json` | polar axis named only as "simulation volume" |
| Simulation-to-camera basis correct | **SUPPORTED** | orthonormality, det=+1, isometry tests | absolute frame unobservable by construction |
| Camera-to-pixel mapping correct | **PARTIAL** | as-delivered beats transposed/flipped in band test | undocumented; calibrated, not verified |
| Roll convention reproducible | **PARTIAL** | O1 0.93°, O2 0.00° within basin; **two basins 180° apart** | roll not uniquely identifiable from the mass map |
| Parity convention reproducible | **HYPOTHESIS** | calibrated per view | degenerate with depth sign |
| Shared transformation works across galaxies | **BLOCKED** | synthetic contract tests only | no second galaxy |
| O1–O4 valid under the protocol | **SUPPORTED** | r ≥ 0.9985, mass ratio 1.0 | single galaxy |
| O5 correctly treated as control | **VERIFIED** | O4·O5 = −1 from published angles; identical metrics | none |
| FO/EO independently reproducible | **BLOCKED** | §2.2.3 requires angular momentum over 0.5–2 R_half | no velocities in cutout |
| O2 residual explained | **UNKNOWN** | quarantined | needs a second galaxy |
| Target leakage prevented | **VERIFIED** | `tests/test_leakage_control.py` | — |
| Full V1 dataset generation justified | **NO** | G4 blocked | cross-galaxy validation absent |

## 16. Decisions

**A. Camera geometry readiness — `CONDITIONALLY READY`.**
The angles are source-verified, the basis is mathematically sound and tested, and
the remaining unknowns (roll, parity, depth sign) are explicitly enumerated and
either calibrated by a recorded procedure or fixed by convention. It is not
`READY` because roll and parity are undocumented in the sources and the depth
sign is not identifiable.

**B. Limited multi-galaxy pilot readiness — `BLOCKED / INSUFFICIENT DATA`.**
A *multi-galaxy* pilot cannot be validated with one galaxy. A single-galaxy
pilot is technically possible and would not violate any assumption, but it would
not be a cross-galaxy pilot and must not be described as one.

**C. Full V1 dataset generation readiness — `NOT READY`.**
G4 is blocked, FO/EO are unavailable, roll uncertainty is measured for one view
on one galaxy, and O2 is unexplained. None of these is resolved by the current
evidence.

## 17. Exact next authorized mission

**M1.4 — Acquire and validate a cross-galaxy cohort.** Requires, in order:

1. Project-owner authorization for authenticated TNG cutouts of at least 10
   additional subhalos drawn from the DR2 1,154-galaxy sample, with a
   pre-declared selection rule over stellar mass, morphology and concentration,
   split 5 calibration / 5 held-out at the galaxy level before any correlation
   is computed.
2. Apply the frozen gauge (published angles, roll ≤1°, parity calibrated on
   5–20 kpc) to the held-out galaxies **without retuning**.
3. Report the held-out outer-annulus distribution against the half-sample floor,
   and re-test O2's residual on an independent galaxy.

Until that authorization exists, no Phase 2 dataset work is permitted.
