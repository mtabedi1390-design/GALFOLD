# GALFOLD — Cohort-128 Loader Contract Repair & Canonical Tensorization

**Mission report.** Branch `arena/25e818cd-galfold`. Evidence:
`docs/evidence/cohort128_loader/`. No training of any kind was performed.

---

## A. Executive verdict

**The data pipeline is repaired and the tensor dataset is delivered. The project is
still `NOT READY` for training, and this report does not authorise training.**

* The cohort now has one canonical, versioned, contract-tested data layer
  (`src/galfold/cohort_contract.py`) and 128 materialised tensor records generated from
  the audited archives by CI, not by hand.
* Every defect the forensic audit raised against the loader is closed with evidence:
  the split is consumed rather than regenerated (E PASS), the target is genuine-star
  mass on one fixed cube with exact mass accounting, the views carry no oracle
  orientation, preprocessing is train-only and invertible, and the target-leakage test
  executes in ordinary CI (G PASS).
* Gate F is **UNVERIFIED**, not passed. Six of its seven checks pass; the seventh asks
  whether the full 3D camera geometry is independently verified, and it is not.
  `geometry_verified` remains `false`. A frozen 2D image transform plus published lines
  of sight constitute a documented, defensible view contract (Outcome A of the mission
  brief), but they do not verify handedness, near/far orientation, or that the image
  transform is a 3D camera basis. Since a mandatory gate is `UNVERIFIED`, the readiness
  rule yields `NOT READY`.
* Scope of the verdict: **data-pipeline readiness only**. A separate, explicitly
  authorised training-preparation mission is the next justified action (§L).

## B. Repository state

| Item | Value |
| --- | --- |
| Branch | `arena/25e818cd-galfold` (PR open; `main` = `93df022`, untouched) |
| Source commit that built the delivered tensors | `c8b2777` |
| Evidence commit written by CI | `e16e68f` |
| CI run that built and validated the dataset | `52101094718` (workflow_dispatch, **success**) |
| Earlier run that built contract v1 and exposed a real defect | `52091816517` (success; §D.4) |
| Final verification run | `52111256381` on `ae305d5` (ordinary CI, **success**: 3.10, 3.11, 3.12 + torch job) |
| Working tree | clean; `stash@{0}` preserved; no force-push, no reset, no `git add -A` |
| New code | `src/galfold/cohort_contract.py`, `scripts/data/build_canonical_tensors.py`, `scripts/data/validate_canonical_tensors.py`, `scripts/ci/junit_to_test_results.py` |
| Changed code | `scripts/audit/cohort128_readiness.py` (`--loader`), `tests/test_leakage_control.py`, `.github/workflows/ci.yml` |
| New tests | `tests/test_cohort_contract.py` (40 contract tests) |

The forensic evidence under `docs/evidence/cohort128_forensic/` and the original
cohort evidence under `docs/evidence/cohort128/` were not modified.

## C. Split integration — Gate E: **PASS (5/5)**

* Source is the committed `docs/evidence/cohort128/split.json`: seed `2027`,
  membership sha256 `cb7cd759ca94d61d3ad6dd5fb15409f53550c3423a64f586bd3f0c67287ffdbe`,
  counts **89 / 21 / 18** = 128, every galaxy once, no duplicate, none missing.
* The ten reserved camera-audit galaxies appear in **no** partition.
* View-level integrity: 640 view records (128 × 5) all resolve to their galaxy's
  partition through `partition_of`; a view is never an independent object.
* `assign_splits(seed=2026)` is not reachable from the contract module; four tests
  prove that a missing, altered, truncated or mis-checksummed split raises
  `ContractError` instead of falling back to a fresh split.
* Evidence: `split_integration_audit.json`.

## D. Physical target — fixed volume, genuine stars only

### D.1 Domain and units

| Property | Value |
| --- | --- |
| Shape | one fixed cube, `(64, 64, 64)` for every galaxy |
| Extent | 80.0 kpc (SubhaloPos-centred), voxel 1.25 kpc |
| Voxel volume | 1.953125 kpc³ |
| Stored unit | **`Msun` per voxel** (`stellar_mass_per_voxel`) |
| Density | derived only: mass / 1.953125 kpc³, never stored as an independent target |
| Axis order | `x, y, z` |
| Centering | `SubhaloPos` from the TNG API metadata (the cutout headers do not carry it) |
| Boundary | particles outside the cube excluded and **reported**; CIC weights of particles whose stencil crosses a face are renormalised over the in-grid corners |
| Renormalisation of the cube | **never** (`renormalised: false`) |

### D.2 Physics

* Target = `PartType4` particles with `GFM_StellarFormationTime > 0` only.
  `SFT <= 0` (wind) is excluded from the target and recorded separately.
* Masses are the **current** `Masses` field, converted `1e10 Msun/h → Msun` by `/h`;
  coordinates `ckpc/h comoving → kpc` with `a/h`, then periodic wrap with `BoxSize`.
* Across the cohort: **110,263,350 genuine stars**, 2,185 wind particles,
  6.4192 × 10¹² `Msun` genuine mass, 1.9620 × 10⁸ `Msun` wind mass (excluded).
* Catalogue reconciliation against the API `mass_stars`: median 0.58 ppm,
  max 4.79 ppm — the target is the same stellar population the catalogue reports.

### D.3 Conservation and the domain boundary

Deposition is CIC and **exactly conservative**: max |relative residual| =
7.76 × 10⁻¹⁵, median 4.34 × 10⁻¹⁶ over all 128 galaxies.
Out-of-domain mass is reported per galaxy (median 0.32 % of the galaxy's stars,
max 27.25 % for the most extended system). It is neither folded back nor compensated
for by rescaling the cube.

### D.4 A defect the first CI run found — and the repair

Contract v1 dropped the out-of-grid share of a boundary particle's CIC weight, losing
up to 1.27 × 10⁻³ of the in-domain mass (median 3.4 × 10⁻⁵). The aggregate residual was
reported, but the target silently lost mass at the domain faces. The boundary rule is
now explicit (surviving weights renormalised to one), the contracts moved to
`cohort128-data/v2` / `cohort128-target/fov80-n64/v2`, the builder refuses to resume
from tensors built under other versions, and a regression test places particles exactly
on the faces. This is exactly why the mission required generating and verifying the
dataset rather than stopping at a design.

### D.5 Stored resolution choice

The image plane is stored at 100 × 100 (0.8 kpc pixels over the same 80 kpc field) by an
8 × 8 area mean of the native 800 × 800 SKIRT products. Justification: it preserves
surface brightness exactly (the mean of intensity is intensity), keeps the 80 kpc field
of view, matches the pixel scale the existing GCBP-U encoder was validated on, and costs
1.1 MB per galaxy instead of 70 MB. The native 800² products remain the acquisition
truth and are re-derivable from the archive checksums. No mass is inferred from
intensity anywhere: `MJy/sr` and `Msun` are different quantities by construction.

## E. Camera and view contract — documented, frozen, not verified

Five views, `O1–O5`, from published observer angles (Baes et al. 2024 A&A 683 A181
§2.4.3 / Table 1; DR2 keeps the DR1 directions):

| view | θ (°) | φ (°) | LOS unit vector | roll (°) | parity flip | depth sign | geometry verified |
| --- | --- | --- | --- | --- | --- | --- | --- |
| O1 | 60.279459 | 99.800435 | (−0.148, 0.856, 0.496) | 275 | yes | +1 | no |
| O2 | 98.997076 | −19.706009 | (0.930, −0.333, −0.156) | 273 | yes | +1 | no |
| O3 | 109.839470 | −146.239796 | (−0.782, −0.523, −0.339) | 117 | yes | +1 | no |
| O4 | 30.457794 | −94.086488 | (−0.036, −0.506, 0.862) | 183 | no | −1 | no |
| O5 | 149.542206 | 85.913512 | (0.036, 0.506, −0.862) | 93 | yes | +1 | no |

* Rays come from published angles, never from a galaxy's particles, images or mass
  distribution: a static scan asserts the module contains no `angular_momentum`,
  `rotation_for_view`, `principal_axis` or `spin_axis`, and no view function accepts
  particles or images.
* The in-plane roll/parity/depth are the documented Phase-1 calibration, measured on the
  **reserved** audit galaxies on the inner 20 kpc with 20–40 kpc held out. They are
  frozen conventions, not fitted here and not derived from any Cohort-128 target.
* O5 is the antipodal control of O4 to machine precision.
* The frozen `[[-1, 0], [0, 1]]` is an **image-plane 2 × 2 operation**, applied exactly
  once at ingestion. It is never used as a 3D basis, and the tests assert its 2 × 2
  shape precisely because a 3D rotation would be a category error.
* `operational_camera_frozen: true`, `geometry_verified: false`,
  `projection_losses_enabled: false`. Unresolved components stay declared per view:
  absolute handedness of the published convention, near/far as a convention rather than
  an observable, and the 2D-transform-is-not-a-camera-basis statement.
* **Outcome A** applies: a defensible documented view contract is sufficient to build
  and consume the dataset. It is *not* sufficient to claim verified 3D camera geometry,
  which is why Gate F's seventh check stays `UNVERIFIED`.

## F. Optical input contract

* `u, g, r, i, z` × `O1–O5`, **attenuated** products only, in `MJy/sr`, one tensor per
  view: `(C=5, H=100, W=100)` `float32`, channel order `u, g, r, i, z`.
* The allowlist is a closed, versioned set of exactly 25 cells
  (`{view}_SDSS_{band}`); a missing cell aborts the galaxy instead of substituting
  another member, another galaxy or a dust-free image.
* Dust-free (`_nodust`) images are kept as `diagnostic_dustfree`, never as input.
* `stellarmass.fits`, gas/SFR/age/metallicity layers and every non-SDSS instrument are
  classified and excluded.
* The transform is applied at ingestion and only there; a test reconstructs the stored
  plane from the native FITS (block mean then x-mirror) and compares bit-for-bit at
  float32 tolerance.
* Dimensions, pixel scale (0.8 kpc), field of view (80 kpc), units, dust treatment,
  view identity, transform and provenance are all in the dataset manifest and in each
  galaxy's `provenance` block (member name + sha256 + BUNIT for all 25 inputs).

## G. Leakage prevention — Gate G: **PASS (4/4)**

* The skipping test is gone. `tests/test_leakage_control.py` now asserts, in ordinary
  CI with no archive and no credential, that the allowlist is closed and target-free,
  and that the committed archive inventory cannot map a target product onto an input
  cell. The archive-level sweep remains as an additional check when raw data is present.
* **All 294 members of all 128 archives are classified** — 37,632 members, zero
  unrecognised. The legacy parser's `unknown` bucket (237 members per archive) is fully
  resolved: 125 other-instrument broadband images, 70 `FO`/`EO` images (which need an
  angular-momentum axis) and 42 non-SDSS physical maps. Per-archive reconciliation:
  25 canonical inputs + 25 dust-free + 7 stellar-mass maps + 237 previously unknown = 294.
* Explicit input allowlist and explicit target source are both in the manifest; the
  loader cannot see `Sigma_star`, particle masses, `stellarmass.fits` or a target-derived
  orientation.
* Gates on the tensors: 128/128 galaxies, 640/640 view tensors, zero failures,
  `intensity_never_mass` recorded.

## H. Tensor dataset

| Item | Value |
| --- | --- |
| Schema | `cohort128-tensors/v1` (independent of the camera-contract version) |
| Data contract | `cohort128-data/v2` |
| View contract | `cohort128-views/published-los-v1` |
| Target contract | `cohort128-target/fov80-n64/v2` |
| Preprocessing | `cohort128-preproc/asinh-robust/v1` |
| Records | 128 `.npz` (one per galaxy) + `galaxies.jsonl` + `normalization.json` + `dataset_manifest.json` |
| Contents per record | 5 × `(5, 100, 100)` `float32` `MJy/sr`, 1 × `(64, 64, 64)` `float32` `Msun`, `meta` JSON with provenance |
| Size | 150.0 MB total, 1.15 MB median per galaxy |
| Identity | per-galaxy `tensor_sha256` over dtype/shape/bytes; archive sha256; member sha256 |
| Committed to Git | code, schema, manifests, checksums, per-galaxy member inventories — **not** the binaries |
| Binaries | CI artifact `cohort128-canonical-tensors`, 14-day retention |

The identity map answers `galaxy_id → partition → view_id → input member (+sha256) →
target source/contract → archive sha256`. Five views deliberately share one target
identity, and the reader rejects a galaxy whose tensor metadata disagrees with the split.

### Normalization (train-only)

Fitted on the 89 training galaxies only — 2,225 images (89 × 5 views × 5 bands) — and
applied unchanged to validation and test:

| band | asinh scale (MJy/sr) | centre | spread |
| --- | --- | --- | --- |
| u | 0.00470 | 0.0016 | 3.150 |
| g | 0.01800 | 0.0021 | 3.012 |
| r | 0.03080 | 0.0015 | 3.042 |
| i | 0.03940 | 0.0014 | 3.080 |
| z | 0.04760 | 0.0017 | 3.112 |

Transform: `f = asinh(x / scale_band)`, then `(f − centre_band) / spread_band`. Chosen
after inspecting the real distributions: intensities include zeros and negative values,
so a blind `log1p` is invalid; `asinh` is linear near zero, logarithmic in the bright
core and defined for every sign. No clipping; non-finite input is replaced by
0 `MJy/sr` (recorded as policy); the transform is analytically invertible
(`Normalization.invert`) and the round trip is tested. It is *not* a per-image
self-normalisation: a bright and a faint image map to different means.

## I. Tests and CI

* Full suite in CI: **575 cases, 558 passed, 17 skipped, 0 failed**; the 17 skips are
  the long-standing torch/Kaggle-dependent tests, and **no skip covers a mandatory
  contract** (`test_results.json`). Eight mandatory contract tests are asserted as
  executed.
* `tests/test_cohort_contract.py` (40 tests) runs with no archive and no credential: the
  split, the particle mask and units, fixed-domain and periodic voxelisation, exact
  boundary conservation, the published-angle view contract, image ingestion
  (band order, view identity, dust choice, unit enforcement, missing-member refusal,
  cross-galaxy refusal, unrecognised-member refusal), normalization (train-only,
  stability, isolation, sign handling, invertibility, fail-closed), dataset schema and
  refusals, and the leakage allowlist.
* CI architecture is unchanged in shape: no new workflow, still exactly **25**
  workflow inputs, the existing `cohort_count` sentinel now separates `128`, `forensic`
  and `loader`. The legacy acquisition job ignores the `loader` sentinel (it previously
  attempted an acquisition on it — fixed in `e58e719`). A re-dispatch resumes from the
  previous tensor artifact and rebuilds only galaxies that are missing or were built
  under another contract version.

## J. Readiness scorecard

`docs/evidence/cohort128_loader/readiness_scorecard.json` — verdict **NOT READY**.

| Gate | Status | Checks |
| --- | --- | --- |
| A — provenance and identity | PASS (carried) | not reopened |
| B — physical reference validity | PASS (carried) | not reopened |
| C — DR2 integrity | PASS (carried) | not reopened |
| D — geometry and scientific interpretation | PASS (carried) | not reopened |
| E — split integration | **PASS** | 5/5 |
| F — physical target, views, preprocessing | **UNVERIFIED** | 6/7 |
| G — leakage prevention and reproducibility | **PASS** | 4/4 |

The single non-passing check: *"the full 3D camera geometry is independently verified"*.
`UNVERIFIED` is not a pass, and a 2D image transform can never satisfy the 3D camera
requirement.

## K. Remaining scientific limitations

1. **Camera geometry is not verified.** Five published lines of sight plus a calibrated
   in-plane convention are a documented operational contract, not a measurement of the
   telescope-to-simulation mapping. Handedness, near/far, and the true image plane remain
   under-determined.
2. **Five projections do not determine a 3D field.** The dataset encodes the ill-posed
   problem; it does not solve it, and no uniqueness is claimed.
3. **The target is one 80 kpc cube.** 0.32 % (median) and up to 27.25 % of a galaxy's
   stars lie outside it; out-of-domain mass is reported, not modelled.
4. **The stored image resolution is 0.8 kpc.** The 8 × 8 area mean preserves surface
   brightness but removes structure below that scale; the native 800² products remain
   available from the archives.
5. **Attenuated products carry the SKIRT dust model.** Dust-free images exist as
   diagnostics but are not inputs; no radiative-transfer assumption is tested here.
6. **No observational validation** is claimed or possible from this cohort: agreement
   with SKIRT/SDSS-like products of the same simulation is a consistency check.
7. **The view contract's calibration galaxies are reserved**, so the roll/parity numbers
   were never fitted on the 128; that is a strength for the split, but it also means the
   calibration's own uncertainty is inherited uncorrected.

## L. Next justified action

Recommend a **separate, explicitly authorised training-preparation mission** — and do
not start it here. It should:

1. Freeze the delivered dataset artifact (or rebuild it by digest) and record its sha256
   set in the model's config.
2. Decide, in writing, what the model is allowed to assume about the camera: either
   train with the documented, weakly-informative view contract and report camera
   ambiguity as a limitation, or commission an independent geometry verification
   (Outcome B path) before any training claim.
3. Re-run `scripts/audit/cohort128_readiness.py --loader` and require Gate F to move from
   `UNVERIFIED` to `PASS` — by evidence, not by editing the gate.
4. Only then touch architecture, losses or optimisers. Nothing in this mission changes
   GCBP-U/R1/R2, parameter counts, objectives or projection losses.

**No training was performed in this mission, and none is authorised by it.**
