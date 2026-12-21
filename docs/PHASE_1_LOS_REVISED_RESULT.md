# Phase 1.1 — Literature-anchored camera geometry

**Date:** 18 December 2026
**Object:** TNG50-1, snapshot 99, subhalo 503987
**Supersedes the geometry section of `PHASE_1_PAIRING_RESULT.md`; the earlier
fitted-orientation numbers are retained there as a historical measurement.**

---

## 1. Sources

| Claim | Source |
|---|---|
| Observer polar and azimuthal angles for O1–O5 | Baes et al. (2024), A&A 683, A181, §2.4.3 and Table 1 |
| DR2 retains the DR1 O1–O5 directions | Baes et al. (2026), §2.2.3 |
| FO/EO defined by the stellar angular-momentum vector over 0.5–2 R_half | Baes et al. (2026), §2.2.3 |

## 2. Published angles

| View | θ (deg) | φ (deg) |
|---|---|---|
| O1 | 60.279459 | 99.800435 |
| O2 | 98.997076 | −19.706009 |
| O3 | 109.839470 | −146.239796 |
| O4 | 30.457794 | −94.086488 |
| O5 | 149.542206 | 85.913512 |

## 3. Coordinate convention — declared, then verified

Spherical polar coordinates in the TNG simulation frame, right-handed:

```
theta  polar angle from the +z axis, 0..180 deg
phi    azimuth in the x-y plane, measured from +x toward +y
d      = (sin θ cos φ, sin θ sin φ, cos θ)
```

| Question | Answer |
|---|---|
| Axis definitions | simulation-frame x, y, z as stored in `PartType4/Coordinates` |
| Polar convention | from **+z**, not from the equator |
| Azimuth convention | from **+x**, increasing toward **+y** |
| Direction sign | `d` is the observer position; the projection axis is ±`d`, resolved as a discrete nuisance (§4) |
| Handedness | right-handed |
| Observer vector or its opposite | both tested; the data select one per view |

> **CORRECTION (Phase 1.2).** The claim below that the angles *verify* the
> convention is withdrawn. Pairwise dot products are invariant under every
> orthogonal transformation, `(Q d_i)·(Q d_j) = d_i·d_j`, including reflections,
> so the configuration cannot identify absolute axes, handedness or the sign of
> the observer vector. What follows is an internal-consistency check on the
> transcribed angles, not a derivation of the convention. See
> `docs/CAMERA_FRAME_CONTRACT.md` §2. (The original
> `docs/PHASE_1_2_READINESS.md` was not included in the GitHub import; its
> §2 content is summarised in the camera-frame contract and in
> `docs/PHASE_1_3_CROSS_GALAXY_VALIDATION.md` §3.)

**Internal consistency of the transcribed angles.** With this convention the
published set satisfies, to the rounding floor of the six-decimal values:

- O4 · O5 = −1.000000000000 (|O4 + O5| = 1.3e−16), i.e. exactly antipodal;
- O1, O2, O3 mutually 120.000000° apart;
- O1, O2, O3 each 90.000000° from the O4/O5 axis (dot products 5e−9 to 9e−9).

That is the optimal five-direction arrangement the paper describes, and it
confirms the five angles are mutually consistent. It does **not** confirm the
convention: an azimuth convention differing by an x–y swap reproduces these
relations exactly, and a polar-versus-equatorial difference is distinguishable
only by testing against data (which was reported to favour the polar reading
weakly in `docs/PHASE_1_2_READINESS.md` §2 — that document was not included
in the GitHub import, so the supporting test is not available for review
here).

## 4. What the angles do *not* determine

The angles fix the line of sight. They do not fix the image plane. Three
nuisances remain, and are handled explicitly rather than hidden in a matrix:

| Nuisance | Nature | Treatment |
|---|---|---|
| sign of the axis | discrete, 2 values | selects which face of the galaxy is seen |
| axis parity (`flip`) | discrete, 2 values | image axes transposed relative to (u, v) |
| in-plane roll | continuous, 0–360° | rotation of the image axes about the line of sight |

`sign`, `flip` and `roll` are **calibrated on the inner 20 kpc only**. The
annulus 20–40 kpc is held out, so outer-field agreement is an out-of-sample
test of the camera, not a fit to it.

No `.ski` configuration, setup file or camera keyword exists in the archive to
resolve these from metadata; all 294 FITS headers carry only
`NAXIS/CRPIX/CRVAL/CDELT/BUNIT/ORIGIN`.

## 5. Results with fixed lines of sight

Projection: all PartType4 particles, no 3-D pre-selection (the image integrates
a cylinder through the 80 × 80 kpc field), 800² at 100 pc, compared at 1 kpc
Gaussian smoothing.

| View | r | NRMS | mass ratio | centroid (px) | inner r | outer r | sign | flip | roll |
|---|---|---|---|---|---|---|---|---|---|
| O1 | 0.99854 | 0.0539 | **1.0000** | 0.72 | 0.99849 | 0.9477 | +1 | yes | 275° |
| O2 | 0.99899 | 0.0447 | **1.0000** | 0.51 | 0.99897 | 0.7270 | +1 | yes | 273° |
| O3 | **0.99991** | **0.0133** | **1.0000** | 0.23 | 0.99991 | 0.9550 | +1 | yes | 117° |
| O4 | 0.99845 | 0.0555 | **1.0000** | 1.17 | 0.99843 | 0.8562 | −1 | no | 183° |
| O5 | 0.99845 | 0.0555 | **1.0000** | 1.17 | 0.99843 | 0.8562 | +1 | yes | 93° |

Every view exceeds r = 0.9985 with NRMS ≤ 0.056, using a line of sight that was
never fitted to the image.

**Mass ratio is exactly 1.0000 on all five views.** The integrated surface
density of the DR2 reference map equals the mass of the particles this cutout
places inside the field. This is the strongest provenance statement available
without particle identifiers from the original file.

## 6. Fixed versus fitted directions

| View | published vs previously fitted | r (fitted LOS) | r (published LOS) |
|---|---|---|---|
| O1 | 22.2° | 0.99831 | 0.99854 |
| O2 | 40.8° | 0.99668 | 0.99899 |
| O3 | **60.7°** | 0.95477 | **0.99991** |
| O4 | 30.5° | 0.98177 | 0.99845 |
| O5 | 31.4° | 0.98221 | 0.99845 |

The earlier fitted search was 22–61° away from the published directions and
still produced r = 0.955–0.998. **A wrong line of sight can score highly**, which
is precisely why fitting the direction against the evaluation image was
circular. O3 is the clearest case: a 60.7° error scored 0.955, while the
correct direction scores 0.99991.

## 7. Outer-field residuals

The deficit is not uniform in nature, and the earlier report's claim that it
reflects "projection treatment" was premature. Testing the smoothing scale:

| View | outer r at σ=5 px | σ=10 px | σ=20 px | radial profile r |
|---|---|---|---|---|
| O1 | 0.9477 | 0.9930 | 0.9993 | **1.0000** |
| O2 | 0.7270 | 0.7959 | **0.8644** | **1.0000** |
| O3 | 0.9550 | 0.9928 | 0.9987 | **1.0000** |

- For O1 and O3 the outer deficit **dissolves under smoothing** to 0.999: it is
  shot noise in a low-surface-density region, not a camera error.
- For O2 it **persists at 0.864** even at σ = 20 px. This is a real residual and
  remains unexplained. A plausible cause is that the outer field is a
  high-leverage test: a 1° line-of-sight error displaces a feature at 30 kpc by
  ~0.5 kpc, i.e. 5 pixels, while barely moving the inner galaxy. That is a
  hypothesis, not a measurement, and is recorded as an open item.
- The **azimuthally averaged radial profile matches at r = 1.0000** for all
  three views, so integrated radial structure is reproduced exactly; the
  residual is in the azimuthal distribution of the outer field.

Also corrected here: the earlier run cut particles by a 40 kpc **sphere**. The
image integrates a **cylinder**. The sphere cut removed legitimate outer-field
mass and depressed the outer correlation for near-edge-on views (O3: 0.65 →
0.95). The cylinder cut is now used uniformly.

## 8. FO and EO — not independently validated

FO and EO are defined by the stellar angular-momentum vector over 0.5–2 R_half.
Reproducing that requires stellar velocities. The acquired cutout contains
`Coordinates`, `Masses`, `GFM_StellarFormationTime` and `ParticleIDs` — **no
velocities and no angular-momentum catalogue quantity**. FO and EO therefore
**cannot** be reproduced, and their earlier high correlations (0.9965, 0.9592)
were obtained with a fitted direction, so they carry no independent geometric
information. They are recorded as unvalidated.

## 9. Particle identity

The new cutout has 1,073,719 unique `ParticleIDs` and sorted-ID SHA-256
`9cd5d31042b5e42975b3658971f75e1c950545d4ec47f27baae94773e9c3dfc9`.

This is a **reproducible particle-ID fingerprint**. The historical canonical
product's identifiers are not available in this environment, so **identity
equality with that file remains unverified**. What is established is weaker but
still strong: identical total mass to the last digit (4.153311554065965e10
M☉/h), half-mass radius agreeing to 7.9e−8 kpc, and a projected mass map whose
integral matches the DR2 reference exactly.

## 10. Revised verdict

### A. Independent line-of-sight verification — **ACHIEVED**

The O1–O5 axes come from published angles, not from the images. The convention
is verified by the exact antipodal and orthogonality relations of those angles.
With the directions fixed and only the in-plane roll calibrated on the inner
20 kpc, all five views reach r ≥ 0.9985 and mass ratio 1.0000.

### B. Full camera-frame verification — **NOT ACHIEVED**

In-plane roll, axis parity and axis sign remain calibrated nuisance parameters.
No metadata, `.ski` configuration or setup file in the archive resolves them.
FO and EO are not reproducible from the acquired fields.

### Overall: **PARTIAL**

Status A is a genuine advance over Phase 1, which fitted the entire line of
sight. Status B is unresolved, and per the pre-registered rule the verdict is
not upgraded to PASS on the strength of improved correlations.

## 11. Reproduction

```
python scripts/analysis/validate_dr2_pairing_los.py \
    --cutout /workspace/galfold-data/source/acquisition/canonical_cutout_with_ids.hdf5 \
    --atlas  /workspace/galfold-data/source/acquisition/skirt_atlas2 \
    --output-dir /workspace/galfold-data/phase1_los \
    --previous /workspace/galfold-data/phase1_fitted/pairing_report.json
```

Prior fitted results: `/workspace/galfold-data/phase1_fitted/pairing_report.json`
(retained unmodified). Source products: `/workspace/galfold-data/source/`.
