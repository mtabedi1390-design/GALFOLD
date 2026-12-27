# Stage 3 — stellar-mass reconciliation, star-only reference maps, camera calibration

Remote HEAD at time of writing: the commit carrying this report. Evidence artifacts carry SHA-256
in `docs/evidence/r2_camera_audit/r2_camera_contract.json`.

## 1. PartType4 semantics and the old 1.48 discrepancy

Cutouts were requested as `stars=Coordinates,Masses,GFM_StellarFormationTime,ParticleIDs` from
`cutouts.subhalo`, authenticated with the documented header (value never logged).

| galaxy | role | N_stars | N_wind | M_star [Msun] | M_wind [Msun] | wind frac | M_star/M_cat | N/len_stars |
|---|---|---|---|---|---|---|---|---|
| 208816 | cal | 164577 | 0 | 9.399e9 | 0 | 0.000 | 1.0000 | 1.0000 |
| 601997 | cal | 254143 | 0 | 1.473e10 | 0 | 0.000 | 1.0000 | 1.0000 |
| 544697 | cal | 611742 | 0 | 3.676e10 | 0 | 0.000 | 1.0000 | 1.0000 |
| 208818 | cal | 144296 | 0 | 8.378e9 | 0 | 0.000 | 1.0000 | 1.0000 |
| 582137 | cal | 346718 | 55 | 2.062e10 | 4.56e6 | 2.2e-4 | 1.0000 | 0.9998 |
| 184935 | cal | 1416133 | 0 | 8.221e10 | 0 | 0.000 | 1.0000 | 1.0000 |
| 63891 | val | 207068 | 0 | 1.158e10 | 0 | 0.000 | 1.0000 | 1.0000 |
| 63871 | val | 477760 | 0 | 2.714e10 | 0 | 0.000 | 1.0000 | 1.0000 |
| 418335 | val | 3200810 | 67 | 1.847e11 | 5.98e6 | 3.2e-5 | 1.0000 | 1.0000 |
| 610988 | val | 215702 | 0 | 1.299e10 | 0 | 0.000 | 1.0000 | 1.0000 |

**The old 1.48 ratio was an error in our own reconciliation, not physics.** The catalogue returns
masses in 1e10 Msun/h; the previous comparison divided the particle side by h but not the catalogue
side, producing exactly 1/0.6774 = 1.476. After applying the documented conversion to both sides,
stellar particle mass equals `mass_stars` to four decimal places in all ten galaxies, and particle
counts match `len_stars`.

Wind-phase particles are almost absent from these subhalo cutouts (0 in eight galaxies, 55 and 67 in
the other two; wind fractions ≤ 2.2e-4). Wind mass cannot explain the historical discrepancy, and
nothing was widened to make the numbers agree. For 582137 and 418335 the wind mass agrees with the
catalogue `windmass` field to 0.9997 and 0.9994.

## 2. Star-only reference maps

Population B (formation time > 0) was projected with CIC mass assignment onto 800×800 maps of
100 pc pixels spanning 80 kpc, from SubhaloPos with periodic wrapping using the header BoxSize.
50 projections (10 galaxies × O1–O5). Units are Msun/pixel for the accumulation and Msun/kpc² for
surface density; these are mass maps, not MJy/sr intensities.

- Maximum conservation residual across all 50 projections: **4.28e-5** (CIC rounding); most are 1e-16.
- Stellar mass fraction inside the field: 0.899–1.000.
- Projection matrices, determinants (all +1), LOS vectors and per-map SHA-256 are recorded.

Conservation is a projection accounting identity. It is not evidence of correct orientation.

## 3. Camera calibration and independent validation

Search space: 2 axis orders × 2 parities × 72 roll steps (5°) = **288 hypotheses**, evaluated on the
six calibration galaxies over O1–O4 using the dust-free r band. Selection metric: mean Pearson
correlation. Frozen before the validation galaxies were scored.

- Selected hypothesis: axis 0, parity −1, roll 0°, calibration mean **0.9709**
- Validation (4 galaxies, no refit): **0.9804**, transfer gap **−0.0095** (validation slightly higher)
- Per-galaxy validation: 63891 0.9994, 63871 0.9948, 418335 0.9947, 610988 0.9325
- Per-galaxy calibration: 0.9283–0.9945; leave-one-out range 0.9662–0.9794 (no single galaxy drives the fit)
- Oracle upper bound on validation (diagnostic only): 0.940–1.000

**Critical caveat — the fit is degenerate.** The margin to the runner-up is exactly 0.0: the second
hypothesis (axis 1, parity +1, roll 90°) is the same linear map written differently. Axis order,
parity and roll therefore form an equivalence class and are **not separately identifiable** from this
data. Report them as one combined transformation, never as three measured properties.

Correlation is a structural diagnostic. A high value does not prove registration, and optical
intensity is not calibrated stellar mass.

## 4. O4/O5 antipodal control

For a fixed reference axis the bases satisfy B(O5) = [−u4, +v4, −n4], which predicts the pixel
relation **x5 = −x4, y5 = y4**. Measured mirror-x correlation is **1.000000 in all ten galaxies**
(mean 1.000000), confirming the basis construction exactly. Direct O4/O5 correlation varies
(0.838–0.994), which is the expected near/far asymmetry of the map, not a depth measurement.

Consequently the mass projection is symmetric under LOS reversal and the **LOS sign remains
unresolved**. Dust attenuation was not shown to break the symmetry, so no signed LOS convention is
claimed.

## 5. WCS and centering

CUNIT1/2 = pc, CDELT1/2 = 100, CRPIX1/2 = 400.5, CRVAL 0, **CTYPE1/2 absent**. Physical scale and
FOV are provisionally supported; the absence of CTYPE means no declared image plane, so axis
semantics are not inferred from it. Centering uses SubhaloPos; equality with the DR2 image centre is
not established and offsets are not yet measured.

## 6. Tests

`tests/test_stage3_semantics.py` runs in CI before the pipeline. It asserts that zero and negative
formation times are wind (never stars), that the mass decomposition is exact, that units match the
documented conversion, that bases are orthonormal with determinant +1, that the O4/O5 mirror
prediction holds to 1e-6 on synthetic particle sets, that only in-field mass is conserved, that
periodic wrapping works, that the hypothesis count is computed (288), and that tracebacks are
scrubbed of the credential.

## 7. Remaining uncertainties

1. Axis order, parity and roll are degenerate — unresolved individually.
2. LOS sign unresolved (symmetry forbids it from mass maps; dust not proven to break it).
3. DR2 image centre versus SubhaloPos offset not measured.
4. CTYPE absent, so axis semantics rest on convention only.
5. Ten-galaxy audit cannot support population claims; the R2 target stays ≥128 galaxies.
6. `geometry_verified` stays **false**; projection losses stay disabled.
