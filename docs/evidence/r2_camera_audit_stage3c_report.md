# Stage 3C — optical registration and final camera contract

## Effective transformation (sign preserved)
288 parameter combinations canonicalise to **144 distinct 2x2 matrices** with the sign retained; every
class has exactly two parameterisations, and 144 of 144 matrices are reachable by more than one axis
label, so axis order is **never** identifiable. Both chiralities occur (det {+1,-1}). Selected matrix
[[-1,0],[0,1]], det -1, calibration 0.999982, validation 0.999991, margin 0.000965.

## Signed LOS convention
`v_obs = (sin t cos p, sin t sin p, cos t)` reproduces the implemented LOS up to its sign, to 3e-5:
dot(-v_obs, LOS) = +1.000028, +1.000032, +0.999966, +0.999989, +0.999989 for O1..O5; O4.v_O5 = -1.000000.
Camera forward is therefore **-v_obs**. This defines the lifting convention; it does **not** establish
front/back asymmetry, which stays unresolved.

## Corrected optical selection
Members are now classified from the actual archive listing rather than constructed: instrument, quantity,
view and dust variant are parsed, physical maps are separated from optical intensities, zero-padded
identifiers are handled, and unrecognised names are excluded (regression tests cover all cases).
Previous null band columns were a lookup defect, not a measurement of zero.

## Optical registration (10 galaxies, frozen 6/4 split, no refit)
| variant | calibration | validation |
|---|---|---|
| g dust-free | 0.941723 | 0.969168 |
| r dust-free | 0.970887 | 0.980373 |
| i dust-free | 0.976956 | 0.982916 |
| g attenuated | 0.903745 | 0.934864 |
| r attenuated | 0.937025 | 0.958624 |
| i attenuated | 0.950894 | 0.967567 |

Scores rise monotonically with wavelength and dust-free exceeds attenuated in every band, as expected
for reddening. Validation is marginally above calibration in all six columns.

Diagnostics against the published stellar-mass reference: raw 0.999982,
radial-only model 0.68762, non-axisymmetric residual
0.999958 (calibration); mismatched-galaxy control
0.917331. The transform's advantage therefore survives removal of
radial structure. Spatial-gradient agreement produced **no value** in this run and is recorded as unverified.

## Centring
50 maps: mean offset [0.069, 0.003] px, maximum 0.649 px. No global or per-galaxy
correction required; the comparison is same-pipeline, so it is recorded as provisional.

## Verdict
PARTIAL. geometry_verified remains **false**; projection losses remain disabled.
