# R2 camera audit — Stage 3E report

Verdict: **PARTIAL**. One operational camera convention is now supported by ten
galaxies and by both statistics and algebra; a quantified, non-blocking ambiguity
remains, and the WCS axis semantics are still undocumented.

## Provenance

| item | value |
|---|---|
| branch / remote HEAD | `arena/25e818cd-galfold`, HEAD as pushed (see git log) |
| evidence run | `52001809087`, head_sha `6791555`, **success**, CI tests **66 passed** |
| earlier successful run | `52000951243`, head_sha `45a94be` (parity + band diagnostics) |
| instrumented failure | `52000215231`, head_sha `5d6598d` — see section 1 |
| base commit | `62d3a29` |
| artifact sha256 | `4780703b838bfea3a02ecf21a6a3b3a2eb508f1855bf1b17fe063f4a67b2db6d` |
| frozen split | calibration `208816, 601997, 544697, 208818, 582137, 184935`; validation `63891, 63871, 418335, 610988` |

## 1. The outstanding CI failure, resolved

`5f9e75c` failed the test step; the runner logs live in blob storage this
environment cannot reach, so the step now tees its output to
`docs/evidence/r2_camera_audit/pytest_stage3d.log` and the existing `always()`
evidence step publishes it.

The recorded failure was:

```
FAILED tests/test_stage3d_integration.py::test_recovers_the_planted_mirror
assert mirrored["best"]["parity"] == -1   ->  assert 1 == -1
```

The test asserted a **parameter label**. In CI the fit returned `parity 1` at the
same score 0.999886 as the locally observed `parity -1`: labels tie, exactly as
the Stage 3D report documents, so the test contradicted the finding it was meant
to protect. It now asserts the score and the matrix. CI then passed 66/66 on
`45a94be` and again on `6791555`.

## 2. Why 288 candidates collapse to 144 matrices

Measured, not assumed. `effective_matrix` composes R(-roll) with a flip and a
transpose. Since the transpose and x-flip of an image together equal a rotation by
-90 degrees in image space,

  (axis=0, parity=+1, roll=t)  ==  (axis=1, parity=-1, roll=t-90)

for every t, verified over all 288 labels to 1e-9. Every matrix therefore has
exactly two label preimages, giving **144 distinct matrices**, class sizes `{2}`.
This is exact algebra, not quantisation: 72 distinct rolls produce 72 distinct
matrices, and 5-degree steps survive (a roll of 5 degrees is not a right angle).

Stage 3C's "144 classes of size 2" was correct. My Stage 3D claim of "8 matrices
(D4)" was **wrong**: it came from a diagnostic loop that sampled only rolls
0/90/180/270.

## 3. The matrix was the transpose of the operation actually scored

`apply_hypothesis` transposes, mirrors x, then rotates; `rotate` maps coordinates
through `[c, s; -s, c]`, so the image-space rotation is R(-roll). The classing
matrix used R(+roll) — the transpose of the scored operation.

Consequence: the candidate *family* is the same 144 matrices, so **no score
changed**, but every label→matrix association was inverted. That is the real
origin of the "x-flip vs y-flip" ambiguity reported at Stage 3D: the label
`(1,1,90)` and the label `(0,-1,0)` are the *same* operation, and under the
corrected matrix both are the x-mirror `[[-1,0],[0,1]]`.

Verified against the rendered operation on coordinate-coded ramps to 1e-16 for all
28 probed label/roll combinations (`tests/test_stage3e_transform_algebra.py`).

## 4. Signed-gradient analysis (run `52001809087`)

| statistic | calibration | validation |
|---|---|---|
| magnitude correlation | **0.999983** | **0.999993** |
| direction, magnitude-weighted | **0.999985** | **0.999994** |
| direction, unweighted | 0.688628 | 0.855181 |
| direction, 3-sigma noise-gated | 0.578826 | 0.776387 |
| corr of signed x-component | 0.999963 | 0.999987 |
| corr of signed y-component | 0.999968 | 0.999987 |
| sign agreement, unrestricted | 0.791896 | 0.878155 |
| sign agreement, noise-gated | 0.719608 | 0.823551 |

Interpretation: the signed components agree almost perfectly in a
variance-weighted sense, and so does direction once weighted by `|g_m||g_s|`. The
unweighted and noise-gated means are dominated by the many cells that carry almost
no gradient, where azimuth is ill-conditioned; the outer-annulus noise floor is so
low (~1e-6 relative) that a 3-sigma gate still admits those cells. All four
statistics are reported; none is substituted for another.

Per-galaxy calibration values (view O1): corr_mag 0.999954–0.999999,
weighted direction 0.9999+, orientation support 0.30–0.42 of the frame.

## 5. Is the mirror axis identifiable?

Yes within this sample, and the mechanism for the small margin is measured rather
than assumed:

| quantity | calibration | validation |
|---|---|---|
| galaxies preferring frozen x-mirror | **6/6** | **4/4** |
| mean gap to 180-degree partner | 0.009181 | 0.020138 |
| minimum gap | 0.002213 | 0.003508 |
| median 180-degree self-symmetry of the published map | **0.990066** | — |

The published `Sigma_star` maps are ~99% self-symmetric under a 180-degree
rotation, so the x-flip and the y-flip (which differ by exactly that rotation)
necessarily score within ~0.009 of each other. All ten galaxies nonetheless agree
on the sign, which is what makes the axis identifiable at the sample level rather
than a coin flip between two equal candidates.

The diagnostic was validated in both directions on synthetic data: asymmetric
morphology is called identifiable (6/6), antipodal symmetric morphology is called
**not** identifiable.

## 6. Statistical robustness

- **Bootstrap**, 2000 galaxy-level resamples (pixels are never treated as
  independent): calibration mean 0.999982, sd 7e-06, 5–95% [0.999971, 0.999992].
- **Margin**: 5–95% [0.000837, 0.001089], never at or below zero; point value
  0.000965. The margin is ~60x the galaxy-to-galaxy score sd (1.6e-05).
- **Win frequency** for `[[-1,0],[0,1]]`: **1.0**. Runner-up classes are 5-degree
  rotated mirrors at 0.999017 and 0.999005.
- **LOOCV**: 6/6 folds retain the same matrix. Labels vary across folds —
  `(0,-1,0)` in five folds, `(1,1,90)` in one — which is the documented 2-to-1
  label redundancy, not instability. `margin_to_next_params` is 0.0 for exactly
  that reason and should not be read as evidence.
- **Sensitivity**: full, inner 50% and inner 40% masks all give 0.999982–0.999986
  under central and Sobel operators and both normalisations; the outer annulus
  falls to 0.484548 because it is noise.
- **Controls**: radial-only 0.687620 / 0.640291; residual 0.999958 / 0.999984;
  mismatched galaxy 0.917331 / 0.919845.

## 7. Optical registration and bands

Unchanged and reproduced in this run: g 0.941723/0.969168, r 0.970887/0.980373,
i 0.976956/0.982916 dust-free; g 0.903745/0.934864, r 0.937025/0.958624,
i 0.950894/0.967567 attenuated.

Band-resolved signed gradients (calibration, magnitude / weighted direction
unavailable per band / corr_gx / corr_gy): g_nodust 0.965664 / 0.945616 / 0.949687;
r_nodust 0.982432 / 0.971536 / 0.974417; i_nodust 0.986156 / 0.977625 / 0.980103;
attenuated variants 0.905838, 0.937944, 0.952753. The same frozen transform works
in all six; g < r < i and dust-free > attenuated in every pairing.

Optical MJy/sr intensities remain a structural cross-check only, never a calibrated
stellar mass.

## 8. Centring and WCS

Centring is unchanged: 50 maps, mean (0.069, 0.003) px, max 0.649 px, i.e.
<0.7 px on a 1 kpc/px grid. This is shared-pipeline self-consistency, not
independent observation, and stays **provisional**.

`CUNIT`/`CDELT` give the physical scale (0.1 kpc/px native, 1.0 kpc/px
downsampled; 80 kpc field). `CTYPE`/axis-order semantics remain **unresolved**.
This does not affect the relative operation, which is measured entirely in image
space, but it prevents a claim of independent geometric verification.

## 9. Property status

| property | status |
|---|---|
| observer directions O1–O5 | documented |
| signed LOS (camera forward = -v_obs) | documented-derived |
| effective image-plane matrix `[[-1,0],[0,1]]` | empirically supported (10/10 galaxies) |
| axis/parity/roll labels | documented non-blocking (2 labels per matrix) |
| pixel scale, FOV | documented-derived |
| centring | provisional |
| O4/O5 antipodal | documented |
| optical registration, six bands | supported |
| gradient magnitude | supported |
| gradient direction (magnitude-weighted) | supported |
| WCS axis semantics | unresolved |

`operational_camera_frozen = true` (the matrix is usable);
`geometry_verified = false`; projection losses remain disabled.

## 10. Verdict and readiness

**PARTIAL.** The geometry is now internally coherent and reproducible: one matrix,
derived from the implementation, verified against the rendered operation, supported
by 10/10 galaxies, stable under 2000 galaxy-level resamples and LOOCV, and
consistent across six optical bands. The residual ambiguity is quantified rather
than mysterious — the maps are 180-symmetric to 99%, so the mirror decision rests
on the remaining 1%, decided consistently by every galaxy but with a small margin,
and the sample shares one pipeline.

R2 is cleared to **acquire** the 128-galaxy cohort with the transform frozen and
the parity test pre-registered as an acceptance criterion. It is **not** cleared to
enable projection-based losses or training, and `geometry_verified` stays false
until an independent orientation witness or documented WCS semantics exist.
