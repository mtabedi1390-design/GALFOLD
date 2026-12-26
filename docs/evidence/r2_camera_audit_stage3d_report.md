# R2 camera audit — Stage 3D report

Status: **PARTIAL**. Gradient magnitude agreement is now measured; gradient orientation,
transform sign/topology and the CI verification of the final code remain unresolved.

## Provenance

| item | value |
|---|---|
| base commit | `62d3a29` |
| evidence run | `51995776067`, head_sha `0404fa70816f5d63b0d94c1092dec1c6ac1d8e99`, success |
| test step of that run | success (Stage 3B job: steps 5, 7, 8 all success) |
| superseded run | `51994770253` on `17de774` failed at the numeric step |
| latest run | `51996931661` on `5f9e75c` **failed at the unit-test step** — no new evidence |
| artifact | `docs/evidence/r2_camera_audit/stage3b_parttype4_vs_sigmastar.json` |
| local test status | 44 passed (numpy 2.4.6 venv, same three files CI runs) |

## Root cause of the null gradient result

Four distinct defects, in the order they were found; each earlier claim is corrected here.

1. **The metric did not exist on the branch.** The artifact had no `gradient_agreement` key at
   all. My earlier statement that "the metric returned no value" was true but misleading: the
   code had never landed, because an insertion silently no-op'd on a stale file. An absent key
   is not an empty computation, and the artifact was the only honest witness to that.
2. **Bare `norm()` → NameError.** `r2_stage3b_crossvalidation.py` imports the orchestrator as
   `O`; `norm` exists only as `O.norm`. Every per-galaxy comparison raised, and the guard
   recorded nothing useful.
3. **`radial_baseline` deleted by my own patch.** A block replacement removed the helper; the run
   on `17de774` died with `NameError: radial_baseline`. This was found in seconds once the
   comparison stage could be executed locally, instead of one 7-minute cycle per guess.
4. **Two statistical defects, found only by running real data:** the class key used
   `abs(matrix)`, collapsing a mirror into the identity; and the orientation gate was
   relative to each map's peak, which on a centrally peaked profile retains 0.28–1.17 % of
   cells, so orientation was never measurable.

## What is evidenced (run `51995776067`, head_sha `0404fa7`)

Frozen 6/4 split unchanged: calibration `208816, 601997, 544697, 208818, 582137, 184935`;
validation `63891, 63871, 418335, 610988`. Validation galaxies were never used to select anything.

**Gradient magnitude agreement** (PartType4 mass map vs published `Sigma_star`, frozen transform):

| split | mean corr | sd | view-comparisons | galaxies | failures |
|---|---|---|---|---|---|
| calibration | 0.999983 | 1.9e-05 | 24 | 6 | 0 |
| validation | 0.999993 | 7e-06 | 16 | 4 | 0 |

Per-galaxy `O1`: 0.999992, 0.999954, 0.999992, 0.999976, 0.999996, 0.999999 (calibration);
0.999994, 0.999997, 0.999998, 0.999980 (validation). Valid-pixel fraction 1.0 everywhere.

**Gradient orientation**: `null` in this run, with `orientation_pixel_fraction` 0.0028–0.0117 —
i.e. the peak-relative gate starved the measurement. Reported as unavailable, never as zero.
The percentile gate that fixes this is implemented and unit-tested but has no CI evidence yet.

**Operator sensitivity (calibration)**: central/sum 0.999983, Sobel 3x3/sum 0.999994,
central/peak-normalised 0.999983. The score is not an artefact of the operator or the
normalisation.

**Galaxy-level bootstrap** (1000 draws, resampling unit = galaxy): mean 0.999982, sd 7e-06,
percentiles [0.999971, 0.999983, 0.999992]; margin percentiles [0.000855, 0.000961, 0.001089];
frozen-class win rate 1.0 — **under the old `abs()` classing**. Because resampling only six
galaxies cannot represent population variability, this measures sensitivity within the sample,
not generalisation to new galaxies.

**Leave-one-calibration-galaxy-out**: 6/6 folds retained the frozen class under `abs()` classing,
with `margin_to_next_params = 0.0` in every fold — the margin was between *labels*, which tie
exactly when they share a matrix. This is the first sign that the reported margin was mis-specified.

**Spatial-mask sensitivity (calibration)**: full, inner 50 % and inner 40 % masks all give
0.999982–0.999986; the outer annulus (r > 40 px, outside the stellar body) falls to 0.4845.
The agreement is carried by the inner map, as expected, and the metric is not driven by the
outer noise floor.

**Optical registration, reproduced (not copied)**: g 0.941723/0.969168, r 0.970887/0.980373,
i 0.976956/0.982916 dust-free; g 0.903745/0.934864, r 0.937025/0.958624, i 0.950894/0.967567
attenuated (calibration/validation). Monotonic g<r<i; dust-free above attenuated in all six.
Identical to Stage 3C, now re-derived in this run.

**Centring**: 50 maps, mean (0.069, 0.003) px, max 0.649 px — unchanged, and still
shared-pipeline self-consistency rather than independent observation.

**Controls**: radial-only 0.687620 (cal) / 0.640291 (val) vs residual 0.999958 / 0.999984;
mismatched-galaxy 0.917331 / 0.919845.

## Structural correction to Stage 3C

288 parameter labels map to only **8 distinct sign-preserving matrices** (the D4 group), and the
`abs()` key collapsed identity, x-mirror, y-mirror and 180-degree rotation into one class.

- Run `0404fa7` selects `axis=1, parity=1, roll=90` → matrix `[[1,0],[0,-1]]` (y-flip), score 0.999982.
- Stage 3C reported `[[-1,0],[0,1]]` (x-flip) at the same score 0.999982.

Two different mirror axes cannot both be the transformation at the same score; the arbitration
between them is the quantity the margin was supposed to measure, and under `abs()` classing it was
invisible. On synthetic data with a planted mirror, sign-preserving classing splits the bootstrap
0.536/0.464 between the two mirror classes and the calibration margin collapses to 0.0. The
correct reading is that **the mirror axis is not robustly determined by this evidence**, and the
0.000965 margin does not establish it.

## Property status

| property | status | basis |
|---|---|---|
| observer directions O1–O5 | documented | TSA DR2/DR1 angles |
| signed LOS (camera forward = −v_obs) | documented-derived | per-view identity ~3e-5, O4·O5 = −1 |
| effective matrix | supported in score, sign unresolved | 0.999982 / 0.999991 |
| axis/parity/roll labels | unresolved (non-identifiable) | 288 labels → 8 matrices |
| pixel scale / FOV | documented-derived | 0.1 kpc/px, 80 kpc |
| centring | provisional | self-consistency only |
| O4/O5 relationship | documented | antipodal |
| optical registration | supported | six bands, two splits |
| gradient magnitude | supported | 0.999983 / 0.999993 |
| gradient orientation | unresolved | gate starved in the evidenced run |

`geometry_verified` remains **false**; projection losses remain disabled.

## Open blockers

1. **CI test step failure on `5f9e75c`** (`51996931661`): the three test files pass locally
   (44 passed) but fail in CI. Actions logs are unreachable from the sandbox, so the failing
   case is not yet identified. Until it is, the percentile-gate orientation numbers and the
   sign-preserving class statistics have no CI evidence.
2. **Mirror-axis determination**: needs an independent discriminator, not a wider tolerance.
3. **WCS/CTYPE**: image-plane semantics remain provisional; `CUNIT`/`CDELT` alone do not
   establish axis orientation.

## Verdict

**PARTIAL.** The gradient diagnostic now exists, is tested for rejection, and produces real
numbers for magnitude agreement that survive operator, normalisation and inner-mask variation.
It also destroyed the confidence of the earlier margin: the transform's mirror axis is not
established, and Stage 3C's "144 distinct matrices" was an artefact of a sign-collapsing key.

R2 is **not ready for the 128-galaxy cohort**: the matrix sign is unresolved, orientation is
unmeasured, WCS remains provisional, and the final code has not passed CI.
