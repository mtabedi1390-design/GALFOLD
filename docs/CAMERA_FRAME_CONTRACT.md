# Camera frame contract

**Scope:** define the camera gauge and its invariants for Phase 1 onward. This is a contract, not a claim that all conventions have been externally verified.

## 1. Mathematical convention

Let the camera basis be

\[
M = [\mathbf u\;\mathbf v\;\mathbf n] \in SO(3),
\]

with columns respectively the camera-right, camera-up and line-of-sight unit vectors expressed in simulation coordinates. A point in simulation coordinates is transformed by

\[
\mathbf x_{camera} = (\mathbf x_{sim}-\mathbf c) M.
\]

The inverse is

\[
\mathbf x_{sim} = \mathbf x_{camera} M^T + \mathbf c.
\]

This convention uses row vectors. `det(M)=+1`; reflection is never folded into the 3-D rotation.

## 2. Gauge variables

| Variable | Meaning | Domain |
|---|---|---|
| `theta` | polar angle from +z | [0, π] |
| `phi` | azimuth about +z from +x toward +y | [−π, π] |
| `roll` | in-plane rotation about the LOS | [0, 2π) |
| `parity` | horizontal image reflection | {−1, +1} |
| `depth_sign` | near/far orientation convention | {−1, +1} |

The implementation separates the SO(3) basis from image parity. `depth_sign` is a gauge choice, not an observable inferred from a scalar mass map.

## 3. What is fixed and what is not

- The five published O1–O5 line-of-sight directions are fixed relative to the TNG50 simulation volume; do not fit a different LOS to every galaxy.
- O5 is antipodal to O4; it is an orientation control, not an independent view.
- FO/EO require the stellar angular-momentum axis, which requires particle velocities and an explicit aperture.
- DR2 FITS headers do not by themselves establish the full camera roll, parity, pixel-up convention or depth sign.

## 4. Data pairing invariants

- All bands belonging to one view share one camera frame.
- The intrinsic stellar-mass target and each image must refer to the same centre, view and pixel orientation.
- The target remains a mass distribution; a SKIRT intensity map is not interchangeable with stellar mass.
- Every transform must be orthonormal, have determinant +1 and be recorded in metadata.
- A parity operation must be explicit and recorded separately from the rotation.
- The near/far sign must be stated as a convention whenever it is not measured.

## 5. Validation discipline

- Calibrate nuisance parameters on a declared region; report an independent held-out region.
- Report roll ambiguity and sensitivity, not only the best correlation.
- Keep the camera's source-provided LOS separate from image-fitted in-plane nuisance parameters.
- Use galaxy-level (preferably FoF-group-level) train/validation/test splits; all views and bands of one galaxy remain together.
- Never let a target mass map or physical-property map enter the encoder when evaluating image-only inference.

## 6. Current conditional contract

The Phase 1 pairing protocol is **conditionally ready**, not a fully verified camera. It is restricted to O1–O4, with O5 as an antipodal control. The roll must be fixed by the documented calibration, parity must be recorded, and `depth_sign` is fixed by convention. O2's outer-annulus residual remains quarantined; FO/EO remain excluded. Metrics must either be mirror-invariant or be reported for both depth signs.
