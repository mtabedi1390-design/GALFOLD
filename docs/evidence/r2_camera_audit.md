# R2 Phase 3 - O1-O4 camera and coordinate audit

**Verdict: PARTIAL** - `geometry_verified = false`.

The published convention fixes *where the observer sits* for O1-O5 in simulation coordinates. It does not fix how the delivered FITS plane is laid out, so the projection loss stays disabled and R2 is **not** cleared for cohort acquisition on geometry grounds.

## Sources inspected

- observer directions: Baes et al. 2024, A&A (TSA DR1) Table 1; arXiv:2401.04224
- field of view / sampling: TSA DR2, arXiv:2608.01908: same five fixed orientations, 80x80 kpc, 100 pc pixels
- repository contract: `docs/CAMERA_FRAME_CONTRACT.md`
- ingestion code: `src/galfold/dr2.py` (FO/EO only), `src/galfold/dr2_r2.py` (O1-O4 selection)
- model lifting: `src/galfold/r2_om3d.py` (`fov` treated as a half-extent)

## Resolved properties

| property | status | source | value |
| --- | --- | --- | --- |
| observer_directions | documented | Baes et al. 2024, A&A (TSA DR1) Table 1; arXiv:2401.04224 | theta from +z, phi from +x toward +y, fixed in simulation coordinates for all galaxies |
| field_of_view | documented | TSA DR2, arXiv:2608.01908 (FOV reduced from 160 kpc in DR1 to 80 kpc; pixel scale 100 pc) | 80.0 kpc full extent (half-extent 40.0 kpc); renderer fov is a HALF-extent |
| pixel_scale | documented | TSA DR2, arXiv:2608.01908 (FOV reduced from 160 kpc in DR1 to 80 kpc; pixel scale 100 pc) | 100.0 pc per pixel; 800 pixels across in DR2 |
| o5_antipodal_to_o4 | derived | Baes et al. 2024, A&A (TSA DR1) Table 1; arXiv:2401.04224; checked arithmetically in camera_contract.antipodal_deviation_deg | O5 = (180-theta_O4, phi_O4+180) exactly, within 1e-6 deg |

Published observer positions (theta from +z, phi from +x toward +y, simulation frame):

| view | theta [deg] | phi [deg] | LOS unit vector (sim frame) | det(basis) |
| --- | --- | --- | --- | --- |
| O1 | 60.279459 | 99.800435 | (+0.1478, -0.8558, -0.4958) | +1.000 |
| O2 | 98.997076 | -19.706009 | (-0.9299, +0.3330, +0.1564) | +1.000 |
| O3 | 109.839470 | -146.239796 | (+0.7820, +0.5227, +0.3394) | +1.000 |
| O4 | 30.457794 | -94.086488 | (+0.0361, +0.5056, -0.8620) | +1.000 |

Control view: **O5** is antipodal to O4 to O4, deviation 8.54e-07 deg. This is an arithmetic check of the published table, and is the strongest independent consistency evidence available without FITS data.

## Imaging geometry

- field of view: 80 kpc **full extent** (half-extent 40 kpc) per the DR2 documentation
- pixel scale: 100 pc, i.e. 800 pixels across
- semantics caveat: full extent in the documentation; the R2 renderer/lifting treats fov as a HALF-extent
- units: MJy/sr

## Unresolved properties

| property | what is missing | how it can be closed |
| --- | --- | --- |
| image_axis_order | which simulation axis maps to image columns vs rows is not published | Correlate O1-O4 optical images with PartType4 mass projections computed along the documented LOS on a multi-galaxy calibration subset; the axis mapping that is consistent across galaxies (and beats the other orderings) fixes the order. Diagnostic only: it cannot by itself prove camera correctness. |
| roll | the in-plane rotation of the delivered image is unknown; must be measured, not guessed | The same calibration sweep over in-plane rotation, held fixed across all calibration galaxies and then checked on held-out galaxies. A per-galaxy best-fit roll would be a leak, so the audit must report one global value plus its residual spread. |
| parity_handedness | a reflected image and a rotated image are not distinguishable without an asymmetry test | Requires an asymmetric feature: compare the dust-attenuated image with the matching dust-free image and the mass projection. Handedness is only identifiable if the morphology is asymmetric; otherwise it stays unresolved and must be reported as such. |
| line_of_sight_sign | whether the stored plane is seen from the observer toward the galaxy or the reverse | NOT resolvable from an integrated mass projection, which is symmetric under LOS reversal. The dust-attenuated versus dust-free pair is the candidate discriminator (near-side dust attenuates differently from far-side dust). Until that is measured, depth sign remains a gauge choice. |
| galaxy_centering | image centre versus particle mass centroid offset is unmeasured | Measure the FITS image centroid (and the peak of the SDSS r band) against the PartType4 mass centroid in the same frame; report the offset distribution rather than assuming zero. |

## Consequences

Blocked while the table above has entries:

- projection loss against PartType4 mass projections
- any claim that a predicted volume is oriented correctly in simulation coordinates
- any inference on real observations using this camera

Shape and total-mass terms remain trainable; they do not assume any image layout. The matched-camera projection loss may not be used, and no predicted volume may be described as correctly oriented in simulation coordinates.

## What was and was not done

Done: documented directions encoded with citations; O5-antipodal arithmetic verified; field of view, pixel scale and fov semantics reconciled; orthonormality and determinant checked for every view; every layout property explicitly marked unresolved.

Not done, and not claimed: no FITS header was inspected in this phase, no optical image was compared with a mass projection, no roll/parity/LOS/centering was measured, and no calibration subset was fitted. Those require the real O1-O4 members and belong to the empirical half of the audit, which must run before acquisition is declared safe.

## Why not PASS

A PASS would require every property in the table to have either a source or an independent empirical validation. Four of the nine properties have neither, and they are exactly the ones a projection loss depends on. Passing software tests does not change that, so the verdict is PARTIAL and `geometry_verified` stays false.
