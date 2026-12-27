# Stage 3B — physical-map cross-validation and transform identifiability

## 1. Product availability (Mission 1)

The DR2 archive carries the physical-property maps **in the same tar as the images**, 42 members per
view. Products: `stellarmass`, `dustmass`, `sfr`, `stellarmetallicity`, `gasmass`,
`gasmetallicity`, `stellarage`. Member pattern `<TNG><sid>_<view>_<product>.fits`, identifier
zero-padded when the subhalo id is short (`TNG063891_...`). Stellar surface density is
`stellarmass.fits`; it is a physical map, not an intensity, and must not be confused with the
`SDSS_*`, `WISE_*`, `PACS_*`, `SPIRE_*`, `SCUBA2_*`, `GALEX_*` or `UKIDSS_*` image families.

## 2. Physical-map contract (Mission 2)

`stellarmass.fits`: 800×800, float, `BUNIT` and `CUNIT` recorded per view, `CDELT = 100`,
`CRPIX = 400.5`, `CRVAL = 0`, `CTYPE` absent, NaN fraction recorded, SHA-256 per member.
Integrated mass check: `sum(map) × (100 pc)²` equals the genuine-stellar PartType4 total to
**0.99994** (208816, O1) and 0.99968 (O2) — independent confirmation of the mass scale and units.

## 3. Cross-validation (Mission 3)

Fitted on the six calibration galaxies with the published map as reference, applied unchanged to the
four validation galaxies:

| metric | calibration | validation |
|---|---|---|
| raw correlation (frozen transform) | **0.999982** | **0.999991** |
| azimuthal-model baseline | 0.687620 | 0.640291 |
| non-axisymmetric residual correlation | **0.999958** | **0.999984** |
| mismatched-galaxy control | 0.917331 | 0.919845 |

Transfer gap **−9 × 10⁻⁶** with no refit. The agreement is carried by resolved non-axisymmetric
structure: a purely radial model reproduces only 0.69/0.64, and the residuals of the two independent
maps still correlate at 0.99996. Mismatched pairings fall to 0.917, which is high only because every
mass map is centrally concentrated — the same reason the radial-only baseline reaches 0.69.

## 4. Transform equivalence (Mission 4)

Measured, not assumed: 288 parameter combinations produce **144 distinct
effective image operations** and, after folding the sign of the matrix, **38
distinct |M| matrices**. Exactly a factor of two is pure redundancy (each operation appears in two
parameterisations, e.g. (axis 0, parity −1, roll 0) and (axis 1, parity +1, roll 90)); the further
collapse of |M| shows that the sign/handedness of the operation is not captured by |M| at all. The
axis/roll/parity triple therefore parameterises one image-plane operation. Best distinct transform:
**(axis 0, parity −1, roll 0°)**, score 0.999982, margin to the next distinct transform
**0.000965**. That margin is small but non-zero, so a single transform is preferred; the *decomposition*
into named parameters is not identifiable and must never be quoted as three measured values.

## 5. O4/O5 control (Mission 6)

On the **published** maps — an implementation independent of our projection code — mirror-x
correlation is **1.000000 in all ten galaxies**, exactly as the basis algebra predicts
(x5 = −x4, y5 = y4). Direct O4/O5 correlation ranges 0.834–0.994, the expected near/far asymmetry.
This establishes the antipodal geometry empirically *and* demonstrates that the mass projection is
symmetric under LOS reversal. **LOS sign remains unresolved**; no signed convention is claimed.

## 6. Centring (Mission 7)

Over 50 map pairs: mean centroid offset **0.069 px in y, 0.003 px in x** (≈0.07 kpc), maximum
absolute offset **0.649 px**. SubhaloPos and the DR2 image reference are therefore the same point to
sub-pixel accuracy, and **one global centring convention is defensible**. No per-galaxy correction
was applied anywhere.

## 7. Known gap

Band-by-band optical diagnostics (`g_nodust`, `r_nodust`, `i_nodust`) returned null in this run: the
member lookup omitted the `SDSS_` token, so those members were never opened. The columns exist in the
artifact but carry no measurement. This is a lookup defect, not a physical result.

## 8. Verdict

**PARTIAL.** The effective image-plane transform is supported and transfers to the four untouched
galaxies; centring is empirically established; the antipodal relation is confirmed on independent
published products; the stellar mass scale is confirmed to 1e-4. The axis-order/parity/roll
*decomposition* remains non-identifiable and LOS sign remains unresolved, so `geometry_verified`
stays **false** and projection losses stay disabled.
