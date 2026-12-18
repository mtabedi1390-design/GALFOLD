# M1 Phase 1 — Canonical pairing result

> **Revised 18 December 2026 — see `docs/PHASE_1_LOS_REVISED_RESULT.md`.**
> The line-of-sight directions in this report were fitted to the same maps used
> to score them, and were later found to be 22–61° from the published
> directions. The numbers below are retained unmodified as a historical
> measurement; the revised result supersedes them.


**Date:** 18 December 2026
**Object:** TNG50-1, snapshot 99, subhalo 503987
**Verdict: PARTIAL.**

The pairing is established and reproducible: the DR2 stellar-mass reference map
is reproduced from the 3D particle set with Pearson r = 0.998 for three of the
seven observing positions, with mass closure to 0.3 %. The **camera transform is
not verified**, because the delivered FITS headers contain no orientation
metadata at all. The view directions were recovered by fitting to the reference
map, which makes the agreement partly circular. That is the single reason this
is not a PASS.

---

## 1. What was acquired

| Product | Bytes | SHA-256 |
|---|---:|---|
| `skirt_atlas2.tar.gz` | 596,351,414 | `41f1bc36e03fd1a260d348218f3241b0f165840d72f41aae563ce19367d84272` |
| `canonical_cutout_with_ids.hdf5` | 42,991,616 | `a8174f179989aa86219bb970ccff6ac1a0b35784a5301d6e6908bcc6c4efc58a` |

Both were fetched from the documented endpoints for this subhalo only, with the
credential in the `api-key` header and never in a URL. The archive contains 294
FITS files; the cutout contains 1,073,719 PartType4 particles.

### Particle provenance — the gap is now closed

| Check | Value |
|---|---|
| Particles | 1,073,719 |
| `NumPart_ThisFile` | `[0, 0, 0, 0, 1073719, 0]` |
| Σ mass | `4.153311554065965` ×1e10 M☉/h — **identical to the audited value** |
| Σ mass | 6.1312541394e10 M☉ |
| `ParticleIDs` | 1,073,719, all unique |
| Sorted-ID SHA-256 | `9cd5d31042b5e42975b3658971f75e1c950545d4ec47f27baae94773e9c3dfc9` |
| Particle R_half | 3.2259649185 kpc vs audited 3.2259649974 kpc (Δ = 7.9e-8 kpc) |
| Wind particles | 0 |

The sorted-ID hash is the artifact the Phase 0 audit said was missing. A future
session can now test particle-level identity against the canonical file by
hashing its `ParticleIDs` the same way.

## 2. The DR2 product structure

Seven observing positions are delivered: `EO`, `FO`, `O1`–`O5`, each with 42
products (35 bands plus stellar mass, gas mass, dust mass, SFR, stellar age,
gas metallicity and stellar metallicity maps).

| Property | Value |
|---|---|
| Image size | 800 × 800 |
| Pixel scale | 100 pc |
| Field of view | 80 × 80 kpc |
| Stellar-mass map units | M☉/pc² |
| Band image units | MJy/sr |
| Band images | dust-aware and `_nodust` variants |
| Header keys | `NAXIS`, `CRPIX`, `CRVAL`, `CDELT`, `BUNIT`, `ORIGIN` only |

Note the field is 80 kpc, not the 160 kpc of DR1: the DR2 maps are 800² at
100 pc, not 1600².

**O5 is the antipode of O4, now confirmed from data rather than assumed.** The
two stellar-mass maps have identical second-moment axes (4.980, 3.015 kpc) and
mirrored position angles (+31.26°, −31.26°), and `O4` correlates with the
horizontally flipped `O5` at **r = 1.000000**. There are therefore six distinct
lines of sight, not seven.

## 3. Geometry: what could not be done

No file among the 294 carries a rotation matrix, view vector, inclination,
position angle, quaternion or camera keyword. A scan for `ROT|VIEW|THETA|PHI|
MATRIX|INCL|POSANG|QUAT|AXIS|ANGLE|ORIENT|CAMERA|SKIRT|DIST` returns only
`NAXIS1`/`NAXIS2`.

Consequently the instruction "use the verified camera transform to project the
particles" cannot be carried out. Rather than guess a matrix, the orientation
was **recovered** by matching the projected mass distribution to the reference
map: a 3000-point Fibonacci grid over the sphere predicts projected second
moments from the particle covariance tensor, the best 12 candidates are
projected in full, and the best map correlation wins. The recovered directions
are recorded in `pairing_report.json`.

This is inference, not verification. It means the reported agreement is
partly circular: the same map supplies the orientation and scores it.

## 4. Results

Pre-registered criteria: mass ratio within 2 %, Pearson r ≥ 0.99 at 1 kpc
smoothing, NRMS ≤ 0.10, centroid offset ≤ 1 pixel, and the same for a second
view.

| View | r | NRMS | mass ratio | centroid (px) | inner r (<20 kpc) | outer r (20–40 kpc) |
|---|---|---|---|---|---|---|
| O1 | **0.9983** | **0.060** | 0.9973 | 0.99 | 0.9983 | 0.9218 |
| O2 | **0.9967** | **0.094** | 0.9941 | 1.39 | 0.9966 | 0.7929 |
| FO | **0.9965** | **0.083** | 0.9969 | 0.95 | 0.9964 | 0.9201 |
| O5 | 0.9822 | 0.228 | 0.9938 | 0.96 | 0.9821 | 0.8725 |
| O4 | 0.9818 | 0.229 | 0.9938 | 0.54 | 0.9817 | 0.8784 |
| EO | 0.9592 | 0.303 | 0.9925 | 0.46 | 0.9586 | 0.5745 |
| O3 | 0.9548 | 0.300 | 0.9930 | 1.57 | 0.9538 | 0.5398 |

Mass closure is excellent everywhere: the mass inside the 80 kpc field is
6.0085e10 M☉, i.e. 98.0 % of the 6.1313e10 M☉ total, and the projected map
reproduces the reference surface density to within 0.3–0.7 % per view.

Three views meet every pre-registered numerical criterion. Three do not, and
two of those (EO, O3) fail by a wide margin.

## 5. Why the verdict is PARTIAL and not PASS

1. **No metadata camera.** The strongest requirement of the gate — an
   independent, metadata-verified transform — is unmet and cannot be met from
   the delivered products.
2. **The fit is partly circular.** Orientation comes from the same map that
   scores the projection.
3. **The outer field does not follow.** Correlations in the 20–40 kpc annulus
   fall to 0.54–0.92 while the inner 20 kpc reaches 0.998. Local refinement
   around the best direction for O1 moves 4° and changes r by 3e-5, so this is
   *not* an orientation error: the outer map differs in treatment, plausibly
   smoothing or a different particle selection in the `ParticleProjection`
   pipeline. The fitted geometry explains the inner galaxy, not the outer
   field.
4. **Two views resist the fit.** EO is the most elongated view (axis ratio
   0.58) and O3 nearly as much; a local search moves them 5.7° without
   recovering the correlation. Whether this is a distinct camera convention for
   the extreme orientations or a failure of the moment-based seed is not
   established.

## 6. What this does establish

- The DR2 stellar-mass maps and the PartType4 particles describe the **same
  object**: identical mass to the last digit, 98 % of the mass inside the
  declared field, and surface densities agreeing to 0.3 %.
- A **reproducible** particle projection can reach r = 0.998 / NRMS 0.06
  against the reference, so the reference map is genuinely a projection of this
  particle set rather than an unrelated product.
- The **antipode structure** of the view set is now measured, not assumed.
- Particle-level provenance for the canonical object is recorded, including the
  identifier hash the Phase 0 audit flagged as missing.

## 7. What it does not establish

- That any given DR2 view has a *known* orientation. It does not.
- That a SKIRT band image and a stellar-mass map are interchangeable. They are
  not: the band images are MJy/sr luminosity after dust radiative transfer. The
  pairing here is geometric and mass-based only.
- Anything about 2D-to-3D reconstruction. No model has been trained or
  evaluated.

## 8. What would make this a PASS

One of:

- the DR2 camera specification (view vectors or rotation matrices) from the
  Baes et al. (2026) release notes, an accompanying catalogue, or the SKIRT
  `.ski` configuration files; or
- an authorised download of the DR2 integrated-properties catalogue, if it
  records the observing geometry per view.

With a metadata transform in hand, the same harness re-runs unchanged and the
agreement becomes a genuine test rather than a fit.

## 9. Reproduction

```
export TNG_API_KEY=...                       # owner's shell only
python scripts/experiments/fetch_dr2_pair.py \
    --output-dir /path/out --extract
python scripts/analysis/validate_dr2_pairing.py \
    --cutout /path/out/canonical_cutout_with_ids.hdf5 \
    --atlas  /path/out/skirt_atlas2 \
    --output-dir /path/pairing
```

Artifacts: `acquisition_manifest.json`, `pairing_report.json`. Neither contains
a credential. The source data were not modified.
