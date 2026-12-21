# M1 Phase 1 — Canonical 2D-light / 3D-stellar-mass pairing gate

**Status: BLOCKED — data access.** The gate is defined and the parts that do
not need the images are implemented and tested. The gate itself has **not**
been evaluated, and no claim of a validated pair is made.

**Blocker.** Every TNG file endpoint requires authentication. Verified without
any credential on 18 December 2026:

```
GET /api/TNG50-1/files/skirt_atlas2/  -> 403 {"detail":"Failed session auth (and no API-Key sent)."}
GET /api/TNG50-1/files/skirt_atlas/   -> 403 {"detail":"Failed session auth (and no API-Key sent)."}
```

The credential used by the previous session was exposed in a transcript and is
treated as compromised. It was not reused, and no replacement was requested.
Phase 1 therefore stops at the access boundary; the remainder is a reproducible
handoff.

---

## 1. Target pairing

| Element | Value |
|---|---|
| Simulation | TNG50-1 |
| Snapshot | 99 (z = 0) |
| Subhalo | 503987 |
| 3D target | PartType4 stellar particles, 1,073,719 members |
| 2D input | TNG50-SKIRT Atlas DR2, subhalo 503987 |

DR2 is the required release. DR1 products are a different radiative-transfer
run with different stellar populations and no sub-mm coverage, and must not be
mixed into the same dataset.

## 2. What is implemented and tested

`src/galfold/validation.py` (11 tests, `tests/test_validation.py`):

- `smooth_map` — Gaussian smoothing with exact mass closure. Both maps in a
  comparison are brought to a common effective resolution, because a discrete
  particle projection at 100 pc pixels is shot-noise dominated (~0.4 particles
  per pixel for this galaxy) while a radiative-transfer reference map
  integrates a smoothed medium.
- `radial_profile` — mass-weighted radial profile about the field centre.
- `compare_maps` — returns mass ratio, Pearson r, normalized RMS, centroid
  offset, and the 95th percentile of the radial-profile ratio, computed on a
  caller-supplied valid region.

These are deliberately unit-agnostic: they compare two maps of the same
physical quantity after normalisation. They do **not** convert flux to mass and
must never be handed a broadband luminosity image as if it were a mass map.

Two bugs were caught by the tests during development and fixed: the radial
profile was measured about the array corner rather than the field centre, and
the edge-corrected smoothing preserved the mean rather than the sum, so mass
ratios were wrong at the 1e-9 level.

Reused unchanged: `project_stellar_mass` (Level 1 geometric mass projection),
`sample_so3`, the canonical schema, and the HDF5 adapter.

## 3. Metadata to extract before any comparison

The following must be read from the actual DR2 files and recorded verbatim in
the manifest. None of it may be assumed, and the camera transform must not be
inferred from the appearance of an image.

From each FITS header:

- atlas release and data-product version string;
- subhalo ID and snapshot;
- observing-position identifier, and whether it is a distinct line of sight or
  an antipode of another (DR2 documents five positions; O5 must be checked
  against O4 rather than assumed distinct);
- the stored view/camera transform, if any, and its convention (which axis is
  the line of sight, handedness, image orientation);
- image dimensions, pixel scale, field of view, and the world coordinate
  system if present;
- filter or wavelength definition and its units;
- physical units of the pixel values, and whether they are surface density,
  flux density, or intensity;
- dust-aware versus dust-free designation;
- any quality-control flags;
- checksum and file size.

From the subhalo catalogue: stellar mass, half-mass radius, `SubhaloFlag`, and
star-forming status, so the cohort selection in Phase 2 can be reproduced.

## 4. Gate procedure

For each selected DR2 viewing configuration:

1. Transform the PartType4 coordinates into the DR2 camera frame using the
   transform recovered from metadata — not a fitted or guessed one.
2. Project to a stellar surface-mass-density map with
   `project_stellar_mass`, recording deposited, in-grid, and out-of-grid mass.
3. Compare against the DR2 **stellar surface-mass-density property map**, using
   `compare_maps` at a smoothing scale justified by the smaller of the two
   native resolutions.
4. Report mass ratio, Pearson r, normalized RMS, centroid offset, and the
   radial-profile ratio, plus the mass-retention accounting.
5. Repeat for a second viewing configuration. Two independent views agreeing on
   the same 3D particle set is the evidence that the geometry — not a
   coincidence of one projection — is correct.

The DR2 stellar surface-mass-density map is an **audit reference only**. It
must never enter the model's observational inputs when the target is 3D stellar
mass.

### Pass criteria (to be fixed before the run, not after)

These thresholds must be committed before the comparison is executed, so that
the gate cannot be tuned to whatever the data produce:

- mass ratio within 2 % after accounting for the declared field of view and
  the measured out-of-grid mass;
- Pearson r ≥ 0.99 at a smoothing scale of 1 kpc;
- normalized RMS ≤ 0.10 at the same scale;
- centroid offset ≤ 1 pixel;
- radial-profile ratio within 10 % between 0.5 and 20 kpc;
- the same criteria met independently by a second viewing configuration.

If a criterion fails, the pair is rejected and the discrepancy is documented;
the thresholds are not relaxed to accommodate it.

## 5. Exact steps to unblock

`scripts/experiments/fetch_dr2_pair.py` performs the acquisition. Its scope is
hard-coded to TNG50-1 / snapshot 99 / subhalo 503987: there is no run, snapshot
or subhalo argument, so it cannot be pointed at anything else. It fetches
exactly two products and nothing more.

```bash
export TNG_API_KEY=...        # in the owner's own shell; never on argv, never in a file
python scripts/experiments/fetch_dr2_pair.py --dry-run     # lists the requests, no credential needed
python scripts/experiments/fetch_dr2_pair.py --output-dir /path/out
```

Credential handling enforced by the script and covered by
`tests/test_fetch_dr2_pair.py`:

- the key is read from the environment only, never from argv;
- any `--api-key` / `--api-key=` token is refused *before* argparse runs,
  because argparse echoes unrecognised arguments and would otherwise print the
  credential into the terminal and any captured log;
- the key travels only in the `api-key` header, never in a URL or query string;
- urllib re-sends the header across the redirect to the data node; both hosts
  are TNG-operated, and because the key is not in the URL it cannot leak
  through a `Location` header or into proxy logs;
- all error text passes through a redaction filter;
- an existing output directory is never reused.

The two requests, and only these two:

```
GET /api/TNG50-1/snapshots/99/subhalos/503987/skirt/skirt_atlas2.tar.gz
GET /api/TNG50-1/snapshots/99/subhalos/503987/cutout.hdf5?stars=Coordinates,Masses,GFM_StellarFormationTime,ParticleIDs
```

The second request adds `ParticleIDs`, which closes the provenance gap left by
the earlier cutout: the audit in `docs/audits/PHASE_0_M1_RECOVERY_AUDIT.md` §3.4
could not demonstrate particle-level identity because that field was missing.

Then:

1. Record the SHA-256 of both products (`acquisition_manifest.json` is written
   automatically, together with the tarball member list and the cutout dataset
   structure, particle count, mass sum, half-mass radius and a sorted
   `ParticleIDs` hash).
2. Extract the header metadata listed in §3 into the manifest.
3. Run §4 and record the outcome, pass or fail.

Do not start the Phase 2 cohort download until this gate passes.

## 6. What this phase does not establish

- That a DR2 image and a mass projection are interchangeable. They are not: the
  image is luminosity after dust radiative transfer; the target is stellar
  mass. The pairing is a *geometric* correspondence, not a physical identity.
- That the reconstruction problem is solvable. Phase 1 only establishes that
  the inputs and targets describe the same object from the same viewpoint.
