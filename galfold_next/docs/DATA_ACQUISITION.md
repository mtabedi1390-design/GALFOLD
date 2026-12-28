# GALFOLD-NEXT Data Acquisition Report

## 1. Authoritative source

- Simulation: **TNG50-1** ( IllustrisTNG; L35n2160TNG), snapshot 99,
  redshift z=0. Verified via API: h=0.6774 (Planck2015 cosmology),
  box 35,000 ckpc/h.
- Cohort: the official **TNG50-SKIRT Atlas DR2** sample catalogue
  (Baes et al. 2024, arXiv:2401.04224), retrieved from
  `https://www.tng-project.org/files/data/baes24_tng50_skirt_atlas.txt`:
  **1,154 subhalos at z=0** (verified: 1,154 catalogue rows).

## 2. Selection

Catalogue filter: **1e10 <= M*/Msun < 5e10** -> **636 galaxies**
(deterministic, sorted by subhalo ID). Rationale:

1. Particle count: TNG50-1 stellar particles average ~5.5e4 Msun, so
   every selected galaxy has >= ~1.8e5 star particles -> dense CIC fields
   at 32^3 (median ~6.4e5 particles).
2. Transfer bound: raw cutout <= ~30 MB per galaxy.
3. >= 512 distinct galaxy identities with margin for failures.
4. Exclusions (documented scope limits): 127 galaxies with M* >= 5e10
   Msun would each require 100-400 MB transfers (the full 1,154-galaxy
   cohort is ~25 GB / ~10 h of transfers, infeasible in this sandbox);
   259 galaxies below 1e10 Msun have fewer particles (noisier fields).
   The trained models are therefore evaluated within 1e10-5e10 Msun and
   generalization beyond that range is NOT claimed.

## 3. Per-galaxy data products

Retrieved per subhalo via the authenticated API
(`TNG50-1/snapshots/99/subhalos/<id>/cutout.hdf5?stars=Coordinates,Masses`):
the stellar-particle table (PartType4; positions + masses). Units verified
against the catalogue: cutout stellar mass matches the DR2 catalogue
value to ~1e-7 relative (float-level agreement).

Processing (deterministic, all constants recorded in the manifest):

1. Unit conversion (z=0): x_phys[kpc] = value/h; M[Msun] = value*1e10/h.
2. **Periodic-boundary-safe centring**: per-axis mass-weighted cyclic
   mean, then unwrapping about it, then the mass-weighted centre. This
   was added after subhalo 167400 failed quality control — it straddles
   the periodic box edge and naive centring split it in two (axis-1
   coordinates span 0..35,000 ckpc/h). Mid-box galaxies are unaffected
   (the unwrap is the identity there); the fix is verified to restore
   f_retained = 0.999 for that subhalo.
3. Deterministic uniform SO(3) rotation, seed = subhalo ID (reproducible;
   the matrix is stored in the manifest).
4. Trilinear CIC deposition to a 32^3 grid, half-extent 5 R_half (R_half
   from the catalogue, physical kpc); mass accounting recorded
   (in-grid / out-of-grid / deposited; eps_dep < 1e-6 verified).
5. The three model input views are the axis sums of that grid (intrinsic
   stellar-mass projections, Msun per pixel, exactly consistent with the
   differentiable forward operator used in the projection-consistency
   loss).

Stored per galaxy (`processed/gal_<id>.npz`, ~110 KB): the CIC volume
(Msun/voxel), the three views (Msun/pixel), the rotation matrix.

## 4. What was NOT retrieved, and why (honest scope)

- **DR2 SKIRT atlas image tarballs** (`skirt_atlas2.tar.gz`, ~596 MB per
  galaxy): at cohort scale this is ~300+ GB — impossible within the
  8 GB sandbox disk. The mandate's DR2-image input path is therefore NOT
  executed at training scale; the trained baseline uses conventional
  TNG50 particle-derived mass projections (the baseline path named in
  the mandate). A single-atlas morphology cross-check WAS performed
  (Pearson r = 0.881 at 1 kpc smoothing; see the technical report and
  tng_data/atlas_check/crosscheck.json).
- Gas / DM particles, and additional star fields (Velocities,
  StellarFormationTime): not needed for stellar-mass reconstruction
  targets; excluded to bound transfer volume (the fields used are
  Coordinates + Masses only).

## 5. Metadata recorded per galaxy (manifest/acquisition.jsonl)

Galaxy ID; simulation (TNG50-1); snapshot (99); stellar, gas and DM mass
(catalogue); SFR; R_half; half-extent and voxel size; particle counts;
rotation matrix; view axes; full mass accounting; integrity block
(cutout-vs-catalogue mass diff, CIC closure); npz path + SHA-256; raw
bytes; UTC timestamp; data-source description; preprocessing record.

## 6. Verification

- `scripts/verify_dataset.py` writes `manifest/dataset_qc.json`:
  max mass-vs-catalogue relative difference, CIC closure, split
  disjointness, view-vs-volume consistency, and the dataset identity
  hash that binds every checkpoint to the exact split.
- Galaxy-level 70/15/15 split (seeded, disjoint, deterministic); no view,
  projection or derived sample of a galaxy crosses splits. The test split
  is read only by `scripts/evaluate.py` (asserted by the identity hash).
