# 03 — Acquisition, provenance and completeness

## 1. Pipeline properties

`scripts/data/acquire_full_dr2.py` has four stages (`inventory`, `acquire`, `verify`,
`report`). The acquisition stage builds on the downloader that was already proven on real
data in Phase 1.4 (`galfold.cohort.download`):

| Property | Implementation |
|---|---|
| Resumable transfer | writes `.part`, resumes with HTTP `Range` (206), promotes only when the byte count matches `Content-Length` |
| Retry policy | exponential backoff; `429` honours `Retry-After`; `401` is never retried (a credential problem is not transient); `403` is retried because the TNG API returns it for both absent products and throttling |
| Integrity | per-product SHA-256 stored in the manifest *after* promotion, plus `archive_sha256` for the atlas tarball |
| Credentials | `TNG_API_KEY` read from the environment only, masked by the runner, redacted from every error string, never written to disk, never committed |
| Interruption | per-galaxy `.npz` + a JSONL manifest appended and `fsync`ed after each galaxy; a re-dispatch restores the tensor artifact and skips completed galaxies |
| Raw data | deleted after tensorisation (only the 1–2 MB `.npz` survives); nothing large enters Git |
| Failures | recorded as `failed` with the error text and rebuilt on the next run; a galaxy is never silently dropped |

## 2. Per-galaxy acquisition manifest

`acquisitions.jsonl` (one JSON object per galaxy) carries: `subhalo_id`, `partition`,
`snapshot`, `split_membership_sha256`, `ok`, `errors`, `summary_version`, `duration_s`,
`tensor_sha256`, `archive_sha256`, `cutout{bytes,sha256,status}`, `atlas{bytes,sha256,status}`,
`images{stored_image_size,native_image_size,down_factor,unit,transform,inputs_by_view}`,
`coverage_by_view`, `views_present`, `bands_present`, `populations{n_particles_total,
n_genuine,n_wind,genuine_mass_msun,wind_mass_msun,particle_ids_unique}`, `target_diagnostics
{in_domain_mass_msun,out_of_domain_mass_msun,out_of_domain_fraction,deposited_mass_msun,
deposition_residual_msun,relative_conservation_residual,n_particles_in_domain,
n_particles_out_of_domain}`, `catalogue{api_mass_stars_msun,api_windmass_msun,
relative_residual_ppm}`, `units`, `member_audit`, `data_contract_version`,
`target_contract_version`, `training_performed: false`.

Every one of those is produced by the same builders that produced Cohort-128
(`build_canonical_tensors.build_galaxy`), so the physics path is identical; only the
membership contract differs.

## 3. What has actually been acquired (real data)

Thirty galaxies were acquired through the Full-DR2 path on networked runners. All are in
the `train` partition, all 5 views × 5 bands present, all with genuine-star (`SFT > 0`)
targets, none failed.

| ID | Genuine mass (M☉) | In-domain (M☉) | Out-of-domain | Atlas (MB) | Cutout (MB) | `.npz` (MB) | Catalogue residual (ppm) |
|---|---|---|---|---|---|---|---|
| 1 | 3.946e+11 | 3.682e+11 | 6.70 % | 547 | 357.8 | 1.87 | 1.347 |
| 2 | 1.923e+11 | 1.784e+11 | 7.22 % | 663 | 173.2 | 1.86 | 2.222 |
| 3 | 9.361e+10 | 9.251e+10 | 1.18 % | 528 | 85.7 | 1.67 | 0.250 |
| 4 | 8.988e+10 | 8.985e+10 | 0.04 % | 395 | 82.3 | 1.29 | 0.803 |
| 5 | 7.210e+10 | 6.961e+10 | 3.45 % | 550 | 66.7 | 1.70 | 0.933 |
| 6 | 9.516e+10 | 9.516e+10 | 0.00 % | 264 | 86.6 | 0.88 | 0.410 |
| 7 | 6.117e+10 | 6.094e+10 | 0.36 % | 468 | 55.8 | 1.37 | 0.974 |
| 8 | 3.732e+10 | 3.694e+10 | 1.03 % | 634 | 32.5 | 1.34 | 0.157 |
| 9 | 6.484e+10 | 6.395e+10 | 1.37 % | 521 | 59.3 | 1.54 | 0.922 |
| 10 | 6.118e+10 | 6.094e+10 | 0.40 % | 649 | 55.4 | 1.44 | 0.613 |
| 11 | 3.749e+10 | 3.728e+10 | 0.57 % | 612 | 33.6 | 1.36 | 0.164 |
| 12 | 3.675e+10 | 3.654e+10 | 0.57 % | 616 | 33.8 | 1.41 | 1.080 |
| 13 | 2.118e+10 | 2.108e+10 | 0.48 % | 370 | 19.1 | 1.06 | 0.178 |
| 14 | 2.763e+10 | 2.760e+10 | 0.11 % | 421 | 25.2 | 1.18 | 0.005 |
| 15 | 3.335e+10 | 3.335e+10 | 0.01 % | 323 | 30.2 | 1.00 | 1.909 |
| 16 | 3.446e+10 | 3.425e+10 | 0.60 % | 522 | 31.8 | 1.46 | 1.491 |
| 17 | 8.527e+09 | 8.518e+09 | 0.11 % | 437 | 7.6 | 1.00 | 0.849 |
| 18 | 2.138e+10 | 2.117e+10 | 1.01 % | 589 | 19.7 | 1.25 | 3.082 |
| 20 | 1.832e+10 | 1.832e+10 | 0.01 % | 507 | 16.6 | 1.09 | 0.265 |
| 21 | 3.326e+10 | 3.326e+10 | 0.00 % | 16 | 30.7 | 0.04 | 0.761 |
| 22 | 2.033e+10 | 2.031e+10 | 0.07 % | 370 | 18.0 | 1.05 | 1.105 |
| 23 | 1.825e+10 | 1.824e+10 | 0.02 % | 310 | 16.8 | 0.87 | 2.166 |
| 24 | 1.614e+10 | 1.612e+10 | 0.09 % | 462 | 14.9 | 1.20 | 1.971 |
| 25 | 2.325e+10 | 2.325e+10 | 0.00 % | 72 | 21.1 | 0.18 | 2.161 |
| 26 | 1.523e+10 | 1.521e+10 | 0.11 % | 440 | 14.2 | 1.15 | 0.089 |
| 27 | 1.510e+10 | 1.503e+10 | 0.46 % | 480 | 13.8 | 1.18 | 4.486 |
| 28 | 8.146e+09 | 8.138e+09 | 0.10 % | 356 | 7.4 | 1.03 | 0.291 |
| 30 | 1.015e+10 | 1.007e+10 | 0.78 % | 471 | 9.3 | 1.13 | 0.504 |
| 31 | 1.493e+10 | 1.493e+10 | 0.00 % | 250 | 13.9 | 0.70 | 4.215 |
| 32 | 1.614e+10 | 1.614e+10 | 0.01 % | 299 | 15.1 | 0.92 | 2.106 |

Totals: 13.14 GB of atlases, 1.45 GB of particle cutouts, 35.2 MB of stored tensors.
Wall-clock per galaxy 25–65 s (mean 35.6 s, median 33.7 s), including both downloads, the
cutout read and the tensorisation. Genuine masses span 8.15 × 10⁹ – 3.95 × 10¹¹ M☉, i.e. the
low-mass end of the catalogue that the twelve-galaxy audit had not reached.

## 4. Completeness: what is missing

| Quantity | Value |
|---|---|
| Catalogue members | 1 154 |
| Members with verified products | **30** |
| Members with gaps | **1 124** |
| Completeness | 2.60 % |
| Reserved galaxies | 10, inventoried, excluded by design |
| Irrecoverable gaps | none identified: every unacquired member is *not yet attempted*, not *unavailable* |

The gap list is `coverage.json:gaps` — one entry per member with the reason
(`views missing`, `bands missing`, `target missing`, `subhalo metadata unavailable`,
`FoF host not verified`). Nothing is deleted from the inventory, and no galaxy is dropped
from a partition because its products are missing: the dataset manifest states
`complete_subset: true` and `galaxies_present` instead.

## 5. What the remaining 1 142 cost — measured, not estimated

Measured on the thirty acquisitions: **486 MB of raw transfer per galaxy**
(atlas 438 MB + cutout 48 MB on average) and **1.17 MB of stored tensor**.

* Remaining transfer: 1 124 × 486 MB ≈ **546 GB**
* Remaining stored dataset: 1 124 × 1.17 MB ≈ **1.3 GB** (the tensors are cheap; the
  transfer is not)
* Remaining runner time: 1 124 × 36 s ≈ **11 h** of a networked runner

The per-galaxy volume is lower than the Phase 1.4 probe (≈ 963 MB) because the thirty
galaxies here are concentrated at moderate mass and the atlases dominate; the Phase 1.4
figure stays the more conservative estimate for the whole cohort, and both are quoted
rather than one being chosen.

The dispatch job enforces a 240-minute timeout and a 120-minute acquisition budget, and the
tensor artifact must survive between dispatches. Completing the cohort therefore needs
≈ 6–8 dispatches of the same job (each resuming the artifact), or a host with ≥ 700 GB of
burst transfer and an 11–50 h window — the same conclusion Phase 1.4 reached for a different
reason. **This is a resource blocker, not a scientific or software one**: the path from
catalogue row to verified tensor is proven for every galaxy attempted.

## 6. Reproduction

```
python scripts/data/acquire_full_dr2.py acquire --limit 6 --partitions train \
  --evidence docs/evidence/full_tng50_dr2 --data /tmp/full_dr2_tensors \
  --work /tmp/full_dr2_work --minute-budget 120
```

Stage logs are committed under `logs/` (`inventory.log`, `acquire.log`, `verify.log`,
`report.log`, `pytest.log`).
