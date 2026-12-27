# 02 — Acquisition and mass accounting for the 128³ cubes

## What exists, exactly

Three cohort members have genuine 128³ products, built by CI run `52179388112` from the raw
TNG50-SKIRT DR2 snapshot-99 products:

| subhalo | partition | target shape | npz size | deposition residual | catalogue-vs-particle residual | seconds |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | train | 128×128×128 | 7.5 MB | 8.29e-16 | 1.35e-06 | 70.6 |
| 2 | train | 128×128×128 | 6.3 MB | 8.55e-16 | 2.22e-06 | 53.9 |
| 229933 | val | 128×128×128 | 8.4 MB | −2.04e-15 | 5.59e-07 | 125.5 |

Every image product is the same five views (O1–O5) × five bands (u, g, r, i, z) in MJy/sr as in
mission 6; only the target grid changed. Per-galaxy checksums of every input FITS member, the
archive and the `.npz` are in `acquisitions.jsonl`.

## Mass accounting

Domain: 80 kpc, 128³, 0.625 kpc voxels, Msun per voxel, `full-dr2-target/fov80-n128/v1`.

| subhalo | genuine mass (Msun) | in-domain (Msun) | out-of-domain fraction | particles (genuine / in-domain) |
| --- | --- | --- | --- | --- |
| 1 | 3.946e11 | 3.682e11 | 6.70 % | 6 880 180 / 6 418 437 |
| 2 | 1.923e11 | 1.784e11 | 7.22 % | 3 329 764 / 3 091 528 |
| 229933 (val) | 8.211e11 | 5.973e11 | 27.25 % | 14 192 856 / 10 334 333 |

Aggregate over the three: mass-weighted out-of-domain fraction 18.75 %, median 7.22 %, maximum
27.25 %, `count_gt_10pct: 1`, `count_gt_20pct: 1`. Maximum absolute conservation residual
2.04e-15; maximum catalogue-relative residual 2.22e-06 (2.2 ppm). `renormalised: false`
everywhere — the in-domain mass is what the particles deposit, not a rescaled total.

The 27 % out-of-domain case is a genuine, disclosed property of a fixed 80 kpc aperture on an
extended galaxy, not a deposition failure: the same galaxy loses the same fraction at 64³ (the
audit in `03` shows the out-of-domain fraction is identical on both grids to machine precision,
as it must be, since it is set by the aperture and the particles, not by the grid).

## Completeness against the cohort

| Quantity | Value |
| --- | --- |
| cohort members | 1154 (1144 in split, 10 reserved camera-audit galaxies excluded) |
| members with complete products for the 128³ contract | 3 |
| completeness | 0.26 % |
| split | train 845 / val 154 / test 145, seed 2029, membership sha256 `bf9db1ad…253c8` |
| leakage | 0 (`host_leakage: 0`) |

Mission 6 left 30 train galaxies with 64³ products. Those are **not** substitutable: a 64³ cube
under the 128³ contract is exactly the substitution Phase 2 forbids, and the pipeline refuses it
(`ContractError`, covered by tests). The three 128³ products here were built from particles.

## Acquisition failures and how they are recorded

The TNG server intermittently answers HTTP 504 on the large cutout/atlas products. Two runs were
affected and both are in `logs/`:

- `logs/resolution.log` (dispatch `52163884940`): galaxy 1 failed with `HTTP 504` after 155.9 s.
- `logs/acquire_val_*.log` (dispatch `52173007958`): the first validation galaxy, 229933, failed
  with `HTTP 504` after 152.2 s, so the smoke run honestly recorded
  `validation.exercised: false` with the reason.

The final dispatch retried the validation galaxy (three attempts, idempotent and resumable) and
succeeded on the retry. Failures are never silently dropped: each attempt is a row in
`acquisitions.jsonl` and each retry a separate log file.

## Why the cohort is not complete

At the mission-6 measured cost of ≈963 MB and ≈4.5 min wall-clock per galaxy, 1144 members
require ≈546 GB of transfer and ≈85 CPU-hours of downloading plus SKIRT assembly, i.e. 6–8
dispatches of the existing 90-minute budgeted workflow job. That budget arithmetic is unchanged
by the 128³ grid: the images dominate, and the 128³ target is 6–8 MB against ≈960 MB of imagery.
It was not attempted in this mission because Phase 4 (a GPU measurement) failed first (see `06`).
