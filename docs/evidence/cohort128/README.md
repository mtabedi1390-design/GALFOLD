# Cohort-128 — acquisition, construction and independent validation

Machine-readable companion to this note. Every number below is either read from the
files listed here or was printed by the run that wrote them; nothing is estimated.

| Artefact | Contents |
|---|---|
| `selection.json` | selection policy, seed, catalogue provenance, the 128 selected rows with rationale, the ten reserved audit galaxies |
| `manifest.jsonl` | append-only, one line per attempt: id, stage, error, validated, archive checksum, bytes, duration |
| `galaxies/<id>.json` | per-galaxy record: particles, populations, reconciliation, projection accounting, DR2 inventory, cross-pipeline comparison |
| `cohort_summary.json` | counts, completeness matrix, identity, QA aggregates, cost |
| `split.json` | galaxy-level partition with seed, membership and checksum |
| `run.log`, `../cohort128_pytest.log` | the acquisition log and the cohort test log from the same CI job |

## Headline

**128 of 128 selected galaxies are acquired and validated, with no duplicates and no
substitutions.** Headline count = distinct validated galaxies.

```
candidates 128 · attempted 128 · distinct validated 128
duplicate validated ids 0 · incomplete or failed 0 · attempts total 163
```

All 128 came from one selection; the extra 35 attempts are retries of transport
failures, not replacements. No galaxy was swapped to reach the count.

## Selection (fixed before any download)

Catalogue: `baes24_tng50_skirt_atlas.txt`, 1 154 rows, 90 024 bytes,
sha256 `fcf0b5967ed95827455bacd677e4031a0ee657665817f157832b476ce467edd3`.

Policy: split the catalogue into log-stellar-mass terciles, sample at interior
quantiles, exclude the ten reserved camera-audit galaxies. Seed `2026` breaks only
the interior-quantile rounding ties; it does not randomise which galaxies are
chosen, so the selection cannot drift between runs. Selection uses catalogue
metadata only — never image success, never DR2 content. Realised composition of the
validated set is 43 / 43 / 42 across the three terciles.

Reserved audit galaxies (`63871, 63891, 184935, 208816, 208818, 418335, 544697,
582137, 601997, 610988`) are excluded from selection and from every partition;
verified as set-disjoint from both.

## Particles (PartType4, snapshot 99, TNG50-1)

- Genuine stars are `GFM_StellarFormationTime > 0`; wind particles `<= 0`. Reported
  separately, never merged: **110 263 350 genuine star particles** across the
  cohort, **2 185 wind particles in 40 galaxies**, median wind mass fraction 0.0
  (most galaxies have no particle in the wind phase at z=0).
- Units come from the snapshot header recorded per galaxy:
  `hubble 0.6774`, `scale_factor 1.0`, `box_kpc 51 668`, coordinates
  `ckpc/h comoving -> physical kpc via a/h`, masses `1e10 Msun/h -> Msun via 1e10/h`.
- Subhalo positions centre each cutout; periodic wrapping uses the measured box
  size; particle IDs are preserved and checked unique per galaxy.
- Catalogue reconciliation, from unrounded masses: **median |relative stellar-mass
  residual| 0.58 ppm, maximum 4.79 ppm** (128 of 128 with exact masses available).
  In 37 galaxies the wind particles account for the residual direction.
- Conservation and retention are distinct and both reported. Median mass fraction
  inside the 80 kpc field: **0.99746, 0.99750, 0.99745, 0.99761, 0.99761** for
  O1–O5. Worst conservation residual over all galaxies and views: **8.4e-5**.

## DR2 products

- 294 members per archive, every archive checksummed (128 distinct archive
  sha256, zero collisions), median archive 573 MB (7 MB – 671 MB), zero malformed
  members, zero zero-filled products.
- Completeness is **128/128 in every one of the 25 band×view cells for both dust
  treatments** (u, g, r, i, z × O1–O5 × attenuated and dust-free).
- Units preserved as delivered: `MJy/sr` for intensity, `Msun/pc2` for stellar-mass
  surface density, plus `Msun/yr/pc2`, `Gyr`, dimensionless. Intensity is never
  converted to mass.
- DR2 carries **no CTYPE/WCS**; `has_ctype=false` is recorded rather than invented,
  and the pixel-area assumption below is stated explicitly as an assumption.
- Every product appears twice in the archives (`TNG<id>_…` and `TNG0<id>_…`); the
  duplication is recorded (median 23 duplicated product classes per archive) rather
  than silently collapsed.

## Cross-pipeline consistency (within-ecosystem, not observational validation)

Our dust-free CIC projection under the frozen transform, compared with the
published DR2 stellar-mass map at 80×80:

| View | median corr (x-mirror) | median corr (direct) | x-mirror wins | median mass ratio |
|---|---|---|---|---|
| O1 | 0.999993 | 0.941596 | 128/128 | 1.000012 |
| O2 | 0.999993 | 0.937649 | 128/128 | 1.000014 |
| O3 | 0.999993 | 0.926273 | 128/128 | 1.000017 |
| O4 | 0.999993 | 0.933527 | 128/128 | 1.000016 |
| O5 | 0.999993 | 0.933527 | 128/128 | 1.000016 |

Surface densities are converted with a declared pixel area (1e4 pc² at the frozen
0.1 kpc/pixel) before any ratio; the ratio is 1.000012–1.000016, i.e. total masses
agree to 12–16 ppm.

**How to read this.** This is an internal consistency check between two products of
the same simulation ecosystem, both derived from the same stellar particles. It
corroborates orientation and mass normalisation — the frozen x-mirror beats the
direct orientation in 128 of 128 galaxies on a map this pipeline did not produce —
but high correlation is *not* evidence that the 3D geometry is correct, and it is
not observational validation. `geometry_verified` remains `false`.

## Leakage split

`split.json`: seed `2027`, stratified by stellar-mass tercile, ids ordered by
`sha256(seed:id)` inside each tercile and cut 0.70/0.15/0.15 →
**train 89 (30/30/29), val 21 (7/7/7), test 18 (6/6/6)**. Membership is a list of
subhalo ids, so every view, band and product of a galaxy stays in one partition by
construction. `membership_sha256`
`cb7cd759ca94d61d3ad6dd5fb15409f53550c3423a64f586bd3f0c67287ffdbe`.
**No training was performed on this cohort in this mission.**

## Cost, measured

- Raw network volume 73.8 GB for the campaign (per-galaxy raw peak: median 573 MB,
  max 671 MB). Resident storage stayed near one galaxy because raw bytes are deleted
  in a `finally` block after the record is written — this is why a 122 GB worst-case
  footprint fits a ~14 GB runner.
- Median 30.6 s per galaxy; 1.46 h of galaxy-level acquisition work spread over four
  dispatches (72.4 min full run, 21.1 min retry, 6.2 min refetch, 2 summary runs).

## Runs and provenance

| Run | Commit | Purpose | Result |
|---|---|---|---|
| `52006407780` | `c26c8dd` | first pilot, 4 galaxies | failed: downsample target/block confusion — 0 validated |
| `52006807002` | `f3082f3` | pilot after downsample fix | failed: `sorted()` over a `None` view — 0 validated |
| `52007137665` | `6f2b735` | 12 galaxies | 12 validated, 60/60 band×view cells |
| `52007901190` | `9cedf78` | full cohort | **113 validated**, 15 transport failures |
| `52016536684` | `d730707` | retry with backoff | **128 validated** |
| `52019161144` | `e3f4d3e` | refetch 12 legacy records | 128 uniform records |
| `52019993005` | `18e7aa2` | summary recompute | exact-mass residuals |
| `52020280101` | `e2ec20b` | summary + band×view matrix | canonical summary |

The first two runs are kept in the record with their failure modes: a helper that
confused a target size with a block size (its old test asserted the wrong reading,
which is why it passed), and a `sorted()` over a `None` view. Both are now covered
by tests that fail on the old behaviour.

## Limitations and what is *not* claimed

- No CCSN/AGN physics is modelled; DR2 intensity is not converted to mass.
- The published maps have no usable WCS, so cross-pipeline comparison rests on the
  frozen 80 kpc / 800 px assumption, stated in every record
  (`pixel_area_assumption`).
- 15 galaxies needed retries; the evidence for each attempt is in the manifest, and
  the retries recovered them rather than replacing them.
- Field retention is ~99.75 %: 0.25 % of stellar mass lies outside the 80 kpc
  aperture and is reported, not projected in.
- `geometry_verified=false`, projection losses remain disabled, no R2 training, no
  architecture change, `main` untouched.

## Next scientifically justified action

The cohort is now large enough to ask the question the pipeline was built for: with
the camera frozen and the split fixed, does a probabilistic 3D reconstruction
recover genuine/wind-separated stellar structure from 2D projections better than the
ellipsoidal baseline, at matched information? That requires a training decision that
this mission deliberately did not take — the split, seeds and evidence are in place,
and `training_performed=false` is recorded so the boundary stays explicit.
