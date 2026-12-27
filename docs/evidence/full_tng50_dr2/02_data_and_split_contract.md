# 02 — The Full-DR2 data and split contract (v1)

Contract version: `full-dr2/v1`. Split schema: `galfold.full_dr2.split/v1`.
This contract **does not touch Cohort-128**: different membership, different split file,
different dataset schema version, different provenance field. Both are readable by the same
loader because the differences are named in `galfold.cohort_contract.DatasetContract`.

## 1. Physical contract (shared with V1, unchanged)

| Element | Value | Audited in |
|---|---|---|
| Target domain | cube of 80 kpc on a side, centred on `SubhaloPos` | doc 04 |
| Grid | 64 × 64 × 64 voxels, 1.25 kpc per voxel | doc 04 |
| Target quantity | genuine stellar mass per voxel, M☉/voxel | doc 04 |
| Stellar population | `PartType4` with `GFM_StellarFormationTime > 0` | doc 03 |
| Images | 5 views (O1…O5) × 5 bands (u, g, r, i, z), attenuated SKIRT, 100 × 100 | doc 03 |
| Image unit | MJy/sr, block mean 8 × 8 from the native 800 × 800 | doc 03 |
| Image-plane transform | `[[-1,0],[0,1]]`, applied exactly once at ingestion | doc 06 |
| Normalisation | `asinh(x/scale_band)` then `(f − centre_band)/spread_band`, fitted on **train only** | doc 06 |
| Mass convention | natural log of total mass, mass-only uncertainty, `lambda_proj = 0` | doc 05 |

No element of the physical contract was changed to improve retention or statistics.

## 2. Membership

* 1 154 catalogue members, all at snapshot 99.
* 10 reserved camera-audit galaxies: inventoried, excluded from every partition.
* 1 144 eligible members assigned to exactly one partition.

## 3. Split: grouped by FoF host, deterministic, independently derived

**Algorithm** (implemented in `galfold.full_dr2.assign_host_split`, documented as data):

1. Eligible members are those with `in_split = true` (1 144).
2. Members are grouped by their FoF host (`grnr`): 692 hosts contain eligible members.
3. Hosts are ordered by `sha256("<seed>:<host>")` — a reproducible shuffle whose order
   depends on neither the subhalo ID nor the mass.
4. Each host, in that order, goes to the partition whose **stellar-mass fraction** is
   furthest below its target (ties broken by count deficit). Whole hosts move, never
   individual members.
5. Membership is hashed as
   `sha256("{\"schema\":\"galfold.full_dr2.split/v1\",\"partitions\":{...}}")` with sorted
   JSON — a different payload from the Cohort-128 hash, so the two can never collide.

Seed: **2029** (the Cohort-128 split used 2027 with a different algorithm and a different
payload; no assumption of that split is reused). Target fractions: 0.70 / 0.15 / 0.15.

**Result**

| Partition | Galaxies | FoF hosts | Stellar mass total (M☉) | Median mass (M☉) | Terciles (low/mid/high) | Realised fraction |
|---|---|---|---|---|---|---|
| train | 845 | 528 | 3.9041 × 10¹³ | 1.89 × 10¹⁰ | 283 / 288 / 274 | 0.7386 |
| val | 154 | 110 | 8.3374 × 10¹² | 1.86 × 10¹⁰ | 60 / 44 / 50 | 0.1346 |
| test | 145 | 70 | 8.3391 × 10¹² | 2.24 × 10¹⁰ | 39 / 49 / 57 | 0.1267 |
| **total** | **1 144** | **692** | 5.5718 × 10¹³ | — | 382 / 381 / 381 | 1.0000 |

Membership SHA-256: **`bf9db1adbabd169696a05727f899ac9c493e0812c8e483d6b88939d930e253c8`**
Host leakage across partitions: **0** (asserted at construction; the splitter raises
rather than emitting a split with a shared host).

The realised fractions (0.739 / 0.135 / 0.127) differ from 0.70 / 0.15 / 0.15 only because
hosts are indivisible: a 52-member host must land whole. Mass balance is the assignment
objective, which is why val and test carry almost identical total mass (8.34 × 10¹² each)
despite 154 vs 145 galaxies.

## 4. Dataset contract (`dataset_manifest.json`)

| Key | Value |
|---|---|
| `schema` | `galfold.tensor_dataset/v1` (tensor layout, unchanged) |
| `data_contract_version` | `full-dr2/v1` |
| `split_membership_sha256` | the hash above |
| `split_source` | `docs/evidence/full_tng50_dr2/split.json` |
| `target_contract` | `cohort128-target/fov80-n64/v2` (unchanged by design) |
| `input_contract` | 5 views × 5 bands, MJy/sr, block mean 8×8, frozen transform, `asinh` normalisation fitted on train |
| `normalization_fit_partition` | `train` |
| `complete_subset` | `true` while fewer than 1 144 products exist |
| `reserved_excluded` | the ten reserved IDs |

The reader (`galfold.full_dr2.FullDR2Dataset`) refuses a dataset whose data-contract
version, split checksum, target domain or normalisation ownership disagree with the split
file it is given. The Cohort-128 reader refuses a Full-DR2 split, and vice versa — tested in
both directions (`tests/test_full_dr2.py`).

## 5. Fingerprints in this directory

| File | Content |
|---|---|
| `catalogue.json` | catalogue identity + 1 154 rows |
| `inventory.json` | per-member record, host, catalogue properties, product state |
| `split.json` | partitions, hosts, statistics, membership hash |
| `coverage.json` | completeness and gap report |
| `acquisitions.jsonl` | one line per acquired galaxy: checksums, coverage, populations, mass accounting |
| `mass_reconciliation.json` | per-galaxy target vs catalogue mass, summary statistics |
| `verification.json` | real-data forward/backward verification (doc 06) |
| `normalization.json` | the train-only preprocessing parameters actually fitted |
| `readiness.json` | machine-readable readiness scorecard |
