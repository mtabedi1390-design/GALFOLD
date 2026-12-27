# 01 — The official DR2 cohort, independently retrieved and verified

**Scope statement, first and unambiguous.** This cohort is the *published TNG50-SKIRT DR2
imaging sample*: 1 154 subhalos of TNG50-1 at snapshot 99 (z = 0), the sample described by
the DR2 atlas release. It is **not** every TNG50 subhalo, and it is **not** a multi-snapshot
or multi-epoch dataset. Every number below is about that sample only.

## 1. The authoritative catalogue

| Property | Value |
|---|---|
| URL | `https://www.tng-project.org/files/data/baes24_tng50_skirt_atlas.txt` |
| Bytes | 90 024 |
| SHA-256 | `fcf0b5967ed95827455bacd677e4031a0ee657665817f157832b476ce467edd3` |
| Rows (after header/comments) | **1 154** |
| Duplicate subhalo IDs | none (the parser refuses duplicates) |
| Retrieved | on a networked GitHub Actions runner by `scripts/data/acquire_full_dr2.py inventory` |
| Verified against | the hash recorded by the Cohort-128 work in `docs/evidence/cohort128/selection.json` |

The catalogue is now committed as data-with-provenance at
`docs/evidence/full_tng50_dr2/catalogue.json` (provenance block + the 1 154 rows). The
inventory stage records the byte length *and* the SHA-256 it observed, so a silent change
in the published file cannot pass unnoticed: the stage prints a warning when the identity
differs and writes the observed identity either way.

## 2. Per-member properties

For every one of the 1 154 members the inventory (`inventory.json`) records:

| Field | Source | Verified how |
|---|---|---|
| `subhalo_id` | catalogue column 0 | unique, asserted |
| `snapshot` | contract | fixed at 99 for every member |
| stellar, gas, dark-matter mass, SFR | catalogue columns 1–5 | parsed, NaN-padded if short |
| `fof_id` (`grnr`) | TNG subhalo API | 1 154 / 1 154 resolved |
| `api.mass_stars`, `api.mass_gas`, `api.sfr`, `api.windmass`, `api.snap` | TNG subhalo API | recorded per member |
| `api_ok`, `api_error` | API call | failures recorded, never hidden |
| `reserved_camera_audit` | contract | 10 members, see §4 |
| `products.*`, `views_present`, `bands_present` | acquisition | filled only when the product exists |

**Host resolution.** The TNG subhalo metadata exposes the FoF group as `grnr`
(`SubhaloGrNr`). All 1 154 members resolved through that field; the fallback order is
declared in `galfold.full_dr2.HOST_FIELDS` and the *field actually used* is written per
galaxy, so a change in the API surface shows up in the evidence instead of silently
changing the grouping. The 1 154 members belong to **712 distinct FoF hosts**; the size
distribution is dominated by single-member hosts (570 hosts with one member) with a small
number of very large groups (52, 29, 28, 23, 22 members).

**Catalogue mass range.** Stellar mass spans 6.34 × 10⁹ – 8.21 × 10¹¹ M☉
(log₁₀ 9.80 – 11.91), median 1.93 × 10¹⁰ M☉; 144 members have catalogue SFR = 0. This is
the mass range the 80 kpc cube has to serve (see doc 04).

## 3. What is *not* verified here

* The catalogue's own internal selection function (why these 1 154 and not others): no
  independent re-derivation of the selection is attempted; the file is taken as the
  published sample.
* The imaging products for 1 148 of the 1 154 members: not acquired yet (doc 03).
* Any subhalo outside the published sample, at any snapshot: out of scope by statement.

## 4. The ten reserved camera-audit galaxies

They are present in the inventory, carry `reserved_camera_audit: true`, are excluded from
every partition, and are excluded from `acquire` unless asked for explicitly.

`63871, 63891, 184935, 208816, 208818, 418335, 544697, 582137, 601997, 610988`

Their FoF hosts (1, 1, 6, 8, 8, 60, 235, 360, 457, 508) also contain ordinary members, which
*are* eligible. So a reserved galaxy's host can appear in a partition through its other
members. This is stated explicitly rather than glossed over: the reserved *galaxies* never
enter a partition, and the split's leakage check operates on hosts of eligible members.

## 5. Reproduction

```
python scripts/data/acquire_full_dr2.py inventory \
  --evidence docs/evidence/full_tng50_dr2 --cache /tmp/dr2_cache --workers 8
```

Runs on a networked runner only. A re-dispatch reuses every host already verified in the
committed inventory (and the cached per-subhalo metadata artifact), so it costs nothing to
repeat; `--no-reuse` forces a full re-query.
