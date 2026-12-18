> **CORRECTION (M1.4-R2).** The CORE retention figure of 83.24 % in §D is
> **non-canonical**. That run used `extent_kpc` as a full side length and a
> count median for R_half, giving a box of half-extent 2.5 R_half. The
> canonical CORE (half-extent 5 R_half) retains **96.34 %**, and EXTENDED
> retains 99.93 %. The `cic_mass_error: 0.0` printed there was rounded for
> display; the true value is ~1e-16. See
> `docs/PHASE_1_4R2_GEOMETRY_RECONCILIATION.md`.

# M1.4-R — Resource audit and lean data path

**Date:** 18 December 2026
**Branch:** `phase-1/m1-pairing-harness`

## A. Resolving the three contradictions

### A1. "76 GB" versus "22 GB"

Both are real; they refer to **different filesystems**, and the 76 GB figure was
misleading.

| Mount | Device | Size | Used | Avail | Role |
|---|---|---|---|---|---|
| `/` | overlay | 72 G | 21 G | **51 G** | container OS root, ephemeral |
| `/workspace` | `/dev/nvme0n2` | 25 G | 2.9 G | **22 G** | the durable data volume |
| `/etc/hosts` | `/dev/root` | 72 G | 21 G | 51 G | bind mount of `/` |

`quota` is not installed on this host, so per-user quota could not be measured.

76 GB was `24.8 + 51` — arithmetically correct but operationally wrong, because
the overlay is the container's own root filesystem. Scientific data must live on
`/workspace`. **The usable figure is 22 GB.**

### A2. "538 KB/s" versus "6.2 MB/s"

The 538 KB/s came from a single `Range: bytes=0-20000000` probe on one file; the
6.2 MB/s came from sustained authenticated full-file transfers (547 MB in 88 s,
663 MB in 93 s). The probe was measuring a throttled range path, not the
sustained rate. **Sustained rate is 6.2 MB/s**; the 538 KB/s figure is discarded.

### A3. "688 GB" versus "1.11 TB"

Both were wrong, in opposite directions.

| Basis | Atlas | Cutout | Per galaxy | Cohort |
|---|---|---|---|---|
| Original estimate | 596 MB | 43 MB (4 fields) | 639 MB | 738 GB |
| Post-M1.4 estimate | 605 MB | 358 MB (5 fields, one massive galaxy) | 963 MB | 1.11 TB |
| **Stratified measurement** | **567 MB** (6 galaxies) | see below | — | see below |

The 1.11 TB figure **over-generalised from subhalo 1**, one of the most massive
galaxies in the sample (≈5.6 M stellar particles). The canonical galaxy has
1.07 M. Using one galaxy as the population mean was the error.

**Measured atlas sizes**, stratified across stellar mass (6.6e9 – 4.5e10 M☉):

| Subhalo | M⋆ | Atlas bytes |
|---|---|---|
| 650791 | 6.6e9 | 577,523,007 |
| 645295 | 8.5e9 | 546,355,668 |
| 63879 | 1.2e10 | 470,438,623 |
| 368844 | 1.7e10 | 586,426,674 |
| 575190 | 2.6e10 | 625,391,060 |
| 459557 | 4.5e10 | 595,333,694 |

Mean **567 MB**, range 470–625 MB, and only weakly mass-dependent.

**Exact per-particle costs**, derived from two real files (not assumed):

| Field set | Bytes/particle | Verified from |
|---|---|---|
| 4 fields (Coords, Masses, GFM_FormationTime, ParticleIDs) | **40.0** | 42,991,616 B / 1,073,719 particles |
| 5 fields (adds Velocities) | **64.0** | 358 MB / ≈5.59 M particles |

## B. Data tiers

| Tier | Fields | Bytes/particle | Serves |
|---|---|---|---|
| **1** | Coordinates, Masses | 28 | O1–O5 stellar-mass reconstruction |
| **2** | + Velocities, GFM_StellarFormationTime, ParticleIDs | 64 | FO/EO angular-momentum axes, provenance |

Tier 1 is **44 %** of tier 2's size. The DR2 paper defines FO/EO by the stellar
angular-momentum vector over 0.5–2 R_half, which needs velocities; Tier 1 alone
cannot reproduce them.

**Remaining unknown:** the cohort's particle-count distribution. The cutout
endpoint is generated on demand and does not honour `Range`, so `Content-Range`
sizes are unavailable; only full downloads give a size. A stratified cutout
sample (≈20 galaxies) is required to fix the mean. With N = 2 M particles:
tier 2 ≈ 128 MB, total ≈ 695 MB/galaxy, **cohort ≈ 800 GB**. That is an
*estimate*, and it is labelled as one.

## C. Execution environments

Only this container is available. `/workspace` (22 GB) is the only durable
volume; no TNG Lab host is reachable from here and none was assumed. No paid
infrastructure was contacted.

## D. Single-galaxy end-to-end

Canonical subhalo 503987, all inputs re-verified by SHA-256 before use.

| Check | Result |
|---|---|
| Particles | 1,073,719 |
| Total stellar mass | 6.131254139453742e10 M☉ |
| CIC mass error (grid vs particles) | **0.0** (exact) |
| CORE 64³, 5 R_half (15.47 kpc, 0.242 kpc voxels) | retains **83.24 %** |
| EXTENDED 64³, 50 R_half (154.66 kpc, 2.417 kpc voxels) | retains **99.15 %** |

**Finding: the 5 R_half CORE volume truncates 16.8 % of the stellar mass** for
this galaxy. CORE is therefore not mass-complete and must always be paired with
the EXTENDED volume for any conservation-sensitive analysis. This contradicts an
implicit assumption that 5 R_half is effectively complete.

Projection and pairing were validated in Phases 1.1–1.3 (r ≥ 0.9985 across
O1–O4 with published lines of sight); they are not re-derived here.

## E. Probabilistic baseline — NOT DELIVERED

The 64³ conditional baseline was **not implemented**. Time and context were
consumed by the audit and the end-to-end run. No model output exists and none is
claimed. This remains the next executable step.

## F. Full-cohort acquisition schedule

| Tier | Products | Est. size | Status |
|---|---|---|---|
| Essential V1 | DR2 atlas + Tier 1 cutout | ≈695 GB | not acquired (2/1154) |
| Optional FO/EO | Tier 2 cutout | +72 GB | not acquired |
| Optional spectra | 344-bin cubes | unmeasured | not acquired |

At 6.2 MB/s, ≈695 GB is ≈31 h of transfer, plus ≈8 h for tier 2. The binding
constraint is **22 GB of storage**, not bandwidth. A host with ≥1 TB durable
space is required; the CLI already supports resumable acquisition.

## G. Gates reassessed

| Gate | Result | Evidence |
|---|---|---|
| G0 Environment | **PASS** | mounts, rates and sizes measured; quota tool absent |
| G1 Cohort integrity | **PASS** | 1,154 unique IDs |
| G2 DR2 acquisition | **FAIL** | 2/1154 |
| G3 Particle acquisition | **FAIL** | 1/1154 |
| G4 Coordinate contract | **PASS** | Phase 1.3, source-verified |
| G5 3D target generation | **PARTIAL** | CIC verified exactly on one galaxy; no cohort |
| G6 Pairing/leakage | **FAIL** | requires cohort |
| G7 Population validation | **FAIL** | requires cohort |
| G8 Reproducibility | **PARTIAL** | scripts, manifests, checksums |
| G9 Software delivery | **PARTIAL** | committed; no PR (read-only token) |

**Decision: `NOT_READY`.**
