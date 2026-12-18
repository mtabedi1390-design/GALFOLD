# Phase 1.4 — Full-cohort acquisition

**Date:** 18 December 2026
**Decision: `NOT_READY`.** The cohort is verified and the acquisition pipeline
is built and proven on real data, but the full 1,154-galaxy cohort **cannot be
acquired in this environment**. The blocker is quantified below.

## 1. Measured resource requirement

Measured on real downloads, not estimated:

| Product | Measured size | Source |
|---|---|---|
| DR2 atlas (`skirt_atlas2.tar.gz`) | 546,797,828 B (TNG1), 663,060,445 B (TNG2) | manifest |
| PartType4 cutout (5 fields incl. `Velocities`) | 357,826,560 B (TNG1) | manifest |

Mean ≈ 963 MB per galaxy. **Full cohort ≈ 1.11 TB.**

| Resource | Required | Available | Verdict |
|---|---|---|---|
| Storage | 1.11 TB | 22 GB | **50× shortfall** |
| Time at 6.2 MB/s measured | ~50 h | — | exceeds any single session |
| Time at the 538 KB/s first probe | ~24 days | — | rate-limited probe |

The earlier estimate of 737.8 GB used a 43 MB cutout size taken from a 4-field
cutout. Adding `Velocities` — required by M1.4 §6 to reconstruct the FO/EO
angular-momentum axes — makes the cutout **8× larger**. That correction alone
raises the cohort requirement from ~740 GB to ~1.11 TB.

## 2. What was actually achieved

- **Cohort verified:** 1,154 unique subhalo IDs from the official catalogue
  (`baes24_tng50_skirt_atlas.txt`), no duplicates, parsed by
  `galfold.cohort.parse_catalogue`, which asserts uniqueness.
- **Pipeline built and proven on real data:** resumable `.part` downloads,
  HTTP 206 range continuation, exponential backoff, `Retry-After` handling,
  `Content-Length` verification, per-file SHA-256, JSONL manifest.
- **Acquired:** 2 DR2 atlases + 1 PartType4 cutout = **1.57 GB**, checksummed.
- **Coverage: 2/1,154 galaxies (0.17 %).** One cutout was interrupted and
  correctly left as `.part` rather than promoted to a complete file — the
  atomic-write design behaving as intended.

## 3. Gates

| Gate | Result | Basis |
|---|---|---|
| G0 Environment and access | **PASS** | API authenticated; storage and bandwidth measured |
| G1 Cohort integrity | **PASS** | 1,154 unique IDs, official catalogue, uniqueness asserted |
| G2 DR2 acquisition | **FAIL** | 2/1,154; 50× storage shortfall |
| G3 Particle acquisition | **FAIL** | 1/1,154 |
| G4 Coordinate contract | **PASS** (carried) | Phase 1.3 contract, source-verified angles |
| G5 3D target generation | **FAIL** | not attempted at scale |
| G6 Pairing and leakage control | **FAIL** | requires the cohort |
| G7 Population validation | **FAIL** | requires the cohort |
| G8 Reproducibility | **PARTIAL** | pipeline + manifest + provenance; dataset incomplete |
| G9 Software delivery | **PARTIAL** | branch committed; no PR (read-only token) |

## 4. What the blocker actually is

Not authentication, not software, not science: **storage and transfer volume**.
Completing the cohort needs ~1.1 TB of durable storage and ~50 h of sustained
transfer at the measured rate.

**Required to proceed:** a host with ≥1.2 TB free durable storage, a stable
network path, and permission to run a ~50 h resumable job. The existing CLI
supports exactly that:

```
export TNG_API_KEY=...          # owner's shell only
python scripts/data/acquire_cohort.py --root /path/with/1.2TB --limit 1154
```

It is idempotent and resumable, so an interrupted run continues where it
stopped.

## 5. What was NOT done, and is not claimed

No 3D volumes, no pairing index, no split manifest, no population validation,
no O2 cross-galaxy investigation. None of these is possible with 2 galaxies,
and none is claimed.

## 6. Scientific statement

The DR2 products are synthetic observations, not real telescope data. Nothing
here constitutes observational validation. A single 2D view does not uniquely
determine 3D structure; the near/far and roll-basin ambiguities from Phase 1.3
remain open and must be carried into any future evaluation.
