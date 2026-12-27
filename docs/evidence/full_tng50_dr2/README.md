# Mission 6 — Full TNG50-SKIRT DR2 dataset expansion and scientific validation

**Verdict: `CONDITIONALLY READY — DATA OR SCIENTIFIC BLOCKERS REMAIN`.**

The cohort, the contract and the pipeline are established and verified on real products.
The dataset itself is **2.60 % complete** (30 / 1 154 members with verified tensors). The
remaining 1 124 members are unattempted, not unavailable, and the blocker is transfer
volume and runner time — quantified below. No model was trained; no optimizer was
constructed; `optimizer.step()` never ran.

## Exact completeness

| Quantity | Value |
|---|---|
| Official DR2 imaging sample (snapshot 99) | **1 154** subhalos |
| Catalogue verified by bytes + SHA-256 | `fcf0b5967ed95827455bacd677e4031a0ee657665817f157832b476ce467edd3` (90 024 B) |
| Members inventoried | **1 154 / 1 154** |
| FoF host resolved (`grnr`) | **1 154 / 1 154** (712 distinct hosts) |
| Reserved camera-audit galaxies | 10, inventoried, excluded from every partition |
| Verified product sets (5 views × 5 bands + target) | **30** |
| Missing products | **1 124** (all unattempted; none irrecoverable) |
| Completeness | **2.60 %** |

## Partitions (FoF-host grouped, no host leakage)

| Partition | Galaxies | Hosts | Seed | Membership SHA-256 |
|---|---|---|---|---|
| train | 845 | 528 | 2029 | — |
| val | 154 | 110 | 2029 | — |
| test | 145 | 70 | 2029 | — |
| total | **1 144** | 692 | | `bf9db1adbabd169696a05727f899ac9c493e0812c8e483d6b88939d930e253c8` |

Host leakage: **0**. The Cohort-128 split, its hash and its tensors are untouched.

## Mass accounting (30 real galaxies)

| Statistic | Value |
|---|---|
| Catalogue reconciliation, worst | 4.49 × 10⁻⁶ relative (4.5 ppm) |
| Deposition conservation, worst | 3.45 × 10⁻¹⁵ |
| Target-integral vs in-domain mass, worst | 1.49 × 10⁻⁹ (float32 storage) |
| Out-of-domain fraction: median / mass-weighted / max | 0.24 % / 2.94 % / 7.22 % |
| Galaxies above 5 % / 10 % / 20 % loss | 2 / 0 / 0 (of 30) |
| Renormalised masses | 0 |

## Real-data verification (13/13 checks)

Forward **and backward** on real tensors; `GCBPUModel` with 155 619 parameters; parameter
checksum identical before and after (`f0f8c1d6…`); gradient norm 24 794.44; loss 686.43;
batch `(2, 5, 10, 100, 100)` images, `(2, 1, 64, 64, 64)` targets; train partition only;
normalisation fitted on train only and owned by this split; `optimizer_steps = 0`;
`training_performed = false`. Full detail in `06_real_data_verification.md` and
`verification.json`.

## Blockers (why this is not `FULL DR2 DATASET VERIFIED`)

1. **1 124 of 1 154 members have no products.** Measured cost of finishing: ≈ 546 GB of
   transfer (486 MB/galaxy measured) and ≈ 11 h of networked runner time, spanning ≈ 6–8
   dispatches of the `full_dr2_loader` job (240-minute timeout, 120-minute acquisition
   budget, tensor artifact resumable across dispatches). Phase 1.4's independent probe
   measured ≈ 963 MB/galaxy and ≈ 50 h, so the honest range is **11–50 h and 0.5–1.4 TB**.
2. **The target-domain audit is 30/1 154.** The 80 kpc cube keeps ≥ 92.8 % of genuine mass
   in every audited galaxy and loses ≤ 8 % at the top of the mass range, but the extremes of
   the cohort are unaudited, and the mission forbids changing the domain to improve
   retention. The audit completes mechanically when the products exist.
3. **No authorised training has run**, by design. A checkpoint does not exist for this
   cohort, and the test partition has never been read by a model.

## The exact next training configuration (for the owner's authorisation)

Once acquisition reaches 1 144/1 144, the authorised run is:

```
python scripts/train/canonical_pilot.py \
  --dataset /path/to/full_dr2_tensors \
  --out /tmp/full_dr2_pilot \
  --preset main \
  --authorize-optimizer-steps
```

with, unchanged from Version 1: `GCBPUModel` (64³ output, 100 × 100 × 5 views × 5 bands,
mass-only uncertainty, `lambda_proj = 0`), natural-log total mass, the Full-DR2 split
`bf9db1ad…` (845 / 154 / 145), train-only normalisation, and the ContractedV1 objective
`L = L_shape + λ_M · L_mass`. The pilot's first authorised step count, learning rate and
stopping policy are the mission-5 configuration; nothing in this mission changes them.

Authorisation required: (a) complete the remaining acquisition (or accept a labelled
subset), (b) owner sign-off to run optimizer steps, (c) confirmation that the test partition
stays sealed until a separate evaluation authorisation.

## Contents

| File | What it is |
|---|---|
| `01_official_cohort_inventory.md` | the 1 154 members, sources, host resolution, reserved galaxies |
| `02_data_and_split_contract.md` | the Full-DR2 contract and the FoF-grouped split |
| `03_acquisition_and_completeness.md` | resumable acquisition, per-galaxy manifests, gaps, measured cost |
| `04_mass_accounting_and_domain_audit.md` | mass reconciliation, conservation, 80 kpc adequacy |
| `05_pipeline_integration.md` | how one reader serves two contracts without a fork |
| `06_real_data_verification.md` | the 13/13 real-data verification and the defects it found |
| `catalogue.json`, `inventory.json`, `split.json` | machine-readable cohort, inventory and split |
| `acquisitions.jsonl`, `mass_reconciliation.json`, `verification.json`, `readiness.json` | per-galaxy manifests, accounting, verification, scorecard |
| `logs/` | inventory, acquire, verify, report and pytest logs from the dispatched run |

## Readiness scorecard

`readiness.json`: **13 / 14 checks true**. The single false check is `products_complete`,
which is exactly the blocker above; everything else — catalogue identity, full inventory,
unique membership, reserved protection, host-grouped split without leakage, deterministic
seed, verified hosts, unchanged target domain, mass conservation, no renormalisation, real
galaxies verified, real forward/backward verified, no training — is true.
