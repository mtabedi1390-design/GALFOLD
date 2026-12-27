# Full DR2 128³ evidence package

**Verdict: `BLOCKED — DATA, SCIENTIFIC OR COMPUTATIONAL REQUIREMENTS NOT MET`**

This directory holds everything Mission 7 produced: a genuinely new 128³ target contract built
from the raw TNG50-SKIRT particles, a 64³-versus-128³ resolution audit on real galaxies, the
integration of that contract into the training pipeline, and the first real-data 128³ training
run — twenty authorised optimiser updates on two genuine Train galaxies with a genuine
validation galaxy, on a CPU-only runner. The full-cohort run (845 Train / 154 Val / 145 Test)
did not happen: 3 of 1144 cohort members have 128³ products, and the configured runner has no
GPU. Both are recorded below rather than worked around.

| Question | Answer in this package |
| --- | --- |
| Is the 128³ target genuine (from particles, not upsampled)? | Yes — `01`, `02`; `upsampling_used: false`, deposition residuals ≤ 2.0e-15 |
| Is it a *separate versioned contract*? | Yes — `full-dr2-target/fov80-n128/v1`, 0.625 kpc voxels; `01` |
| Can the pipeline load it and refuse the 64³ one? | Yes — `04`, `05`; 14/14 verification checks, cross-contract load refused |
| Did real 128³ training happen? | Yes, a two-galaxy smoke run: 20/20 authorised optimiser updates, `05` |
| Did the full cohort train? | No — 3/1144 products acquired; `02`, `06` |
| Is there a GPU measurement? | No — the runner is CPU-only; `04`, `06` |
| Was the Test partition read? | No, by construction and by check (`test_partition_untouched`) |

## Contents

- `01-target-contract.md` — the 128³ contract, its units, and why it is a separate version.
- `02-acquisition-and-mass-accounting.md` — the three acquired galaxies, their checksums, and
  catalogue-versus-particle reconciliation.
- `03-resolution-audit.md` — 64³ versus 128³ from the same particles, plus the honest statement
  about what "128³" means next to 100×100 images.
- `04-model-and-hardware.md` — the versioned 128³ model config, device plumbing, and the
  measured hardware: CPU only, 8.1 GB for one 128³ micro-batch, 30.85 s forward+backward.
- `05-smoke-run.md` — the authorised 20-update run, its acceptance table, and its checkpoint.
- `06-blockers-and-verdict.md` — the stop conditions that fired and the verdict.

## Machine-readable artefacts (produced by the dispatched job, not by hand)

| File | What it is |
| --- | --- |
| `split.json` | the committed cohort split, membership sha256 `bf9db1ad…253c8`, seed 2029 |
| `inventory.json`, `coverage.json` | cohort inventory and completeness against 1154 members |
| `acquisitions.jsonl` | one row per acquired galaxy: product checksums, mass accounting, targets |
| `normalization.json` | train-only normalisation, `cohort128-preproc/asinh-robust/v1` |
| `mass_reconciliation.json` | catalogue-versus-particle mass accounting for the 128³ cubes |
| `resolution_audit.json` | 64³/128³ audit, per galaxy and aggregated |
| `verification.json` | 14 contract/batch checks, zero optimiser steps |
| `smoke_report.json` | hardware measurement, the 20-update run, checkpoint and cross-contract checks |
| `readiness.json` | readiness for this subset: 14/16 (completeness and catalogue identity fail) |
| `test_results.json` | the suite that ran alongside (`950 passed, 4 skipped`) |
| `logs/` | raw logs of every stage, including the failures described in `06` |

## Provenance

- Branch `arena/25e818cd-galfold`, evidence commit `097533d`, code commits `065aea3`, `182b651`,
  `a38b3bb`, `ed49ba7` on top of mission-6 HEAD `6b280376493d50ec501d605303ce4581a61010ce`.
- CI run `52179388112` (dispatch `cohort_count=dr2x:2`), job `full_dr2_128_loader`, cpu runner
  `Linux-7.0.0-1024-azure-x86_64`, `torch 2.16.0+cu132`, 4 CPUs, no CUDA device.
- The next section of this file's history — `docs/evidence/full_tng50_dr2/` — remains the
  mission-6 record and is untouched.

## What this package does *not* claim

- It does not claim a scientifically usable 128³ model. Twenty updates on two galaxies is a
  plumbing test; the validation metric after 20 updates is still ≈ the initialisation error
  (`median_abs_log_mass_error` 24.59, predicted mass ≈ 0), exactly as expected.
- It does not claim a GPU result, a GPU memory figure, or GPU step time.
- It does not claim the 128³ grid resolves 625 pc of *observable* structure; see `03`.
- It does not claim any Test-partition number. The final held-out evaluation is still pending
  separate authorisation.
