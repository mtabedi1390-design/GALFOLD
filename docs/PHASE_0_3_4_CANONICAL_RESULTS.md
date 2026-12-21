# Phase 0.3.4 — Canonical A/B/C estimator comparison results

> **Provenance note (21 December 2026).** The original
> `docs/PHASE_0_3_4_CANONICAL_RESULTS.md` was produced on 17–18 December 2026
> on branch `phase-0.3.4/canonical-comparison`, which was **never pushed**
> (the session credential was read-only; see
> `docs/AGENT_HANDOFF.md` update of 17 December 2026). The document was not
> part of the M1.5 GitHub import. This file is a **reconstruction**: every
> number below is copied from documents that *are* in the repository —
> primarily `docs/audits/PHASE_0_M1_RECOVERY_AUDIT.md` and
> `docs/AGENT_HANDOFF.md` — and no value has been re-measured here. Where
> the recovery audit amended an earlier claim, the amended value is the one
> shown. Treat the underlying canonical run as historical evidence pending
> re-execution, not as a result reproduced in this checkout.

**Date of original work:** 17 December 2026 (claims audited 18 December 2026)
**Object:** TNG50-1, snapshot 99, subhalo 503987
**Input:** canonical particle set reconstructed from the public IllustrisTNG
cutout service (`build_canonical_input_from_tng_api.py`, original branch
only), verified against every audited invariant.

## 1. What was executed

1. The Phase 0.3 estimator was audited against the historical notebook
   algorithm (`Untitled.ipynb` cell 13) and pinned with a verbatim
   transcription test.
2. Two latent defects on the production path were fixed: a CSV-writer crash
   on text columns, and the 50 × R_half aperture being mis-keyed as 49
   because `50 * R_half / R_half` evaluates to `49.99999999999999` in
   float64. **Both defects were still present in `main` at the time of the
   21 December 2026 integration and were repaired there with regression
   tests** (see `docs/BRANCH_INTEGRATION_AUDIT.md`).
3. The gate tolerance was reduced from `5e-5` to `1e-6` to match the
   six-decimal precision of the notebook's recorded summary table; the
   six-decimal reference values are reproduced in §2.
4. The canonical A/B/C comparison was executed: **Variant A gate passed**
   at `1e-6`, 18 summary rows, 263 iteration rows, 26.2 s, 1.07 M particles.
5. `run_estimator_ground_truth_validation.py` (72 synthetic runs) quantified
   recovery error, sampling floor, centre bias, and aperture self-similarity.
6. Test suite: 93 passing (up from 53) on that branch.

The scripts `build_canonical_input_from_tng_api.py`,
`run_estimator_ground_truth_validation.py`, and
`scripts/audits/audit_phase_0_3_4_claims.py` existed only on the unpushed
branches and were **not** recovered. They must be re-implemented before any
re-execution.

## 2. Variant A gate reference (cell 13, `display(summary.round(6))`)

Now implemented in `scripts/analysis/compare_ellipsoidal_estimators.py` as
`HISTORICAL_REFERENCE` with `GATE_TOL = 1e-6`:

| R/R_half | N | b/a | c/a | iterations |
|---|---|---|---|---|
| 1 | 575,540 | 0.454728 | 0.320712 | 16 |
| 2 | 835,705 | 0.654349 | 0.242951 | 22 |
| 5 | 1,026,534 | 0.959102 | 0.323840 | 9 |
| 10 | 1,048,448 | 0.961870 | 0.422024 | 7 |
| 20 | 1,062,599 | 0.670145 | 0.372519 | 22 |
| 50 | 1,072,638 | 0.804787 | 0.401956 | 6 |

## 3. Input identity — audited scope

| Test | Result |
|---|---|
| Particle count, wind particles | identical |
| Σ mass (1e10 M☉/h) | 4.153311554065965, identical to all printed digits |
| Particle R_half | 3.225964997376438 kpc, difference 0.0 |
| Enclosed mass, six apertures | reproduces the notebook to ≤ 1.3e-7 relative |
| Variant A N, iterations, b/a, c/a | gate passed at 1e-6 |
| Particle-level identity via `ParticleIDs` | **not demonstrated** (original run); closed later by the Phase 1 pairing work, which recorded the sorted-ID SHA-256 `9cd5d310…dfc9` |

Claims of "bit-identity" are to be read as "identical under every audited
invariant", nothing stronger.

## 4. Membership differences between variants (audited, amended)

Direct mask measurement (`A xor C`, `A xor B`):

| R/R_half | N_A | N_A − N_C | A xor C | A xor B |
|---|---|---|---|---|
| 1 | 575,540 | −26 | 652 | 0 |
| 2 | 835,705 | +23 | 867 | 0 |
| 5 | 1,026,534 | −16 | 68 | 0 |
| 10 | 1,048,448 | −1 | 9 | 0 |
| 20 | 1,062,599 | −54 | 74 | 0 |
| 50 | 1,072,638 | 0 | 0 | 0 |

Variant B returns a mask identical to Variant A at every aperture on this
galaxy. The earlier claim "recentring moved at most 54 particles" was a
lower bound inferred from counts and is superseded by the direct
symmetric-difference measurements above.

## 5. Orientation uncertainty (bootstrap, 25 resamples, seed 20261218)

| R/R_half | b/a | sd(b/a) | mean axis angle | p95 axis angle |
|---|---|---|---|---|
| 1 | 0.45473 | 1.44e-3 | 0.21° | 0.47° |
| 5 | 0.95910 | 1.62e-3 | 0.79° | 1.99° |
| 20 | 0.67015 | 5.11e-3 | 0.27° | 0.48° |

Bootstrap scatter measures particle-sampling variability only; it excludes
the systematic error of the shared ellipsoidal model. The sampling floor on
b/a (1.4e-3 – 5.1e-3) is three orders of magnitude above the 1e-6 gate
tolerance: the gate is a determinism check and must never be read as a
statistical agreement test.

## 6. Standing caveats

- Synthetic reference experiments use constant-mass subsets of a truncated
  Hernquist/triaxial construction; the untruncated second moment diverges
  and is not a usable reference.
- The canonical run above was executed on unpushed branches with a
  now-compromised API key (rotation status unknown). Re-execution requires
  a rotated credential, the re-implemented scripts, and explicit approval.
- Nothing in this document establishes generalisation, uncertainty
  calibration, or any neural-reconstruction claim.
