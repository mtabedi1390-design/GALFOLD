# GALFOLD — Live Agent Handoff

> Continuity record between agents and sessions. Update after meaningful work. Historical notes are not proof of current runtime access or production validation.

## 1. Mission

Develop a reproducible scientific pipeline to test whether physically meaningful 3D stellar structure can be inferred from incomplete 2D astronomical information, using IllustrisTNG as controlled ground truth. The long-term target is probabilistic inference with explicit ambiguity and calibrated uncertainty.

## 2. Repository state observed on 12 December 2026

Repository: `mtabedi1390-design/GALFOLD`  
Default branch: `main`  
Branches observed at audit time: six.

| Branch | Head SHA (abbreviated) | Role |
|---|---|---|
| `main` | `1cab93e` | Public research showcase |
| `phase-0.3/ellipsoidal-comparison` | `56f8282` | Estimator comparison and TNG procedures |
| `phase-0.3.3/audit-repair` | `8515f8d` | Historical repair branch; overlaps Phase 0.3 |
| `docs/agent-operating-contract-v1` | `6ed5d44` | Governance and scientific-method documents |
| `codex/agent-foundation` | `2c3e404` | Python package, data contracts, tests, agent profiles |
| `funding/ai-agent-credits-readiness` | `6d5ad6a` | Same software foundation plus AI-credit support documents |

The current consolidation candidate is `integration/main-foundation-and-ci`. Verify its exact HEAD, PR, and CI result before relying on this handoff.

## 3. Software foundation in the integration candidate

- Phase 0.3 A/B/C ellipsoidal estimator comparison and Variant A reproduction gate.
- Unit-explicit canonical particle catalog schema and provenance validation.
- Read-only, chunked HDF5 adapter for the canonical catalog schema.
- Deterministic galaxy-identity split assignment with temporal grouping and overlap checks.
- Seeded SO(3) rotation sampling.
- Level 1 intrinsic projected stellar-mass maps with crop/deposition accounting.
- Synthetic Plummer projection pilot and machine-readable manifest.
- Specialist Codex agent profiles for physics audit, pipeline engineering, and test validation.
- Scientific governance, execution-safety, handoff, TNG execution, and AI-credit support documents.

This is not an end-to-end neural reconstruction model. Instrument-aware observation synthesis, model training/evaluation, real-observation validation, and the persistent self-organizing agent collective are not implemented.

## 4. Scientific reference case — historical audited context

- Simulation: `TNG50-1`
- Snapshot: `99`
- Subhalo: `503987`
- Stellar sample: `1,073,719` genuine PartType4 particles
- Previously audited physical stellar mass: approximately `6.131254e10 Msun`
- Previously audited physical half-mass radius: approximately `3.225901924 kpc`
- Previously recorded Hubble parameter: `0.6774`

Canonical and CIC HDF5 products are external to Git. Confirm file existence, hashes, source identifiers, units, and manifests in live TNG Lab before reuse. This document does not establish that the current session has TNG Lab access.

## 5. Validation evidence and limits

- Phase 0.3 synthetic regression suite: 24/24 passed on a historical Phase 0.3 GitHub Actions run dated 8 December 2026.
- Phase 1 development branch reported 40 local synthetic tests passing on 9 December 2026 at an earlier commit; rerun after integration.
- The old main branch had no workflow runs at the time of audit.
- No canonical TNG50 production run was verified in this repository audit.
- No trained neural reconstruction model or real-observation validation was established.

After integration, require successful full CI on the exact main SHA before TNG-side execution.

## 6. Active task ledger

| ID | Task | Status | Evidence / next action |
|---|---|---|---|
| INT-001 | Consolidate reviewed software and governance into main | Integration PR pending | `integration/main-foundation-and-ci` |
| QA-001 | Fix projection upper-edge accounting | Added with regression test; CI pending | projection module/tests |
| QA-002 | Reject non-finite split fractions | Added with regression test; CI pending | split module/tests |
| QA-003 | Validate HDF5 transformation metadata types | Added with regression test; CI pending | HDF5 adapter/tests |
| SCI-001 | Execute canonical TNG50 Variant A gate | Pending authorized TNG Lab run | Exact-SHA CI and explicit approval required |
| ML-001 | Implement and evaluate first inverse model and baselines | Not started | Separate bounded scientific design task |

## 7. Runtime and data safety

Previously reported TNG Lab paths:
- Simulation root: `/home/tnguser/sims.TNG/TNG50-1`
- Data/project area: `/home/tnguser/galfold`
- Separate code checkout: `/home/tnguser/galfold-code`

Verify live paths and quota before writing. Treat source simulation data as read-only. A GitHub or browser connection is not equivalent to shell/Jupyter access.

## 8. Handoff template

```text
TASK ID:
STATUS: complete | partial | blocked
UTC TIME:
AGENT / ROLE:
START COMMIT:
END COMMIT:
BRANCH / PR:
QUESTION:
CHANGES:
INPUT DATA AND IDENTIFIERS:
COMMANDS RUN:
TESTS AND RESULTS:
ARTIFACTS / LOGS:
UNVERIFIED ITEMS:
RISKS / LIMITATIONS:
NEXT TASK:
APPROVALS NEEDED:
```

## 9. Decision log

Append dated decisions with rationale and evidence. Do not silently rewrite prior decisions; supersede them with dated entries.
