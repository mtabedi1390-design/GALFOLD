# GALFOLD — Live Agent Handoff

> This document is the continuity record between agents and sessions. Update it at the end of every meaningful task. Do not treat historical entries as proof of current repository or runtime state.

## 1. Current mission

Develop a reproducible scientific pipeline to test whether 3D stellar structure can be reconstructed from 2D projected data, using IllustrisTNG as controlled ground truth.

## 2. Current verified state

**Repository:** `mtabedi1390-design/GALFOLD`  
**Default branch:** `main`  
**Known branches at the time this governance package was prepared:** `main`, `phase-0.3/ellipsoidal-comparison`, `phase-0.3.3/audit-repair`, and `docs/agent-operating-contract-v1`.

The repository was historically reported to contain an initial notebook (`Untitled.ipynb`) and very little supporting project structure. This is a historical note, not a substitute for inspecting the current tree. The agent taking over must inventory the repository and branch history before deciding what is implemented.

## 3. Scientific target and historical data baseline

The project has used the following canonical IllustrisTNG target:

- Simulation: `TNG50-1`
- Snapshot: `99`
- Subhalo: `503987`
- Stellar particle count previously audited: `1,073,719`
- Previously derived physical stellar mass: approximately `6.131254e10 Msun`
- Previously audited stellar half-mass radius: approximately `3.225902 kpc`
- Previously recorded Hubble parameter: `0.6774`

Previously reported processed products (verify they still exist and match checksums before use):

- `TNG50-1_snap099_subhalo503987_canonical_v1.h5`
- `TNG50-1_snap099_subhalo503987_CIC_fields_v1.h5`

Previously reported CIC configurations:

- CORE: (128^3), half-width (5 R_{half}), retention approximately (0.96342).
- EXTENDED: (256^3), half-width (50 R_{half}), retention approximately (0.999315).

These values are context from prior audits. Recompute or inspect source manifests before citing them as current experimental results. Do not silently change units or mix comoving and physical coordinates.

## 4. Runtime and data location — historical context

The user previously reported access to TNG Lab / JupyterLab, with simulation data under:

`/home/tnguser/sims.TNG/TNG50-1`

A project working area was reported as `/home/tnguser/galfold`, with a separate code checkout possibly at `/home/tnguser/galfold-code`. Confirm the live filesystem and current access before executing anything. The simulation data are expected to be treated as read-only.

Do not assume that a GitHub agent has SSH, shell, Jupyter, or filesystem access to TNG Lab. Browser access is not equivalent to a trusted execution bridge.

## 5. Candidate next scientific work

Prior project discussions identified a Phase 0.3 shape-diagnostic audit as a candidate next task, particularly comparing iterative ellipsoidal-shape variants (including full particle-mask equality rather than relying only on particle-count and axis convergence). This is **not automatically the active task**.

The incoming agent must:
1. Inspect the latest commits and diffs on `phase-0.3/ellipsoidal-comparison` and `phase-0.3.3/audit-repair`.
2. Determine whether the B/C variants already exist and whether they are correct.
3. Inspect the notebook execution history and prior errors; do not assume stale outputs are valid.
4. Write a concise gap analysis and proposed bounded task before implementation.
5. Avoid duplicating existing code or experiments.

## 6. Current task ledger

| ID | Task | Status | Evidence / owner |
|---|---|---|---|
| GOV-001 | Add agent operating contract and handoff rules | In progress until this branch is reviewed and merged | This documentation branch |
| SCI-001 | Re-audit current repository and Phase 0.3 branches | Not started | Incoming orchestrator |
| SCI-002 | Determine whether B/C mask-convergence variants are implemented and tested | Blocked by SCI-001 | Incoming scientific/data agent |

Update this ledger rather than creating conflicting status notes elsewhere.

## 7. How to take over

An incoming agent must post a takeover note containing:
- timestamp (UTC);
- agent/model/tool identity, if known;
- checked-out branch and commit SHA;
- files and branches inspected;
- active task ID;
- available execution environments and unavailable access;
- planned next action and acceptance criteria.

If the task ledger conflicts with code, tests, logs, or newer commits, the executable evidence and newer reviewed decisions take precedence. Explain the discrepancy and update this document.

## 8. Handoff template

Copy and complete this block at task completion:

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

Append dated decisions here. Each decision must include rationale and evidence. Do not silently rewrite a past decision; supersede it with a new dated entry.
