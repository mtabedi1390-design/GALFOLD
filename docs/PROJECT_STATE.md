# GALFOLD — Project State Snapshot

> Continuity snapshot, not live telemetry. Verify exact Git state, test runs, manifests, and TNG Lab environment before relying on it.

Last repository inventory: 12 December 2026.

## Project objective

Test whether useful, physically meaningful three-dimensional stellar structure can be inferred from incomplete two-dimensional projected information. IllustrisTNG provides controlled 3D simulation ground truth. Keep geometric reconstruction, observational forward modeling, inverse inference, and physical interpretation separate.

## Historical canonical target

| Field | Previously audited value |
|---|---|
| Simulation | TNG50-1 |
| Snapshot | 99 |
| Subhalo | 503987 |
| Genuine stellar particles | 1,073,719 PartType4 |
| Physical stellar mass | approximately 6.131254 × 10^10 Msun |
| Physical half-mass radius | approximately 3.225901924 kpc |
| Hubble parameter | 0.6774 |
| Box size | 35,000 ckpc/h |

Previously audited center in simulation coordinates: approximately [34467.65625, 21022.86914, 3303.83765] ckpc/h.

The catalog stellar mass was previously recorded as 4.153311729 × 10^10 Msun/h and the particle sum as 4.153311554 × 10^10 Msun/h, with relative difference approximately 4.22 × 10^-8. These remain historical audit values until source fields and conversions are checked again.

## Historical derived products

Previously reported external files:
- `TNG50-1_snap099_subhalo503987_canonical_v1.h5`
- `TNG50-1_snap099_subhalo503987_CIC_fields_v1.h5`

Previously reported CIC configurations:
- CORE: 128^3, half-width 5 Rhalf, retention approximately 0.963422842.
- EXTENDED: 256^3, half-width 50 Rhalf, retention approximately 0.999314935.

Verify manifests, checksums, and outputs before describing these as a fresh production run.

## Software inventory in the integration candidate

- `scripts/analysis/compare_ellipsoidal_estimators.py`: Phase 0.3 A/B/C ellipsoidal estimator and Variant A reproduction gate.
- `src/galfold/schema.py`: canonical stellar-particle schema and provenance validation.
- `src/galfold/adapters/hdf5.py`: read-only, chunked adapter for the canonical catalog schema; not a generic raw TNG snapshot reader.
- `src/galfold/splits.py`: deterministic galaxy-identity splits and leakage checks.
- `src/galfold/projection.py`: seeded-rotation-compatible Level 1 intrinsic stellar-mass projection with crop/deposition accounting.
- `scripts/experiments/run_synthetic_projection_pilot.py`: synthetic Plummer projection pilot and manifest.
- `tests/`: estimator, HDF5, schema/splits, and projection contracts.
- `.codex/agents/`: physics auditor, pipeline engineer, and test validator profiles.

The package is an initial software foundation, not an end-to-end probabilistic reconstruction model. Instrument-aware observation synthesis, model training/evaluation, and real-observation validation remain future work.

## Test evidence and limits

- Phase 0.3 synthetic suite: 24/24 passed in a historical GitHub Actions run on 8 December 2026.
- Phase 1 branch reported 40 local synthetic tests passing on 9 December 2026 at an earlier commit; rerun after consolidation.
- The old main branch had no CI runs at the time of the audit.
- Synthetic tests are not canonical TNG production validation.
- The Variant A reproduction gate and Variants B/C have not been verified against the canonical TNG50 HDF5 in this audit.

## Runtime context — historical, verify before use

Previously reported TNG Lab environment:
- Python 3.11.4 (conda-forge)
- Simulation root: `/home/tnguser/sims.TNG/TNG50-1`
- Data/project area: `/home/tnguser/galfold`
- Separate code checkout: `/home/tnguser/galfold-code`

Treat simulation source data as read-only. Check live paths, personal quota, and free space before writing. Do not assume a GitHub agent has shell, SSH, or Jupyter access.

## Branch inventory observed 12 December 2026

- `main`
- `phase-0.3/ellipsoidal-comparison`
- `phase-0.3.3/audit-repair`
- `docs/agent-operating-contract-v1`
- `codex/agent-foundation`
- `funding/ai-agent-credits-readiness`

See `docs/BRANCH_AUDIT_2026-12-12.md` for head SHAs, comparisons, PR/CI observations, and consolidation decisions.

## Immediate priorities

1. Confirm full-project CI passes on the exact integrated default-branch SHA.
2. Synchronize the separate TNG Lab code checkout using the exact-SHA controller.
3. Run the real-data Variant A gate only after explicit user approval.
4. Review gate output before interpreting or executing Variants B/C.
5. Design the first inverse-model baseline and benchmark after data/projection contracts are stable.
6. Keep HDF5, model weights, and large arrays outside Git.

## State update rules

Record UTC timestamp, evidence path/command, old and new values, whether measured/derived/inferred, and responsible commit. Never silently overwrite a historical value.
