# GALFOLD Project State

Updated: 2026-12-10

## Current state

- Research objective: probabilistic reconstruction of plausible 3D stellar structure from incomplete 2D information; intrinsic mass projections are not light or observed images.
- Research phase: Phase 1 (simulation adapters and dataset infrastructure) in progress; canonical Phase 0 production gate remains blocked.
- Current verified milestones: Phase 0.3 methodology documents GitHub Actions run 7 with 24/24 synthetic regression tests on commit `e5414ccd463265735e049b2fdaa1113ac3937cf5`; INFRA-001 persistent execution infrastructure is VERIFIED; P1-001 is VERIFIED after aligning projection retention and weighted histogram deposition to the documented half-open `[lo, hi)` domain. Its exact/adjacent-edge regression, focused projection suite, and full local suite passed 1/1, 7/7, and 46/46, and the independent physics review approved the correction. These are software controls, not canonical-data validation. INFRA-002 remains BLOCKED because its fresh Codex process exited 124 after 900 seconds without structured JSON; the upper-edge discrepancy it exposed is resolved by P1-001.
- Branch: `codex/agent-foundation`; starting audit HEAD `2c3e404075f90c0995fa9d34ec2d6582c531c3c2`. Do not switch, merge, reset, or push.
- The working tree contains uncommitted INFRA-001/INFRA-002 work and pre-existing untracked `.codex/environments/`; preserve these alongside the P1-001 source, test, and project-memory changes. No commit or push was made. Two ignored synthetic pilot NPZ outputs exist under `outputs/`.
- Python 3.10.7 and pytest 9.1.1 are installed. Current P1-001 validation: boundary regression 1/1, projection suite 7/7, and full suite 46/46. The earlier exact-upper-edge failure is preserved as pre-fix evidence. All are synthetic software checks only.

## Implemented functionality (code exists; acceptance still scoped)

- `src/galfold/schema.py`: versioned canonical particle schema/provenance validation.
- `src/galfold/adapters/hdf5.py`: HDF5 adapter under development; test before claiming complete.
- `src/galfold/splits.py`: stable identity split assignment and grouping checks; manifest persistence is not implemented.
- `src/galfold/projection.py`: seeded SO(3) sampling and intrinsic 2D particle-mass projection with separate mass-accounting fields; projected grid uses a half-open `[lo, hi)` domain on both axes, and only particles selected by that mask reach weighted histogram deposition.
- Phase 0.3 estimator comparison and tests under `scripts/analysis/` and `tests/`.
- Synthetic pilot artifacts under ignored `outputs/`; not production evidence.

## Data and access

- No canonical TNG50 HDF5 file was found in the shallow workspace inspection; only two ignored synthetic pilot NPZ files were visible. Do not treat the search as proof that no mounted copy exists elsewhere.
- Capability checks are recorded in `docs/ENVIRONMENT_CAPABILITIES.md`: GitHub read access works; TNG API is blocked because no key is configured; OpenRouter has a user-level key; an authenticated request failed and compatibility is blocked; Colab/Kaggle CLIs and CUDA tooling are absent; TNG Lab remains unverified.
- No credentials may be copied or printed. Simulation inputs remain read-only and outside Git.

## Active task and next task

- `P1-001` is VERIFIED: the boundary convention is explicit and consistent, required accounting equations pass at documented floating-point tolerance, all tests pass, and Physics Auditor approved. Evidence is recorded in `docs/WORK_LOG.md` and `docs/science/VERIFICATION.md`.
- `INFRA-002` remains BLOCKED because the corrected runner did not return structured completion within 900 seconds; its boundary discrepancy is resolved by P1-001.
- No next task is selected in this task; roadmap dependencies remain recorded in `ROADMAP.md`.
- Full task definitions and dependencies are in `ROADMAP.md`.

## Test status and blockers

- Historical CI: 24/24 synthetic tests as cited above.
- Current P1-001 boundary test: PASS, 1 passed/0 failed/0 skipped; `outputs/codex_cycles/P1-001-validator-20261210-02/01-boundary.log`.
- Current P1-001 projection suite: PASS, 7 passed/0 failed/0 skipped; `outputs/codex_cycles/P1-001-validator-20261210-02/02-projection.log`.
- Current full suite: PASS, 46 passed/0 failed/0 skipped; `outputs/codex_cycles/P1-001-validator-20261210-02/03-full-suite.log`.
- Temporary interior-only smoke: PASS, 1 passed/0 failed/0 skipped; log: `outputs/codex_cycles/20261210T064038Z-61d9e62c/validator-interior-smoke.log`. Earlier temporary harness also passed 1/1 in the manual INFRA-002 run.
- Pre-fix upper-edge mass-accounting probe: FAIL, 0 passed/1 failed. At x=hi, the crop mask excluded the particle while `numpy.histogram2d` deposited it; log: `outputs/codex_cycles/20261210T064038Z-61d9e62c/validator-temporary-smoke.log`. Resolved by the P1-001 half-open-mask histogram filtering and verified by the new two-axis edge regression.
- INFRA-002 cycle runner: BLOCKED; process exit 124 after 900s with empty structured response. Final status: `outputs/codex_cycles/20261210T064038Z-61d9e62c/cycle-status.json`; transcript: `cycle-01-attempt-00.jsonl`.
- Canonical TNG50 production validation: BLOCKED pending verified input and authorized TNG Lab access.
- CAMELS adapter/access, observation model, probabilistic reconstruction, uncertainty calibration, and held-out evaluation are not complete.
- OpenRouter agentic compatibility is BLOCKED by a remote connection close; do not change the native primary provider.

## Decision references

- `D-001` intrinsic stellar mass remains distinct from light/observables.
- `D-002` split all derivatives by stable galaxy identity; multi-snapshot lineage policy must be explicit.
- `D-003` source data read-only; report spatial retention separately from deposition conservation.
- `D-004` preserve native primary provider; OpenRouter secondary only until compatibility is demonstrated.
- `D-007` current projection uses weighted histogram deposition, not CIC.
- `D-009` use underscore Codex runtime IDs for the hyphenated project roles.
- `D-010` bound the noninteractive child with a per-process model/approval override and workspace-write sandbox.
- `D-011` historical upper-edge discrepancy; superseded by `D-012`, which documents the consistent half-open convention.
- `D-012` projected-grid domain is `[lo, hi)` on both axes and the same mask selects retained particles and histogram inputs.

## Required session startup

Read this file first, then only the relevant `ROADMAP.md` work package, decision entries, `docs/science/METRICS.md`, and `docs/science/VERIFICATION.md`. Check Git status before source inspection or delegation. The orchestrator includes those relevant document contents in every agent task packet.
