# GALFOLD — First Codex Mission

Run Codex from the repository root on branch codex/agent-foundation after trusting the repository.

## Mission: Phase 0.3 verification and Phase 1 architecture audit

This first mission is READ-ONLY. Do not implement Phase 1 yet.

1. Read AGENTS.md, docs/TNG_LAB_RUNBOOK.md, docs/methodology/ellipsoidal-estimator-comparison.md, and the notebook audit.
2. Inspect Git state: current branch, HEAD, working-tree status, recent commits, and differences from the Phase 0.3 comparison branch. Do not switch branches or overwrite local work.
3. Inspect the estimator implementation, tests, CI workflow, and notebook references. Confirm whether the documented 24/24 synthetic tests are still reproducible on this branch. Run tests only if dependencies are already available and the run is non-destructive; report exact commands and exit status.
4. Inspect the production runbook and identify every prerequisite for the canonical TNG50-1, snapshot 99, subhalo 503987 run. Do not access or modify the remote TNG Lab unless explicitly authorized.
5. Delegate independent reviews where supported:
   - physics-auditor: read-only review of scientific assumptions, units, CIC accounting, geometry, and leakage risks.
   - test-validator: review test adequacy and identify missing synthetic/integration contracts. Do not claim execution unless tests were actually run.
   - pipeline-engineer: prepare an architecture proposal only; do not create or modify implementation files.
6. Propose a Phase 1 architecture for src/galfold/adapters/ and dataset schemas. Keep source-specific I/O, canonical internal representations, synthetic-observation generation, and model code separate.
7. Check that all projections and derived samples for one galaxy/subhalo inherit one split assignment. If no split implementation exists yet, report it as a Phase 1 requirement, not as a completed safeguard.
8. Reconcile the three agent reports. Distinguish confirmed defects, potential risks, unverified assumptions, and design decisions requiring the user's approval.

## Required deliverables

- Current repository and branch state.
- Phase 0.3 code/test/CI audit.
- Scientific and numerical findings with file/function references.
- Production-run readiness checklist for the canonical TNG50 case.
- Proposed adapter and dataset-schema architecture.
- Data-leakage prevention design and test strategy.
- Prioritized Phase 1 implementation plan, with dependencies and acceptance criteria.

## Hard constraints

- Do not edit, create, delete, rename, or reformat project files.
- Do not commit, push, merge, or switch branches.
- Do not modify, copy, upload, or delete simulation data.
- Do not overwrite diagnostics or generated outputs.
- Do not treat synthetic tests as proof of production-data validity.
- Do not state that the production run passed without its actual logs and artifacts.
- End with a recommendation for the next smallest safe implementation step, but wait for user approval before making changes.
