# GALFOLD — Next Codex Mission

Run Codex from the repository root after trusting the repository. Read `AGENTS.md` and all mandatory documents before acting.

## Mission: verify the integrated foundation and close correctness gaps

This mission starts READ-ONLY. Do not begin a neural-model implementation or production TNG run.

1. Inspect exact branch, HEAD, working-tree status, recent history, open PRs, and current default-branch tree.
2. Read `AGENTS.md`, `docs/AGENT_HANDOFF.md`, `docs/PROJECT_STATE.md`, `docs/SCIENTIFIC_METHOD.md`, `docs/EXECUTION_SAFETY.md`, the estimator methodology, and TNG runbook.
3. Confirm `.github/workflows/ci.yml` passed for the exact commit SHA. If absent or failed, report that clearly.
4. Run the full local test suite only when dependencies are available and the working tree is safe. Report exact command, environment, test counts, and exit status.
5. Independently inspect projection upper-edge accounting, finite split-fraction validation, and strict HDF5 transformations metadata validation.
6. Review HDF5 adapter chunking/read-only semantics, hashing, provenance, and input immutability.
7. Audit estimator convergence semantics, Variant A gate, membership masks, cycle detection, and eigenvalue-degeneracy limits.
8. Confirm README, runbook, handoff, and status claims match the code and CI evidence.
9. Produce a severity-ranked review with reproduction steps and the next smallest safe task.

## Hard constraints

- Do not edit, create, delete, rename, or reformat files during this read-only task.
- Do not commit, push, merge, or switch branches.
- Do not modify, copy, upload, or delete simulation data.
- Do not run production jobs or install packages in the shared TNG Lab environment.
- Do not treat synthetic tests as proof of canonical-data validity.
- Do not claim direct TNG Lab access unless a trusted execution tool returns evidence.
- Do not claim an end-to-end neural reconstruction model or autonomous self-organizing runtime exists.

## Required report

- Exact repository HEAD and branch.
- CI workflow/run URL and exact tested SHA.
- Full test command, environment, count, and exit status.
- Scientific/numerical findings.
- Remaining TNG production prerequisites.
- Next bounded task, acceptance criteria, and approval requirements.
