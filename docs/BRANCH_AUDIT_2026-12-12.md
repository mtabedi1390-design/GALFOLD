# GALFOLD branch audit — 12 December 2026

## Scope and method

This audit used the live GitHub branch list, recursive Git trees, commit comparisons against `main`, open/closed PR metadata and diffs, and GitHub Actions workflow-run records. It does not claim a local test run or access to TNG Lab.

Repository: `mtabedi1390-design/GALFOLD`  
Default branch: `main`  
Base SHA during audit: `1cab93ef9b3c63b4354f1930dc3cbf5216e5fffa`

## Branch inventory

Exactly six branches were present:

| Branch | HEAD SHA | Compare with main | Role |
|---|---|---|---|
| `main` | `1cab93ef9b3c63b4354f1930dc3cbf5216e5fffa` | base | Public research showcase: README, historical notebook, visual assets |
| `phase-0.3/ellipsoidal-comparison` | `56f82822c0fccb8de3f8d0b6dcc4c617ab5f6825` | 13 ahead, 6 behind; diverged | A/B/C estimator, methodology, tests, TNG runbook/controller |
| `phase-0.3.3/audit-repair` | `8515f8dbe0aeaa063cc1b41cb2fbedaf55d53324` | 14 ahead, 6 behind; diverged | Earlier repair path; key estimator/test blobs overlap Phase 0.3 |
| `docs/agent-operating-contract-v1` | `6ed5d44a90bd5b94854a61af8e79b0ef830aa3e8` | 9 ahead, 0 behind | Agent governance, handoff, scientific method, execution safety |
| `codex/agent-foundation` | `2c3e404075f90c0995fa9d34ec2d6582c531c3c2` | 21 ahead, 6 behind; diverged | Python package, canonical schema, split logic, HDF5 adapter, projection, pilot, tests |
| `funding/ai-agent-credits-readiness` | `6d5ad6a1030c207fa522b03bf47e2e445a2483ca` | 25 ahead, 6 behind; diverged | Same software blobs as Codex foundation plus model/API and coding-agent credit documents |

Commit counts do not equal unique source files. The funding branch is not a separate implementation: its core package/test blobs match the Codex foundation branch, while its own contribution is primarily grant documentation and a shorter README.

## Branch-by-branch review and consolidation decision

### 1. main

- Contains the full public research showcase, historical `Untitled.ipynb`, hero SVG, and concept GIF.
- Does not contain the Python package, estimator source, tests, package metadata, or agent governance.
- Had no GitHub Actions workflow runs at audit time.
- Its research README was valuable and scientifically cautious; it was retained rather than replaced by the shorter funding-branch README.

**Decision:** preserve its research narrative, notebook, and assets; update the roadmap and source-code map, then add the reviewed implementation and CI.

### 2. phase-0.3/ellipsoidal-comparison

- Contains the A/B/C ellipsoidal estimator, Variant A historical reproduction gate, methodology, synthetic tests, CI, TNG Lab runbook, and GitHub-to-TNG controller.
- A successful historical Actions run exists for HEAD `56f8282`; it tests the focused Phase 0.3 synthetic suite, not the full package or canonical TNG production.
- The open PR #2 had historical Codex findings, including exact-SHA CI gating in the direct runbook path. The separate bridge already checks the exact SHA, so the runbook was changed to direct operators through that controller.

**Decision:** transfer estimator code, tests, methodology and audited TNG procedures into the integration. The legacy Phase 0.3 workflow becomes manual-only after adding full CI.

### 3. phase-0.3.3/audit-repair

- Contains an earlier repair implementation and a smaller/older workflow/methodology.
- The estimator and regression-test blob SHAs match the later Phase 0.3 branch for key files.
- A successful historical workflow run exists for HEAD `8515f8d`, but it is still estimator-only synthetic testing.

**Decision:** do not copy it as a second active implementation. Its corrections are already represented in the later Phase 0.3 code. Preserve branch history; do not delete the branch as part of this integration.

### 4. docs/agent-operating-contract-v1

- Adds `AGENTS.md`, handoff, agent roles, execution safety, scientific-method rules, Cline rules, and GitHub Copilot instructions.
- The original handoff listed only four branches and described an earlier sparse-repository state.
- PR #3's Codex code review reported no findings, but stale project-state text still needed updating.

**Decision:** integrate the governance system, update its implementation inventory and handoff, and preserve its explicit human approval gates.

### 5. codex/agent-foundation

- Adds package metadata, `.gitignore`, specialist Codex profiles, canonical particle schema, deterministic galaxy-level splits, read-only chunked HDF5 adapter, seeded SO(3) sampling, Level 1 intrinsic stellar-mass projection, synthetic Plummer pilot, and tests.
- The branch status file reported 40 local synthetic tests passing on 9 December at an earlier snapshot; this audit did not rerun those tests.
- Its instructions incorrectly described Phase 1 as merely planned, although code and tests already existed.
- The HDF5 adapter is for the canonical versioned catalog schema; it is not a generic reader for arbitrary raw IllustrisTNG snapshots.
- Confirmed defect: the in-grid mask used half-open upper edges, but `numpy.histogram2d` was called on all points and includes the final rightmost edge in its last bin. This could make deposited mass disagree with in-grid mass.
- Confirmed defect: split fractions were checked for negatives and sum but not explicitly checked for NaN/Infinity.
- The HDF5 `transformations` parser coerced arbitrary JSON values to strings and did not enforce its documented array-of-strings contract.

**Decision:** use this as the package source; fix those three validation/accounting defects and add regression tests.

### 6. funding/ai-agent-credits-readiness

- Shares the same core package/test blobs as `codex/agent-foundation`.
- Adds `AI_CREDITS_SUPPORT_BRIEF.md`, `AI_AGENT_CREDIT_PLAN.md`, `GRANT_READINESS.md`, project-status and Codex task documents, and a shortened README.
- The funding brief correctly asks for LLM API, multi-model inference, and coding-agent usage credits—not GPU rental. The USD 5,000 amount is a requested planning ceiling, not measured consumption.
- The readiness checklist correctly records that no license has yet been selected and that an operational self-organizing collective does not yet exist.

**Decision:** integrate the credit documents, refresh stale branch links and project-state claims, and preserve the full research README from main.

## Pull requests observed

| PR | Title | Status at audit | Decision |
|---|---|---|---|
| #1 | Phase 0.3.3: repair estimator gate and regression tests | Closed, merged into Phase 0.3 branch | Preserve history; use repaired code already present in Phase 0.3 |
| #2 | Phase 0.3 estimator comparison | Open | Superseded by the integrated candidate once accepted |
| #3 | Add persistent agent operating contract and scientific governance | Open | Governance content integrated and refreshed in this candidate |

No existing PR was merged or closed as part of this audit.

## CI evidence observed before integration

- `main`: no workflow runs.
- `phase-0.3/ellipsoidal-comparison`: a successful historical run exists for HEAD `56f8282`.
- `phase-0.3.3/audit-repair`: a successful historical run exists for HEAD `8515f8d`.
- `docs/agent-operating-contract-v1`: no workflow runs.
- `codex/agent-foundation`: no workflow runs.
- `funding/ai-agent-credits-readiness`: no workflow runs.

The historical successes cover only the Phase 0.3 estimator tests. They do not validate the full package, this integration, TNG production data, a trained model, or telescope observations.

## Integration decisions

The integration candidate:
1. preserves main's research README, historical notebook, and credited assets;
2. brings estimator code, package, tests, governance, Codex profiles, TNG procedures, and AI-credit support docs together;
3. adds full CI for Python 3.10, 3.11, and 3.12, including package installation, compile check, all tests, and wheel build;
4. fixes the projection upper-edge accounting mismatch;
5. rejects non-finite split fractions;
6. enforces HDF5 transformations as a non-empty string array;
7. does not add a license because the owner has not selected one;
8. does not delete branches, modify the historical notebook, add simulation binaries, or claim production validation.

## Remaining items

- Require full CI success on the exact integration PR head.
- Review any findings from the CI and PR checks before merge.
- Run the canonical TNG50 reproduction gate only in authorized TNG Lab and after explicit approval.
- Decide separately whether to close superseded PRs #2 and #3 after the integration is accepted.
- Select a software license separately; this audit does not infer consent.
