# GALFOLD Work Log

Append one compact record per execution cycle. Store full transient output under ignored `outputs/`; never include secrets or simulation binaries.

## Cycle GALFOLD-INFRA-20261209-01

- **Task ID:** INFRA-001
- **Start commit:** `2c3e404075f90c0995fa9d34ec2d6582c531c3c2`
- **Initial Git status:** tracked tree clean; pre-existing untracked `.codex/environments/`; ignored synthetic pilot NPZ outputs present.
- **Changes made:** Added persistent roadmap/project state/decision/work/metrics/verification/capability records; added shared-memory orchestration policy; added Scout and persistent-context instructions for all four agents; added work-cycle skill; registered OpenRouter as secondary without changing primary settings; added bounded PowerShell runner.
- **Tests executed:** Codex CLI version/help inspection completed (`codex-cli 0.175.0`; `codex exec --help` confirms `--sandbox workspace-write`, `--json`, and `--output-last-message`). Python 3.10.7 and pytest 9.1.1 detected. `codex --strict-config --version` exited 0. `tomli` parsed user/project/four-agent TOML with required fields and no duplicate keys; original MCP/plugin/model/provider/reasoning/sandbox/approval values matched timestamped backup. PowerShell AST parse passed. Default runner guard correctly returned BLOCKED with process exit 1 and created `outputs/codex_cycles/20261209T190042Z-339f2ccc/{cycle-status.json,final-report.md}`. OpenRouter public model-catalog GET listed all five candidate slugs and each advertised `tools`/`tool_choice`; authenticated tool/reasoning/provider execution remains untested. Runtime agent/skill discovery, temporary/full pytest, and explicit fresh-session runner smoke remain pending.
- **Agent findings:** None yet.
- **Final state:** INFRA-001 VERIFIED; INFRA-002 IN_PROGRESS.
- **End commit:** Not applicable; no commit is permitted.

## Cycle GALFOLD-INFRA-20261210-02

- **Task ID:** INFRA-002
- **Start commit:** `2c3e404075f90c0995fa9d34ec2d6582c531c3c2`
- **Initial Git status:** Infrastructure edits from Cycle 01 plus pre-existing untracked `.codex/environments/`; no commit or push.
- **Changes made:** No production code changes. Clarified that `project_stellar_mass()` uses weighted histogram binning rather than CIC in `METRICS.md` and `VERIFICATION.md`; appended decision D-007 from inspected code and independent Scout finding.
- **Tests executed:** `python -m pytest -q` exited 0: 45 passed, 0 failed, 0 skipped (17.75s). Temporary synthetic pytest exited 0: 1 passed, 0 failed, 0 skipped (0.20s). Logs: `outputs/codex_cycles/manual_INFRA-002/existing-suite.log` and `temporary-smoke.log`; report: `validation-report.txt`. No canonical data used.
- **Agent findings:** Scout report completed read-only (runtime Explorer agent assigned the `scout-summarizer` role): mapped schema, HDF5, split, and projection APIs; confirmed `(N,3)` physical kpc coordinates, `(N,)` Msun masses, and `numpy.histogram2d`; noted no split-manifest persistence API in `src/galfold/splits.py`. Test Validator completed independent tests and reports no production, test, or memory edits. Their reports were integrated; histogram/CIC terminology is clarified by D-007.
- **Runner attempts:** Default dirty-worktree guard was verified in Cycle 01. First explicit invocation failed before starting because PowerShell `-File` supplied `$true` as a string to a Boolean parameter; parameter parsing was corrected. The next outer runner launched a fresh Codex process, which read the supplied project memory, but that process recursively invoked the runner. The nested runner lacked a user-home context (`Could not find home directory`) and its four bounded Codex process attempts all exited 1 without a structured response; artifact: `outputs/codex_cycles/20261209T192405Z-e01a8c76/cycle-status.json`. Codex logs also record model-routing timeouts and a Windows process-start error 1053. Recursion is now prohibited in the task prompt and per-process timeout/no-blind-retry behavior has been added; the corrected runner has not yet passed its end-to-end smoke.
- **Final state:** IN_PROGRESS. Full pytest and temporary synthetic tests PASS. Fresh-runner execution and project-agent/skill runtime discovery remain NOT VERIFIED.
- **End commit:** Not applicable; no commit is permitted.
- **Evidence:** `outputs/codex_cycles/manual_INFRA-002/validation-report.txt`; `outputs/codex_cycles/20261209T192405Z-e01a8c76/cycle-status.json`; corresponding JSONL transcripts and final report. Temporary smoke test file/cache were removed by the validator.


## Cycle GALFOLD-INFRA-20261210-03

- **Task ID:** INFRA-002
- **Start commit:** `2c3e404075f90c0995fa9d34ec2d6582c531c3c2`
- **Initial tree:** Existing infrastructure edits plus pre-existing untracked `.codex/environments/`; no commit or push.
- **Changes:** Renamed the four Codex runtime profile IDs to underscore forms (`scout_summarizer`, `pipeline_engineer`, `physics_auditor`, `test_validator`) while retaining the requested hyphenated role labels in descriptions and mapping documentation. Codex rejected hyphens in delegated `agent_name`; the corrected Scout and Validator profiles were subsequently launched. The runner now pins the saved user model `gpt-6-luna`, sets `approval_policy=never` for the noninteractive child only, and keeps `workspace-write` sandboxing. User-global settings were not changed.
- **Config verification:** Python `tomli` parsed all four agent TOMLs and confirmed names matched filenames (exit 0). `codex --strict-config --version` exited 0 (`codex-cli 0.175.0`). PowerShell AST parse of the updated runner passed. No source or simulation data was modified.
- **Fresh-session memory evidence:** The final corrected Codex process read the project skill, state, roadmap, decisions, metrics, verification rules, work log, and Git status from disk. It selected INFRA-002 and reported both requested agents had the complete five-source packet. This verifies fresh-process persistence and agent launch.
- **Agents:** `scout_summarizer` (role `scout-summarizer`) completed a read-only summary; `test_validator` (role `test-validator`) completed its test report. The configured `pipeline_engineer` and `physics_auditor` profiles were not executed. A separate attempt to spawn the physics-auditor collaboration role returned “agent type is currently not available”; no code change was made.
- **Tests:** `python -m pytest -q` exited 0: 45 passed, 0 failed, 0 skipped in 10.04s; log `outputs/codex_cycles/20261210T064038Z-61d9e62c/validator-full-suite.log`. Boundary probe `python -m pytest -q outputs/codex_cycles/20261210T064038Z-61d9e62c/temporary-tests/test_infra_smoke.py -p no:cacheprovider` exited 1: 0 passed, 1 failed; log `validator-temporary-smoke.log`. Interior-only deterministic smoke `python -m pytest -q outputs/codex_cycles/20261210T064038Z-61d9e62c/temporary-tests/test_infra_interior_smoke.py -p no:cacheprovider` exited 0: 1 passed; log `validator-interior-smoke.log`. Temporary test files were removed; logs remain.
- **Scientific finding:** For extent `(-1, 1)`, a particle at `x=1` is excluded from the manual half-open in-grid mask but included by NumPy’s rightmost histogram bin. The probe had input 6 Msun, in-grid 4 Msun, out-of-grid 2 Msun, deposited 6 Msun; expected deposition under the mask was 4 Msun. Evidence is in `validator-report.txt` and `validator-temporary-smoke.log`; source references are `src/galfold/projection.py:59,82-87`. This conflicts with the current half-open docstring/accounting closure. No source/test fix was authorized here; P1-001 should review, and any correction must be a new bounded task with independent review.
- **Runner attempts:** The first corrected-code attempt used hyphenated agent IDs and inherited unsupported `gpt-6.1-terra` (900s, exit 124). A second run exposed the noninteractive ask-human approval policy (300s, exit 124). A third run set per-process approval but still inherited `gpt-6.1-terra` and timed out before agent launch (300s). A fourth pinned `gpt-6-luna`, launched Scout, and started Validator but reached the 300s cap before test completion. The final run with corrected IDs, model, and approval settings completed agent work and test capture but exited 124 after 900s while updating records; no structured response was written. Runner status: BLOCKED; no blind retry. Final artifacts: `outputs/codex_cycles/20261210T064038Z-61d9e62c/cycle-status.json`, `final-report.md`, `cycle-01-attempt-00.jsonl`, and Validator artifacts named above.
- **Final state:** INFRA-001 VERIFIED; INFRA-002 BLOCKED pending a structured fresh-cycle completion and resolution of the exact-upper-edge accounting contract. P1-001 remains READY. Canonical TNG50 validation remains BLOCKED.
- **Backups:** Authoritative memory snapshots are under `C:/Users/F_M/.codex/backups/GALFOLD-infrastructure-pre-final-memory-20261210T072500Z/`; runner/skill/config snapshots are in earlier task-specific backup directories.
- **End commit:** Not applicable; no commit is permitted.

## Cycle GALFOLD-P1-001-20261210-01

- **Task ID:** P1-001 — Scientific boundary and mass conservation repair
- **Start commit:** `2c3e404075f90c0995fa9d34ec2d6582c531c3c2`; branch `codex/agent-foundation`.
- **Initial Git state:** Existing uncommitted INFRA-001/INFRA-002 edits and pre-existing `.codex/environments/` were preserved. No commit or push.
- **Persistent-context delegation:** Before each delegated task, the orchestrator supplied the relevant contents of `docs/PROJECT_STATE.md`, decision entries, this P1-001 roadmap package, `docs/science/METRICS.md`, and `docs/science/VERIFICATION.md`. All reports identify P1-001. Actual runtimes: Scout was an Explorer assigned the `scout-summarizer` role; implementation was a worker assigned `pipeline-engineer`; independent review was an Explorer assigned `physics-auditor`; test execution was a worker assigned `test-validator`. The specialized `pipeline-engineer`, `physics-auditor`, and `test-validator` agent types were unavailable in the collaboration tool, so no claim is made that those custom profiles loaded. The Scout runtime was available. Reports are saved in `outputs/codex_cycles/P1-001-20261210-agent-reports/`.
- **Scout findings:** Verified `project_stellar_mass()` rotates caller-provided physical-kpc coordinates, projects x/y, reports input/in-grid/out-of-grid/deposited mass, and used a half-open mask with an unfiltered histogram. NumPy includes the final rightmost histogram edge; no exact-edge regression existed. The Scout also mapped schema, read-only HDF5, split, and existing projection/test contracts. No edits or tests.
- **Implementation:** Source/test changes were limited to `src/galfold/projection.py` and `tests/test_projection.py`. The projected domain remains `[lo, hi)` on both axes; the same mask now selects coordinates and weights passed to `numpy.histogram2d`. Exact `hi` and particles outside either projected axis are excluded from both in-grid accounting and deposition; interior binning is unchanged. The new regression covers exact, just-inside, and just-outside lower/upper boundaries on both axes, an interior point, and nonuniform masses; it checks expected membership and both mass-accounting equations. Tolerance is `8 * N * eps64 * M_input`, scoped to the synthetic fixture and not a production threshold. Source/test backups were verified under `C:/Users/F_M/.codex/backups/GALFOLD-P1-001-before-source-edit/` before modification.
- **Independent physics review:** APPROVE. The Physics Auditor verified the shared mask, boundary behavior, separate spatial/deposition accounting, and unchanged rotation/labels. No decision conflict or blocking scientific concern. It noted the regression checks aggregate closure rather than per-pixel expectations and that production-scale temporary-array performance was not measured. Report: `outputs/codex_cycles/P1-001-20261210-agent-reports/physics-auditor.md`.
- **Independent test execution:** The Test Validator ran these commands in order; each exited 0:
  - `python -m pytest -q tests/test_projection.py::test_projection_uses_half_open_domain_on_both_axes` — 1 passed, 0 failed, 0 skipped; `outputs/codex_cycles/P1-001-validator-20261210-02/01-boundary.log`.
  - `python -m pytest -q tests/test_projection.py` — 7 passed, 0 failed, 0 skipped; `outputs/codex_cycles/P1-001-validator-20261210-02/02-projection.log`.
  - `python -m pytest -q` — 46 passed, 0 failed, 0 skipped; `outputs/codex_cycles/P1-001-validator-20261210-02/03-full-suite.log`.
  The orchestrator inspected all combined stdout/stderr logs and confirmed commands, exit codes, and counts. `git diff --check` exited 0. No existing test was weakened and no tolerance was raised in an existing test.
- **Memory update:** Before updating authoritative memory, copies of `PROJECT_STATE.md`, `DECISIONS.md`, `WORK_LOG.md`, `METRICS.md`, `VERIFICATION.md`, and `ROADMAP.md` were saved under `C:/Users/F_M/.codex/backups/GALFOLD-P1-001-before-memory-update/`. D-012 explicitly documents the half-open convention and supersedes the unresolved boundary status in D-011. P1-001 is now VERIFIED; INFRA-002 remains BLOCKED only for its missing structured runner completion after exit 124 at 900 seconds.
- **Data and scope:** No TNG data was downloaded or read; no canonical HDF5 or Codex/MCP configuration was changed. Changes and evidence are synthetic/software-only. No next roadmap task was selected.
- **Final state:** P1-001 VERIFIED. No commit or push.

- **Evidence:** Timestamped copies of five existing user/project config files were SHA-256 verified under `C:\Users\F_M\.codex\backups\GALFOLD-infrastructure-20261209T183826Z`.

## Cycle GALFOLD-R1-20261221-01

- **Task ID:** R1 (Build R1 — Iterative Projection-Residual Refiner).
- **Start commit:** `4d04dba3d9603c103840db657101fc12fbc5bb80` (working tree content == `origin/arena/25e818cd-galfold`; the local branch pointer was behind at `62d3a29` and was left untouched — verified 142/142 file contents identical, nothing discarded).
- **Changes made:** Added the R1 observation operator and its exact adjoint (`src/galfold/refine.py`), the shared-weight refiner and model (`src/galfold/models/iprr.py`), the refiner training loop (`src/galfold/r1_training.py`), per-iteration evaluation (`src/galfold/r1_evaluation.py`), the controlled comparison and aggregation scripts (`scripts/experiments/`), three test modules, and `docs/ARCHITECTURE_R1_IPRR.md`; appended decision D-018. No existing module was modified.
- **Tests executed:** `tests/test_refine_operator.py` 35 passed, `tests/test_iprr.py` 34 passed, `tests/test_r1_experiment.py` 9 passed. Adjoint identity ≤2.2e-15 (float64); operator reproduces the synthetic generator to 1e-9; joint multi-view null-space pair has projections agreeing to 1e-17 with equal total mass and both members strictly positive.
- **Experiment executed (CPU only, no GPU, no remote job):** 60 synthetic systems, D=16, seeds 0/1/2, one M1.6 initialiser (200 steps) plus two refiners (200 steps each, shared weights). Test-split TV 0.4528 ± 0.0268 (baseline) → 0.3842 (−15.1 %, 1 iteration) → 0.3464 (−23.5 %, 2 iterations), better in every seed; validation split −18.3 % / −29.7 %; enclosed-mass L1 halved. Records in `runs/r1_compare_seed*.json` and `runs/r1_aggregate_*.json`.
- **Data and scope:** no TNG data downloaded, no SKIRT/JWST intensity model, no radiative-transfer quantity, no dataset publication, no GPU allocation, no push.
- **Final state:** R1 implemented and locally verified; the reported improvement is a small-sample synthetic CPU result, not a population-level or real-data claim.

## 2026-12-21 — acquisition workflow, torch CI job, and the secret that is not there

- Added `.github/workflows/tng-acquire.yml`: `workflow_dispatch` + `workflow_call`,
  one subhalo per run, `timeout-minutes` from an explicit input, no GPU, no
  `kaggle kernels push`, secret gate first, `::add-mask::` before any use,
  artifact upload, optional private-dataset publish.
- Discovery: `gh workflow run tng-acquire.yml` → **HTTP 404**. GitHub only
  registers `workflow_dispatch` workflows that exist on the default branch, and
  this branch may not write there. Worked around inside policy: `ci.yml` (id
  451117725, already registered) gained dispatch inputs and a gated `acquire` job
  that calls the acquisition workflow as a local reusable workflow with
  `secrets: inherit`. Pushes and PRs can never reach it (`if:` requires
  `workflow_dispatch` with a non-empty subhalo).
- Added `scripts/data/acquire_pair.py`: env-only key, API probe (`subhalos/<id>/`),
  DR2 atlas + PartType4 cutout via `cohort.download`, tar/FITS-member and
  HDF5/PartType4 checks (non-zero particle count, positive mass sum, coordinate
  bounds), units recorded explicitly (masses 1e10 Msun/h, coords ckpc/h, SKIRT
  images MJy/sr and *not* mass), redacted manifest.
- Added `scripts/ci/check_gcbpu_run.py` and a dedicated torch CI job, because the
  existing matrix skips the whole GCBP-U module via `importorskip`.
- Local: refusal path exit 2 with no network; fake key → probe fails with exit 3
  and the value stays unprinted; full suite 479 passed / 3 skipped.
- Remote: torch job success; acquisition gate step failure + acquire step skipped
  (see `docs/PROJECT_STATE.md`). Next action is a human one — add the secret.

## 2026-12-21 — executing the real-data pipeline (run IDs and what they proved)

- **51046833746** — torch CI job green with JUnit execution proof.
- **51052101846** — first real pair (503987): probe 200, atlas 657 MB, cutout
  712 MB, both verified, private dataset published. Steps 6–9 all success.
- **51054277323** — `startup_failure`: a reusable workflow may only keep or
  reduce the caller's token permissions, and `contents: write` in the callee
  invalidated the whole workflow. Moved to the calling jobs.
- **51054507302** — first cohort attempt: 3 of 5 galaxies, two HTTP 403s.
- **51056211601** — count=2 diagnostic failed before any download: the catalogue
  fetch raised an uncaught `URLError`. `fetch_catalogue` now retries and raises
  `AcquisitionError` with the HTTP status, and a failed run always writes a
  manifest explaining itself.
- **51057474354** — 5 galaxies, 6.90 GB, pilot trained (400 steps, 106 s). Then
  the mass-range check: 0.0056 dex spread, constant baseline 0.0017–0.0038 dex.
  The reported 0.03–0.045 dex was worse than doing nothing. Selection rewritten.
- **51060557879** — stratified: 6 galaxies, **2.112 dex**, 4.43 GB, pilot
  400 steps / 96 s; model 0.054 / 0.319 / 0.155 dex on train/val/test versus
  constant baselines 0.636 / 0.333 / 0.221; projection r 0.57–0.79 versus a
  shuffled control of ≈0.
- **51062794413** — Kaggle mount audit: mount succeeded (296 files), cutout
  SHA-256 and size matched exactly, atlas arrived expanded by Kaggle so its
  archive digest cannot match. Per-member digests added to acquisition; the
  audit now fails closed when the atlas cannot be verified.

Defects found by measurement rather than inspection, each with a test or a guard:
`log1p` before normalisation broke scale invariance; SVD-based parity repair
silently negated the optical axis; top-N selection destroyed the mass dynamic
range; 4 parallel streams drew 403s; a push to the same ref cancelled a running
dispatch; the publish step called an uninstalled `kaggle`; FITS BUNIT was never
checked, so a mass-density product could have passed as intensity.
