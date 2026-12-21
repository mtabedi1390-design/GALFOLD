# GALFOLD branch integration audit — 21 December 2026

Integration branch: `arena/8ffbe98b-galfold`
Base: `main` @ `ffc3358` (v0.1.0 + Zenodo DOI)
Backup before integration: branch `backup/pre-integration-ffc3358` and tag
`backup/v0.1.0-main`, both pointing at `ffc3358`.

This report records what was discovered across the repository's history,
what was integrated and why, what was repaired, what was validated by
actually running it, and what remains unverified. Claims of test or
experiment success below were observed in this environment on 21 December
2026 unless explicitly attributed to a historical run.

---

## 1. Discovery: the whole repository

### 1.1 History and topology

The checkout arrived shallow (one commit). After `git fetch --unshallow`,
`main` has 17 commits; GitHub exposes **14 remote branches** and **10 pull
requests**. All branches were fetched and compared against `main`.

| Branch | State vs main | Content verdict |
|---|---|---|
| `main` | base | Foundation package, governance, docs, CI (53 tests at base) |
| `codex/m1.5-cvae-gradient-audit` | **2 ahead, 0 behind** | The M1.5 research line (PR #10, draft, CI green) — **the single largest unmerged contribution** |
| `research/synthetic-mass-space-prototype` | 22 ahead, 16 behind | Roadmap/decisions/metrics/verification/work-log, SenseNova provider, scout agent, PowerShell runner — **plus regressions of newer main content** |
| `phase-0.3/ellipsoidal-comparison` | 13 ahead, 16 behind | Already consolidated into main via PR #4 |
| `phase-0.3.3/audit-repair` | 14 ahead, 16 behind | Superseded by the above; preserved |
| `docs/agent-operating-contract-v1` | 9 ahead, 10 behind | Governance; already in main |
| `codex/agent-foundation` | 21 ahead, 16 behind | Package source; already in main via PR #4 |
| `funding/ai-agent-credits-readiness` | 25 ahead, 16 behind | Foundation + grant docs; already in main |
| `integration/main-foundation-and-ci` | 0 ahead | Merged (PR #4) |
| `legal/apache-2.0-license`, `codex/release-v0.1.0`, `docs/add-zenodo-doi-badge-citation` | merged | PRs #6, #8, #9 |
| `editorial/research-identity-cleanup` | 0 ahead | Fully merged |
| `website/research-platform-v1` | 6 ahead, 5 behind | Static website + Pages workflow; PR #7 closed unmerged by its author |

Pull-request history at integration time: #1, #4, #6, #8, #9 merged; #5, #7
closed; #2, #3 open but superseded by earlier consolidations; #10 (M1.5)
open draft with green CI on Python 3.10/3.11/3.12. After this integration:
#11 merged (this work), #10 auto-marked merged (its commits are in `main`),
#2 and #3 closed with supersession comments.

### 1.2 The lost-and-recovered lines (critical finding)

`docs/AGENT_HANDOFF.md` and `docs/audits/PHASE_0_M1_RECOVERY_AUDIT.md`
document three development lines that existed **only inside an OpenHands
export ZIP** and were never pushed to GitHub because that session's
credential was read-only:

- `phase-0.3.4/canonical-comparison` — canonical A/B/C run, gate passing at
  1e-6, 93-test suite, CSV/aperture/gate fixes;
- `phase-0/m1-recovery-audit` — claim corrections (membership differences,
  input-identity downgrade, bootstrap orientation errors);
- `phase-1/m1-pairing-harness` — the entire Phase 1 pairing/LOS/roll work.

The M1.5 import (`codex/m1.5-cvae-gradient-audit`) recovered most of this
as a snapshot, but **four referenced documents were not imported**:
`GRADIENT_AUDIT_2026-12-18.md`, `M1_5_FIRST_PROBABILISTIC_BASELINE.md`,
`PHASE_0_3_4_CANONICAL_RESULTS.md`, `PHASE_1_2_READINESS.md`, and neither
were the Phase 0.3.4 scripts (`build_canonical_input_from_tng_api.py`,
`run_estimator_ground_truth_validation.py`,
`audit_phase_0_3_4_claims.py`). The original ZIP (SHA-256 `dd5b70d1…32ad9`)
and its 34-commit bundle are not present in this environment.

### 1.3 Defects confirmed empirically in `main`

Two Phase 0.3.4 fixes never reached `main`. Both were **reproduced in this
environment before repair**:

1. `write_summary_csv` crashed on the first row: `_nan_to_str("A")` called
   `float("A")` and caught only `TypeError`, so the `ValueError` escaped.
   The production summary CSV could never be written.
2. The Variant A gate computed `factor = int(result["rhalf_factor"])` where
   `rhalf_factor = (50 * r) / r = 49.99999999999999` in float64, truncating
   to **49**. `HISTORICAL_REFERENCE.get(49)` returns `None`, so the
   canonical production gate would have failed spuriously at the 50 × R½
   aperture. The synthetic tests never caught this because their fixtures
   used exact integer factors.

Additionally, the cVAE's projection-consistency branch (disabled by
default) had a gradient/loss scaling inconsistency (§3.3), and four
documentation references dangled (§3.4).

## 2. What proved valuable (and what did not)

**High value, integrated:**

- The whole M1.5 line: camera-frame gauge with source-verified angles and
  honest gauge limitations; CIC volume contract (it repaired a historical
  factor-of-two half-extent error and a median-vs-mass-weighted R½ error);
  map-comparison validation; cohort acquisition with checksums and storage
  budgets; the NumPy cVAE with corrected KL gradient; the Phase 1 report
  chain (pairing → LOS revision → geometry reconciliation → resource
  audit); experiment records and provenance.
- Research-branch governance: `ROADMAP.md`, append-only `DECISIONS.md`
  (D-001…D-012), `science/METRICS.md`, `science/VERIFICATION.md`,
  `WORK_LOG.md` — these encode decisions and evidence that exist nowhere
  else.
- The underscore Codex runtime agent IDs (D-009): `main`'s hyphenated
  profiles were **rejected by Codex delegated agent names**; the research
  branch proved the underscore forms work. This is a real bug fix for the
  agent infrastructure.
- The SenseNova provider adapter: small, credential-safe (OS store only,
  sanitized errors), offline-mocked tests.

**Rejected (with reasons):**

- Research-branch `AGENTS.md` rewrite — superseded by main's operating
  contract from the governance line.
- Research-branch `pyproject.toml` — would have removed PEP 639 licensing,
  classifiers, and project URLs.
- Research-branch `projection.py`/`test_projection.py` — would have
  regressed main's stricter input validation (`np.integer` acceptance,
  boolean-pixel rejection); its P1-001 boundary fix is already in main.
- Research-branch `docs/PROJECT_STATE.md` — a 10 December snapshot,
  superseded by the M1.5 state document; its unique content survives in
  `DECISIONS.md` and `WORK_LOG.md`.
- Website branch (PR #7) — deliberately closed by its author; the project
  website lives at galfold-web.vercel.app. The branch is preserved intact.
- The original M1.5 training metrics — preserved as historical evidence
  only; invalid as performance evidence (stated in every relevant doc).

## 3. What was changed, repaired, or newly implemented

### 3.1 Merged (provenance: PR #10 head `a171846`, strictly ahead of base)

36 files, +3,825 lines: `camera.py`, `volumes.py`, `validation.py`,
`cohort.py`, `models/cvae3d.py`, `m1_5_cvae_baseline.py`,
`acquire_cohort.py`, 47 tests, 14 Phase 1/handoff documents, experiment
records, provenance files. Merge commit documents the provenance.

### 3.2 Selectively ported from `research/synthetic-mass-space-prototype`

`ROADMAP.md`, `docs/DECISIONS.md`, `docs/science/{METRICS,VERIFICATION}.md`,
`docs/WORK_LOG.md`, `docs/ENVIRONMENT_CAPABILITIES.md`,
`docs/MODEL_MESH_TASK.md` (renamed from a downloaded duplicate filename),
underscore Codex agent profiles + `scout_summarizer`, environment toml,
work-cycle skill, PowerShell runner (historical INFRA evidence), SenseNova
provider + offline tests, connectivity script.

### 3.3 New implementation and repairs by this integration

1. **Phase 0.3 production-path repairs** (§1.3): ValueError-safe CSV
   stringification; positional `isclose` aperture validation with
   float64-normalised factor reporting; regression tests for both.
2. **Gate reference precision**: six-decimal `HISTORICAL_REFERENCE` at
   `GATE_TOL = 1e-6`, justified by `PHASE_0_M1_RECOVERY_AUDIT.md` §3.1
   (the notebook records `summary.round(6)`); methodology document updated.
3. **cVAE projection-term repair** (`cvae3d.backward`): the gradient is now
   exactly that of `w_proj * mean(residual²)`; the reported loss includes
   `w_proj`; a `projection_mse` component was added to the loss dictionary.
4. **Extended gradient audit** (`tests/test_cvae3d_gradients.py`, 9 tests):
   all 20 parameter arrays × four coordinates × five objective-term
   configurations with non-zero reparameterisation noise; loss
   decomposition; projection scaling regression; clip-boundary behaviour.
   See `docs/GRADIENT_AUDIT_2026-12-21.md`.
5. **Synthetic training closure** (`tests/test_cvae3d_training.py`): the
   M1.5 Adam loop on a controlled projection-closure problem — every term
   decreases; KL stays bounded (details in §5).
6. **Dangling-reference repair**: `GRADIENT_AUDIT_2026-12-21.md` created
   (superseding the non-imported 12-18 file); `PHASE_0_3_4_CANONICAL_RESULTS.md`
   reconstructed with an explicit provenance label; references to
   `M1_5_FIRST_PROBABILISTIC_BASELINE` and `PHASE_1_2_READINESS` redirected
   to surviving evidence with the loss stated.
7. **Packaging/CI hygiene**: `experiment` (astropy) and `model-mesh`
   (keyring) extras; provider tests skip cleanly without keyring (verified);
   CI triggers extended to `arena/**`, `research/**`, `website/**`; CI
   installs `model-mesh`; `build/`, `dist/`, `*.egg-info/` ignored.
8. **Documentation**: README callouts/roadmap/tree/governance links,
   CHANGELOG `Unreleased` section, dated integration updates appended to
   `PROJECT_STATE`, `CURRENT_PROJECT_STATUS`, `AGENT_HANDOFF`, `ROADMAP`.

### 3.4 Architecture comparison with the original `main`

| Capability | original `main` | after integration |
|---|---|---|
| Data contracts (schema, splits, projection, HDF5) | yes | unchanged |
| Camera-frame gauge / LOS source verification | absent | implemented + tested |
| 3D CIC volume contract (half-extent, retention vs deposition) | absent | implemented + tested |
| Map-comparison validation (pairing gate statistics) | absent | implemented + tested |
| Cohort acquisition (checksums, budgets, manifests) | absent | implemented + tested |
| Probabilistic 2D→3D model | absent | NumPy cVAE, gradients audited end-to-end, training closure proven |
| Gradient verification | n/a | 400+ finite-difference checks across all parameters and loss terms |
| Phase 0.3 production gate | broken (2 latent defects) | repaired + regression-tested; six-decimal reference |
| Research roadmap/decision/metric contracts | absent | added |
| Agent profiles | hyphenated (rejected by Codex) | underscore runtime IDs + scout |
| Model providers | absent | optional SenseNova adapter (credential-safe) |
| Tests | 53 | **122 passing, 1 skipped** (with keyring) / 115+2 skipped (without) |

## 4. Validation actually performed (21 December 2026, this environment)

| Command | Result |
|---|---|
| `python -m pytest -q` (with `keyring`) | **122 passed, 1 skipped** in ~5 s |
| `python -m pytest -q` (keyring uninstalled) | **115 passed, 2 skipped** — provider module skips cleanly |
| `python -m pytest -q tests/test_cvae3d_gradients.py` | 9 passed |
| `python -m pytest -q tests/test_cvae3d_training.py` | 1 passed |
| `python -m pytest -q tests/test_ellipsoidal_estimators.py` | 29 passed (incl. 6 new regressions) |
| `python -m compileall -q src scripts` | exit 0 |
| `python -m build --wheel` | `galfold-0.1.0-py3-none-any.whl` built |

Environment: Python 3.11.2, numpy 2.4.6, h5py 3.16.0, pytest 9.2.0,
keyring (installed), 2 CPU cores, no GPU. The single skip is the raw-DR2
FITS atlas check — the data is intentionally outside Git.

**Synthetic training experiment (measured, fixed seeds):** initial
total 18.91 → 5.20 after 300 Adam steps; spatial NLL 6.45 → 5.18; mass
Huber 12.25 → 0.008; KL 20.71 → 0.62 (historical pre-correction run:
KL 7,629 at step 250); posterior TV to target 0.14–0.33 per sample.
This is a software closure on synthetic data, not an astronomical result.

**Not run here:** GitHub Actions (validates on push/PR), any TNG data
execution, any DR2 download (network and credentials unavailable), the
PyTorch port.

## 5. What remains scientifically or technically unverified

- **Model quality.** The historical M1.5 metrics remain invalid; no
  reconstruction-accuracy, generalisation, or calibration claim exists.
- **Canonical TNG50 production gate.** Repaired and unit-tested, but the
  canonical A/B/C run has not been re-executed (requires authorized data
  access and a rotated API key — the original key is treated as
  compromised).
- **PyTorch port and `torch.autograd.gradcheck`** (handoff sequence items
  2–3): not attempted; this environment has no CPU-only PyTorch wheel
  channel, and a CUDA-weighted install is inappropriate. The NumPy
  reference implementation is the verified one.
- **Clip-boundary kinks** in the cVAE: finite differences are not asserted
  exactly at −8/6 where the clipped function is non-smooth.
- **Phase 0.3.4 scripts** (canonical input builder, ground-truth
  validation, claim audit): lost with the unpushed branches; must be
  re-implemented before re-execution.
- **Retention discrepancy:** the original extraction audit records CORE
  retention 96.3423 % while M1.4-R2 records 96.3425 % (likely catalog- vs
  mass-weighted R½ half-extent). Particle data is unavailable here, so the
  difference is documented, not resolved.
- **Cohort acquisition** (2/1,154 atlases at last audit), FO/EO views, O2
  outer-annulus residual, roll's ~180° twin basins, depth-sign gauge —
  all as recorded in the Phase 1 reports.
- ~~CI on this exact head~~ — **resolved**: GitHub Actions passed on all
  three Python versions for PR #11's head and for the merge commit on
  `main` (run 50767910319).

## 6. Preservation of branches and history

- No branch was deleted, renamed, or force-pushed. All 14 remote branches
  remain; local backup refs `backup/pre-integration-ffc3358` and tag
  `backup/v0.1.0-main` pin the pre-integration state.
- PR #10's content is integrated with its commit history (merge, not
  squash); its draft PR can be closed as superseded once this integration
  merges.
- PRs #2 and #3 remain open and untouched; the earlier branch audit already
  marked them superseded — closing them is a maintainer decision.
- The historical notebook, assets, and all Phase 1 reports are unmodified
  except for explicit, labelled reference repairs.
- No credentials, data binaries, arrays, or checkpoints are committed; the
  ported documents were scanned and contain no secret values.

## 7. Integration artefacts

- Branch: `arena/8ffbe98b-galfold` (this branch), pushed to `origin`.
- Pull request: **PR #11**, "Upgrade main: audited M1.5 research line,
  research-branch governance, production-gate repairs, and extended
  gradient audit" — **MERGED** into `main` at merge commit `3207201`
  (21 December 2026) with a merge commit, preserving the M1.5 commit
  history.
- CI on the exact PR head: all three Python versions (3.10/3.11/3.12)
  passed; CI on `main` after the merge also passed (run 50767910319).
- Merged sources: `codex/m1.5-cvae-gradient-audit` @ `a171846` (PR #10,
  now auto-marked MERGED because its commits are in `main`), selective
  paths from `research/synthetic-mass-space-prototype` @ `a7e8421`.
- PR housekeeping: superseded PRs #2 and #3 closed with explanatory
  comments; PRs #5 and #7 were already closed by their author; no branch
  was deleted.
- Backup: `backup/pre-integration-ffc3358`, `backup/v0.1.0-main`.
- Key new documents: `docs/BRANCH_INTEGRATION_AUDIT.md` (this file),
  `docs/GRADIENT_AUDIT_2026-12-21.md`,
  `docs/PHASE_0_3_4_CANONICAL_RESULTS.md` (labelled reconstruction).
