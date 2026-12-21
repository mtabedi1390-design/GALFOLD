# GALFOLD Research Roadmap

Updated: 2026-12-10

## Research objective and hypothesis

GALFOLD investigates probabilistic reconstruction of physically plausible three-dimensional stellar structure from incomplete two-dimensional simulation-space projections. The target is a distribution over plausible structures, not a unique solution inferred from information that the observations do not contain.

Working hypothesis: multiple projections and explicit physical/provenance constraints can support useful probabilistic 3D stellar-mass reconstructions, with uncertainty calibrated against known simulation ground truth. This remains a research hypothesis, not a demonstrated result.

## Inputs, outputs, and boundary

- Reference data: IllustrisTNG TNG50-1, snapshot 99, subhalo 503987; expected 1,073,719 PartType4 particles, physical stellar mass about 6.131254e10 Msun, and physical half-mass radius 3.2259019244058598 kpc.
- Inputs must be inspected and verified before use. Raw/canonical simulation data are immutable, read-only, and outside Git.
- Current code includes canonical particle schema and provenance validation, a read-only HDF5 adapter, identity-based splits, and intrinsic particle-mass projection. Their existence does not establish canonical-data validation.
- Expected research outputs include reproducible schemas/manifests, intrinsic mass representations, explicitly modeled instrument-space observations, 3D reconstruction distributions, uncertainty diagnostics, and held-out evaluation reports.
- Intrinsic stellar-mass density/projections are not light or telescope observations. Observation synthesis requires explicit stellar-population/emissivity, dust, filter, PSF, pixel, detector, background, and noise assumptions as applicable.

## Research phases

### Phase 0 — Data and Scientific Foundation

Establish canonical particle catalogs and provenance, explicit units/frames, synthetic baselines, mass accounting, and initial geometry validation. The Phase 0.3 estimator comparison has documented synthetic CI evidence; production reproduction on canonical TNG50 remains blocked pending authorized data access and artifact review.

### Phase 1 — Simulation Adapters and Dataset Infrastructure

Complete TNG50 and CAMELS adapters, stable schemas, validated provenance and unit conversion, galaxy-level splits with persisted manifests, temporal/lineage grouping policy, and deterministic multi-view sampling.

### Phase 2 — Observation and Projection Engine

Separate intrinsic projections from observation synthesis. Add documented observing configurations, viewing metadata, PSF, pixel sampling, filter response, noise, and other justified instrument effects.

### Phase 3 — Three-Dimensional Reconstruction

Build baselines, latent 3D representations, candidate continuous models, and learned reconstruction architectures. Keep forward projection explicit and address non-identifiability.

### Phase 4 — Uncertainty and Scientific Evaluation

Develop posterior or other probabilistic outputs, local and relative spatial uncertainty, calibration, robustness, and justified distributional/geometric metrics.

### Phase 5 — Generalization and Research Validation

Evaluate held-out galaxies, independent simulation families, domain generalization, reproducibility, and publication readiness. Never treat a single galaxy or synthetic closure as generalization evidence.

## Work packages

### INFRA-001 — Persistent execution infrastructure

- **Phase:** Enabling infrastructure
- **Title:** Establish project memory, four agents, skill, provider entry, and bounded runner
- **Status:** VERIFIED
- **Dependencies:** Initial repository and Codex audit
- **Scientific objective:** Enable fresh-session work while preserving research integrity and the existing native provider.
- **Required inputs:** `AGENTS.md`, current branch/configuration, Phase 0.3 methodology, current implementation, and this roadmap.
- **Expected outputs:** Persistent state/decision/work/metric/verification/environment files; four project-scoped custom agents; project cycle skill; bounded PowerShell cycle runner; optional secondary OpenRouter provider registration.
- **Acceptance criteria:** Persistent documents and four required-field agent definitions exist; TOML and PowerShell syntax are valid; user config adds only the OpenRouter secondary endpoint while preserving native model/provider/MCP settings; the primary remains native; project concurrency is four; the skill is in the supported project skill path; runner statically enforces dirty-worktree guard, one READY task per cycle, bounded repairs/cycles, structured status, and workspace-write sandbox. Runtime discoverability and agent execution are verified separately by INFRA-002.
- **Verification commands:** `tomli` parse of user/project/agent TOML; `codex --strict-config --version`; PowerShell AST parse; runner default dirty-worktree guard.
- **Evidence:** TOML preservation/config parsing, CLI strict-config load, PowerShell AST parse, and expected default-guard BLOCKED result are recorded in `docs/WORK_LOG.md`; runner artifacts under ignored `outputs/codex_cycles/20261209T190042Z-339f2ccc/`.
- **Known risks:** API key and external access are not assumed; current worktree includes pre-existing untracked `.codex/environments/`.

### INFRA-002 — Fresh-session orchestration smoke

- **Phase:** Enabling infrastructure
- **Title:** Reconstruct context, run parallel scout/validator smoke checks, and complete one bounded cycle
- **Status:** BLOCKED
- **Dependencies:** INFRA-001
- **Scientific objective:** Verify persistent memory and bounded execution without touching research data or changing scientific code.
- **Required inputs:** Current state, decisions, this work package, verification rules, and current Git status.
- **Expected outputs:** Scout reconnaissance, independent test-validator output including a temporary synthetic pytest and existing relevant suite, one new-process structured report, transcript, status record, and exit code.
- **Acceptance criteria:** The outer controller selects only this READY package and starts one fresh Codex process. That fresh process delegates Scout and Test Validator in parallel using their configured names; it must not invoke the cycle runner or start another Codex process recursively. Each agent receives the relevant contents of all five memory sources. Scout reads memory before source and makes no changes. Test Validator preserves contracts, runs the full current pytest suite plus a temporary deterministic synthetic smoke test, and does not access canonical data. The orchestrator distinguishes facts from assumptions, compares Git status/diff, records actual evidence, and stops after one cycle. A dirty worktree is allowed only by an explicit flag and pre-existing work is preserved.
- **Verification commands:** The primary orchestrator confirms the default dirty-worktree guard, then invokes `scripts/codex/Invoke-GALFOLDCycle.ps1 -MaxCycles 1 -MaxRepairAttempts 3 -MaxProcessSeconds 900 -CodexModel gpt-6-luna -AllowDirtyWorkspace true` once. The Codex process launched by that invocation must not launch the runner again.
- **Evidence:** Latest corrected run under `outputs/codex_cycles/20261210T064038Z-61d9e62c/`. The fresh Codex process read the persistent documents, launched `scout_summarizer` and `test_validator` with the five-document packet, received Scout findings, and captured the Validator report. Full suite PASS (45/45); interior-only synthetic smoke PASS (1/1); upper-edge mass-accounting probe FAIL (0/1). The child exited 124 after 900 seconds before returning structured JSON; the runner status correctly records BLOCKED. See `validator-report.txt`, `validator-full-suite.log`, `validator-temporary-smoke.log`, `validator-interior-smoke.log`, `cycle-status.json`, and `cycle-01-attempt-00.jsonl`. Git status confirms no source/data changes from this cycle.
- **Known risks:** Model catalog/telemetry requests and Codex process/tool state were slow; an earlier run inherited unsupported alias `gpt-6.1-terra`, and a noninteractive run inherited ask-human approval. The runner now selects saved user model `gpt-6-luna` per process, sets `approval_policy=never` per process, and retains `workspace-write`; the 900-second run still failed to return structured completion. The pre-fix upper-edge mass-accounting discrepancy was resolved under P1-001; INFRA-002 remains BLOCKED for the missing structured runner response only. No blind repair retry is used.

### P1-001 — Scientific boundary and mass conservation repair

- **Phase:** Phase 1 — Simulation Adapters and Dataset Infrastructure
- **Title:** Align projected grid retention with histogram deposition and verify existing synthetic contracts
- **Status:** VERIFIED
- **Dependencies:** INFRA-001
- **Scientific objective:** Establish reproducible software evidence for existing adapter and intrinsic mass projection behavior before canonical-data use.
- **Required inputs:** `src/galfold/`, `tests/`, `pyproject.toml`, `docs/science/METRICS.md`, `docs/science/VERIFICATION.md`; no canonical simulation files.
- **Expected outputs:** An explicit projected-grid boundary convention; consistent retention and histogram inputs; regression coverage for exact and adjacent representable lower/upper boundaries on both axes, nonuniform masses, and mass closure; independent physics review; exact pytest evidence and reviewed code/test map.
- **Acceptance criteria:** The half-open `[lo, hi)` convention is documented and applied identically to in-grid accounting and deposition. `M_input ≈ M_in + M_out` and `M_dep ≈ M_in` hold within the documented fixture tolerance. New boundary tests, relevant projection tests, and the complete pytest suite pass without weakening existing tests. Physics Auditor approves. Schema/unit/provenance and split contracts are reviewed; synthetic evidence remains separate from production validation.
- **Verification commands:** `python -m pytest -q tests/test_projection.py::test_projection_uses_half_open_domain_on_both_axes`; `python -m pytest -q tests/test_projection.py`; `python -m pytest -q`.
- **Evidence:** Exit 0 with 1/1 boundary test, 7/7 projection tests, and 46/46 total tests. Logs in `outputs/codex_cycles/P1-001-validator-20261210-02/`; implementation, independent review, and agent execution details in `docs/WORK_LOG.md` and `outputs/codex_cycles/P1-001-20261210-agent-reports/`. D-012 records the convention; Physics Auditor APPROVE.
- **Known risks:** Local synthetic success does not validate canonical TNG50 behavior or replace the pending Phase 0.3 reproduction gate. Boundary mass accounting is verified only for the tested projection implementation and synthetic fixture; no production-scale performance or canonical-data result is claimed.

### P0-001 — Phase 0.3 synthetic estimator regression

- **Phase:** Phase 0 — Data and Scientific Foundation
- **Title:** Preserve the ellipsoidal estimator comparison regression baseline
- **Status:** VERIFIED
- **Dependencies:** None
- **Scientific objective:** Retain the established Variant A/B/C numerical contracts and gate behavior.
- **Required inputs:** `scripts/analysis/compare_ellipsoidal_estimators.py`, `tests/test_ellipsoidal_estimators.py`, methodology document.
- **Expected outputs:** Deterministic synthetic regression evidence and an unchanged historical Variant A gate.
- **Acceptance criteria:** The documented GitHub Actions run 7 passed 24 synthetic tests on commit `e5414ccd463265735e049b2fdaa1113ac3937cf5`; no canonical-production claim follows.
- **Verification commands:** `python -m pytest -q tests/test_ellipsoidal_estimators.py` (run locally for current branch before relying on it).
- **Evidence:** Historical evidence described in `docs/methodology/ellipsoidal-estimator-comparison.md` and `docs/CURRENT_PROJECT_STATUS.md`.
- **Known risks:** Historical run is not a local current-branch run or real-data validation.

### P0-002 — Canonical TNG50 reproduction gate

- **Phase:** Phase 0 — Data and Scientific Foundation
- **Title:** Run Variant A reproduction gate, then B/C only when authorized
- **Status:** BLOCKED
- **Dependencies:** P0-001; verified canonical input and authorized TNG Lab route
- **Scientific objective:** Reproduce the six historical aperture values before comparing estimators on canonical data.
- **Required inputs:** Read-only canonical HDF5 with verified checksum, schema, particle count, units, mass, and provenance.
- **Expected outputs:** Unique run directory with gate JSON, metadata, iteration diagnostics, and report.
- **Acceptance criteria:** Variant A gate passes all six apertures before B/C execute; failures preserve diagnostics and stop the comparison.
- **Verification commands:** Follow `docs/TNG_LAB_RUNBOOK.md` after environment and input verification.
- **Evidence:** No production artifacts currently reviewed.
- **Known risks:** Canonical dataset and authorized TNG Lab execution are not available in this local environment.

### P1-002 — Complete TNG50 adapter boundary validation

- **Phase:** Phase 1 — Simulation Adapters and Dataset Infrastructure
- **Title:** Validate chunked read-only TNG HDF5 catalog adaptation
- **Status:** IN_PROGRESS
- **Dependencies:** P1-001
- **Scientific objective:** Map verified source metadata and physical quantities into the canonical schema without loading unnecessary snapshot data.
- **Required inputs:** Versioned catalog schema, read-only adapter, synthetic HDF5 fixtures; canonical data only after authorization.
- **Expected outputs:** Adapter tests for metadata, units, chunking, malformed/missing data, and provenance; no simulation binaries in Git.
- **Acceptance criteria:** Finite aligned coordinates/masses, positive masses, explicit physical/comoving units and cosmology metadata, immutable source, and distinct input/in-grid/out-of-grid/deposited mass accounting where deposition occurs.
- **Verification commands:** Relevant tests from `docs/science/VERIFICATION.md`; canonical run remains separate.
- **Evidence:** P1-001 dependency synthetic suite passed (46/46); this adapter's scoped validation and production input remain pending.
- **Known risks:** Current adapter status is in progress; source units must not be inferred from names alone.

### P1-003 — Galaxy-identity split manifests

- **Phase:** Phase 1 — Simulation Adapters and Dataset Infrastructure
- **Title:** Preserve zero-leakage galaxy grouping and manifests
- **Status:** IN_PROGRESS
- **Dependencies:** P1-001
- **Scientific objective:** Keep every view and derived sample of a galaxy in one partition.
- **Required inputs:** Stable simulation/run/snapshot/subhalo identity and explicit grouping policy.
- **Expected outputs:** Deterministic persisted split manifest, seed/version, and overlap assertions.
- **Acceptance criteria:** No identity overlap among train/validation/test; temporal snapshots are grouped under a documented lineage policy before multi-snapshot training.
- **Verification commands:** `python -m pytest -q tests/test_schema_splits.py` and related schema tests.
- **Evidence:** P1-001 full suite passed, including current schema/split tests; manifest persistence and this task's scoped acceptance remain pending.
- **Known risks:** Subhalo identity alone may not capture descendants/merger-tree lineage across snapshots.

### P1-004 — CAMELS adapter and data access

- **Phase:** Phase 1 — Simulation Adapters and Dataset Infrastructure
- **Title:** Add a separately validated CAMELS adapter
- **Status:** PENDING
- **Dependencies:** P1-001; documented CAMELS access and schema
- **Scientific objective:** Support a second simulation family without conflating unit or provenance conventions.
- **Required inputs:** Authorized CAMELS data and dataset documentation.
- **Expected outputs:** Typed adapter, schema/provenance tests, and capability record.
- **Acceptance criteria:** Explicit source/version units and cosmology; deterministic, read-only, chunked ingestion; synthetic and authorized-data evidence clearly separated.
- **Verification commands:** To be defined after source format audit.
- **Evidence:** No access or adapter evidence yet.
- **Known risks:** External access and schema are unverified.

### P2-001 — Instrument-aware observation model

- **Phase:** Phase 2 — Observation and Projection Engine
- **Title:** Add documented instrument-space synthesis
- **Status:** PENDING
- **Dependencies:** P1-001 and validated intrinsic projections
- **Scientific objective:** Model observation formation explicitly while retaining the distinction from intrinsic stellar mass.
- **Required inputs:** Declared wavelength/filter response, stellar-population model, dust assumptions, PSF, detector/pixel/noise model as applicable.
- **Expected outputs:** Versioned observation configuration, synthetic image arrays, and metadata.
- **Acceptance criteria:** Forward model and units are explicit; stochastic components seeded; outputs never mislabeled as observations without these assumptions.
- **Verification commands:** To be defined with model and instrument choices.
- **Evidence:** No observation synthesis implemented.
- **Known risks:** Scientific model choices require justified decisions and independent audit.

### P3-001 — Probabilistic 3D reconstruction baseline

- **Phase:** Phase 3 — Three-Dimensional Reconstruction
- **Title:** Define and evaluate a probabilistic reconstruction baseline
- **Status:** PENDING
- **Dependencies:** P2-001; leakage-safe train/validation/test manifests
- **Scientific objective:** Infer a distribution over plausible 3D structures and expose non-identifiability.
- **Required inputs:** Instrument-aware projections, simulation-space 3D ground truth, stable galaxy partitions.
- **Expected outputs:** Reproducible baseline, forward-projected predictions, uncertainty outputs, training provenance.
- **Acceptance criteria:** Held-out galaxy evaluation and forward-projection checks; no unique-orientation claim from a single 2D view.
- **Verification commands:** To be defined after model selection.
- **Evidence:** No probabilistic model or held-out results verified.
- **Known risks:** A low image loss does not establish the true 3D structure.

### P4-001 — Uncertainty calibration and multi-scale evaluation

- **Phase:** Phase 4 — Uncertainty and Scientific Evaluation
- **Title:** Calibrate local and relative spatial uncertainty
- **Status:** PENDING
- **Dependencies:** P3-001
- **Scientific objective:** Determine whether uncertainty outputs track actual spatial and structural error.
- **Required inputs:** Posterior-capable model outputs and held-out 3D targets.
- **Expected outputs:** Calibration curves, empirical coverage, suitable proper scores, and multi-scale metrics.
- **Acceptance criteria:** Metrics are mathematically matched to outputs and calibrated across galaxy types/view directions; no unsupported pLDDT/PAE naming.
- **Verification commands:** To be defined with the probabilistic model.
- **Evidence:** Not implemented.
- **Known risks:** Metric suitability and calibration populations remain unresolved.

### P5-001 — Cross-simulation generalization

- **Phase:** Phase 5 — Generalization and Research Validation
- **Title:** Evaluate held-out and cross-family generalization
- **Status:** PENDING
- **Dependencies:** P3-001, P4-001, and P1-004
- **Scientific objective:** Test whether results generalize beyond training galaxies and one simulation family.
- **Required inputs:** Locked galaxy-level splits, TNG50 and CAMELS data, reproducible model/artifacts.
- **Expected outputs:** Independent evaluation report and reproducibility package.
- **Acceptance criteria:** No identity/lineage leakage; performance, robustness, and uncertainty are reported by family and relevant subgroup.
- **Verification commands:** To be defined before evaluation.
- **Evidence:** No held-out/cross-family results exist.
- **Known risks:** Domain shift and simulation-to-observation mismatch.

## External requirements and general risks

- Authorized TNG Lab and canonical TNG50 input for P0-002.
- Authorized CAMELS source access for P1-004 and later cross-family evaluation.
- OpenRouter credentials plus validated Codex agentic compatibility before any provider switch; native Codex remains primary.
- Instrument/stellar-population assumptions must be scientifically selected before observation synthesis.
- CUDA/GPU, Colab, Kaggle, and cloud access must be directly verified, never inferred.
- Do not commit raw/derived simulation binaries, expose credentials, push, merge, or overwrite historical evidence.

## Integration note — 21 December 2026

The `arena/8ffbe98b-galfold` integration merged the audited M1.5 line
(`codex/m1.5-cvae-gradient-audit` @ `a171846`, PR #10) into the mainline
candidate. Consequences for the packages above:

- **P3-001 progress:** a first NumPy cVAE baseline exists
  (`scripts/experiments/m1_5_cvae_baseline.py`) with a verified gradient
  contract (`docs/GRADIENT_AUDIT_2026-12-21.md`,
  `tests/test_cvae3d_gradients.py`, `tests/test_cvae3d_training.py`). Its
  recorded metrics remain invalid as performance evidence; the package is
  still PENDING for any acceptance claim.
- **P1 progress:** camera-frame gauge (`src/galfold/camera.py`), CIC volume
  contract (`src/galfold/volumes.py`), map-comparison validation
  (`src/galfold/validation.py`), and storage-budgeted DR2 cohort tooling
  (`src/galfold/cohort.py`) are implemented and synthetic-tested. Cohort
  acquisition (2/1154 atlases at last audit) remains BLOCKED on storage and
  credentials.
- **INFRA:** the underscore Codex runtime agent IDs (D-009) and the optional
  SenseNova provider adapter are integrated; the PowerShell cycle runner is
  preserved as historical INFRA evidence (its end-to-end smoke remains
  BLOCKED as recorded in `docs/WORK_LOG.md`).
- **Estimator gate:** the Phase 0.3 production path was repaired (CSV writer,
  50 x R_half mis-key) and the gate reference now matches the six-decimal
  notebook precision; canonical re-execution is still PENDING authorized
  data access.

Full provenance, validation commands, and limitations:
`docs/BRANCH_INTEGRATION_AUDIT.md`.

### M1.6 integration note (2026-12-21, `arena/3025b694-galfold`)

The M1.6 PyTorch work advances **P3-001** with decisions D-013…D-017:

- **Verified torch foundation:** a float64 PyTorch reference port of the
  NumPy cVAE proven equivalent (forward/losses/gradients), passing
  `torch.autograd.gradcheck` and FD regressions for the historical
  gradient defects (`tests/test_cvae3d_torch_reference.py`).
- **Redesigned trainable model:** conditional multi-view cVAE with
  disjoint prior/posterior interfaces, masked view fusion, fixed-scale
  inputs, fine conv decoder, SiLU; plain deterministic training loop with
  metadata-rich checkpoints; mode-labelled evaluation (prior-only vs
  posterior-assisted vs mean baseline) plus null-space ambiguity bounds.
- **Audit:** `docs/M1_6_MODEL_AUDIT.md` (10 questions, reproducible
  probes); verification record: `docs/M1_6_VERIFICATION_AND_EXPERIMENTS.md`.
- **Evidence class:** synthetic reconstruction on held-out synthetic
  systems + software verification. Real-data evaluation remains BLOCKED
  (no TNG50/DR2 files or credentials in this environment); no
  calibration or population claims are made.
