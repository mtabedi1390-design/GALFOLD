# GALFOLD Decisions (Append-only)

New decisions are appended with a unique ID. Do not edit or remove historical entries; supersede a decision with a new entry that names it.

## D-001 — Keep intrinsic stellar mass distinct from light

- **Status:** ACTIVE
- **Decision:** Particle masses, mass-density fields, and their projections are simulation-space mass representations. They are not flux, luminosity, surface brightness, or telescope images without an explicit physical emission and observing model.
- **Rationale:** Mass and light have different physical meanings; projection alone does not supply stellar population, dust, or instrument effects.
- **Evidence:** `AGENTS.md` scientific safeguard 2; `README.md` current implementation status; `docs/methodology/ellipsoidal-estimator-comparison.md` unit contract.
- **Affected tasks:** P1-001, P2-001, P3-001.

## D-002 — Group all derived samples by galaxy identity

- **Status:** ACTIVE
- **Decision:** Assign partitions by stable simulation/run/snapshot/subhalo identity; all views, filters, augmentations, and derived observations inherit that partition. If multiple snapshots are included, define descendant/merger-lineage grouping before training.
- **Rationale:** Image-level splitting leaks galaxy-specific information across partitions.
- **Evidence:** `AGENTS.md` safeguard 1; `src/galfold/splits.py`; `tests/test_schema_splits.py` (execution evidence pending in current cycle).
- **Affected tasks:** P1-001, P1-003, P3-001, P5-001.

## D-003 — Preserve input immutability and separate mass accounting

- **Status:** ACTIVE
- **Decision:** Open canonical simulation inputs read-only. Report spatial crop/retention separately from CIC deposition error; distinguish input, in-grid, out-of-grid, and deposited mass and their denominators.
- **Rationale:** Deposition conservation over in-grid particles does not prove the crop retained all input mass.
- **Evidence:** `AGENTS.md` safeguards 3 and 6; `docs/TNG_LAB_RUNBOOK.md`; current adapter/projection tests pending local execution.
- **Affected tasks:** P0-002, P1-001, P1-002, P2-001.

## D-004 — Retain native Codex as primary; keep OpenRouter secondary pending tests

- **Status:** ACTIVE
- **Decision:** Do not set `model_provider` or assign provider-specific agent models until provider and model compatibility, tool calls, file access, and subagent execution are demonstrated. Agents inherit the parent model/provider. OpenRouter can be registered as a secondary endpoint without changing the primary.
- **Rationale:** Reliable delegated tools and inherited provider compatibility take priority over speculative model routing.
- **Evidence:** Pre-change audit of `C:\Users\F_M\.codex\config.toml` found model `gpt-6-luna`, no explicit provider selection, no OpenRouter key in the process environment, and existing MCP configuration. Current Codex subagent docs specify inherited parent provider/permissions/MCP. Provider registration and CLI validation pending.
- **Affected tasks:** INFRA-001.

## D-005 — Main orchestrator owns authoritative project memory

- **Status:** ACTIVE
- **Decision:** Agents may read and report on authoritative project-state documents but may not edit them. Only the main orchestrator updates roadmap, project state, decisions, metrics/verification status, and work log after independently integrating evidence.
- **Rationale:** A single evidence owner prevents conflicting status claims and preserves append-only decision history.
- **Evidence:** User-mandated delegation protocol and agent instructions under `.codex/agents/`.
- **Affected tasks:** INFRA-001, INFRA-002, and all future delegated tasks.


## D-006 — Keep provider-specific model routing disabled until agentic tests pass

- **Status:** ACTIVE; follow-up evidence for D-004.
- **Decision:** Register OpenRouter only as a secondary endpoint; leave `model_provider` unset and let agents inherit the parent model/provider. Do not assign the candidate slugs to agents based only on catalog presence or advertised tool parameters.
- **Rationale:** Catalog metadata does not verify Codex Responses API compatibility, reasoning behavior, file/tool execution, or one-/two-agent orchestration.
- **Evidence:** User config TOML parses and its existing MCP/plugin/model/reasoning/sandbox/approval values match the timestamped backup. A public catalog request listed all five supplied slugs and `tools`/`tool_choice` parameters. `OPENROUTER_API_KEY` is absent from the current process environment; live calls were not performed.
- **Affected tasks:** INFRA-001 and INFRA-002.

## D-007 — Distinguish current histogram deposition from CIC

- **Status:** ACTIVE
- **Decision:** GALFOLD's current Level 1 `project_stellar_mass()` uses weighted `numpy.histogram2d`, not a cloud-in-cell kernel. Report its deposited-versus-in-grid mass closure generically; reserve CIC-specific wording and tests for an actual CIC implementation.
- **Rationale:** Method-specific names must match the numerical weights actually applied. Histogram deposition and CIC have different kernels and boundary behavior.
- **Evidence:** `src/galfold/projection.py:59-60,84` documents the half-open `numpy.histogram2d` grid and calls `np.histogram2d(..., weights=masses)`. `tests/test_projection.py` exercises this implementation. The INFRA-002 Scout independently reported the distinction; the Test Validator's current full-suite run passed but does not establish CIC behavior.
- **Affected tasks:** P1-001 and any future CIC work package.

## D-008 — Keep OpenRouter unselected until an authenticated request and agent test succeed

- **Status:** ACTIVE; follow-up evidence for D-004 and D-006.
- **Decision:** A listed model slug and advertised `tools`/`tool_choice` parameters do not establish OpenRouter compatibility. Keep the native Codex provider primary and do not assign OpenRouter-only models to agents until a successful authenticated Responses request and the Codex tool/file/agent tests pass.
- **Rationale:** Public catalog metadata tests discovery only; the transport failure prevented model behavior from being evaluated.
- **Evidence:** The public `/api/v1/models` request listed all five supplied candidate slugs. An authenticated POST to `/api/v1/responses` using the user-configured key failed with `An existing connection was forcibly closed by the remote host`; no HTTP response or model result was returned. The key value was not emitted or logged.
- **Affected tasks:** INFRA-001 and INFRA-002.


## D-009 — Map hyphenated GALFOLD roles to valid Codex runtime IDs

- **Status:** ACTIVE
- **Decision:** Preserve the project role labels `scout-summarizer`, `pipeline-engineer`, `physics-auditor`, and `test-validator`, while defining Codex profile names and filenames with underscores: `scout_summarizer`, `pipeline_engineer`, `physics_auditor`, and `test_validator`.
- **Rationale:** Codex rejected hyphens in delegated `agent_name` values. Underscore IDs were accepted and the fresh INFRA-002 process launched Scout and Validator.
- **Evidence:** Initial trace `outputs/codex_cycles/20261210T050619Z-e2e76a50/cycle-01-attempt-00.jsonl`; successful launches and reports in `outputs/codex_cycles/20261210T064038Z-61d9e62c/cycle-01-attempt-00.jsonl`. All four TOMLs parsed and matched their filenames.
- **Affected tasks:** INFRA-002 and all future delegated work.

## D-010 — Bound noninteractive Codex child settings per process

- **Status:** ACTIVE
- **Decision:** The project runner explicitly selects the saved user model `gpt-6-luna`, sets `approval_policy=never` only for its noninteractive child, and retains the `workspace-write` sandbox. Do not rewrite the user’s global model, provider, MCP, or approval configuration.
- **Rationale:** An inherited `gpt-6.1-terra` alias was reported unsupported by the ChatGPT account, and a noninteractive child inherited an ask-human approval policy. Per-process arguments keep the runner bounded without replacing global configuration.
- **Evidence:** Runner implementation in `scripts/codex/Invoke-GALFOLDCycle.ps1`; the latest run records `codex_model=gpt-6-luna` in `outputs/codex_cycles/20261210T064038Z-61d9e62c/cycle-status.json`.
- **Affected tasks:** INFRA-002 and future autonomous cycles.

## D-011 — Treat exact upper-edge mass accounting as unresolved

- **Status:** ACTIVE; code correction not authorized in INFRA-002.
- **Decision:** The current crop mask classifies `lo <= x,y < hi`, while weighted `numpy.histogram2d` includes the final rightmost edge. An exact-`hi` particle can therefore be excluded from `M_in` but included in `M_dep`. Do not claim deposition closure at the boundary until a separate bounded task defines and aligns the grid convention, with independent physics review.
- **Rationale:** Spatial retention and deposited mass must use a consistent declared domain for `M_dep - M_in` to measure deposition closure.
- **Evidence:** `src/galfold/projection.py:59,82-87`; failing probe in `outputs/codex_cycles/20261210T064038Z-61d9e62c/validator-temporary-smoke.log`; independent test-validator report. This clarifies the boundary evidence in D-007 without changing its valid method distinction (histogram, not CIC).
- **Affected tasks:** P1-001 and a future bounded boundary-accounting correction.

## D-012 — Use one half-open projected domain for retention and deposition

- **Status:** ACTIVE; supersedes the unresolved boundary status in D-011.
- **Decision:** `project_stellar_mass()` defines its projected x/y domain as `[lo, hi)` on both axes. The existing in-grid mask is authoritative for both mass accounting and weighted `numpy.histogram2d` inputs. Exact `lo` is in-grid; exact `hi` and points outside either axis are out-of-grid and are not deposited. Interior histogram binning is unchanged. `M_dep - M_in` is generic deposition closure for this histogram method, not CIC error.
- **Rationale:** NumPy histogramming includes the final rightmost edge, unlike the intended half-open retention mask. Filtering histogram inputs through the same mask makes the reported retained mass and deposited sample consistent while preserving crop losses.
- **Evidence:** `src/galfold/projection.py`; regression `tests/test_projection.py::test_projection_uses_half_open_domain_on_both_axes`; boundary, projection, and full-suite logs in `outputs/codex_cycles/P1-001-validator-20261210-02/`; independent Physics Auditor report in `outputs/codex_cycles/P1-001-20261210-agent-reports/physics-auditor.md`.
- **Affected tasks:** P1-001; future deposition implementations must declare their own boundary/kernel convention and preserve separate spatial and deposition accounting.

## D-013 — Prove a float64 PyTorch port equivalent before trusting PyTorch results

- **Status:** ACTIVE (M1.6).
- **Decision:** The NumPy `galfold.models.cvae3d` remains the primary mathematical reference. A mechanical float64 port (`galfold.models.cvae3d_torch.TorchCVAE3DReference`) must match it on forward outputs, sampling, loss components, and parameter gradients, pass `torch.autograd.gradcheck` (inputs and parameters), match an independent closed-form KL derivation, and pass central-difference regressions on the exact parameter blocks of the historical gradient defects, before any PyTorch-only model is used for reported results.
- **Rationale:** The project's only fully verified gradients are the NumPy analytic backward; equivalence makes every later torch result comparable to that verified baseline instead of a fresh unverified implementation.
- **Evidence:** `tests/test_cvae3d_torch_reference.py` (11 tests); `docs/M1_6_VERIFICATION_AND_EXPERIMENTS.md`.
- **Affected tasks:** P3-001; all M1.6+ torch model work.

## D-014 — Redesign the trainable model as a conditional multi-view VAE

- **Status:** ACTIVE (M1.6).
- **Decision:** The trainable model (`galfold.models.multiview_cvae3d.MultiviewCVAE3D`) is not a line-by-line port: decoder and mass head are conditioned on fused multi-view image features; K views fuse by masked mean pooling with an explicit mask (missing views supported); inputs use fixed-scale `log1p(I/i0)` features (no per-image max normalisation); the decoder refines a learned coarse feature volume with interleaved nearest-upsample + 3D conv stages instead of fixed 8³ nearest blocks; activations are smooth SiLU; the posterior takes an explicitly named target-derived summary only on training/diagnostic paths.
- **Rationale:** The audit (`docs/M1_6_MODEL_AUDIT.md` Q1–Q10) showed the baseline is an autoencoder through a 16-dim bottleneck rather than a conditional VAE, destroys absolute flux scale in inputs, is block-limited to ~4 kpc structure, and makes posterior/prior confusion too easy.
- **Evidence:** `docs/M1_6_MODEL_AUDIT.md`; `tests/test_multiview_cvae3d.py` (interface separation + full-parameter gradcheck).
- **Affected tasks:** P3-001.

## D-015 — Plain PyTorch training loop with metadata-rich checkpoints

- **Status:** ACTIVE (M1.6).
- **Decision:** Training uses a plain deterministic loop (seeded manual batching, no DataLoader workers, no Lightning): Adam, linear KL warmup, optional cosine LR decay, optional view dropout (never dropping the last present view), optional grad clipping, validation every `log_every` in both labelled modes, and checkpoints storing model config, train config, history, step, split membership, dataset identity, and environment versions.
- **Rationale:** The loop is small enough to audit directly; reproducibility and post-hoc auditability outweigh framework features at this stage; CPU-first with device/dtype in config for later GPU runs.
- **Evidence:** `galfold/training.py`; `tests/test_training_evaluation.py` (reproducibility, round-trip, metadata).
- **Affected tasks:** P3-001.

## D-016 — Keep synthetic data generation torch-free with an independent observation implementation

- **Status:** ACTIVE (M1.6).
- **Decision:** `galfold.synthetic` (dataset families, projections, observation stage, splits) is pure NumPy and does not import torch; its Gaussian blur is an independent implementation cross-tested against the torch `galfold.forward.gaussian_blur` at float64. All synthetic quantities declare arbitrary simulation units (a.u.); inputs are declared synthetic observations of surface mass density, never radiative-transfer intensity. Splits are by system id with a hard leakage assertion; rotations of a system never count as separate systems.
- **Rationale:** Keeps data generation usable without the torch extra, catches operator bugs through two independent implementations, and prevents unit/quantity and leakage errors by construction.
- **Evidence:** `tests/test_synthetic.py`, `tests/test_forward_operator.py` (torch/numpy parity).
- **Affected tasks:** P3-001; future real-data pipelines must declare their own units/quantities.

## D-017 — Projection consistency compares mass to mass

- **Status:** ACTIVE (M1.6).
- **Decision:** Any projection-consistency loss or metric involving model outputs uses the predicted mass volume `prob * exp(log_mass)` against clean intrinsic projections in mass units, with a dimensionless relative MSE. Unit-sum `prob` must never be compared against mass-unit projections.
- **Rationale:** An M1.6 experiment iteration exposed exactly this mismatch: the term evaluated ≈1 (pure scale mismatch) and contributed no meaningful gradient; a regression test now pins the correct behaviour for the mean predictor.
- **Evidence:** fix in `training_objective` / `evaluate_systems` / `mean_predictor_baseline`; `tests/test_training_evaluation.py::test_baseline_projection_mse_zero_for_identical_train_eval`.
- **Affected tasks:** P3-001; P2-001 future observation-model work.

## D-018 — R1 refinements use the data-generating operator and its exact adjoint

- **Status:** ACTIVE (GALFOLD-R1).
- **Decision:** The Iterative Projection-Residual Refiner compares model projections with observations only through `galfold.refine.MultiViewOperator`, which reproduces the synthetic pipeline exactly (axis-sum LOS integral, then a per-system Gaussian PSF with replicated borders and per-sample truncation), and backprojects only through its mathematically exact adjoint (`P*` = broadcast along the LOS axis; `B*` = transposed padded convolution with the replicate-padding fold, never the forward blur reused as an "adjoint"). Residuals are formed in linear intrinsic surface-mass-density units, never on `log1p` features and never against an intensity image. Spatial refinement is a softmax over logits with the initialiser's total mass held fixed, so mass stays non-negative, the total is preserved to floating-point error, and total-mass error is reported separately rather than presented as a refinement benefit.
- **Rationale:** An approximate backprojection called an adjoint silently changes the optimisation problem, and a replicate-padded blur is not symmetric, so reusing it as its own adjoint is wrong precisely at the boundary where an extended galaxy's residual is largest. Expressing the update as a bounded logit step (`γ tanh`) with a zero-initialised output layer makes R1 start as the baseline, so any measured gain or loss is attributable to what the refiner learned. Holding mass fixed keeps R1 a spatial operation; conflating it with mass correction would make the reported improvement uninterpretable.
- **Evidence:** `tests/test_refine_operator.py` (adjoint dot-product identity ≤2.2e-15 at float64, operator-vs-generator agreement ≤1e-9, joint multi-view null-space pair with projections agreeing to 1e-17), `tests/test_iprr.py` (non-negativity, mass preservation, weight sharing, bounded updates, zero first update, finite gradients), `tests/test_r1_experiment.py`, `docs/ARCHITECTURE_R1_IPRR.md`.
- **Affected tasks:** R1 (this build); any future observation model must supply its own operator and adjoint rather than reusing this one.

## D-019 — acquisition is gated on the secret alone, and the gate is the evidence

The TNG credential is a single secret, `TNG_API_KEY`, consumed only on a GitHub
runner and only as the official `api-key` header. There is no repository-variable
fallback, no local `.env` path, and no path that carries it into a Kaggle kernel.
Because `gh secret list` is unreadable from the agent sandbox, secret presence is
proven by running the gate and recording its exit: a failing presence step with a
skipped download step is the positive evidence that the gate is wired correctly
and that the secret is missing. Since GitHub registers `workflow_dispatch`
workflows only from the default branch — which this branch may not write — the
manual entry point is a dispatch-gated job in the already-registered `ci.yml`
that calls the acquisition workflow as a local reusable workflow. This adds no
GPU path and does not modify the control plane.

## D-020 — intensity is an input, never a mass, and the camera is an assumption

DR2 products are SKIRT broadband intensity in MJy/sr. They are used as network
inputs (log-scaled, self-normalised) and never as mass surface density, never as
`observed_mass_images`, and never in a projection *loss*. Because the FITS
headers carry no WCS or camera matrix, `FO`/`EO` frames are reconstructed from
PartType4 masses, coordinates and velocities; projection consistency is
therefore reported as a correlation against a shuffled-image control, not as a
calibrated residual. Any future claim of calibrated projection consistency
requires camera metadata that the data release does not currently provide.

## D-021 — a mass-recovery metric must beat a constant predictor

A cohort drawn from the most massive galaxies spans 0.0056 dex, where predicting
the training mean scores 0.0017–0.0038 dex. Cohort selection is therefore
stratified across the catalogue with a 0.5 dex refusal floor, and every pilot
records a constant baseline per split plus `science_gate`, so a metric that is
indistinguishable from a constant cannot be reported as recovery.

## D-022 — a mount audit fails closed

Kaggle expands `tar.gz` on ingest, so an archive digest cannot be verified from
a mounted dataset. Acquisition records per-member SHA-256 in addition, and the
audit fails, with the reason, when neither an archive nor member digests are
available. "Uploaded" and "verified" are different claims.
