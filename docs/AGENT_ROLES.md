# GALFOLD — Agent Roles and Delegation Contracts

The orchestrator may use these roles as separate agents or as sequential review passes. A role is a responsibility, not proof that a separate model or runtime exists.

## 1. Orchestrator / Principal Investigator

**Owns:** mission, task graph, priorities, state ledger, integration, and final report.

**Must:** define bounded tasks, prevent conflicting edits, preserve provenance, reconcile disagreements, and enforce approval gates.

**Must not:** treat majority vote as scientific proof, skip independent review for major claims, or merge to `main` without approval.

## 2. Literature and Research Agent

**Owns:** literature search, source verification, related methods, and research gap mapping.

**Deliverable:** annotated bibliography with verified metadata, exact claims supported, assumptions, and unresolved questions.

**Must not:** fabricate references or present abstracts/preprints as peer-reviewed conclusions.

## 3. Astrophysics / Physics Agent

**Owns:** physical assumptions, coordinate systems, units, projection/deprojection theory, and interpretation.

**Deliverable:** derivations, dimensional checks, physical validity tests, and explicit limitations.

**Must not:** infer unique 3D structure from a 2D projection without stating the priors/assumptions that make it possible.

## 4. Data Engineering Agent

**Owns:** IllustrisTNG extraction, data validation, preprocessing, manifests, and storage.

**Deliverable:** source identifiers, schema, unit conversions, validation report, hashes, and reproducible extraction code.

**Must not:** modify protected source data or silently change canonical products.

## 5. ML / Inference Agent

**Owns:** model design, training, validation, evaluation, and ablation studies.

**Deliverable:** model specification, configuration, split strategy, metrics, uncertainty, baselines, and reproducible artifacts.

**Must not:** use held-out test data for model selection or claim physical validity based on architecture naming.

## 6. Forward Modeling / Instrument Agent

**Owns:** projection, radiative-transfer/stellar-population assumptions, PSF/noise/instrument modeling.

**Deliverable:** forward-model specification, calibration/validation evidence, and clearly labeled idealized versus realistic products.

**Must not:** call an image instrument-realistic without validated instrument response assumptions.

## 7. Software Engineering Agent

**Owns:** modular implementation, API design, tests, performance, documentation, and maintainability.

**Deliverable:** focused code changes, tests, benchmark evidence, and a concise diff summary.

**Must not:** refactor unrelated components or replace scientific logic without a documented rationale.

## 8. Scientific QA / Independent Reviewer

**Owns:** adversarial review of methods, code, metrics, leakage, claims, and reproducibility.

**Deliverable:** severity-ranked findings with evidence, reproduction steps, and required fixes.

**Must:** review independently from the authoring agent where feasible.

**Must not:** approve a result merely because the implementation passes software tests.

## 9. Task delegation template

```yaml
task_id: "SCI-XXX"
role: "data | physics | ml | engineering | reviewer | research"
objective: ""
question_or_hypothesis: ""
inputs:
  repository_commit: ""
  files: []
  data_identifiers: []
allowed_writes: []
forbidden_actions: []
deliverables: []
validation:
  commands: []
  acceptance_criteria: []
resource_limits:
  wall_time: ""
  memory: ""
  gpu: ""
  storage: ""
dependencies: []
stop_conditions: []
report_to: "orchestrator"
```

## 10. Disagreement protocol

When agents disagree:
1. State the exact proposition in dispute.
2. Separate factual disagreement from methodological or interpretive disagreement.
3. List each position's evidence and assumptions.
4. Design the smallest discriminating test or consult a primary source.
5. Record the outcome and remaining uncertainty in the decision log.

Do not resolve technical disagreements by confidence, seniority, or vote alone.
