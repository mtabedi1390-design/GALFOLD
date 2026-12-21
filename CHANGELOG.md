# Changelog

All notable software releases are documented here. This project uses
version tags of the form `vMAJOR.MINOR.PATCH`.

## [Unreleased]

### Added — M1.5 research line (merged from `codex/m1.5-cvae-gradient-audit`, PR #10)

- Camera-frame gauge with source-verified observer angles and explicit
  roll/parity/depth-sign limitations (`src/galfold/camera.py`).
- Mass-conserving CIC volume construction with an explicit half-extent
  contract and separated deposition/retention metrics (`src/galfold/volumes.py`).
- Map-comparison validation for the geometric pairing gate
  (`src/galfold/validation.py`).
- DR2 cohort catalogue parsing, resumable checksum-verified acquisition, and
  storage budgeting (`src/galfold/cohort.py`, `scripts/data/acquire_cohort.py`).
- NumPy conditional 3D VAE with hand-written gradients
  (`src/galfold/models/cvae3d.py`) and the M1.5 baseline experiment script.
- Phase 1 pairing, line-of-sight, geometry-reconciliation, resource-audit,
  and cross-galaxy validation reports with experiment records and provenance.
- 47 focused tests (camera gauge, volumes, validation, leakage control, cVAE).

### Added — research-branch governance (selectively merged from
`research/synthetic-mass-space-prototype`)

- `ROADMAP.md` work packages, append-only `docs/DECISIONS.md`,
  `docs/science/METRICS.md`, `docs/science/VERIFICATION.md`, and
  `docs/WORK_LOG.md`.
- Underscore Codex runtime agent IDs plus a `scout_summarizer` profile
  (hyphens are rejected by Codex delegated agent names — decision D-009).
- Optional SenseNova provider adapter with credential-store-only secrets
  (`src/galfold/providers/`, extra `model-mesh`), offline-mocked tests.
- Bounded work-cycle skill and the historical PowerShell cycle runner.

### Fixed

- Phase 0.3 summary CSV writer crashed on text columns (`float("A")`
  `ValueError`); non-numeric values now stringify correctly.
- Phase 0.3 Variant A reproduction gate mis-keyed the 50 x R_half aperture
  as 49 because `int((50*r)/r)` truncates `49.99999999999999`; aperture
  identity is now validated positionally with `isclose` and normalised for
  reporting.
- cVAE projection-consistency term: the analytic gradient was scaled by
  `n` relative to the reported mean loss and the reported loss omitted
  `w_proj`; both now match exactly and are covered by finite-difference
  tests with `w_proj > 0`.
- Four documentation references pointed at files that were not part of the
  M1.5 GitHub import; they now resolve to surviving evidence or clearly
  labelled reconstructions.

### Changed

- Variant A gate reference upgraded to the six-decimal notebook table at
  `GATE_TOL = 1e-6` (justified by `docs/audits/PHASE_0_M1_RECOVERY_AUDIT.md`
  §3.1); methodology document updated to match.
- CI now also triggers on `arena/**`, `research/**`, and `website/**` pushes
  and installs the `model-mesh` extra so provider tests run.
- Extended cVAE gradient audit (all parameters × four coordinates × five
  loss configurations, non-zero reparameterisation noise) and a synthetic
  training-closure test were added; see `docs/GRADIENT_AUDIT_2026-12-21.md`.

### Scope limits (unchanged)

No validated 2D-to-3D reconstruction model, no canonical TNG50 production
gate re-execution, no cross-galaxy generalisation, no calibrated
uncertainty, and no real-observation validation is claimed. The historical
M1.5 training metrics remain invalid as performance evidence.

## [0.1.0] — 2026-12-18

Initial public, pre-alpha software release.

### Included

- Initial Python package foundation and build configuration.
- Ellipsoidal estimator comparison workflow and Variant A reproduction-gate tooling.
- Versioned canonical stellar-particle schema and provenance validation.
- Read-only, chunked HDF5 adapter for the canonical catalog schema.
- Deterministic galaxy-identity split generation and overlap checks.
- Seeded viewing-rotation utilities.
- Level 1 intrinsic stellar-mass projection with explicit crop and deposited-mass accounting.
- Synthetic Plummer projection pilot and machine-readable experiment manifest.
- Scientific-method, execution-safety, data-provenance, and agent-handoff documentation.
- Automated CI for Python 3.10, 3.11, and 3.12, including source compilation, tests, and wheel build.

### Explicit scope limits

This release is a software foundation for research and method development. It does
not claim to provide:

- An end-to-end trained 2D-to-3D galaxy reconstruction model.
- A validated probabilistic posterior over three-dimensional galaxy structures.
- A complete SKIRT-to-three-dimensional paired training dataset.
- A verified, population-wide camera-frame contract.
- Production validation of all estimators against the canonical TNG50 target.
- Instrument-realistic JWST/Hubble observation synthesis.
- Validation against real telescope observations.

Simulation data, derived HDF5 products, model weights, and other large scientific
artifacts are not included in this source release. Their provenance and execution
requirements are documented separately.
