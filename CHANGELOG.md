# Changelog

All notable software releases are documented here. This project uses
version tags of the form `vMAJOR.MINOR.PATCH`.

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
