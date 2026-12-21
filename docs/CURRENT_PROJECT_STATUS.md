# GALFOLD Current Project Status

Updated: 2026-12-12

## Integration snapshot

- Repository: `mtabedi1390-design/GALFOLD`
- Default branch before integration: `main`
- Integration candidate: `integration/main-foundation-and-ci`
- Base commit: `1cab93ef9b3c63b4354f1930dc3cbf5216e5fffa`
- Software source branch: `codex/agent-foundation` at `2c3e404075f90c0995fa9d34ec2d6582c531c3c2`
- Governance source: `docs/agent-operating-contract-v1` at `6ed5d44a90bd5b94854a61af8e79b0ef830aa3e8`
- AI-credit documents source: `funding/ai-agent-credits-readiness` at `6d5ad6a1030c207fa522b03bf47e2e445a2483ca`

This describes an integration candidate. Verify its exact PR head and CI result before treating this as the current default-branch state.

## Included software foundation

- Python package metadata and editable installation.
- Versioned canonical stellar-particle schema and provenance validation.
- Read-only, chunked HDF5 adapter for the canonical catalog schema.
- Deterministic galaxy-identity split manifest with temporal grouping and overlap assertion.
- Seeded SO(3) rotation sampling.
- Level 1 intrinsic stellar-mass projection with input/in-grid/out-of-grid/deposited mass accounting.
- Phase 0.3 A/B/C estimator comparison and Variant A reproduction gate.
- Synthetic Plummer projection pilot with a machine-readable manifest.
- Specialist Codex profiles, scientific governance, TNG procedures, and AI-credit sponsorship documents.

## Correctness repairs in the integration candidate

1. Projection deposits only particles included by the documented half-open grid mask, avoiding disagreement between upper-edge handling in the crop mask and NumPy's final histogram bin.
2. Split fractions must be finite, non-negative, and sum to one; NaN and infinities are rejected.
3. HDF5 `transformations` metadata must be a non-empty array of non-empty strings; arbitrary values are no longer coerced to strings.

Regression tests were added for all three. Their execution on this integration candidate is pending full CI.

## Historical test evidence

- Phase 0.3: 24/24 synthetic regression tests passed in a historical GitHub Actions run on 2026-12-08.
- Phase 1 branch: 40 local synthetic tests were reported passing on 2026-12-09 at an earlier commit.
- The pre-integration `main` branch had no CI runs as of the audit.

Do not claim integrated CI success until the new workflow passes for the exact candidate commit SHA.

## Not implemented or not verified

- Canonical TNG50 Variant A gate and B/C real-data comparison are not verified.
- A trained probabilistic 2D-to-3D reconstruction model is not implemented.
- Instrument-aware synthetic observations and JWST-realistic PSF/noise pipeline are not implemented.
- Real telescope observation validation is not complete.
- CAMELS access and adapter are not verified.
- Persistent self-organizing multi-agent collective is a proposed experiment, not an operational runtime.
- This integration did not access TNG Lab or run a production job.

## Next actions

1. Review and merge only after full CI passes on the exact PR SHA.
2. Use the exact-SHA controller for the separate TNG Lab code checkout.
3. Run the canonical Variant A gate only with explicit user approval.
4. Review scientific outputs before deciding whether to run B/C.
5. Establish a measured AI API/coding-agent cost baseline for credit applications.


## Update — 21 December 2026 (branch integration)

- Integration branch: `arena/8ffbe98b-galfold`; base `main` @ `ffc3358`.
- Merged: `codex/m1.5-cvae-gradient-audit` @ `a171846` (PR #10 content),
  plus selected assets from `research/synthetic-mass-space-prototype`.
- Local full suite on the integration head: **122 passed, 1 skipped**
  (the skip is the raw-DR2-atlas check; the FITS data is intentionally
  outside Git). Wheel build succeeds. See `docs/BRANCH_INTEGRATION_AUDIT.md`
  for the exact commands.
- New verification: extended cVAE gradient audit (400+ finite-difference
  checks across all parameters and all loss terms) and a synthetic training
  closure test — both passing. Gradient correctness still does not validate
  the M1.5 metrics, which remain invalid as performance evidence.
- Repaired in this integration: Phase 0.3 CSV-writer crash, Phase 0.3
  50 x R_half gate mis-key, cVAE projection-term scaling, and four dangling
  documentation references from the import.

Unchanged and still not established: canonical TNG50 production gate,
cross-galaxy generalisation, calibrated uncertainty, instrument-realistic
observation synthesis, real-telescope validation, and any neural
reconstruction-performance claim.
