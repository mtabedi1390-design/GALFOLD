# GALFOLD Scientific Verification

Verification status is evidence-based. A converged iteration or passing synthetic test does not by itself establish physical validity or canonical-data validation.

## Gates

1. **Synthetic closure:** controlled 3D profiles/ellipsoids with analytical or generated ground truth; test resolution, particle-sampling, and projection effects. Derive thresholds per experiment.
2. **Mass accounting:** validate `M_input = M_in + M_out` and `M_dep ≈ M_in`; report absolute/relative errors and separate spatial retention from deposition error.
3. **Geometric equivariance:** test 3D rotations of object plus viewing geometry and 2D image-plane rotations separately; account for interpolation. Never infer unobservable line-of-sight orientation from one 2D view.
4. **Forward projection:** evaluate intrinsic projection and observation effects separately, with noise-aware residuals where stochastic.
5. **Ground-truth metrics:** density, mass-weighted distribution, profiles, mass recovery, axis ratios, identifiable orientations, and multi-scale/aperture comparisons.
6. **Uncertainty calibration:** suitable proper scores, empirical coverage, calibration curves, and uncertainty/error relationships when probabilistic outputs exist.
7. **Zero leakage/generalization:** zero galaxy/group overlap; review temporal lineage where multiple snapshots are included; evaluate held-out galaxies and eventually a second simulation family.

## Current test inventory (source-level; local run evidence recorded below)

- `tests/test_ellipsoidal_estimators.py`: estimator variants, synthetic geometry, reproduction gate and convergence/cycle contracts.
- `tests/test_projection.py`: intrinsic particle-mass projection and mass accounting.
- `tests/test_schema_splits.py`: canonical schema and stable-identity split contracts.
- `tests/test_hdf5_adapter.py`: read-only HDF5 adapter behavior with controlled fixtures.
- Test framework: pytest; project test path configured in `pyproject.toml`.

`project_stellar_mass()` uses weighted `numpy.histogram2d` binning (`src/galfold/projection.py`), not CIC. Its projected domain is `[lo, hi)` on both axes after rotation. The mask that computes in-grid mass also filters histogram coordinates and weights, so exact `lo` is retained, exact `hi` is excluded, and particles outside either axis are not deposited. The P1-001 regression covers exact and adjacent representable lower/upper values on both axes, a point interior to both axes, and nonuniform positive masses. It checks expected membership, `M_input ≈ M_in + M_out`, and `M_dep ≈ M_in`. Its tolerance `8 * N * eps64 * M_input` bounds float64 summation/subtraction roundoff for the fixture; it is not a universal or production threshold. CIC-specific acceptance remains out of scope until a CIC implementation exists.

## Verification commands and evidence ledger

| Command | Scope | Result |
|---|---|---|
| `python -m pytest -q tests/test_ellipsoidal_estimators.py` | Phase 0.3 synthetic regression | Covered by the full suite below; not separately run in this cycle |
| `python -m pytest -q tests/test_projection.py tests/test_schema_splits.py tests/test_hdf5_adapter.py` | Phase 1 synthetic contracts | Covered by the full suite below; not separately run in this cycle |
| `python -m pytest -q tests/test_projection.py::test_projection_uses_half_open_domain_on_both_axes` | P1-001 exact/adjacent boundary and mass accounting regression | PASS: 1 passed, 0 failed, 0 skipped; exit 0; `outputs/codex_cycles/P1-001-validator-20261210-02/01-boundary.log` |
| `python -m pytest -q tests/test_projection.py` | P1-001 projection regression suite | PASS: 7 passed, 0 failed, 0 skipped; exit 0; `outputs/codex_cycles/P1-001-validator-20261210-02/02-projection.log` |
| `python -m pytest -q` | P1-001 complete local pytest suite | PASS: 46 passed, 0 failed, 0 skipped; exit 0; `outputs/codex_cycles/P1-001-validator-20261210-02/03-full-suite.log` |
| `python -m pytest -q` | Full local suite | PASS: 45 passed, 0 failed, 0 skipped; exit 0; `outputs/codex_cycles/manual_INFRA-002/existing-suite.log` |
| Temporary deterministic synthetic smoke | Infrastructure verification | PASS: 1 passed, 0 failed, 0 skipped; exit 0; `outputs/codex_cycles/manual_INFRA-002/temporary-smoke.log`; temporary test file/cache removed |
| `python -m pytest -q` | Fresh INFRA-002 custom-agent run | PASS: 45 passed, 0 failed, 0 skipped; exit 0 in 10.04s; `outputs/codex_cycles/20261210T064038Z-61d9e62c/validator-full-suite.log` |
| Pre-fix upper-edge temporary synthetic probe | Grid-boundary accounting | Historical FAIL: 0 passed, 1 failed; exit 1; deposition 6 Msun vs in-grid 4 Msun; resolved by P1-001; `outputs/codex_cycles/20261210T064038Z-61d9e62c/validator-temporary-smoke.log` |
| Interior-only temporary synthetic smoke | Harness control | PASS: 1 passed, 0 failed, 0 skipped; exit 0; `outputs/codex_cycles/20261210T064038Z-61d9e62c/validator-interior-smoke.log` |
| `Invoke-GALFOLDCycle.ps1 -MaxCycles 1 -MaxRepairAttempts 3 -MaxProcessSeconds 900 -CodexModel gpt-6-luna -AllowDirtyWorkspace true` | Fresh-session runner | BLOCKED: process exit 124, no structured response after 900s; `outputs/codex_cycles/20261210T064038Z-61d9e62c/cycle-status.json` and `cycle-01-attempt-00.jsonl` |

For every run, append the exact command, exit code, passed/failed/skipped counts, and compact output artifact path to `docs/WORK_LOG.md`. Do not retrofit historical test counts as local results.

## Production boundary

- Current local synthetic validation cannot establish canonical TNG50 adapter correctness, reproduce the Phase 0.3 gate, validate astrophysical assumptions, or establish cross-galaxy generalization.
- Canonical run remains blocked until the input path/schema/checksum/count/units/provenance are verified read-only, a new output directory is selected, relevant tests pass, and authorized TNG Lab artifacts are reviewed.
- No synthetic substitute may be passed off as canonical simulation data.

## M1.6 evidence (2026-12-21, torch extra installed)

| Command | Scope | Result |
|---|---|---|
| `python scripts/analysis/m1_6_audit_probes.py` | cVAE audit probes A1–A4 | PASS: JSON printed; posterior/prior/baseline TVs 0.222/0.222/0.528, sample diversity 0.032 (quoted in `docs/M1_6_MODEL_AUDIT.md`) |
| `python -m pytest tests/test_cvae3d_torch_reference.py -q` | NumPy↔PyTorch equivalence + gradcheck + FD regressions | PASS: 11 passed, exit 0 |
| `python -m pytest tests/test_multiview_cvae3d.py tests/test_forward_operator.py tests/test_synthetic.py -q` | improved model, forward operators, synthetic framework | PASS: 31 passed, exit 0 |
| `python -m pytest tests/test_training_evaluation.py -q` | training loop, checkpoints, mode separation, null space | PASS: 13 passed, exit 0 |
| `python -m pytest -q` | full local suite (torch 2.16.0 CPU) | PASS: 169 passed, 2 skipped (keyring absent; DR2 atlas absent), exit 0 |
| `python scripts/experiments/m1_6_torch_multiview_synthetic.py --out outputs/m1_6_run2 --steps 2000 --n-systems 96 --log-every 250 --n-samples 8 --scheduler cosine` | held-out synthetic reconstruction experiment | PASS: exit 0, 439.3 s; prior-only TV 0.3949 vs mean baseline 0.4129; full record `outputs/m1_6_run2/m1_6_results.json`; evidence class: synthetic only |

Scope notes: these runs establish software verification and synthetic
reconstruction evidence only (see `docs/M1_6_VERIFICATION_AND_EXPERIMENTS.md`
§0 for the evidence-class table). No canonical-data, calibration, or
population claim is attached to them.
