# GALFOLD — Development Handoff

A concise record for continuing work across sessions. Verify live repository and runtime state before acting.

## Mission

Build and evaluate a reproducible method for inferring three-dimensional stellar structure from incomplete two-dimensional galaxy observations, using IllustrisTNG as controlled ground truth. The intended result is probabilistic and must expose degeneracy and uncertainty.

## Repository state

The default branch is `main`. The repository now contains the estimator comparison, Python package foundation, tests, scientific-method documentation, TNG execution procedures, and compute-support notes.

The integrated `main` commit `659698e70b33cbe4d5ec674cd79ea49925496dea` passed full CI: 53 tests on each of Python 3.10, 3.11, and 3.12, plus compilation and wheel build. Check the Actions record for later commits.

## What is not complete

- Canonical TNG50 Variant A reproduction gate and B/C production results.
- Instrument-aware synthetic observations.
- A trained and evaluated 2D-to-3D model.
- Uncertainty calibration and held-out-galaxy evaluation.
- Validation against real telescope observations.

Do not describe any of these as completed without new evidence.

## Reference case

TNG50-1, snapshot 99, subhalo 503987. Previously audited values and external HDF5 product names are recorded in `docs/PROJECT_STATE.md`. Verify source manifests and checksums before reuse.

## Immediate sequence

1. Verify the current `main` SHA and matching CI.
2. Confirm canonical input files, manifests, and units in TNG Lab.
3. Obtain explicit approval, then run the Variant A gate.
4. Review the output and only then proceed to B/C.
5. Design a transparent baseline for the inverse problem before selecting a complex architecture.

## Execution constraints

The simulation source tree is read-only. Keep derived data outside Git. Do not assume GitHub access implies shell, SSH, Jupyter, GPU, or TNG Lab access. Estimate resources before any substantial run and obtain approval for changes to shared environments or costly execution.

## Handoff record

For a substantive task, record:
- task and question;
- starting and ending commit;
- files changed;
- data identifiers and input provenance;
- commands and tests actually run;
- outputs and their locations;
- unresolved issues and limitations;
- next bounded task and approvals needed.
