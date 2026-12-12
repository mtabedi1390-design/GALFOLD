# GALFOLD — Project Working Rules

These rules apply to contributors and automated development tools working in this repository.

## Research objective

GALFOLD investigates what can be inferred about three-dimensional stellar structure from incomplete two-dimensional galaxy observations. IllustrisTNG provides controlled simulation ground truth. The goal is measurable reconstruction performance, explicit degeneracy, and calibrated uncertainty—not visually persuasive renderings alone.

## Current implementation

The repository includes:
- A/B/C ellipsoidal-estimator code and synthetic tests.
- A versioned stellar-particle schema and provenance checks.
- A read-only HDF5 adapter for the canonical GALFOLD catalog format.
- Galaxy-level split manifests and leakage assertions.
- Seeded viewing rotations and intrinsic stellar-mass projection.
- A synthetic Plummer projection pilot.
- Optional Codex profiles under `.codex/agents/`.

This is a software and methodology foundation. There is no trained end-to-end reconstruction model, no instrument-realistic observation pipeline, and no verified real-telescope reconstruction.

## Before changing code

1. Inspect the current branch, working tree, recent commits, and relevant files.
2. Read `docs/PROJECT_STATE.md` and the relevant scientific or execution document.
3. Identify the scientific question and define a bounded change.
4. Check whether an implementation or test already exists.
5. Record the starting commit and intended files.

## Scientific standards

- Separate measured results, derived values, assumptions, hypotheses, and plans.
- Record simulation identifiers, units, coordinate frames, selection criteria, and provenance.
- Keep all views of a galaxy in the same split when evaluating generalization to unseen galaxies.
- Distinguish intrinsic stellar mass from luminosity and telescope measurements.
- Report crop losses, conservation errors, uncertainty, and failure cases.
- A passing software test does not establish physical validity.
- Never describe a result as reproduced unless the relevant experiment was actually rerun.

See `docs/SCIENTIFIC_METHOD.md` for the experiment and reporting protocol.

## Data and execution safety

- Treat original IllustrisTNG data as read-only.
- Keep canonical HDF5 products, model weights, large arrays, and generated image collections outside Git.
- Inspect scripts and notebooks before execution.
- Start with small tests; estimate runtime, memory, storage, and cost before large jobs.
- Do not install packages or alter shared TNG Lab configuration without approval.
- Never commit credentials, tokens, cookies, or private account data.
- Do not claim access to TNG Lab, a GPU, or a remote runtime unless it is actually available.

See `docs/EXECUTION_SAFETY.md`.

## Git workflow

- Work on a task branch; do not commit directly to `main`.
- Keep changes focused and review the complete diff.
- Add tests for changed numerical or scientific behavior.
- Do not rewrite shared history or force-push.
- Open a pull request and leave merging to the repository maintainer.
- Do not add large data products or checkpoints without an explicit versioning decision.

## Completion note

For each substantive change, report the commit, files changed, commands and tests run, results, limitations, and the next unresolved task. Update the project-state record when implementation or evidence changes.
