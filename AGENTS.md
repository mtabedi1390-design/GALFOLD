# GALFOLD — Project Instructions for Codex

## Mission

GALFOLD investigates probabilistic reconstruction of plausible three-dimensional stellar structure from incomplete two-dimensional astronomical observations. The long-term inference target is a distribution over physically plausible 3D structures, not an unjustified unique reconstruction.

Primary simulation reference case:
- Simulation: IllustrisTNG TNG50-1
- Snapshot: 99
- Subhalo: 503987
- Canonical stellar-particle sample: 1,073,719 PartType4 particles
- Canonical physical stellar mass: approximately 6.131254e10 Msun
- Canonical stellar half-mass radius: 3.2259019244058598 kpc

## Verified project state — do not overstate it

The repository's Phase 0.3 estimator-comparison work is on branch phase-0.3/ellipsoidal-comparison. Its methodology records 24/24 passing synthetic regression tests on a specific GitHub Actions run. This is software validation on synthetic inputs, not validation on the canonical TNG50 production data.

The canonical TNG50 production experiment (Variant A reproduction gate followed by Variants B/C) remains pending until reproducible output artifacts from the authorized TNG Lab run are reviewed.

Phase 1 — reproducible simulation adapters and dataset schemas — is a planned workstream. Do not claim it is implemented unless the code and tests demonstrate that.

The current branch codex/agent-foundation is an isolated setup branch created from the Phase 0.3 comparison branch. Do not merge it automatically.

## Mandatory scientific safeguards

1. **Galaxy-level split integrity / zero leakage**
   - Assign train/validation/test splits by stable galaxy or subhalo identity, never by projection image.
   - Every projection, wavelength, viewing angle, augmentation, and derived sample belonging to one galaxy must inherit the same split.
   - Persist split manifests and their generation seed/version. Check for identity overlap across splits.
   - If multiple snapshots of one evolving object can cross splits, define and document the grouping policy before training.

2. **Mass is not light**
   - Stellar mass-density fields and their projections are simulation-space mass representations, not telescope images.
   - Do not label them flux, luminosity, surface brightness, or observed images without an explicit stellar-population/emissivity model and relevant radiative-transfer assumptions.
   - Synthetic observations require documented wavelength/filter response and, where applicable, dust treatment, PSF convolution, pixel sampling, detector effects, background, and noise.
   - Preserve the distinction between intrinsic quantities and instrument-space observables in schemas and filenames.

3. **Explicit mass and particle accounting**
   - Report spatial particle retention/crop loss separately from CIC mass-deposition conservation error.
   - State the denominator used for every retention fraction.
   - CIC conservation applies to the particles actually deposited; it does not prove that the spatial crop retained the full input sample.
   - Record input mass, in-grid mass, out-of-grid mass, deposited mass, and relative errors where applicable.

4. **Units, frames, and provenance**
   - Never infer units from variable names alone. Declare units in schema metadata and validate conversions.
   - Keep comoving and physical coordinates distinct; record scale factor, redshift, and Hubble parameter when relevant.
   - Record simulation, run, snapshot, subhalo ID, source file identity/checksum, coordinate origin/centering, and transformations.
   - Use explicit unit-bearing names (for example, Coordinates_physical_kpc and Masses_Msun).
   - Validate finite values, shapes, mass positivity, and coordinate/mass alignment at adapter boundaries.

5. **Geometric and numerical validity**
   - A converged iteration is not automatically physically valid.
   - Inspect eigenvalue ordering, positivity, axis-ratio stability, orientation stability, and near-degenerate eigenspaces.
   - Principal-axis directions can be ill-conditioned when eigenvalues are nearly degenerate; report degeneracy diagnostics rather than over-interpreting orientation.
   - Document tolerances, stopping conditions, initialization, and failure modes. Never silently change a historical baseline.

6. **Reproducibility and data integrity**
   - Use explicit random generators/seeds and record them.
   - Treat canonical/raw simulation inputs as immutable and open source HDF5 files read-only unless a task explicitly requires otherwise.
   - Prefer chunked HDF5 reads for large arrays; do not load entire simulation snapshots unnecessarily.
   - Do not overwrite historical results. Use unique output directories and preserve failed-run diagnostics.
   - Do not claim a test, production run, or scientific validation passed without its actual command, exit status, and inspectable artifacts.

7. **Repository hygiene**
   - Never commit raw or derived simulation binaries, including HDF5, NPY/NPZ, FITS, model checkpoints, or large generated arrays.
   - Keep data products outside Git; commit code, compact metadata, schemas, documentation, and reproducible procedures.
   - Never add credentials, tokens, private keys, or machine-specific secrets.
   - Do not rewrite or delete notebook history or existing diagnostics without explicit authorization.

## Engineering conventions

- Keep scientific algorithms independent from simulation-specific I/O.
- Put reusable Python package code under src/galfold/ when Phase 1 implementation is authorized.
- Keep adapters responsible for reading source formats, validating provenance/schema, and converting into canonical internal representations.
- Keep observation synthesis separate from mass-field construction.
- Prefer small, typed functions with explicit inputs/outputs and documented units.
- Tests must include analytical or controlled synthetic cases (for example, Plummer/Hernquist-like distributions where appropriate), edge cases, invalid inputs, and regression contracts.
- Use deterministic fixtures. Do not use synthetic tests as a substitute for production-data validation.
- Preserve backward compatibility deliberately; flag schema changes and provide migration notes.

## Multi-agent workflow

Available project agents:
- physics-auditor: independent scientific/numerical review. Treat its task as read-only; it must report evidence and must not implement fixes.
- pipeline-engineer: implementation and refactoring of adapters/package code, only within an explicitly assigned scope.
- test-validator: test design, execution, coverage-gap analysis, and regression checks.

Delegate independent work in parallel when useful. Do not spawn agents mechanically for every task. For scientific changes, obtain an independent physics audit; for implementation, request relevant tests. Reconcile conflicting findings explicitly.

Agent configuration does not replace the parent Codex session's sandbox or approval controls. The primary agent remains responsible for enforcing scope and reviewing all changes.

## Safe operating protocol

Before modifying files:
1. Read this file and the relevant methodology/runbook.
2. Inspect the current branch, working tree, and recent history.
3. Identify the exact files and data products in scope.
4. Propose a short plan and preserve unrelated work.

Before any production run:
1. Verify the input path, schema, checksum, particle count, units, and expected metadata.
2. Confirm that the input is read-only and output path is new.
3. Run relevant synthetic tests first.
4. Preserve full logs and machine-readable outputs.
5. Separate software test results from scientific conclusions.

Never push, merge, delete data, overwrite historical artifacts, or modify the canonical simulation input unless the user explicitly asks.

## Persistent memory and delegated-task protocol

The project state is external to conversation history. At the start of every task, read `docs/PROJECT_STATE.md`, then the relevant work package in `ROADMAP.md`, applicable entries in `docs/DECISIONS.md`, and the relevant definitions/rules in `docs/science/METRICS.md` and `docs/science/VERIFICATION.md`. Check Git status before inspecting or editing source.

Before every delegated task, the primary Codex orchestrator must provide the agent with the relevant contents of all five documents above, including the exact assigned work package. Do not send an agent to source code until it has this packet. Every agent report must identify the Task ID, distinguish verified facts from assumptions, cite evidence, and report decision conflicts. The scout reads project memory before source exploration; the engineer follows documented architecture/scientific decisions; the physics auditor is independent and read-only; the test validator preserves established contracts and never weakens tests.

Only the primary orchestrator for the current execution cycle may authorize and make changes to authoritative project memory. Agents must not edit `PROJECT_STATE.md`, `ROADMAP.md`, `DECISIONS.md`, `WORK_LOG.md`, `METRICS.md`, `VERIFICATION.md`, or `ENVIRONMENT_CAPABILITIES.md`. After a milestone is actually verified, the orchestrator records exact commands, exit statuses, artifacts, agent findings, and status updates in the relevant memory files. Never mark a task VERIFIED without inspectable evidence.

Use `.agents/skills/galfold-work-cycle/SKILL.md` for a bounded research cycle. Each fresh Codex process reconstructs context from project files and Git state, selects one dependency-ready `READY` package, and stops after the configured cycle limit. A repair loop is limited to three attempts per task; unresolved work becomes BLOCKED with evidence. No process may push, commit, merge, download large simulation data, alter external infrastructure, or continue indefinitely.


Codex agent identifier mapping: runtime IDs must use underscores (`scout_summarizer`, `pipeline_engineer`, `physics_auditor`, `test_validator`) because Codex rejects hyphens in delegated `agent_name` values. These IDs implement the corresponding project role labels `scout-summarizer`, `pipeline-engineer`, `physics-auditor`, and `test-validator`.
