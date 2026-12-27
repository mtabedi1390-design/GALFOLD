# GALFOLD — Live Agent Handoff

> Continuity record between agents and sessions. Update after meaningful work. Historical notes are not proof of current runtime access or production validation.

## 1. Mission

Develop a reproducible scientific pipeline to test whether physically meaningful 3D stellar structure can be inferred from incomplete 2D astronomical information, using IllustrisTNG as controlled ground truth. The long-term target is probabilistic inference with explicit ambiguity and calibrated uncertainty.

## 2. Repository state observed on 12 December 2026

Repository: `mtabedi1390-design/GALFOLD`  
Default branch: `main`  
Branches observed at audit time: six.

| Branch | Head SHA (abbreviated) | Role |
|---|---|---|
| `main` | `1cab93e` | Public research showcase |
| `phase-0.3/ellipsoidal-comparison` | `56f8282` | Estimator comparison and TNG procedures |
| `phase-0.3.3/audit-repair` | `8515f8d` | Historical repair branch; overlaps Phase 0.3 |
| `docs/agent-operating-contract-v1` | `6ed5d44` | Governance and scientific-method documents |
| `codex/agent-foundation` | `2c3e404` | Python package, data contracts, tests, agent profiles |
| `funding/ai-agent-credits-readiness` | `6d5ad6a` | Same software foundation plus AI-credit support documents |

The current consolidation candidate is `integration/main-foundation-and-ci`. Verify its exact HEAD, PR, and CI result before relying on this handoff.

## 3. Software foundation in the integration candidate

- Phase 0.3 A/B/C ellipsoidal estimator comparison and Variant A reproduction gate.
- Unit-explicit canonical particle catalog schema and provenance validation.
- Read-only, chunked HDF5 adapter for the canonical catalog schema.
- Deterministic galaxy-identity split assignment with temporal grouping and overlap checks.
- Seeded SO(3) rotation sampling.
- Level 1 intrinsic projected stellar-mass maps with crop/deposition accounting.
- Synthetic Plummer projection pilot and machine-readable manifest.
- Specialist Codex agent profiles for physics audit, pipeline engineering, and test validation.
- Scientific governance, execution-safety, handoff, TNG execution, and AI-credit support documents.

This is not an end-to-end neural reconstruction model. Instrument-aware observation synthesis, model training/evaluation, real-observation validation, and the persistent self-organizing agent collective are not implemented.

## 4. Scientific reference case — historical audited context

- Simulation: `TNG50-1`
- Snapshot: `99`
- Subhalo: `503987`
- Stellar sample: `1,073,719` genuine PartType4 particles
- Previously audited physical stellar mass: approximately `6.131254e10 Msun`
- Previously audited physical half-mass radius: approximately `3.225901924 kpc`
- Previously recorded Hubble parameter: `0.6774`

Canonical and CIC HDF5 products are external to Git. Confirm file existence, hashes, source identifiers, units, and manifests in live TNG Lab before reuse. This document does not establish that the current session has TNG Lab access.

## 5. Validation evidence and limits

- Phase 0.3 synthetic regression suite: 24/24 passed on a historical Phase 0.3 GitHub Actions run dated 8 December 2026.
- Phase 1 development branch reported 40 local synthetic tests passing on 9 December 2026 at an earlier commit; rerun after integration.
- The old main branch had no workflow runs at the time of audit.
- No canonical TNG50 production run was verified in this repository audit.
- No trained neural reconstruction model or real-observation validation was established.

After integration, require successful full CI on the exact main SHA before TNG-side execution.

## 6. Active task ledger

| ID | Task | Status | Evidence / next action |
|---|---|---|---|
| INT-001 | Consolidate reviewed software and governance into main | Integration PR pending | `integration/main-foundation-and-ci` |
| QA-001 | Fix projection upper-edge accounting | Added with regression test; CI pending | projection module/tests |
| QA-002 | Reject non-finite split fractions | Added with regression test; CI pending | split module/tests |
| QA-003 | Validate HDF5 transformation metadata types | Added with regression test; CI pending | HDF5 adapter/tests |
| SCI-001 | Execute canonical TNG50 Variant A gate | Pending authorized TNG Lab run | Exact-SHA CI and explicit approval required |
| ML-001 | Implement and evaluate first inverse model and baselines | Not started | Separate bounded scientific design task |

## 7. Runtime and data safety

Previously reported TNG Lab paths:
- Simulation root: `/home/tnguser/sims.TNG/TNG50-1`
- Data/project area: `/home/tnguser/galfold`
- Separate code checkout: `/home/tnguser/galfold-code`

Verify live paths and quota before writing. Treat source simulation data as read-only. A GitHub or browser connection is not equivalent to shell/Jupyter access.

## 8. Handoff template

```text
TASK ID:
STATUS: complete | partial | blocked
UTC TIME:
AGENT / ROLE:
START COMMIT:
END COMMIT:
BRANCH / PR:
QUESTION:
CHANGES:
INPUT DATA AND IDENTIFIERS:
COMMANDS RUN:
TESTS AND RESULTS:
ARTIFACTS / LOGS:
UNVERIFIED ITEMS:
RISKS / LIMITATIONS:
NEXT TASK:
APPROVALS NEEDED:
```

## 9. Decision log

Append dated decisions with rationale and evidence. Do not silently rewrite prior decisions; supersede them with dated entries.

---

## Update 17 December 2026 — Phase 0.3.4 canonical comparison completed

**Status: complete.** Full evidence, tables, and interpretation:
`docs/PHASE_0_3_4_CANONICAL_RESULTS.md`.

### What was done

1. Verified `main` at `91664561adf4ad3547d905126945586e132e080b` with green CI
   (run 49771079850, 53 tests on Python 3.10/3.11/3.12).
2. Audited the Phase 0.3 estimator against the historical notebook algorithm
   and pinned it with a verbatim transcription test.
3. Fixed two latent defects that blocked the production path (CSV writer crash
   on text columns; 50-R_half aperture mis-keyed as 49 because
   `50 * R_half / R_half` rounds to 49.99999999999999). Also reduced `GATE_TOL`
   from 5e-5 to 1e-6 to match the recorded precision, applied the unused
   degeneracy threshold, and fixed the Variant C centre bug.
4. Built `scripts/experiments/build_canonical_input_from_tng_api.py`, which
   re-executes the canonical builder recipe against the public IllustrisTNG
   cutout service. This removes the dependency on TNG Lab for the canonical
   input.
5. Verified the reconstructed input against every audited invariant
   (1,073,719 particles; Σm = 4.153311554065965 ×1e10 M☉/h; particle R_half =
   3.225964997376438 kpc exactly).
6. Ran the canonical A/B/C comparison: gate **passed**, 18 rows, 263 iteration
   rows, 26.2 s, 1.07 M particles.
7. Added `scripts/experiments/run_estimator_ground_truth_validation.py` (72
   synthetic runs) to quantify recovery error, sampling floor, centre bias, and
   aperture self-similarity, which the interpretation depends on.
8. Test suite: 93 passing (was 53).

### Standing caveats

- The reconstructed input is not byte-identical to the protected canonical
  HDF5; it is identical under every audited invariant. Record this distinction
  in any downstream claim.
- `SubhaloPos` is served by the API rounded to six significant digits; the
  exact value must be supplied explicitly (`--center`).
- The TNG API key is supplied through `TNG_API_KEY` and must never be
  committed. A key was provided in session on 17 December 2026 and should be
  rotated if the session transcript is shared.

### Recommended next task

Define the first inverse-problem baseline: a parametric 3D-to-2D forward model
(triaxial ellipsoid or Hernquist + triaxiality) with a likelihood on projected
second moments, and an explicit degeneracy analysis of which 3D parameters are
identifiable from a single projection. This must precede any learned model, and
must reuse the galaxy-level split manifests to avoid rotation/band leakage.

### Publication status (17 December 2026)

The work above is committed on branch `phase-0.3.4/canonical-comparison`
(commit `1245fd8`), based on `main` @ `9166456`. It is **not** pushed: the
GitHub credential available to this session is a read-only installation token,
so both `git push` and `POST /git/refs` return 403 ("Resource not accessible by
integration"). A maintainer must push the branch and open the pull request, or
re-run the session with a credential that has contents write access.

---

## Update 18 December 2026 — M1 Phase 0 complete, Phase 1 blocked

**Branch state (all local; the session credential is read-only, so nothing is
pushed and no PR exists):**

| Branch | Commit | Contents |
|---|---|---|
| `phase-0.3.4/canonical-comparison` | `30cbe4d` | recovered Phase 0.3.4 canonical comparison |
| `phase-0/m1-recovery-audit` | `a388b64` | audit, corrections, membership-mask exposure |
| `phase-1/m1-pairing-harness` | `7272126` | map-comparison harness, gate definition |

`main` remains at `9166456` and is untouched.

**Phase 0: complete.** See `docs/audits/PHASE_0_M1_RECOVERY_AUDIT.md`. The
substantive corrections are the membership-difference measurement, the
downgrade of the input-identity claim, and the measured orientation
uncertainty.

**Phase 1: blocked on data access.** TNG50-SKIRT Atlas DR2 is behind
authentication. The credential from the previous session is compromised and was
deliberately not reused. To unblock: rotate the key, store the replacement in
an approved secret store, download
`/api/TNG50-1/snapshots/99/subhalos/503987/skirt/skirt_atlas2.tar.gz`, record
its checksum and FITS headers, then run the gate procedure in
`docs/PHASE_1_PAIRING_GATE.md` §4.

**Phases 2 and 3 not started.** Both depend on the Phase 1 gate, and the
mission forbids skipping it.

**Next action:** obtain authorised DR2 access for subhalo 503987 and evaluate
the pairing gate against the pass criteria fixed in advance.

---

## Update 18 December 2026 — Phase 1 executed (PARTIAL)

**Branch:** `phase-1/m1-pairing-harness` (local). The experiment was executed
against the canonical DR2 data by a human-authorised, one-time download.

**Acquired:** the 596 MB DR2 atlas and 42.99 MB cutout, with checksums recorded
in the pairing report. Raw data remain outside Git.

**Result:** the pairing gate was run, and the status remains **PARTIAL**. The
line-of-sight directions reproduce the DR2 stellar-mass maps well for O1–O4,
but the full camera frame is not source-verified; roll, parity, and depth-sign
ambiguities remain. O5 is antipodal to O4 and is not an independent view. The
FO/EO orientations are not available from the acquired cutout because it has
no stellar velocities.

Do not claim a fully verified camera frame or telescope-realistic image model.
See `docs/PHASE_1_LOS_REVISED_RESULT.md`, `docs/CAMERA_FRAME_CONTRACT.md`,
and `docs/PHASE_1_PAIRING_RESULT.md`.

---

## Update 18 December 2026 — M1.5 first probabilistic baseline

The original detailed report `docs/M1_5_FIRST_PROBABILISTIC_BASELINE.md`
was part of the OpenHands export but was not included in the GitHub import;
the machine-readable run record survives at
`docs/handoff/2026-12-18/experiment_records/phase1_5b_m1_5_result.json`
and the summary is in `docs/STATUS_2026-12-18.md`. The model is a NumPy cVAE with
manually written gradients, run on O1–O4 of **one** galaxy. The first training
run was discarded because an array-wide log-softmax normalised different views
together. A later run produced NLL ≈ 9.76 and TV ≈ 0.52, but its gradient check
failed; these are not valid performance results. The decoder's coarse 8³ grid
also limits spatial detail. There is no population-level or calibrated-
uncertainty claim.


---

## Update 21 December 2026 — branch integration

**Branch:** `arena/8ffbe98b-galfold` (integration branch for `main`).
**Merged:** `codex/m1.5-cvae-gradient-audit` @ `a171846` — the audited M1.5
baseline, camera gauge, CIC volumes, cohort tooling, Phase 1 records, and
the corrected KL gradient (PR #10). Selective assets from
`research/synthetic-mass-space-prototype`: roadmap, decision log, metric and
verification definitions, work log, underscore Codex runtime agent IDs
(D-009), and the optional SenseNova provider.

**Repaired during integration (details in `docs/BRANCH_INTEGRATION_AUDIT.md`):**

1. `write_summary_csv` crashed on text columns (`ValueError` from
   `float("A")`); the Phase 0.3.4 fix never reached `main`.
2. The Variant A gate mis-keyed the 50 x R_half aperture as 49 because
   `int((50*r)/r)` truncates `49.99999999999999`; the production gate would
   have failed spuriously on the canonical input.
3. The cVAE projection-consistency term's gradient did not match its
   reported loss (batch-size scaling error, missing `w_proj`); repaired and
   covered by finite-difference tests with `w_proj > 0`.
4. Four documents referenced by the M1.5 import were absent from the import;
   references now resolve to surviving evidence or labelled reconstructions.

**Validation executed:** full pytest suite (122 passed, 1 skipped),
`compileall` over `src` and `scripts`, wheel build, extended gradient audit
(9 tests), synthetic training closure (1 test).

**Still unverified:** canonical TNG50 gate re-execution, the PyTorch
port/gradcheck (sequence items 2-3), DR2 cohort acquisition, any
model-quality or generalisation claim.

**Recommended next task:** implement the first inverse-problem baseline
recommended on 17 December 2026 (parametric 3D-to-2D forward model with a
likelihood on projected second moments and an explicit degeneracy analysis)
before further learned-model work, reusing the galaxy-level split manifests.

---

## M1.6 handoff update (21 December 2026, `arena/3025b694-galfold`)

**Supersedes** the "Still unverified" note above regarding items 2-3
(PyTorch port/gradcheck): the port now exists and is verified — see
`docs/M1_6_VERIFICATION_AND_EXPERIMENTS.md` §2 and decisions D-013…D-017.

**Completed in M1.6:**
- Independent cVAE audit with reproducible probes
  (`docs/M1_6_MODEL_AUDIT.md`, `scripts/analysis/m1_6_audit_probes.py`).
- Float64 PyTorch reference port equivalent to the NumPy model (forward,
  losses, gradients; `gradcheck` on inputs and parameters; closed-form KL;
  FD regressions for the historical defect blocks).
- Conditional multi-view cVAE with disjoint prior/posterior interfaces,
  differentiable forward operators (quantity-separated), torch-free
  synthetic data framework, deterministic training loop with
  metadata-rich checkpoints, mode-labelled evaluation + null-space bounds.
- CPU synthetic experiment (2000 steps, ~7.5 min): prior-only TV 0.3949
  vs mean baseline 0.4129, mass rel.err 0.059 vs 0.642, projection rel.MSE
  0.295 vs 1.034 on 15 held-out systems; posterior 0.3626; noise +30 %
  → TV 0.4384; null-space floor 0.3414 (projection invariance 3.5e-18).
  Synthetic evidence only.

**Still unverified / blocked:** canonical TNG50 gate re-execution, DR2
cohort acquisition (no data files or credentials exist in this
environment — exact blocker in `docs/M1_6_VERIFICATION_AND_EXPERIMENTS.md`
§6), calibration experiments, population generalisation, 64³/GPU runs.

**Known limitations carried forward:** KL gap widens during training at
β=0.01 (prior lags posterior); val split small/harder than test; views
are redundant so the missing-view ablation is weak; torch tests skip in
CI without the `torch` extra.

**Recommended next task:** provision a fresh data credential + acquire the
canonical galaxy inputs (§6 requirements), or — if data remains
unavailable — raise the KL/capacity schedule and re-run the synthetic
experiment at 64³ with GPU before any real-data claim.

---

## Stage 3C — optical registration and main-branch incident (2026-12-26)

**Branch:** `arena/25e818cd-galfold` (PR #17 open). Working tree recovered by stashing 80 pre-existing
foreign edits (stash kept), then re-checking out the remote branch; the previous detached state no
longer blocks pushes.

**Incident.** Commit `93df022` was created directly on `main` by an API write that ignored the branch
parameter. It is byte-identical (same patch md5) to local `76b4ce6`. A revert is prepared on branch
`fix/revert-main-93df022` (`0005961`, single-file deletion restoring main's prior content). The revert
PR is **not opened** pending explicit authorisation. No history was rewritten.

**Completed.** Optical member selection now parses the archive listing (instrument, view, quantity,
dust variant; zero-padded ids; physical maps separated; unrecognised names excluded) with regression
tests. Corrected diagnostics ran on all ten galaxies under the frozen 6/4 split: band scores rise with
wavelength (g < r < i) and dust-free exceeds attenuated throughout; calibration/validation separation
honoured with no refit. Contract updated to v4 with `signed_los_convention = documented_derived`.

**Still unverified.** Spatial-gradient agreement (metric returned no value), DR2 centroid convention
(same-pipeline only), near/far-side depth asymmetry, and any population-level claim.

**Next task.** Authorise the revert PR; then investigate why the gradient metric returned null before
any further camera claim.

## Stage 3D — gradient diagnostics, robustness, final readiness (PARTIAL)

Read `docs/evidence/r2_camera_audit_stage3d_report.md` first; the camera contract is v5.

- Evidence run `51995776067` on `0404fa7` succeeded: gradient magnitude agreement
  0.999983 (cal, sd 1.9e-05, 24 views, 0 failures) and 0.999993 (val, sd 7e-06, 16 views).
  Optical bands and centring reproduced exactly from that run.
- Four defects were fixed to get there: the metric never existed on the branch; a bare `norm()`
  raised NameError; my own patch deleted `radial_baseline` (this killed run `51994770253`); and
  `abs()` class keys collapsed a mirror into the identity.
- Corrected finding: 288 labels map to 8 distinct sign-preserving matrices. Runs `a1efe1a` and
  `0404fa7` select different mirror axes at identical score 0.999982, so the mirror axis is
  **not** established and the 0.000965 margin does not establish it. `geometry_verified` stays false.
- Gradient orientation is still unmeasured on real data (peak-relative gate retained <1.2 % of
  cells). A percentile gate is implemented and unit-tested locally.
- Open blocker: the three test files pass locally (44 passed) but fail in the CI test step on
  `5f9e75c`; Actions logs cannot be fetched from the sandbox. Identify the failing case from the
  Actions UI before trusting any further Stage 3D number.
- New: `scripts/audit/r2_stage3b_crossvalidation.py` now exposes `build_comparison(results)` so the
  whole comparison path runs locally against synthetic galaxies; `tests/test_stage3d_integration.py`
  plants a known image-plane relation and asserts the fit follows the data.
- Local numeric work is possible again: `python -m venv /tmp/venv && /tmp/venv/bin/pip install numpy pytest`.
- Unchanged: frozen 6/4 split, `main` untouched, revert PR still unopened, projection losses disabled.

## Stage 3E — geometric identifiability and final camera determination (PARTIAL)

Read `docs/evidence/r2_camera_audit_stage3e_report.md`; contract is v6.

- CI blocker resolved: `5f9e75c` failed because `test_recovers_the_planted_mirror`
  asserted a *label* while CI's fit returned the other label at the same score.
  The step now tees pytest output to `docs/evidence/r2_camera_audit/pytest_stage3d.log`
  and the always() evidence step publishes it, so CI failures are readable without
  runner logs. CI is green: 66 tests.
- Operations were reconstructed independently and three claims were corrected:
  (1) `effective_matrix` returned the **transpose** of the scored operation — the
  scored image rotation is R(-roll); (2) the true space is 288 labels -> **144**
  matrices, each with exactly 2 preimages because transpose+mirror = rotation by
  -90 (my Stage 3D "8 matrices" came from sampling only quadrant rolls);
  (3) under the corrected matrix, labels `(1,1,90)` and `(0,-1,0)` are the **same**
  x-mirror, so the Stage 3D "x-flip vs y-flip ambiguity" was a labelling artefact.
- The mirror axis is identifiable in this sample: 6/6 calibration and 4/4 validation
  galaxies prefer the x-mirror over its 180-degree partner. The margin is small
  (0.0092 cal, 0.0201 val) because the published maps are 0.990 self-symmetric under
  180 degrees — measured, not assumed.
- Bootstrap (2000 galaxy-level draws) win frequency 1.0, margin 5-95%
  [0.000837, 0.001089] never crossing zero; LOOCV 6/6 at matrix level (labels vary,
  which is the documented 2-to-1 redundancy; `margin_to_next_params` = 0.0 is an
  artefact, not evidence).
- Signed gradients: magnitude 0.999983/0.999993, magnitude-weighted direction
  0.999985/0.999994, corr_gx/corr_gy 0.999963-0.999987. Unweighted direction is only
  0.689/0.855 because weak cells dominate it; all variants are reported, none
  substituted.
- `operational_camera_frozen = true`, `geometry_verified = false`, projection losses
  still disabled. R2 may acquire the cohort with the transform frozen; it may not
  train on projections.
- Local numeric work: `python -m venv /tmp/venv && /tmp/venv/bin/pip install numpy pytest`.
  A pipeline edit once swallowed `radial_profile`/`azimuthal_model` by replacing a
  span between two functions; use function-scoped replacement and re-run the suite.
- Unchanged: frozen 6/4 split, `main` untouched, revert PR unopened, foreign edits in `stash@{0}`.

## Cohort-128 — acquisition and validation (2026-12-21, `arena/25e818cd-galfold`)

**Verdict: COMPLETE for acquisition and validation — 128 of 128 distinct galaxies
validated. No training was performed.**

- Code: `scripts/data/cohort128.py` (+ `tests/test_cohort128.py`, 48 tests),
  job `cohort128` in `.github/workflows/ci.yml`, dispatched with the sentinel
  `cohort_count=128[:max_galaxies[:max_gb[:minutes[:refetch_ids]]]]`. The legacy
  `cohort` job skips that sentinel. A separate workflow file cannot be dispatched
  by filename unless it also exists on `main`, which is why the job lives in
  `ci.yml`.
- Evidence: `docs/evidence/cohort128/` — `README.md` (scientific handoff),
  `selection.json`, `manifest.jsonl` (163 attempts, append-only), `galaxies/*.json`
  (128), `cohort_summary.json`, `split.json`, `run.log`.
- Counts: candidates 128, attempted 128, **distinct validated 128**, duplicates 0,
  failures 0. The 35 extra attempts are retries of transport failures (10× HTTP 504,
  5× HTTP 403 in the big run), never substitutions.
- DR2: 294 members per archive, 128 distinct archive checksums, zero malformed
  members, **128/128 in all 25 band×view cells for both dust treatments**, units
  preserved (`MJy/sr`, `Msun/pc2`), no CTYPE in DR2 — recorded as absent, not invented.
- Particles: genuine stars (`SFT>0`) vs wind (`<=0`) reported separately —
  110 263 350 vs 2 185 particles (wind present in 40 galaxies); header-derived units
  recorded per galaxy; catalogue reconciliation median 0.58 ppm, max 4.79 ppm;
  retention inside 80 kpc 0.9975 median; worst conservation residual 8.4e-5.
- Cross-pipeline vs the published stellar-mass map: frozen x-mirror wins **128/128**
  galaxies in every view, median corr 0.999993 vs 0.926–0.942 direct, mass ratio
  1.000012–1.000016 after a declared 1e4 pc² pixel area. Within-ecosystem
  consistency only; `geometry_verified` stays `false`.
- Split: seed 2027, tercile-stratified, 89/21/18, membership sha256
  `cb7cd759ca94d61d3ad6dd5fb15409f53550c3423a64f586bd3f0c67287ffdbe`; the ten
  audit galaxies are in no partition; nothing trained.
- Cost: 73.8 GB network volume; raw deleted in a `finally` block so resident disk
  stays near one galaxy (median raw peak 573 MB, max 671 MB) — the reason a 122 GB
  worst case fits a 14 GB runner. Median 30.6 s per galaxy.
- Defects found only by running against real archives, all fixed and regression
  tested: (1) a downsampler that took a block size where a target size was passed
  (the old test asserted the wrong reading, so it passed); (2) `sorted()` over a
  `None` view from an unparseable member name; (3) a stellar-mass map classified as
  broadband intensity because its name also carried a band; (4) QA covering 116 of
  128 because twelve records predated the `validated` flag; (5) ppm residuals that
  were an artefact of the orchestrator's five-decimal rounding.
- Untouched: `main`, the revert PR, `stash@{0}`, the frozen transform
  (`[[-1,0],[0,1]]`), projection losses, R1/R2 training paths. Unresolved: none
  blocking acquisition; the open scientific question is the training decision,
  which this mission deliberately did not take.

## Cohort-128 forensic audit — training readiness (2026-12-27, `arena/25e818cd-galfold`)

**Verdict: `NOT READY`.** Three gates fail; the dataset itself passes.

- Audited commit: `ea65187` (the acquisition mission's HEAD). Working state at audit
  start was a partial snapshot on base `62d3a29`; the worktree was backed up to
  `/tmp/pre_audit_backup`, then materialised to `ea65187` exactly, with the previous
  worktree state preserved in `stash@{0}`.
- Verified, not assumed: run `52024698889` really tested `ea65187`; run
  `52021148278` tested `7b1cf17`, which differs from `ea65187` by two evidence files.
- Evidence: `docs/evidence/cohort128_forensic/` — `README.md` (verdict),
  `provenance_audit.json`, `identity_audit.json`, `selection_bias_report.json`,
  `particle_reference_audit.json`, `dr2_integrity_audit.json`,
  `cross_pipeline_reproduction.json`, `split_leakage_audit.json`,
  `training_interface_audit.json`, `reacquisition_audit.json` (+
  `reacquisition/<id>.json`, 12), `selection_reproduction.json`, `test_audit.json`,
  `readiness_scorecard.json`, plus logs.
- Independent routes: (1) recomputation of every statistic from the committed
  evidence, including a re-derivation of the split hash `cb7cd759…`; (2)
  re-acquisition of 12 galaxies (4 per partition, seed 20261227) in run
  `52086072852` — 12/12 archive sha256 matched, 12/12 with 50/50 cells, particle
  counts and masses reproduced exactly, API catalogue reconciliation median 0.582 ppm,
  wrap verified, and the **x-mirror dominant in 60/60 independent view comparisons**.
- Gates A–D PASS (provenance/identity, physical reference, DR2 integrity, geometry).
  Gate E FAIL: the training loader re-splits with `assign_splits(seed=2026)` and never
  reads `split.json`. Gate F FAIL: the mass target includes wind particles and the
  camera is an oracle from particle angular momentum, not the frozen transform; the
  evidence package contains no tensors. Gate G FAIL: `test_leakage_control`'s only
  end-to-end leak test skips unconditionally.
- Discrepancies recorded, not hidden: the selection policy text claimed "interior
  quantiles" and a tie-breaking seed, but the formula anchors at both tercile
  endpoints (6 galaxies at fraction 0.0/1.0) and uses no seed — behaviour kept, text
  and docstring corrected, behaviour pinned by a test. 22 members per archive remain
  unclassified (not intensity, not mass). Two forensic dispatches failed on defects in
  the audit's own tooling and are listed with their causes.
- Untouched: `main`, the revert PR, the R2 transform `[[-1,0],[0,1]]`,
  `geometry_verified=false`, projection losses disabled, no training, no architecture
  change. Local final state: 516 passed / 17 skipped / 0 failed (new audit module:
  29 contract tests).
- Next action: one bounded mission to make the loader speak the audited semantics
  (SFT>0 target filter, frozen-transform views, consume `split.json`, runnable leak
  test, versioned tensors with train-only normalisation), then re-run the scorecard.

## 2026-12-27 — Cohort-128 loader contract repair and canonical tensorization

Mission report: `docs/COHORT128_LOADER_RESULT.md`; evidence
`docs/evidence/cohort128_loader/`; source `c8b2777`; CI run `52101094718` (success).

- `src/galfold/cohort_contract.py` is the single data authority: committed split
  consumed and verified (seed 2027, `cb7cd759…ffdbe`), genuine-star-only target on a
  fixed 80 kpc / 64³ cube with exactly conservative CIC, published O1–O5 lines of sight
  with no oracle, train-only invertible normalization, exhaustive member classification.
  The legacy `dr2.py` oracle path is untouched but is not used by the canonical interface.
- `scripts/data/build_canonical_tensors.py` materialises 128 records (150 MB) and
  `scripts/data/validate_canonical_tensors.py` validates them on CPU and writes the
  E/F/G evidence; `scripts/audit/cohort128_readiness.py --loader` re-scores the gates.
- Verdict: **NOT READY** — E PASS, F **UNVERIFIED** 6/7 (3D camera geometry not
  independently verified; `geometry_verified=false`), G PASS, A–D carried PASS.
- Tests: 40 new contract tests; full suite 575 cases, 558 passed, 17 skipped, 0 failed;
  the leakage test no longer skips. CI still has 25 inputs; the `cohort_count` sentinel
  now separates `128`, `forensic`, `loader`, and the loader job resumes from its artifact.
- Do not start training: the next mission must be authorised separately and must move
  Gate F to PASS by evidence.

## 2026-12-27 — View-contract closure, spatial-domain validation and resolution convergence

Mission report: `docs/VIEW_DOMAIN_RESOLUTION_RESULT.md`; evidence
`docs/evidence/view_domain_resolution/`; source `3892b5e`; CI run `52126782618` (job
`view_domain_resolution`, 20/20 galaxies, evidence committed as `618f5c1`).

- **View contract closed on the simulation side.** `view_geometry.py` reconstructs the five
  bases from the published angles with no import of the camera producer: orthonormal to
  1.2e-16, det +1, right-handed, invertible, signed LOS = -observer, published cross-view
  relations reproduced. The delivered plane is the documented projection composed with one 2D
  reflection `[[-1,0],[0,1]]` (det -1) applied exactly once; it is never folded into a basis.
  The shipped contract moved to `cohort128-views/effective-operator-v2`: additive metadata
  (`camera_forward`, `basis_matrix`, determinant, operator) with the phase-1 labels kept but
  declared non-identifiable (288 labels -> 144 operations; the committed "38 up to sign" is a
  coarser producer-internal fold that cannot be reproduced here and is disclosed, not adopted).
- **Two states, still separate.** `simulation_view_contract_verified` is now **true** by the
  committed `camera_contract_decision.json`; `geometry_verified` stays **false** (absolute sky
  handedness, near/far sign, roll against north, WCS order).
- **Held-out view parity.** 12 galaxies x 5 views, no tuning: median `corr_xmirror` 0.930 vs
  `corr_direct` 0.789, mirror preferred in 59/60 pairs; 0.934 on the stored 100 px plane.
  Absolute magnitude is limited by physics (dust-free particle map vs dusty r-band image).
- **Domain.** All-128 retention median 0.32% / p95 7.9% / max 27.25%; 12 galaxies >5%, 6 >10%,
  2 >20%. Re-measured from 20 fresh cutouts and reproduced the committed audit to 1.8e-15.
  Cause is genuine physical extension: half-mass radii 1.0-18.5 kpc, lost mass at 200-1340 kpc.
  Cube vs 80x80 aperture: median 0.6-0.7% of aperture mass comes from outside the cube, 1.7-1.9%
  of cube mass projects outside the aperture. Keep the cube, mask the boundary, never renormalise,
  never exclude high-loss galaxies.
- **Resolution.** 20 pre-registered galaxies, 64/96/128 + 256 reference on 4. Mass conserved to
  6.1e-15; 2 kpc-smoothed difference 0.85% (64 vs 128) and 1.43% (64 vs 256); half-mass radius
  within one voxel in the worst case; axis ratios converged to <0.5%; central voxel 19% low at
  64^3 (CIC kernel width). **Keep 64^3**; no dataset regenerated.
- **Scorecard.** A PASS, B PASS, C **UNVERIFIED**, D PASS, E PASS, F PASS, G PASS, H PASS,
  I PASS -> **CONDITIONALLY READY — SCOPE DECISION REQUIRED** (D1: adopt in-domain target
  definition or authorize a domain study).
- **Tests.** 52 new always-on contract tests (geometry/domain/resolution), no skips; full suite
  610 passed / 17 skipped / 0 failed. CI unchanged at 25 inputs; the `cohort_count=vdr` sentinel
  selects the audit job.
- **Not done.** No training, no optimizer, no architecture/parameter change, no projection
  losses, no cohort/split/reserved-galaxy change, no dataset overwrite, no `main` push.
- **Next action.** Resolve D1 in writing, then prepare (not run) training per
  `training_preparation_proposal.md` acceptance criteria A1-A7.

## 2026-12-27 — Mission 4: target finalisation, training readiness, contract verification

- **Verdict:** `CONDITIONALLY READY — BLOCKERS REMAIN`. One blocker (B1): no canonical training
  loop exists. `docs/evidence/training_readiness/` holds the nine-document package plus five JSON
  artifacts, the coverage measurement and the pytest logs; `scorecard.json` is the machine-readable
  version and `08_adversarial_review_and_verdict.md` carries the 18 failure classes and the 10
  READY conditions (9 pass, condition 10 fails).
- **New code (only additions, no redesign):** `src/galfold/canonical_adapter.py` (contract ->
  `GCBPUModel`: camera basis from `camera_frame`, delivered plane flipped exactly once,
  `target_prob` + natural-log `target_log_mass`, availability planes, metadata; refuses
  `lambda_proj > 0` unless explicitly opted in) and `tests/test_canonical_adapter.py` (12 tests,
  torch extra, executed in CI's torch job). Reproducible audits:
  `scripts/audit/training_readiness.py` (split/provenance/mass/metadata) and
  `scripts/audit/resolution_recheck.py` (synthetic 64^3 re-validation).
- **Key numbers:** mass-weighted out-of-domain fraction 0.098703, max 0.272492 (229933), 12/6/2
  above 5/10/20%, conserved to 7.76e-15; per-view voxel coverage 86.05-90.77% (all five 70.46%,
  282 voxels never covered); 64^3 common-scale L1 vs 128^3 median 1.42%; GCBP-U 155 949
  parameters, 13 s/step on 4 CPU threads at batch 2, ~2.6 GB peak.
- **Model identity:** Version 1 is `GCBPUModel`; `MultiviewCVAE3D` (no camera input) is an
  ablation only, and `pilot_dr2.py`'s legacy dataset/log10 path is not Version 1. The legacy log10
  convention is incompatible with `volumes()` (natural log) - the adapter pins natural log.
- **Tests:** 614 passed / 18 skipped without torch, 853 passed / 4 skipped with torch 2.16.0;
  mission files 24 (`test_view_geometry`, was 21) + 12 (`test_canonical_adapter`). CI run
  52130311734 (baseline `e9d2100`): the four executing jobs passed, eight manual-dispatch jobs
  skipped; per-job test counts are not quoted because the job-log endpoint returns EOF.
- **Next action:** authorise a training-preparation mission that implements the loop specified in
  `07_training_specification_v1.md` and passes its CPU smoke run (2 galaxies, 20 steps, loss
  decreases, checkpoint round-trips). Nothing else is missing from the specification.
- **State hazards for the next agent:** only **one** stash exists (`stash@{0}`, the mission-4
  bootstrap snapshot); the older pre-mission-3 stash referenced by earlier notes is gone (no
  dangling stash commit exists in `git fsck`), so do not assume two. Local `torch 2.16.0+cu132`
  lives only in the throwaway venv `/tmp/vci` (not in the repo). `lambda_proj` still defaults to
  0.5 in `GCBPUConfig`; the adapter guard is what makes that safe.

## 2026-12-27 — Mission 5: canonical training pipeline (implemented, not run)

- **Verdict:** `IMPLEMENTED — AWAITING OWNER-AUTHORIZED SMOKE RUN`
  (`docs/evidence/canonical_training_pipeline/readiness.json`; 12/12 checks true, no
  blockers). Zero optimizer steps, no GPU, no regeneration, test partition untouched.
- **New files:** `src/galfold/canonical_training.py` (pipeline), `scripts/train/canonical_pilot.py`
  (CLI with `--check-only` / `--dry-run` / authorised run), `scripts/audit/pipeline_verification.py`
  (reproducible verification), `tests/test_canonical_training.py` (41 tests),
  `docs/evidence/canonical_training_pipeline/` (5 documents + `verification.json` + `readiness.json`).
  **Changed:** `src/galfold/gcbpu.py` (uncertainty surface only), `docs/PROJECT_STATE.md`,
  `docs/AGENT_HANDOFF.md`.
- **Uncertainty:** V1 supervises one value — total in-domain mass log-sigma. `GCBPUConfig`
  gains `uncertainty_outputs` (default `"summary"`, V1 uses `"total_mass"`) and
  `uncertainty_width`; `total_mass_log_sigma` is the only accessor; `gcbp_objective` uses it.
  Parameter count 155 619, not 155 949, because the ten unused head outputs are gone.
- **Guards:** `ALLOWED_PARTITIONS = ("train", "val")` raises before any file read;
  `TrainConfig.authorize_run` is required for `fit()`; `lambda_proj` is refused in three
  independent places; checkpoints are rejected on any contract mismatch and on a parameter
  checksum mismatch.
- **Verification numbers:** forward/backward gradient norm 1.82e4 with 48/48 parameters
  covered; loop counters 2 updates / 4 micro-batches / 0 optimizer steps; checkpoint
  656 666 bytes and reloads clean; CLI dry-run exit 0, unauthorised training exit 2.
- **Prepared, unexecuted command:**
  `python scripts/train/canonical_pilot.py --dataset /path/to/cohort128_tensors --out /tmp/canonical_smoke --preset smoke --authorize-optimizer-steps`.
- **Next action:** owner authorisation for that smoke run. Acceptance: 20 updates, finite
  loss, checkpoint written and reloaded with matching checksum, no test-partition access.
- **Caution for the next agent:** `torch.load` in `load_checkpoint` uses
  `weights_only=False` (RNG states), so only load checkpoints this pipeline wrote. One
  stash (`stash@{0}`) still exists and must not be dropped.

## Mission 6 — Full-DR2 expansion (2026-12-27)

**State.** Verdict `CONDITIONALLY READY — DATA OR SCIENTIFIC BLOCKERS REMAIN`. Evidence in
`docs/evidence/full_tng50_dr2/`; code in `src/galfold/full_dr2.py`,
`scripts/data/acquire_full_dr2.py`, `tests/test_full_dr2.py`; dispatch job
`full_dr2_loader` in `.github/workflows/ci.yml` (sentinel `cohort_count=dr2[:n]`).

**What is established.**
- Catalogue `baes24_tng50_skirt_atlas.txt` verified (90 024 B, sha256 `fcf0b596…edd3`,
  1 154 rows) and committed with provenance.
- Full inventory: 1 154 members, FoF host resolved for all (field `grnr`, 712 hosts), 10
  reserved camera-audit galaxies excluded from every partition.
- Full-DR2 split: 845 / 154 / 145, seed 2029, membership `bf9db1ad…253c8`, host leakage 0.
- 30 real galaxies acquired and tensorised; mass accounting and domain audit on those 30.
- Real-data verification 13/13 (forward + backward, checksum unchanged, 0 optimizer steps).

**What remains.**
1. Acquire the other 1 124 members: ≈ 546 GB transfer, ≈ 11 h runner time, ≈ 6–8 dispatches
   of `full_dr2_loader` (each restores the tensor + metadata artifacts). Re-dispatch with
   `gh workflow run ci.yml --ref arena/25e818cd-galfold -f cohort_count=dr2:6` repeatedly; the
   inventory/acquire stages skip completed galaxies. Do **not** raise the 120-minute
   `--minute-budget` beyond the 240-minute job timeout.
2. When products reach 1 144/1 144, re-run `report` and `verify`; `readiness.json` flips
   `products_complete` to true by itself. `mass_reconciliation.json` then covers the whole
   cohort and the domain audit stops being a 30-galaxy audit.
3. Only then consider the authorised training run (README §"exact next training
   configuration"). Test partition stays sealed.

**Traps for the next agent.**
- The verification compares the target integral to `in_domain_mass_msun`; voxel values are
  **mass per voxel**, so the total is a plain sum — multiplying by `voxel_kpc**3` produces a
  spurious 95 % deficit.
- `fit_normalization` needs `source_split_sha256`; a Full-DR2 artifact carrying the
  Cohort-128 hash is refused (correctly).
- The dispatch job must install the `torch` extra; editing a YAML install block by first
  match will hit the Cohort-128 loader instead (it did).
- `gh run view --log` and artifact downloads fail from this sandbox (no egress); read the
  committed `logs/` and JSON evidence instead.

## Mission 7 handover — the 128³ path (read `docs/evidence/full_dr2_128/README.md` first)

The 128³ contract, the model integration and the smoke harness are **done and green**; the
cohort is **not** acquired and there is **no GPU**. Verdict:
`BLOCKED — DATA, SCIENTIFIC OR COMPUTATIONAL REQUIREMENTS NOT MET`.

**What exists now**

- `cohort_contract.TARGET_128` (`full-dr2-target/fov80-n128/v1`, 0.625 kpc voxels) alongside the
  untouched 64³ contract; `target_by_version()` refuses anything unapproved.
- `scripts/data/acquire_full_dr2.py --target 128 [--galaxy-ids a,b]` builds genuine 128³ cubes
  from raw particles; `--galaxy-ids` exists so a *specific* member (e.g. the first Val galaxy in
  split order) can be acquired for a smoke run.
- `scripts/audit/full_dr2_resolution.py` — 64³ vs 128³ from the same particles.
- `scripts/audit/full_dr2_smoke.py` — memory/throughput measurement, then (with
  `--authorize-optimizer-steps`) the 20-update smoke run, checkpoint reload, cross-contract
  refusal, memory guard.
- CI job `full_dr2_128_loader`, dispatched as `cohort_count=dr2x[:n]`; `full_dr2_loader` now
  excludes `dr2x` explicitly.

**How to continue**

1. Acquire the remaining 1141 members. Same resumable job, higher `--limit` per dispatch, or a
   loop of dispatches. Expect **HTTP 504** flakes; they are retried and recorded per attempt.
2. For a GPU: the workflow uses `ubuntu-latest` (CPU only). Add a GPU runner label **with owner
   authorisation** and re-run `full_dr2_smoke.py --device cuda --authorize-optimizer-steps`.
3. Then Phase 6: 845 Train / 154 Val / 145 Test, early stopping on Val, sealed Test.

**Traps the next agent will hit if they do not read this**

- `np.isfinite(tensor)` raises for a tensor that requires grad — detach first. This silently
  emptied a whole dispatched measurement pass.
- The smoke run needs a **validation** galaxy or the epoch-end evaluation dies on
  `ContractError: galaxy … is in the split but has no tensors`. `TrainConfig.limit_val_galaxies`
  limits it; absence is recorded as `validation.exercised: false` with a reason, never skipped
  silently.
- With 2 galaxies, `batch_size 1`, `grad_accum 2` there is **one update per epoch**: derive
  `epochs` from `ceil(max_updates / steps_per_epoch)` or the run stops after one step.
- The GCBPU decoder is coordinate-sampled, so 64³ and 128³ checkpoints have **identical shapes**.
  Never rely on shapes for cross-contract safety; the provenance keys are the guard.
- Inline `python -c "..."` in `run:` blocks must stay single-line; newlines inside the quotes are
  an `IndentationError`. There is a test for this now.
- The runner has 16 GB and a 128³ micro-batch costs ≈ 8.1 GB RSS: keep `--memory-limit-mb` at
  16000 and micro-batch 1 × accumulation 2.
