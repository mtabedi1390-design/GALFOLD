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

## Update 29 December 2026 — GeoLift-HVAE-PR implemented and unit/integration-tested

**TASK ID:** GEOLIFT-HVAE-PR full architecture implementation
**STATUS:** partial (implementation + tests + CPU-synthetic training complete;
real-data training and GPU execution blocked)
**BRANCH:** `geolift/hvae-pr` (isolated; `main` untouched)

**Commits:** `db3e9ad` (contracts/encoder/lifting) → `f69313f`
(teacher/pairformer) → `bef136e` (latent/structure) → `5f3841a`
(operators/residual/recycling) → `f266119` (adaptive field + integrated
model) → `90656fe` (data/configs) → `7361908` (trainer/evaluation) →
`4470267` (tests part 1) → `ec43815` (four defect fixes: evaluator/trainer)
→ `3512d07` (adaptive_field fix) → `a748e8c` (tests part 2, E–H) →
`0a5e936` (tests part 3, I–J + trainer/eval; suite complete) → `95f6f01`
(training + evaluation CLIs, Kaggle `geolift_train` kernel mode) →
this push: `docs/GEOLIFT_HVAE_PR_STATUS.md` + this handoff update.

**TESTS AND RESULTS:** full repo suite 339 passed / 2 skipped (skips =
real-cohort gates; no cohort present this session). Evidence classes used
exactly per §21 of the brief; GPU-EXECUTED and REAL-DATA-TESTED are
deliberately NOT claimed.

**Execution evidence:** CPU-synthetic 12-epoch training through the real
CLI (loss 337.8→14.3 monotonic, NLL 1.02→0.12, conservation O(1e-7));
Student-only held-out evaluation (TV 0.549; mass head far from converged —
smoke-scale sanity, not performance).

**Defects fixed this session (each regression-tested):** batched
`radial_profile`; `extract_subvolume` box/mass bug; trainer/evaluator
target-grid vs npz-grid mismatch (the smoke/kaggle_gpu presets were
un-runnable on the real cohort); 0-dim tensor slicing in
`evaluate_dataset`.

**UNVERIFIED ITEMS / exact blockers:**
1. No Kaggle credential in this session → `geolift_train` GPU mode
   implemented but unexecuted.
2. The retained TNG npz cohort is not in this session's filesystem
   (`tng_data/processed/` is empty; sandbox recycled; prior local
   working tree lost) → no real-data training; no prior GeoLift training
   metrics exist anywhere to retrieve (the prior branch commits are
   source+tests only). The local GNL-XL campaign (different model
   family) completed separately: best val TV 0.2995, test TV 0.3089 —
   recorded for provenance, NOT claimed for GeoLift.
3. Camera gauge (roll/parity/depth-sign) still unverified per
   docs/CAMERA_FRAME_CONTRACT.md; RT/instrument operators UNSUPPORTED.

**RISKS / LIMITATIONS:** single-seed CPU evidence; uncertainty probe not
a validated calibration; smoke-scale mass head far from convergence.

**NEXT TASK:** (a) provision Kaggle credential + attach the private TNG
npz dataset, dispatch `run_mode=geolift_train`, record
GPU-EXECUTED/TRAINED evidence; or (b) restore the npz cohort and run
`--variant cpu_small` real-data training on CPU.

**Full report:** `docs/GEOLIFT_HVAE_PR_STATUS.md`.

---

## GeoLift-HVAE-PR v2 — 2026-12-29 (branch `geolift/hvae-pr-v2`, base `geolift/hvae-pr`@03943d2)

**Mission:** full-architecture implementation, integration, testing and training
of GeoLift-HVAE-PR (brief: `docs/GEOLIFT_HVAE_PR_IMPLEMENTATION.md`).

**Audit outcome (source-level, not report-level):** the v1 branch had every
component nominally present but the integrated graph was broken in twelve places
(listed with fixes in `docs/GEOLIFT_HVAE_PR_STATUS.md` §1) — most importantly a
spatially scrambled decoder layout, an unused recycling feedback path, unlearned
"adaptive" refinement (uniform splits), unused multi-scale features, a wrong
view→pixel mapping in the lifting, and a canonical schema without the
genuine-star (SFT>0) guarantee.

**Delivered:** complete v2 implementation (17 modules, 36 architecture tests +
220 repository tests green locally), `docs/GEOLIFT_HVAE_PR_IMPLEMENTATION.md`
(tensor / coordinate / unit / mode contracts), v2 evidence report, Kaggle
`geolift_train` mode (now dispatchable: payload allow-list, push-request
parameters, data-tier discovery, remote tests, artefact/release publication),
torch CI job, SFT>0 data contract end to end (`adapters/tng_raw.py`).

**Evidence classes (honestly labelled):** IMPLEMENTED, UNIT-TESTED,
INTEGRATION-TESTED (local); TRAINED on CPU with the *synthetic-native* tier
(see report §3 — not TNG, not real data). NOT claimed: REAL-DATA-TESTED,
GPU-EXECUTED, INDEPENDENTLY-VALIDATED.

**Exact blockers:** (1) GitHub connector write confirmation timed out twice in
this session → branch exists as `download/geolift-hvae-pr-v2.bundle` / `.patch`;
pushing the branch (which contains `infra/kaggle/requests/*.json`) triggers the
Kaggle GPU run through the audited workflow. (2) No TNG credential anywhere
reachable (API 403; no public mirror exists) → real-data tier untested.

**Next task:** push `geolift/hvae-pr-v2` (or apply the bundle), confirm the Kaggle
workflow run (GEOLIFT notices / release assets), then record GPU-EXECUTED and
TRAINED(GPU) evidence in the report; with a `TNG_API_KEY`, run the `cutout` tier.

## 2026-12-29 — GeoLift v2.1: authenticated TNG acquisition + real-data training path

**Credentials/infrastructure (owner-confirmed):** `TNG_API_KEY` is a GitHub
Actions secret (validity confirmed by the owner against the official API);
`KAGGLE_API_TOKEN` and `KAGGLE_KERNEL_ID` are the existing Actions
secret/variable. Values are never printed, logged, committed or copied into
Kaggle. GitHub Actions secrets are not available inside Kaggle notebooks.

**What was added (branch `geolift/hvae-pr-v2`):**
- `scripts/data/acquire_tng_cohort.py` — mass-stratified TNG50-1 snapshot-99
  cohort from the authenticated cutout endpoint; HTTP failures classified by
  cause (401/403/404/429/5xx/transport); raw cutout → canonical schema 1.1.0
  via `convert_raw_cutout` (SFT>0 enforced, gzip); manifest + dataset_info.
- `.github/workflows/tng-acquire.yml` — push on `infra/tng/requests/**`:
  acquires with `secrets.TNG_API_KEY`, publishes the canonical catalogs as a
  **private Kaggle dataset** (`<owner>/galfold-tng50-cutouts` or
  `vars.KAGGLE_TNG_DATASET_ID`), then dispatches `kaggle-runner.yml` with
  `infra/kaggle/geolift_train_cutout.json` (`attach_tng_dataset`).
- `kaggle-runner.yml` — `config` dispatch input, dataset attachment
  (`--dataset-source`, existence-checked before push).
- `remote_runner.py` — presence-only probe of the Kaggle Notebook Secret
  `TNG_API_KEY` in `runtime_report.json`; `half_extent_kpc`/`batch_size`/
  `lr`/`width` pass-through.
- Real-data domain handling: stars outside |x| < E are excluded from target,
  views and Teacher states (never clipped to the edge); `mass_fraction_in_box`
  recorded per galaxy. `geolift_train.py --half-extent`.
- Tests: `tests/geolift/test_tng_acquisition.py` (cohort determinism, failure
  classification, closed fail without key, fake-endpoint end-to-end, no
  credential in outputs, in-box exclusion, payload dataset source).
- The synthetic push request `infra/kaggle/requests/2026-12-29-geolift-v2-train.json`
  was removed so that the first kernel run is the real-data one; the synthetic
  GPU config (`infra/kaggle/geolift_train.json`) remains dispatchable manually.

**Kaggle Notebook Secrets:** whether `TNG_API_KEY` is attached there is not
observable from outside; the kernel reports it (present/absent) in
`runtime_report.json`. The dataset route does not require it.

**Evidence state:** acquisition + real-data training are IMPLEMENTED /
UNIT-TESTED only until the workflows have actually run; no REAL-DATA-TESTED
or GPU-EXECUTED claim is made here. After a run, record the acquisition
manifest (counts, failure classes, wind-phase exclusions) and the training
summary/eval in `docs/GEOLIFT_HVAE_PR_STATUS.md`.

**v2.2 additions (same branch):** acquisition is fail-closed end to end (authentication
pre-check → subhalo validation → raw-cutout validation → SFT>0 conversion → API mass
consistency → enclosed-mass fractions → completeness verification incl. a credential byte
search → content declaration "intrinsic stellar particle catalogs only"); acquisition
evidence is published as a prerelease `tng-cohort-<run>` and the private Kaggle dataset is
verified (owner, id, file count/sizes). The kernel validates the runtime before training
(GPU/CUDA/memory, data mount, HDF5 readability, loader throughput, AMP, budget) and refuses to
run if the expected real-data tier is not attached (`expect_data_tier`). Training writes
recovery checkpoints every 300 s (complete state + dataset-manifest hash), skips non-finite
steps, never overwrites the best checkpoint with an unvalidated one, and resumes from the
latest release checkpoint through the private dataset `galfold-geolift-resume`. Tests:
`tests/geolift/test_tng_acquisition.py` (14), `tests/geolift/test_recovery_and_runtime.py` (6).
