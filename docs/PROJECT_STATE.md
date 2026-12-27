# GALFOLD — Project State Snapshot

> Continuity snapshot, not live telemetry. Verify exact Git state, test runs, manifests, and TNG Lab environment before relying on it.

Last repository inventory: 12 December 2026.

## Project objective

Test whether useful, physically meaningful three-dimensional stellar structure can be inferred from incomplete two-dimensional projected information. IllustrisTNG provides controlled 3D simulation ground truth. Keep geometric reconstruction, observational forward modeling, inverse inference, and physical interpretation separate.

## Historical canonical target

| Field | Previously audited value |
|---|---|
| Simulation | TNG50-1 |
| Snapshot | 99 |
| Subhalo | 503987 |
| Genuine stellar particles | 1,073,719 PartType4 |
| Physical stellar mass | approximately 6.131254 × 10^10 Msun |
| Physical half-mass radius | approximately 3.225901924 kpc |
| Hubble parameter | 0.6774 |
| Box size | 35,000 ckpc/h |

Previously audited center in simulation coordinates: approximately [34467.65625, 21022.86914, 3303.83765] ckpc/h.

The catalog stellar mass was previously recorded as 4.153311729 × 10^10 Msun/h and the particle sum as 4.153311554 × 10^10 Msun/h, with relative difference approximately 4.22 × 10^-8. These remain historical audit values until source fields and units are rechecked.

## Original software foundation

- Canonical stellar-particle schema and HDF5 provenance checks.
- Deterministic identity-level dataset split and leakage guard.
- Seeded SO(3) viewing-direction sampling.
- Intrinsic stellar-mass projection with explicit crop and mass accounting.
- Synthetic Plummer projection regression.
- Phase 0.3 estimator comparison and canonical-result audit.
- Agent role and workflow documentation.

## Phase 0.3.4 update — 17 December 2026

The canonical A/B/C ellipsoidal estimator comparison was reproduced against the audited TNG50-1 reference case. It passed its pre-registered comparison gate. See `docs/PHASE_0_3_4_CANONICAL_RESULTS.md` for the exact algorithm, tolerances, and results.

## Phase 1 update — 18 December 2026

- DR2 source angles were read from the cited literature; one global LOS transform per view is the correct intended design.
- The full image-plane frame is not externally specified: roll and parity are calibrated and the near/far sign is not identifiable from a scalar mass map.
- O5 is antipodal to O4 and must not be treated as an independent view.
- Only one galaxy is locally available; no cross-galaxy empirical validation is possible.
- O2's outer residual remains unexplained and quarantined.
- FO/EO require velocities that are absent from the acquired cutout.

## M1.4-R2 and M1.5 update — 18 December 2026

The canonical CORE grid is 64³, half-extent 5 R_half = 16.130 kpc, voxel 0.5041 kpc, and mass retention 0.963425. The earlier 83.24 % retention claim was caused by a factor-of-two box-size error and an unweighted median radius; it is not canonical. EXTENDED retains 0.999315.

A first NumPy cVAE baseline ran on four DR2 views of subhalo 503987 using four image bands. Its prior is image-only; its posterior also sees a coarse summary of the 3D target during training. The initial test found an incorrect KL prior log-variance derivative. The derivative has now been corrected on the import branch, including the clipping chain-rule mask, and the cVAE tests pass 10/10.

The training metrics generated before this fix are invalid as scientific performance evidence. Spatial TV was approximately 0.52, the spatial reconstruction was weak, and no model-quality claim is supported. One galaxy and four correlated views do not support population generalisation or calibrated uncertainty. The original DR2 input files remain outside Git and must be supplied separately with checksum verification.

## Immediate engineering sequence

1. Extend the gradient finite-difference checks to more parameter coordinates and lower/upper clipping boundaries.
2. Port the same cVAE architecture, objective, and data contract to plain PyTorch; run float64 `torch.autograd.gradcheck`.
3. Add PyTorch Lightning after the plain PyTorch model and loss pass tests.
4. Re-run the single-galaxy baseline using the exact input checksums; report spatial and mass metrics separately.
5. Resolve the data/storage budget and acquire independent galaxies before any population-level claim.

## Explicit non-claims

This snapshot does not establish a validated 2D-to-3D reconstruction model, uncertainty calibration, generalisation to unseen galaxies, full DR2-cohort acquisition, telescope-realistic JWST/Hubble rendering, or validation against real telescope observations.


## Branch integration update — 21 December 2026

The M1.5 line (`codex/m1.5-cvae-gradient-audit`, PR #10) and selected
research-branch governance assets are now integrated. Relative to the
18 December snapshot:

- **Gradient checks extended (sequence item 1 complete).**
  `tests/test_cvae3d_gradients.py` verifies all 20 parameter arrays at four
  coordinates each under five objective-term configurations with non-zero
  reparameterisation noise, plus loss-decomposition, projection-scaling,
  and clip-boundary tests. See `docs/GRADIENT_AUDIT_2026-12-21.md`.
- **Projection-term repair.** The disabled projection-consistency branch had
  a gradient/loss scaling inconsistency; it is repaired and regression-tested.
- **Synthetic training closure.** `tests/test_cvae3d_training.py` runs the
  M1.5 Adam loop on a controlled synthetic problem: every objective term
  decreases and KL stays bounded (0.62 after 300 steps, versus 7629 at
  step 250 in the historical pre-correction run). Software evidence only.
- **Phase 0.3 production-path repairs.** Two defects confirmed present in
  `main` and fixed with regression tests: the summary CSV writer crashed on
  text columns, and the 50 x R_half aperture was mis-keyed as 49 by
  `int(49.99999999999999)` in the reproduction gate. The gate reference is
  now the six-decimal notebook table at `GATE_TOL = 1e-6` per
  `docs/audits/PHASE_0_M1_RECOVERY_AUDIT.md` §3.1.
- **Lost-document references repaired.** Four documents referenced by the
  import but absent from it (`GRADIENT_AUDIT_2026-12-18`,
  `M1_5_FIRST_PROBABILISTIC_BASELINE`, `PHASE_0_3_4_CANONICAL_RESULTS`,
  `PHASE_1_2_READINESS`) now either point to surviving evidence or carry
  clearly labelled reconstructions.
- **Governance assets added** from `research/synthetic-mass-space-prototype`:
  `ROADMAP.md`, `docs/DECISIONS.md`, `docs/science/METRICS.md`,
  `docs/science/VERIFICATION.md`, `docs/WORK_LOG.md`, the underscore Codex
  runtime agent IDs (D-009), and the optional SenseNova provider adapter.

Sequence items 2-3 (PyTorch port and Lightning) remain **not done**; this
environment has no CPU-only PyTorch channel and the port must be a separate
bounded task. Item 4 (re-run with exact checksums) and item 5 (cohort
acquisition) remain blocked on data access and storage.

See `docs/BRANCH_INTEGRATION_AUDIT.md` for the full audit.

## M1.6 — PyTorch probabilistic reconstruction (2026-12-21)

- **Environment correction.** The earlier "no CPU-only PyTorch channel"
  note above is SUPERSEDED: plain `pip install torch` from PyPI works in
  this environment (torch 2.16.0, CPU; `torch.cuda.is_available()` is
  False). Hardware: 2 CPU cores, 3 GB RAM, no GPU.
- **Data readiness (unchanged blocker).** No TNG50 snapshot data, no
  DR2/SKIRT atlas files, and no data credentials exist in this
  environment; the canonical-input acquisition scripts remain
  unrecoverable. All M1.6 evidence is therefore synthetic + software
  verification; the exact blocker and required inputs are recorded in
  `docs/M1_6_VERIFICATION_AND_EXPERIMENTS.md`.
- **Audit.** An independent 10-question audit of the cVAE with four
  reproducible probes is in `docs/M1_6_MODEL_AUDIT.md`
  (`scripts/analysis/m1_6_audit_probes.py`). Key findings: the posterior
  is image-driven (summary nearly inert on the closure problem); the
  prior matches the posterior on deterministic toys but sample diversity
  is tiny (0.032 TV) so ambiguity is unrepresented; per-image max
  normalisation destroys absolute mass scale; 8³ nearest outputs are
  block-limited to ~4.03 kpc; the projection MSE as originally scaled is
  numerically irrelevant next to the NLL.
- **Implementation.** Decisions D-013…D-017. A float64 PyTorch reference
  port proven equivalent to the NumPy model (forward, losses, gradients,
  `gradcheck` inputs+parameters, closed-form KL, FD regressions for the
  historical defects) in `tests/test_cvae3d_torch_reference.py`. The
  trainable model is a redesigned conditional multi-view cVAE
  (`galfold.models.multiview_cvae3d`) with disjoint prior/posterior
  interfaces, masked view fusion, fixed-scale inputs, a fine conv
  decoder, and SiLU activations; plus `galfold.forward` (differentiable,
  quantity-separated operators), `galfold.synthetic` (torch-free dataset
  framework with an independent numpy observation stage), and a plain
  deterministic training pipeline with metadata-rich checkpoints
  (`galfold.training`) and mode-labelled evaluation
  (`galfold.evaluation`).
- **Tests.** `torch` is an optional extra (`galfold[torch]`); torch tests
  skip via `importorskip` when absent. Local full suite (with torch):
  see `docs/M1_6_VERIFICATION_AND_EXPERIMENTS.md` for the exact recorded
  run.
- **Still not done:** real-data evaluation, radiative-transfer intensity
  inputs, calibration experiments, population-level claims, 64³-scale
  GPU training, and any Lightning adoption (explicitly unneeded).

## 2026-12-21 — secure TNG acquisition path: gates 1–2 resolved, 3–6 blocked

Branch `arena/25e818cd-galfold` at `3f45d7d`. No training was started.

**Gate 1 — PyTorch CI job: PASS (evidence, not claim).** `.github/workflows/ci.yml`
gained a `torch` job (Python 3.11, installs `.[test,tng,model-mesh,torch]`) that
runs `pytest tests/test_gcbpu.py --junitxml` and then `scripts/ci/check_gcbpu_run.py`,
which fails the build if fewer than 50 tests executed, if any were skipped, or if
any failed. The 3.10/3.11/3.12 matrix is unchanged. Run 51046833746:
`Python 3.11 — PyTorch GCBP-U tests (torch extra)` → **success**, alongside all
three matrix jobs. The checker was also exercised locally: 52 tests → exit 0;
a synthetic all-skipped report → exit 1.

**Gate 2 — credential gate: implemented, and it fails closed.** `TNG_API_KEY` is
read from the environment only (`src/galfold/cohort.py` contract, official
`api-key` header). `scripts/data/acquire_pair.py` refuses with exit 2 *before any
network call* when it is absent, and never prints, stores, or URL-encodes the
value (only a presence line). The workflow masks it with `::add-mask::` on entry.

**Blocking finding.** Dispatching the manual acquisition on this branch,
step 5 *Verify TNG_API_KEY presence without revealing it* → **failure**, and
step 6 *Acquire …* → **skipped** (job 157608790545, run 51046833746). That is the
gate working: **the GitHub Actions secret `TNG_API_KEY` does not exist on this
repository**, so nothing was downloaded and no request was sent. Per the standing
instruction there is no fallback to a repository variable, so acquisition stops
here and the requirement is reported instead. `gh secret list` is 403 from this
sandbox, which is why the gate itself had to produce this evidence.

**Gate 4 — dataset mounting: PASS (mechanism).** `scripts/kaggle/build_payload.py`
needed no new code: it already accepts repeatable `--extra-dataset-source`, which
`kaggle-runner.yml` uses for the checkpoint dataset. A real local payload build
with `--extra-dataset-source tahaabedi/galfold-tng-pair-503987` emits
`dataset_sources: ['tahaabedi/galfold-tng-pair-503987']`, `is_private: true`, and
contains no `TNG_API_KEY` reference anywhere.

**Not done, and why.** No file was downloaded, no private dataset was created, and
no Kaggle mount/audit ran: all of them require the acquisition that gate 2 blocks.
Nothing here should be read as evidence about TNG data quality — none was seen.

## 2026-12-21 — real-data pipeline executed end to end (supervisor's branch `arena/25e818cd-galfold`)

**Headline: the pipeline runs, and its first honest result is negative-then-corrected.**
The initial pilot was meaningless and that was caught, not published.

### Gate 1 — PyTorch GCBP-U CI: PASS
`ci.yml` now has a dedicated `torch` job (Python 3.11, `.[test,tng,model-mesh,torch]`)
plus `scripts/ci/check_gcbpu_run.py`, which fails the build when fewer than 50
GCBP-U tests executed, any were skipped, or any failed. Every run since
`51046833746` shows that job green alongside the untouched 3.10/3.11/3.12 matrix.
The checker was tested in both directions locally (52 tests → exit 0;
all-skipped report → exit 1).

### Gate 2 — acquisition on the runner: PASS
`TNG_API_KEY` exists and is used only as the `api-key` header. Real evidence:
run **51052101846** — probe HTTP 200, both products downloaded, verified and
**published as a private Kaggle dataset**; run **51057474354** and
**51060557879** — cohort acquisition and pilot training, all steps green.

### Products, measured rather than assumed
Each DR2 atlas holds **294 FITS members**, `TNG<id>_<VIEW>_<BAND>[_nodust].fits`,
800×800, `BUNIT = MJy/sr`. Views include `FO`/`EO`; bands span GALEX, SDSS,
UKIDSS, WISE, PACS, SPIRE, SCUBA2 plus `dustmass`/`gasmass` maps. They are SKIRT
*broadband intensity*. Nothing in this pipeline converts them to mass: images
enter the network log-scaled and self-normalised, and mass enters only from
PartType4, whose mass sum reproduces the API `mass_stars` to
**ratio 0.999996–1.000102**.

### Gate 3 — first pair and first cohort: PASS
Cohort run **51060557879**: 6 galaxies `[229933, 446665, 575190, 596986, 640331,
665976]`, **4.43 GB**, zero failures, identity matched on all six, particle
counts 106 018–14 193 408, catalogue 1154 galaxies with
`sha256 fcf0b5967ed95827455bacd677e4031a0ee657665817f157832b476ce467edd3`.

### Gate 6 — first real-data pilot, and the correction that made it valid
Run **51057474354** trained on the five most massive catalogue galaxies and
reported 0.029–0.045 dex mass error. That number is worthless: those five span
**0.0056 dex** of total stellar mass, so a constant predictor scores
0.0017–0.0038 dex — ten times better than the model. Selection was replaced by
stratified sampling with a 0.5 dex refusal floor, and the pilot now reports a
constant baseline and a shuffled-image control for every split.

Corrected run **51060557879** (stratified, 6 galaxies spanning **2.112 dex**,
400 steps, 96 s, seed 2026):

| split | n | model (dex) | constant baseline (dex) | shape TV | proj r | shuffled control |
|---|---|---|---|---|---|---|
| train | 4 | 0.054 | 0.636 | 0.396 | 0.627 | −0.036 |
| validation | 1 | 0.319 | 0.333 | 0.548 | 0.568 | −0.071 |
| test | 1 | 0.155 | 0.221 | 0.538 | 0.790 | −0.026 |

`science_gate.mass_recovery_demonstrated = true` and
`projection_correlation_above_shuffled_control = true`, with the caveat that
validation and test hold **one galaxy each**: this is a pipeline validation, not
a generalisation result, and validation barely clears its baseline (0.319 vs
0.333). No population claim is made anywhere.

Camera geometry had to be reconstructed: DR2 FITS headers carry no WCS and no
camera matrix, so `FO` looks along the total stellar angular-momentum direction
from PartType4 masses/coordinates/**velocities**, and `EO` along the in-plane
principal axis. Projection consistency is therefore a correlation under a stated
assumption, never a calibrated residual, and the projection *loss* is disabled
(`observed_mass_images=None`) so intensity is never trained as if it were mass.

### Gate 5 — private dataset and mount audit: PARTIAL, with the reason recorded
The private dataset published. A fresh mount (**51062794413**) downloaded 296
files and the cutout matched its recorded SHA-256 **and** byte count exactly;
the atlas, however, arrived **expanded** — Kaggle unpacks `tar.gz` on ingest, so
its archive digest can never match. Acquisition now records a SHA-256 per atlas
member and the audit verifies those; when neither the archive nor member digests
are available the audit **fails closed** rather than reporting a pass. A republish with the updated manifest followed (run
**51063131599**: pair re-acquired, per-member digests recorded, dataset
versioned). The two audit attempts against that version, **51064317187** and
**51065036940**, both failed at the *mount* step itself — the download, not the
verification — which is what a dataset looks like while Kaggle is still
reprocessing a new version; the same download had succeeded an hour earlier.
Download retries with backoff were added to the audit. **So: the mount is proven
against the earlier version (296 files, cutout byte-exact), and a fully verified
mount of the digest-carrying version is the one gate still open.**

## Cohort-128 acquired and validated (2026-12-21, `arena/25e818cd-galfold`)

Acquisition and validation are **complete**: 128 of 128 selected galaxies are
distinct, validated, and traceable to both a PartType4 particle reference and a
checksummed DR2 archive. Evidence: `docs/evidence/cohort128/` (`README.md` is the
scientific handoff; `cohort_summary.json` is the machine-readable summary;
`manifest.jsonl` keeps every attempt including failures).

What the numbers are: 128/128 in every band×view cell for both dust treatments;
294 archive members each with 128 distinct archive checksums and zero malformed
members; genuine stars (110 263 350 particles) and wind (2 185 particles in 40
galaxies) reported separately; catalogue reconciliation median 0.58 ppm / max
4.79 ppm; 99.75 % of stellar mass inside the 80 kpc field with worst conservation
residual 8.4e-5.

What the numbers are **not**: the 0.999993 correlation with the published DR2
stellar-mass map is within-ecosystem consistency between two products of the same
particles. It corroborates orientation (the frozen x-mirror beats the direct
orientation in 128/128 galaxies) and mass normalisation (12–16 ppm), and it is not
observational validation. `geometry_verified` remains `false`, projection losses
remain disabled, and no training was performed.

Cost and constraint: 73.8 GB of network volume, 1.46 h of galaxy-level work, raw
bytes deleted per galaxy so peak disk is one archive (median 573 MB). The 122 GB
worst-case footprint measured earlier is a network figure, not a storage
requirement — that is what made a runner-sized execution possible.

Leakage: `split.json`, seed 2027, tercile-stratified 89/21/18, membership
sha256 `cb7cd759…ffdbe`, audit galaxies in no partition, `training_performed=false`.

Next action: decide whether to train on this frozen cohort. The split, seeds,
provenance and checksums are now in place; the decision is scientific, not
engineering, and this mission intentionally stopped short of it.

## 2026-12-27 — Cohort-128 forensic audit: NOT READY for training

An independent audit of `ea65187` (evidence in `docs/evidence/cohort128_forensic/`)
confirms the cohort's integrity and refuses the training step:

- **Data verified.** All reported counts, checksums, populations and correlations
  reproduce from the committed evidence, and a bounded re-acquisition of twelve
  galaxies (run `52086072852`, 4 per partition) re-derived the raw physics: 12/12
  archive checksums matched, 12/12 complete 50-cell DR2 coverage, genuine/wind
  populations reproduced exactly, API catalogue reconciliation median 0.582 ppm,
  periodic wrapping confirmed, and the frozen x-mirror dominated in 60/60
  independent view comparisons. Gates A–D pass.
- **Pipeline does not.** Gate E fails because the training loader re-splits with
  `assign_splits(seed=2026)` instead of consuming the audited `split.json`
  (seed 2027, `cb7cd759…`). Gate F fails because `build_example` builds the mass
  target from all PartType4 particles — wind included — and derives the camera from
  the particles' angular momentum rather than the frozen transform; the evidence
  package also carries no tensors. Gate G fails because the repository's only
  end-to-end target-leakage test skips unconditionally.
- **Consequence.** The cohort is fit to train *once a loader with these semantics
  exists and is tested*. Until then, no leakage guarantee proven here transfers to a
  training run, so the honest verdict is `NOT READY` rather than "ready modulo".
- **Recorded discrepancies.** The selection policy text overstated what the algorithm
  does (endpoints are included; no seed). 22 members per archive remain unclassified.
  The contract's `schema` string still says `v4` while `version` says `v6`.
- **Untouched.** `main`, the revert PR, the R2 transform, `geometry_verified=false`,
  projection losses disabled, no training, no architectural change.
- **Next action.** One bounded loader mission (SFT>0 target, frozen-transform views,
  consume `split.json`, runnable leak test, versioned tensors with train-only
  normalisation), then re-run `scripts/audit/cohort128_readiness.py`.

## 2026-12-27 — Cohort-128 loader repaired and canonical tensors delivered; still NOT READY

Evidence `docs/evidence/cohort128_loader/`, report `docs/COHORT128_LOADER_RESULT.md`,
source commit `c8b2777`, CI run `52101094718` (success).

- **Repaired.** `src/galfold/cohort_contract.py` is now the single data authority: it
  consumes the committed `split.json` (seed 2027, `cb7cd759…ffdbe`) and fails closed; the
  target is genuine-star mass only (`SFT > 0`) on one fixed 80 kpc, 64³ cube with
  exactly conservative CIC deposition; the five views use published O1–O5 lines of sight
  plus the documented Phase-1 in-plane calibration with no particle-derived orientation;
  normalization is train-only, per band, `asinh` + robust centring and invertible; every
  archive member is classified.
- **Delivered.** 128 tensor records (150 MB, median 1.15 MB) with 640 image tensors
  `(5,100,100)` attenuated `MJy/sr` and 128 mass cubes `(64,64,64)` `Msun`, plus
  per-galaxy provenance (member name + sha256 + BUNIT), a train-only `normalization.json`,
  a dataset manifest and per-galaxy checksums. Binaries are a CI artifact, not Git.
- **Numbers.** 110,263,350 genuine stars, 2,185 wind particles excluded (1.96 × 10⁸
  `Msun`), 6.419 × 10¹² `Msun` genuine mass, catalogue reconciliation median 0.58 ppm,
  deposition residual ≤ 7.8 × 10⁻¹⁵, out-of-domain mass median 0.32 % / max 27.25 %.
- **Fixed during the mission.** The first build lost up to 1.3 × 10⁻³ of in-domain mass
  at the cube faces; the boundary rule is now exact and the contracts moved to `/v2`.
- **Scorecard.** E PASS 5/5, F **UNVERIFIED** 6/7, G PASS 4/4, A–D carried PASS →
  **NOT READY**. The only failing check is independent verification of the 3D camera
  geometry; `geometry_verified` stays `false`.
- **Keys.** 22 previously unclassified members per archive were part of a 237-member
  `unknown` bucket; all 37,632 members of all 128 archives are now explicitly classified
  (125 other-instrument images, 70 FO/EO images, 42 physical maps). The leakage test
  runs in ordinary CI. 575 tests, 558 passed, 17 skipped, 0 failed.
- **Not done.** No training, no architecture change, no GCBP-U/R1/R2 change, no
  projection losses, no cohort/split/X-mirror change, no `main` push.
- **Next action.** A separate, explicitly authorised training-preparation mission; Gate F
  must reach PASS by evidence (independent geometry verification or a written decision to
  train under the documented view contract) before any training run.

## 2026-12-27 — Mission 3: view-contract closure, domain and resolution

- **Verdict.** **CONDITIONALLY READY — SCOPE DECISION REQUIRED**
  (`docs/VIEW_DOMAIN_RESOLUTION_RESULT.md`). Dimensions: math geometry PASS, simulation view
  contract PASS, independent physical camera verification **UNVERIFIED**, domain compatibility
  PASS, 80 kpc adequacy PASS, 64^3 adequacy PASS, target semantics PASS, cohort/split
  preservation PASS, reproducibility/tests PASS.
- **View contract.** Bases reconstructed independently from the published O1-O5 angles
  (orthonormal 1.2e-16, det +1, right-handed, invertible); delivered plane = documented
  projection composed with one 2D reflection applied once. Contract v2 is additive metadata.
  `simulation_view_contract_verified=true`, `geometry_verified=false`, reported separately.
- **Held-out parity.** 12 galaxies x 5 views, no tuning: mirror preferred in 59/60 pairs
  (median 0.930 vs 0.789 unmorrored).
- **Domain.** All-128 retention median 0.32%, p95 7.9%, max 27.25%; 2 galaxies above 20%.
  Independent re-measurement matches the committed audit to 1.8e-15. Loss is distant halo and
  satellites (200-1340 kpc) around compact half-mass radii (<=18.5 kpc): genuine extension, not
  a bug. Cube and 80x80 aperture correspond within a few per cent in mass.
- **Resolution.** 64^3 retained: mass exact, 2 kpc-smoothed agreement 0.85% vs 128^3 and 1.43%
  vs 256^3, radii and axis ratios converged; central voxel 19% low (documented). No production
  dataset regenerated.
- **Open decision D1.** Adopt "in-domain stellar mass inside 80 kpc" as the official target, or
  authorize a domain study. Recommendation: adopt.
- **Blocker for any training run.** Written resolution of D1 plus acceptance criteria A1-A7 of
  `docs/evidence/view_domain_resolution/training_preparation_proposal.md`.

## 2026-12-27 — Mission 4: target finalisation, training readiness, contract verification

- **Verdict.** **CONDITIONALLY READY — BLOCKERS REMAIN**, one blocker: no canonical training
  loop exists (`docs/evidence/training_readiness/08_adversarial_review_and_verdict.md`).
  Scorecard data: `docs/evidence/training_readiness/scorecard.json` (9 of 10 READY conditions
  pass; condition 10 fails on the missing loop).
- **Target (Version 1).** In-domain intrinsic stellar mass per 1.25 kpc voxel, 64^3, 80 kpc cube,
  genuine `PartType4` only, wind excluded by formation time, `SubhaloPos` centring, Msun/voxel,
  out-of-cube mass excluded and accounted, never renormalised, never called total stellar mass.
  Decision record (6 points) in `docs/evidence/training_readiness/01_target_definition_v1.md`;
  condition D1 of mission 3 is now closed by definition.
- **Reconciliation (all recomputed).** mass-weighted loss 9.8703%, max 27.2492% (galaxy 229933),
  12 / 6 / 2 galaxies above 5 / 10 / 20%; genuine mass and particle counts equal the build
  records (0.0 relative difference); out-of-domain fraction reconstructed to 1.06e-8; deposition
  residual 7.76e-15. Full per-galaxy table: `mass_reconciliation.json`.
- **Input contract (A-H).** Intensity never mass; dust/gas/DM excluded; camera once; parity once;
  preprocessing train-only (2225 = 89x5x5 images); five bases mutually consistent; **per-view
  voxel coverage 86.05-90.77%**, all-five coverage 70.46%, 282 voxels never covered; a tilted
  80 kpc cube projects up to 69.3 kpc, so the image and cube are not mutually covering. Cause
  attribution: projection and dust dominate, band third, truncation negligible in the median
  galaxy. `simulation_view_contract_verified=true`, `geometry_verified=false` unchanged.
- **Grid.** Independent 64^3 re-check on synthetic galaxies: max conservation residual 3.45e-15,
  common-scale L1 vs 128^3 median 1.42% (max 2.44%), sub-voxel arrangements indistinguishable
  (max difference 0.0). Two caveats recorded: the comparison smoother is sum-preserving but
  sign-unstable (-2.7e-5 ringing), and the half-mass-radius estimator is quantised to 1.667 kpc
  bins.
- **Model.** Version 1 = `GCBPUModel` at `out_vox=64, image_size=100, image_channels=10`,
  155 949 parameters, `lambda_proj=0`. New `src/galfold/canonical_adapter.py` bridges
  `CanonicalDataset` to it (contract basis, plane operator once, natural-log mass) with 12 tests
  including a backward pass. Seven findings recorded; the training entry point and the library
  loop still train different models (blocker B1).
- **Cohort.** Split recomputed: seed 2027, 89/21/18, sha `cb7cd759...ffdbe`; 11/11 split checks
  and 17/17 provenance checks pass; no image shared across partitions; metadata gaps declared
  (preprocessing version is global, not per sample; voxel count implied by shape).
- **Tests.** `tests/test_view_geometry.py` module-mutation defect fixed (24 tests, +3 regression).
  Suite: 614 passed / 18 skipped without torch; 853 passed / 4 skipped with torch 2.16.0. Mission
  code: `tests/test_canonical_adapter.py` 12, `test_view_geometry` 24.
- **Boundaries respected.** No training, no optimizer step, no GPU, no dataset regeneration, no
  architecture/loss/camera/grid change, no `main` push, no stash dropped.

## 2026-12-27 — Mission 5: canonical training pipeline implemented

- **Verdict.** **IMPLEMENTED — AWAITING OWNER-AUTHORIZED SMOKE RUN**
  (`docs/evidence/canonical_training_pipeline/`, `readiness.json`). Blockers cleared; the
  two-galaxy / 20-update CPU smoke run is prepared and **not executed**. Zero optimizer
  steps were taken, no GPU was used, the test partition was never read and no dataset was
  regenerated.
- **Pipeline.** `src/galfold/canonical_training.py` connects the official `CanonicalDataset`
  to `GCBPUModel`: partition-guarded deterministic batching with correct short-batch and
  accumulation-window semantics, `v1_objective` (shape TV + Gaussian NLL on natural-log
  in-domain mass), validation without gradients, early stopping, per-galaxy metrics with
  retention strata, atomic checkpoint/resume with contract checks, constant-mass and
  band-sum baselines plus shuffled-target and permuted-camera controls. CLI:
  `scripts/train/canonical_pilot.py` (`--check-only`, `--dry-run`, or an authorised run).
- **Uncertainty repaired.** Version 1 now supervises exactly one uncertainty, the total
  in-domain mass log-sigma: `GCBPUConfig.uncertainty_outputs="total_mass"` gives a
  `(B, 1)` head, `total_mass_log_sigma` is the single accessor, and the objective uses it
  in both layouts. Parameter count 155 619 (Mission 4's 155 949 minus the 330 removed
  head outputs/biases). No calibration is claimed.
- **Verification (no update).** `scripts/audit/pipeline_verification.py`:
  forward/backward through the real loader and V1 model (48/48 parameters receive
  gradients), loop mechanics with an injected no-op step (2 updates, 0 optimizer steps,
  weights byte-identical, LR 1.5e-4 → 3.0e-4), checkpoint round trip (656 666 bytes,
  counters restored), three refusals (test partition, unauthorised training,
  contract-mismatched checkpoint), CLI dry-run exit 0 and unauthorised training exit 2.
- **Tests.** `tests/test_canonical_training.py` 41 tests. Suites: 614 passed / 19 skipped
  without torch; 894 passed / 4 skipped with torch 2.16.0.
- **Disclosed defect.** A draft of the loop-mechanics test omitted the no-op step hook and
  executed two AdamW steps on a throwaway 16³ synthetic model; the `optimizer_steps == 0`
  assertion caught it, the hook is now injected, and the incident is recorded in
  `04_adversarial_findings.md` #1.

## 2026-12-27 — Mission 6: Full TNG50-SKIRT DR2 expansion and scientific validation

- **Verdict.** **CONDITIONALLY READY — DATA OR SCIENTIFIC BLOCKERS REMAIN**
  (`docs/evidence/full_tng50_dr2/README.md`, `readiness.json` 13/14). The cohort, the
  contract and the pipeline are established and verified on real products; the dataset is
  30/1 154 complete (2.60 %) and the remaining members are unattempted, not unavailable.
- **Official cohort, independently retrieved.** `baes24_tng50_skirt_atlas.txt`, 90 024 B,
  SHA-256 `fcf0b596…edd3`, **1 154 rows**, no duplicates — verified on a networked runner and
  committed with its provenance (`catalogue.json`). Every member carries its FoF host from
  the TNG API (field `grnr`): 1 154/1 154 resolved, **712 distinct hosts**; the ten reserved
  camera-audit galaxies are inventoried and excluded from every partition.
- **New contract, Cohort-128 untouched.** `full-dr2/v1` with `galfold.full_dr2`; a
  `DatasetContract` parameterises the existing reader so one loader serves both datasets
  without inheriting either one's split hash, counts or schema. Physical contract unchanged
  (80 kpc, 64³, 1.25 kpc/voxel, 5 views × 5 bands, 100 × 100, natural-log mass,
  `lambda_proj = 0`).
- **Split by FoF host.** Seed 2029, `sha256("<seed>:<host>")` host ordering, whole-host
  assignment by mass deficit: **845 / 154 / 145** (1 144 members, 528 / 110 / 70 hosts),
  membership SHA-256 **`bf9db1ad…253c8`**, host leakage **0**. Not derived from, and not
  comparable to, the Cohort-128 hash `cb7cd759…`.
- **Real acquisition.** 30 galaxies acquired through the Full-DR2 path (ids 1–18, 20–28,
  30–32; train partition), 5 views × 5 bands, genuine `PartType4` stars only, 13.14 GB of
  atlases + 1.45 GB of cutouts transferred, 35.2 MB of tensors stored, no failures.
- **Mass accounting.** Catalogue reconciliation worst 4.49 × 10⁻⁶ (4.5 ppm); deposition
  conservation worst 3.45 × 10⁻¹⁵; target integral vs in-domain mass 1.5 × 10⁻⁹ (float32);
  out-of-domain fraction median 0.24 %, mass-weighted 2.94 %, max 7.22 %; 2/30 above 5 %,
  0/30 above 10 %; nothing renormalised. The 80 kpc cube keeps ≥ 92.8 % of genuine mass in
  every audited galaxy; the domain was **not** changed to improve retention.
- **Real-data verification (no update).** 13/13 checks: forward **and** backward through the
  real loader and `GCBPUModel` (155 619 parameters), parameter checksum identical before and
  after (`f0f8c1d6…`), gradient norm 24 794.44, loss 686.43, train partition only,
  train-only normalisation owned by this split, `optimizer_steps = 0`. No optimizer was ever
  constructed.
- **Three real defects found by the real-data verification and fixed** (normalisation
  stamped with the Cohort-128 hash; the target integral multiplied by the voxel volume;
  torch missing in the dispatch job), each with a regression test.
- **Disclosed cost of finishing.** ≈ 546 GB transfer and ≈ 11 h of runner time at the
  measured 486 MB and 36 s per galaxy, i.e. ≈ 6–8 additional dispatches; Phase 1.4's
  independent probe measured 963 MB/galaxy and ≈ 50 h. That is the data blocker.
- **Tests.** `tests/test_full_dr2.py` 31 tests; suites 640 passed / 21 skipped without torch
  and 921 passed / 4 skipped with torch before the verify-stage tests, 31/31 Full-DR2 tests
  with torch.

## Mission 7 — the 128³ target and the first 128³ training run

Verdict recorded in `docs/evidence/full_dr2_128/README.md`:
**`BLOCKED — DATA, SCIENTIFIC OR COMPUTATIONAL REQUIREMENTS NOT MET`**.

- **A second, separately versioned contract exists.** `full-dr2-target/fov80-n128/v1`: same
  80 kpc domain, same Msun-per-voxel quantity, same conservative CIC deposition, 128³ grid,
  0.625 kpc voxels (0.244140625 kpc³). The 64³ contract and its artifacts are untouched.
  Unknown versions are refused, not guessed.
- **The 128³ cubes are generated from the raw `PartType4` particles.** Operationally proven:
  block-summing a genuine 128³ cube to 64³ differs from the 64³ cube by 6.7 % L1 on average
  (3.6 % in the central 8 voxels); a flat upsampling would differ by zero.
- **Three genuine 128³ products exist** (Train 1, 2; Val 229933), with deposition residuals
  ≤ 2.0 × 10⁻¹⁵ and catalogue residuals ≤ 2.2 ppm. Out-of-domain fractions 6.7 %, 7.2 %,
  27.2 % — reported, never renormalised.
- **Resolution audit (2 galaxies, both grids):** occupancy 98 % → 73 %, particles per occupied
  voxel 18.4 → 3.0, r50/r90 stable to ≤ 1 %, mass within 2 kpc +26 % to +41 %. The 128³ grid is
  1.28× finer in linear scale than the stored 100 × 100 images; the package states explicitly
  that no 625 pc observable structure is claimed.
- **Integration is contract-complete.** Contract selection comes from the dataset manifest and
  refuses substitution; `model_config_for` binds the unchanged V1 architecture (155 619
  parameters at both grids) to an approved grid; `CORE_CONTRACT_KEYS` are enforced even with
  `strict_contract=False` because the coordinate-sampled decoder gives both grids identical
  parameter shapes; 64³ checkpoints are refused by the 128³ model.
- **The authorised smoke run passed on real data**: 2 Train galaxies, **20/20 optimiser
  updates**, 40 micro-batches, loss 366.83 → 4.45, checkpoint
  `7536ee906ad7272f…` (1 942 439 bytes) reloaded to matching parameters with matching
  provenance, cross-contract load refused, validation exercised on galaxy 229933 at updates
  10 and 20, Test partition never read. CPU-only, 1 272 s, peak RSS 8 284 MB, 30.85 s per
  128³ forward+backward, peak RSS 8 130 MB for one micro-batch.
- **Two blockers, both environmental and both disclosed:** 3 of 1144 members acquired (0.26 %;
  ≈ 546 GB and 6–8 dispatches remain), and the configured runner has **no GPU**
  (`torch.cuda.is_available() == False`), so Phase 4's GPU memory/time requirements are unmet.
  The development sandbox (3 GB RAM, no GPU) cannot run a 128³ forward at all — exit 137.
- **Tests.** 21 mission-7 tests in `tests/test_full_dr2_128.py`; suites **950 passed / 4
  skipped** with torch and **654 passed / 33 skipped** without.
