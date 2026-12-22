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
