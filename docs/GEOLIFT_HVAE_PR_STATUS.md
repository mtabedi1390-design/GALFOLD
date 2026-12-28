# GeoLift-HVAE-PR — Implementation Status and Scientific Evidence Report

**Branch:** `geolift/hvae-pr` · **Report date:** 2026-12-29
**Authoritative brief:** the GeoLift-HVAE-PR full-architecture implementation
assignment (GALFOLD.md; the three-path architecture graph: Student image
path, Particle-Teacher path, observation-feedback recycling, sparse
Pairformer reasoning, hierarchical variational latent, mass-conserving
structure decoder, adaptive 1024³/4096³ representation).

This report uses the exact evidence-class vocabulary required by the brief
(§21) and never substitutes one class for another:

`IMPLEMENTED · UNIT-TESTED · INTEGRATION-TESTED · REAL-DATA-TESTED ·
GPU-EXECUTED · TRAINED · INDEPENDENTLY-VALIDATED`

---

## 1. Implementation commits on the branch (all verified on GitHub)

| # | Commit | Content |
|---|---|---|
| 1 | `db3e9ad` | contracts, multi-scale spectral image encoder, geometry-aware lifting |
| 2 | `f69313f` | hierarchical particle encoder + teacher, sparse pairformer |
| 3 | `bef136e` | hierarchical variational latent, mass-conserving structure decoder |
| 4 | `5f3841a` | forward operators, residual+confidence, recycling loop |
| 5 | `f266119` | adaptive 1024³/4096³ field, integrated `GeoLiftHVAEPR` model |
| 6 | `90656fe` | verified data contract, configs, package exports |
| 7 | `7361908` | staged trainer and evaluation metrics |
| 8 | `4470267` | test suite part 1 (A–D: contracts/data/encoder/lifting) |
| 9 | `ec43815` | four evidence-driven defect fixes (evaluator/trainer) |
| 10 | `3512d07` | adaptive_field extract_subvolume fix (completes ec43815) |
| 11 | `a748e8c` | test suite part 2 (E–H: pairformer/latent/structure/operators/residual/recycling) |
| 12 | `0a5e936` | test suite part 3 (I–J + trainer/evaluation; suite complete) |
| 13 | `95f6f01` | training + evaluation CLIs, Kaggle `geolift_train` GPU mode |
| 14 | *(this push)* | this report + AGENT_HANDOFF update |

Branch base: `main` @ `ce0b433` (2026-12-27). All commits live only on
`geolift/hvae-pr`; `main` is untouched.

## 2. Component status matrix (brief §19 deliverables)

| Deliverable | Status | Evidence |
|---|---|---|
| 1. Complete architecture implementation | IMPLEMENTED, UNIT-TESTED, INTEGRATION-TESTED | 17 modules in `src/galfold/geolift/`; `GeoLiftHVAEPR` full-forward/backward tests |
| 2. Teacher/Student separated paths | IMPLEMENTED, UNIT-TESTED | mode contracts raise on teacher-in-STUDENT; h5py-trap integration test proves HDF5-free Student inference |
| 3. Multi-scale spectral image encoder | IMPLEMENTED, UNIT-TESTED | `test_image_encoder.py` (8 tests: scales, masking, determinism, gradients, band embedding) |
| 4. Geometry-aware voxel/cell lifting | IMPLEMENTED, UNIT-TESTED | `test_lifting.py` (independent-loop oracle, roundtrip, missing-view, gradient, view-basis conventions) |
| 5. Hierarchical particle encoder | IMPLEMENTED, UNIT-TESTED | `test_particle.py` (level fractions, cross-level aggregation, pair states on real edges) |
| 6. Particle Teacher Single + Pair states | IMPLEMENTED, UNIT-TESTED | `supervise`/`supervise_batch` stacking, mass-semantics tests |
| 7. Sparse Pairformer / geometric reasoner | IMPLEMENTED, UNIT-TESTED | `test_pairformer.py`: graph-validity (triangle legs resolve to real axis-neighbor edges), single/pair updates, O(N) edge scaling, efficiency report |
| 8. Hierarchical Variational Latent | IMPLEMENTED, UNIT-TESTED | `test_latent.py`: reparameterization, closed-form KL match, bounded logvar, collapse diagnostics, distillation hook |
| 9. Structure Module (mass-conserving decoder) | IMPLEMENTED, UNIT-TESTED | `test_structure.py`: EXACT parent→child conservation at every split (≤1e-5), density/volume semantics, uncertainty head separate from mass |
| 10. Modality-aware forward operators | IMPLEMENTED, UNIT-TESTED | `test_forward_operators.py`: axis convention, mass conservation (rel < 1e-6), RT/instrument operators raise `CapabilityError` (declared UNSUPPORTED, never silently degraded) |
| 11. Observation residual + confidence | IMPLEMENTED, UNIT-TESTED | `test_residual.py`: masks, noise normalization, bounded non-collapsing confidence in (0,1], masked-gradient correctness |
| 12. Recycling / iterative refinement | IMPLEMENTED, UNIT-TESTED | `test_recycling.py`: 0/1/K-iteration ablations, bounded posterior update, resolution-mismatch handling, gradient flow through the loop |
| 13. Adaptive 1024³ representation | IMPLEMENTED, UNIT-TESTED | `test_adaptive_field.py`: sparse refinement (≤ ~5×10⁴ cells vs 1.07×10⁹ dense), traceable reasons |
| 14. Mass-conserving refinement | IMPLEMENTED, UNIT-TESTED | exact conservation through every refinement (tests assert per split) |
| 15. 4096³ queryable field | IMPLEMENTED, UNIT-TESTED | `local_refine` to depth 12 in a small region: points resolve at exactly 1/4096 resolution, <10⁵ cells vs 6.9×10¹⁰ dense |
| 16. Data-loading + validation pipeline | IMPLEMENTED, UNIT-TESTED (real cohort gated) | verified npz convention (views[k]==Σaxis k, rel ≤ 2.05e-7 on 24-file cohort), leakage-safe galaxy splits (overlap=0) |
| 17. Training + evaluation implementation | IMPLEMENTED, UNIT-TESTED, TRAINED (CPU, synthetic) | loss-decomposed trainer; JSONL logs; checkpoint/resume; per-galaxy + aggregate evaluation |
| 18. Kaggle execution workflow | IMPLEMENTED, **NOT GPU-EXECUTED** | `geolift_train` kernel mode + spec + scripts; exact blocker in §6 |
| 19. Automated tests | UNIT-TESTED | 119 geolift tests; full repo suite 339 passed / 2 skipped (real-cohort gates) |
| 20. Experiment configurations | IMPLEMENTED | `smoke` / `cpu_small` / `kaggle_gpu` presets + CLI overrides |
| 21. Data/experiment manifests | IMPLEMENTED | dataset_info (split sizes, leak report, convention error) written into every eval JSON; run `summary.json` |
| 22. Architecture documentation | IMPLEMENTED | module docstrings + this report |
| 23. Training/inference documentation | IMPLEMENTED | CLI docstrings + `infra/kaggle/README.md` geolift_train section |
| 24. Scientific limitations report | IMPLEMENTED | §7–§9 below |
| 25. Reproducible run instructions | IMPLEMENTED | CLI commands in §5 |
| 26. Final implementation summary with commits | IMPLEMENTED | §1 + handoff |

## 3. Test evidence (executed 2026-12-29, this environment)

- **Full repository suite: 339 passed, 2 skipped.**
- Skipped: the two real-cohort npz tests (`TestNpzDataset`) — the retained
  TNG npz cohort is not present in this session's filesystem (see §7);
  skips are honest, not silent.
- Environment: CPython 3.12.16, `torch 2.16.0+cpu` (CPU only;
  `cuda.is_available() == False`), pytest 8.x, 2-core sandbox.
- Coverage by brief §17 categories: A (data), B (image), C (geometry),
  D (teacher/student), E (pairformer), F (variational), G (structure),
  H (forward/recycling/residual), I (high-resolution), J (integration).

## 4. Defects found and fixed (evidence-driven)

1. `radial_profile` crashed on batched `(B,G,G,G)` volumes — the exact
   shape `evaluate_galaxy` receives on real batches. Fixed: batch-aware
   profile; regression-tested.
2. `AdaptiveMassField.extract_subvolume` ignored its `box` argument and
   dropped all leaves coarser than `level` (returned zeros for a fresh
   32³ field at level ≥ 6). Fixed: box-cropped, mass-conserving extraction
   matching the `integrated_mass` center-in-box convention.
3. **Trainer/evaluator grid mismatch:** `GeoLiftTrainer._losses` and
   `evaluate_galaxy` assumed the target volume/views live at
   `cfg.target_grid` resolution; with the real npz contract (always 32³)
   every preset except `cpu_small` crashed (shape corruption). Fixed with
   mass-conserving `resize_volume`/`resize_maps`; regression test added
   (`test_trainer_handles_target_grid_below_dataset_grid`). The `smoke`
   and `kaggle_gpu` presets are now runnable against the real cohort.
4. `evaluate_dataset` crashed on 0-dim tensors (`conservation_error`).
   Fixed with dim-guarded slicing.

No test was loosened to pass; each fix is verified by a dedicated test.

## 5. Training execution evidence (CPU, synthetic cohort — labelled)

Executed through the real CLI (`scripts/experiments/geolift_train.py`,
`geolift_evaluate.py`) on a 24-galaxy **synthetic** npz cohort honouring
the verified npz contract. This is execution-path and convergence
evidence, **not** scientific performance:

- smoke preset, 12 epochs, 9 steps/epoch, CPU (2 cores), torch CPU build.
- Loss trajectory (per-epoch means): 337.8 → 194.3 → 132.7 → … → 17.7 →
  **14.3** (monotonic); NLL 1.016 → **0.122**; conservation error stayed
  at O(1e-7) (exact-by-construction, monitored not penalized).
- Held-out test split (2 galaxies), Student-only inference: TV 0.549;
  `mass_rel_err` = 1.0 — the root log-mass head is still ~22 log-units
  from the target at smoke scale, so the absolute-mass term dominates and
  the run is explicitly **not** a converged training. Honest reading:
  pipeline executes and learns; full-scale training is the GPU/real-data
  phase (§6).
- Artifacts: `events.jsonl`, `checkpoint.pt`, `summary.json`, per-galaxy
  `eval_test*.json` with dataset_info (split sizes, leak=0).

## 6. GPU / Kaggle status — exact blocker, no fabricated execution

- `geolift_train` kernel mode is implemented in the audited Kaggle
  control plane (`infra/kaggle/remote_runner.py`, spec
  `infra/kaggle/geolift_train.json`, CLI scripts) with exact-SHA
  checkout, attached-dataset discovery (raises when no npz cohort is
  attached — never fabricates data), CUDA requirement, JSONL logs,
  checkpoints, and test-split evaluation with results recorded into
  `runtime_report.json`.
- **NOT GPU-EXECUTED.** No Kaggle credential exists in this session
  (no `KAGGLE_API_TOKEN`, no account access). Evidence class deliberately
  unclaimed. Required to execute: attach the Kaggle token secret, the
  private TNG npz dataset to the kernel, and dispatch
  `operation=submit, run_mode=geolift_train` (README §GeoLift GPU
  training mode).

## 7. Data status

- The retained TNG50 npz cohort is **not present** in this session's
  filesystem: `tng_data/processed/` is empty (the sandbox was recycled
  and prior local working trees were lost). Consequently: no real-data
  training of GeoLift-HVAE-PR, and no prior GeoLift training metrics
  exist anywhere (local or GitHub) to retrieve — the 8 original branch
  commits are source+tests only.
- The retained **GNL-XL campaign** (a separate, prior model family,
  `galfold_next` package) IS present locally with checkpoints and its own
  completed run: 24.8M params, 142 epochs (early stop, best val TV
  0.2995 @ epoch 122), test TV 0.3089 / mass rel err 0.082 on the
  96-galaxy test split. It is recorded for provenance only: it is NOT the
  GeoLift-HVAE-PR architecture and its metrics are NOT claimed for it.
- All real-cohort tests gate on `GALFOLD_NPZ_ROOT` and skip cleanly.
- The Teacher's real-data path in this codebase is the documented CIC
  voxel-center macro-particle surrogate of the retained volumes; the raw
  HDF5 cutout path (`RawTNGCutoutReader`) is implemented and unit-tested
  on a synthetic cutout fixture (PartType4 + SFT>0 + h-units) but no raw
  cutouts are retained.

## 8. Relationship to prior repository work (from repository records)

- **M1.5 / M1.6 cVAE baselines:** flat conditional VAEs (NumPy + verified
  PyTorch port) on the same npz mass maps. GeoLift-HVAE-PR supersedes
  them architecturally (sparse geometric reasoning, teacher path, exact
  mass conservation, recycling) while reusing their audited lessons
  (KL-gradient audit, modality separation).
- **GNL / GNL-XL campaign:** trained projection-CVAE models (13.5M/24.8M
  params) on the 636-galaxy cohort; their campaign artifacts (2026-12-25)
  are unrelated to this branch — GeoLift was not trained here.
- **R1 / IPRR / Phase-1 pairing gate:** the camera-frame verification
  program. GeoLift inherits its unresolved gauge honestly:
  `GeometryStatus.camera_gauge_verified = False` (roll/parity/depth-sign
  unverified), while the npz view convention IS verified empirically.
- **GCBP-U:** earlier geometry-constrained model whose inference render
  is referenced on `main`; no code or checkpoints are shared with this
  branch. GeoLift reuses the shared, validated kernels
  (`galfold.forward.project_volume`, `galfold.splits.assign_splits`)
  and nothing else from those code paths.
- **Shared infrastructure deliberately reused:** forward kernels, split
  machinery, camera-frame contract, Kaggle runner control plane. No
  audited infrastructure was rewritten; the runner extension is additive.

## 9. Known limitations (unchanged from the brief, honestly carried)

- Camera gauge (roll/parity/depth-sign) unverified → `geometry_verified`
  stays false; results are gauge-relative.
- RT (SKIRT) and telescope-instrument operators remain declared
  UNSUPPORTED — mass-projection and synthetic-observation are the only
  validated modalities; no multi-band physical consistency is claimed.
- Uncertainty calibration is a probe, not a validated posterior
  (single-seed, smoke-scale); no population-level claim is made from a
  24-galaxy synthetic cohort.
- Kaggle GPU execution and real-data training remain the two unexecuted
  evidence classes, with exact blockers in §6–§7.

## 10. Reproducible run instructions

```bash
# full test suite (CPU)
python -m pytest tests/ -q

# smoke training + held-out evaluation on a npz cohort
python scripts/experiments/geolift_train.py --variant smoke \
  --root <npz_dir> --out runs/geolift_smoke --epochs 12 --max-files 24
python scripts/experiments/geolift_evaluate.py \
  --ckpt runs/geolift_smoke/checkpoint.pt --root <npz_dir> \
  --split test --out eval/geolift_smoke_test.json

# CPU-scale real-cohort training (hours-bounded)
python scripts/experiments/geolift_train.py --variant cpu_small \
  --root tng_data/processed --out runs/geolift_cpu

# Kaggle GPU (requires credentials + attached dataset; see §6)
# Actions -> GALFOLD Kaggle GPU Runner -> submit, run_mode=geolift_train
```
