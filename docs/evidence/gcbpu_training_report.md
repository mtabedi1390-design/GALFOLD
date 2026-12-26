# GCBP-U real-data training report — cohort n24

**Status: a real training run completed on real audited TNG data, its checkpoint was saved,
reloaded in a clean inference pass, and held-out evaluation was produced.** This is a
development-scale result on 24 galaxies, not population evidence.

| Item | Value |
| --- | --- |
| Git commit | `99e6df1e10cd` (branch `arena/25e818cd-galfold`) |
| Actions run | `51088633768`, job `GCBP-U real-data training` — all steps 1–10 green |
| Machine-readable record | `docs/evidence/gcbpu_training_record_51088633768.json` |
| Hardware / precision | **CPU, fp32** (`device: cpu`, `precision_mode: fp32_cpu`, torch 2.1.2+cu121, no CUDA device present) |
| Dataset | private Kaggle dataset `tahaabedi/galfold-gcbpu-cohort`, mounted via credential |
| Cohort manifest SHA-256 | `61e53ad32eb74af7…` (`galfold.gcbpu_cohort_cache/v1`, `audit_passed: true`, 0 problems) |
| Cohort | **24 galaxies**, 3 log-mass terciles 8/8/8, mass dynamic range 2.11 dex, compact cache 1.99 MB |
| Splits (galaxy-level) | train 16 / validation 4 / test 4 — no galaxy appears in two splits |
| Seed | 2026 (single seed, no sweep) |
| Model | existing GCBP-U: width 24, fusion 32, 2 decoder blocks, **32³ output**, 8 radial bins, uncertainty on, `image_channels=12` (6 fixed-order bands × value+availability) |
| Losses | shape TV/2 + log-normal NLL on log₁₀ stellar mass + λ=0.5 mass-vs-mass projection at matched camera and 32×32 |
| Epochs / steps / duration | 35 completed + early stop (patience 8), **560 optimizer steps**, 176.7 s |
| Checkpoint selection | best validation shape TV at epoch 26 (0.5021) |
| Checkpoint | `results/gcbpu_checkpoint.pt`, 2 588 269 bytes, SHA-256 `e1dddcd91a42895ddf6860cff05302d53501629d31b0093ece28f79e60939062` |
| Checkpoint artifact | Actions artifact `gcbpu-training-51088633768` (2 360 395 bytes); not in Git |
| Reload | `reload_verified: true` — reloaded in a clean pass, all outputs finite |

## Held-out results (test n=4, after selection on validation only)

| Split | n | median abs mass error (dex) | constant baseline (dex) | beats baseline | shape TV | projection r |
| --- | --- | --- | --- | --- | --- | --- |
| train | 16 | 0.1666 | 0.2548 | yes | 0.380 | 0.919 |
| validation | 4 | 0.4462 | 0.5563 | yes | 0.502 | 0.749 |
| **test** | **4** | **0.1613** | **0.3543** | **yes** | 0.461 | 0.848 |
| test, shuffled images | 4 | 0.2001 | 0.3543 | yes | 0.434 | 0.865 |

Mass conservation per system: `mass_conservation ≥ 0.99999` (max deviation 3.4 × 10⁻⁵ on test).
Per-galaxy test rows: `208816` +0.152 dex (σ 0.198, covered), `375075` −0.034 (σ 0.211, covered),
`563471` +0.171 (σ 0.165, not covered), `633614` +0.430 (σ 0.159, not covered).
Uncertainty coverage at 1σ: 0.50 (test), 0.25 (validation), 0.625 (train) — **under-calibrated**.
Mean predicted σ ≈ 0.18 dex, so the headline 0.161 dex error is roughly at the model's own noise floor.

## What this result does and does not say

- It beats the constant-mass baseline on held-out galaxies by 2.2× in median error. With n=4 that is
  a development signal only.
- **The shuffled-image control is the most important number here.** Feeding test galaxies images from
  the wrong galaxies gives 0.2001 dex against 0.1613 for matched images — a margin of ~0.04 dex. On this
  cohort the mass prediction is dominated by the mass prior learned from 16 training galaxies, and the
  image content contributes little. This must not be presented as image-driven mass inference.
- Projection correlations for matched (0.848) and shuffled (0.865) images are indistinguishable, so
  projection correlation measures the shared centrally concentrated morphology, not recovered identity.
  It is a morphology diagnostic, never a calibrated photometric loss.
- The intensity channel never entered any loss (`intensity_in_any_loss: false`); the projection loss is
  mass-versus-mass against matched PartType4 projections. The camera geometry is simulation-oracle and
  says nothing about real-observation inference.

## Defects found by running for real (all fixed before this run)

1. The merge audit rewrites galaxy entries with `cache_sha256` and drops `cache.path` → trainer raised
   `KeyError: 'cache'`. Loader now accepts both shapes and verifies the cache digest at load.
2. `bands`/`views` live at manifest top level after the merge → `KeyError: 'bands'` after a full run.
   `resolve_channel_metadata` accepts both shapes and refuses to guess a band order.
3. Evaluator compared a dex error against **log** σ (`split_uncertainty` returns log σ) → negative
   "sigma" and meaningless coverage. Now exponentiated via `sigma_from_log`, with both values recorded.
4. CI matrix errored rather than running the DR2 band tests (astropy missing) → astropy added to the
   `test` extra.
5. The training job could not run its own post-training tests (`No module named pytest`) → test extra
   installed.

## Remaining limitations

- No GPU was available on the runner, so this is a CPU fp32 run. The FP16 AMP + GradScaler path exists
  and activates only when CUDA is detected; **it has not been exercised on a real GPU** and this run
  must not be described as one.
- 24 galaxies, one seed, four test galaxies: no population or generalisation claim.
- 3D reconstruction is not unique; many volumes share a projection.
- Images are synthetic SKIRT renders in MJy/sr, not observations.
- Uncertainty is under-calibrated (coverage 0.5 at 1σ).
- Larger cohorts (48) and a GPU run would both sharpen this; neither was available here.
