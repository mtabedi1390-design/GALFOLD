# GALFOLD GNL-XL Extended Training, Optimization & Scientific Evaluation
## Campaign delivery package (session of 2026-12-25)

All artifacts were produced by real runs in this session on the restored
636-galaxy TNG50 dataset. Nothing here is simulated or fabricated; the
machine-readable bundle `campaign_data.json` records the provenance of
every number. The full scientific narrative is in
`GALFOLD_GNLXL_campaign_report.pdf` (15 pages).

## Headline results (all on the untouched 96-galaxy test split)

| model | params | epochs | test TV | mass rel err | mass 95% cov |
|---|---|---|---|---|---|
| GNL-L (original, recorded) | 13.53 M | 40 | 0.3300 | 0.050 | 0.688 |
| GNL-L (retrain, same code) | 13.53 M | 40 | 0.3455 | 0.048 | 0.792 |
| GNL-XL (previous 12-ep run) | 24.82 M | 12 | 0.3952 | 0.069 | 0.812 |
| **GNL-XL campaign (this session)** | 24.82 M | 142 (best @122) | **0.3089** | 0.082 | 0.406 |

- XL best validation TV: 0.2995 (epoch 122); early stopping fired at
  epoch 142 after a 20-epoch plateau (patience protocol pre-registered).
- Split verdict: XL wins 3D spatial reconstruction decisively and is the
  most noise-robust (TV 0.3130 at 30% input noise); L retains the better
  stellar-mass readout at half the per-epoch cost; the latent-sampling
  uncertainty stays severely over-confident in both (68% coverage ~0.01) -
  a formulation-level limitation, not a training-duration one.

## Contents

- `GALFOLD_GNLXL_campaign_report.pdf` - the campaign report (cover +
  TOC + 11 sections, figures and tables from the real artifacts)
- `campaign_data.json` - machine-readable results bundle (environment,
  dataset verification, all runs' histories/summaries, all evaluations,
  diagnostics, calibration, prior-campaign references, disclosures)
- `figures/` - the six report figures (PNG, 140 dpi)
- `code/` - every script used: campaign trainer, evaluation, robustness,
  calibration analysis, diagnostics, figures, report builder + cover,
  plus the rebuilt library modules (model / training / losses /
  evaluation / dataset) and the dataset restore/verify scripts
- `run_records/` - per-run configs, JSONL training logs and summaries
  for runs/{XL_campaign, XL_probeA, XL_probeB, L_retrain}
- `evaluations/` - evaluation JSONs (+ calibration curve PNG):
  XL_campaign (test), L_retrain (test), XL robustness, XL calibration,
  XL architecture diagnostics, and the old-checkpoint re-evaluations
  (L_orig_v2, XL_orig_v2) quantifying the rebuilt-code effect
- `manifests/` - post-restore dataset QC, original QC, acquisition
  summary, restore log (per-galaxy verification records)
- `logs/` - raw run logs (campaign, L retrain, probes, phase-1 driver,
  dataset restore)
- `checkpoints/` - XL_campaign best_val.pt (epoch 122) and L_retrain
  best_val.pt (epoch 40)

## Exact reproduction (2-core CPU; ~9 h wall total)

```bash
export TNG_API_KEY=...            # only to re-download the dataset
python3 scripts/restore_dataset.py && python3 scripts/verify_dataset.py
python3 scripts/train_campaign.py --variant L --out runs/L_retrain \
  --epochs 40 --lr 3e-4 --lr-warmup-epochs 0 --min-lr-frac 0 \
  --eval-samples 4 --patience-evals 8
python3 scripts/train_campaign.py --variant XL --out runs/XL_probeB \
  --epochs 400 --lr 1.5e-4 --kl-warmup-frac 0.025 ...   # 8 epochs, stop
cp -r runs/XL_probeB runs/XL_campaign
python3 scripts/train_campaign.py --variant XL --out runs/XL_campaign \
  --epochs 400 --lr 1.5e-4 --kl-warmup-frac 0.025 --resume
python3 scripts/evaluate_v2.py  --ckpt runs/XL_campaign/best_val.pt --out eval/XL_campaign --also-val
python3 scripts/run_robustness.py --ckpt runs/XL_campaign/best_val.pt --out eval/XL_rob
python3 scripts/calibration_analysis.py --ckpt runs/XL_campaign/best_val.pt \
  --out eval/XL_campaign_cal --n-samples 32 --batch 1
python3 scripts/arch_diagnostics.py --ckpt runs/XL_campaign/best_val.pt --out eval/XL_campaign_diag
python3 scripts/campaign_figures.py && python3 scripts/assemble_campaign_data.py
bash scripts/report_pipeline.sh
```

## Data integrity notes

- The 636-galaxy dataset (445/95/96 galaxy-level splits, disjoint) was
  re-verified after re-download: particle counts exact, in-grid mass
  within 1e-9 relative (float64 deposition check), stored float32
  volumes within 8.2e-9 relative of the manifest records; per-galaxy
  records in `manifests/restore_log.json`.
- The test split was read exactly once per model, after selection on
  validation; it was never used for tuning or checkpoint choice.
- Known disclosures (detailed in the report, Section 10): post-recycle
  code reconstruction (PHI_SCALE calibration; old-checkpoint
  re-evaluation is quantified, not used for comparisons), float32
  accumulation-order noise in re-downloaded files, single-seed results,
  early stop at epoch 142 before the cosine's low-LR phases.
