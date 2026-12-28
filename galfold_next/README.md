# GALFOLD-NEXT

Autonomous expansion of [GALFOLD](https://github.com/mtabedi1390-design/GALFOLD):
a probabilistic multi-view conditional VAE for 3D stellar-mass reconstruction
of galaxies, trained and evaluated on real IllustrisTNG / TNG50-1 simulation
data from the **TNG50-SKIRT Atlas DR2** cohort (Baes et al. 2024).

## What this repository contains

| Component | Where |
|---|---|
| DR2 cohort acquisition + preprocessing (TNG API, cutouts, CIC voxelisation, multi-view mass projections) | `src/galfold_next/tng/` |
| GALFOLD-NEXT architecture (~13.5M params flagship, 2.5M–24.8M family) | `src/galfold_next/models/gnl_cvae3d.py` |
| Losses (spatial NLL, log-mass Huber, KL, projection consistency) | `src/galfold_next/losses.py` |
| Training pipeline (AdamW, cosine, KL warmup, early stopping, resume, checkpoints) | `src/galfold_next/training.py` |
| Scientific evaluation (TV/MAE/RMSE/mass/coverage/multi-view consistency) | `src/galfold_next/evaluation.py` |
| Experiment scripts | `scripts/` |
| Reports | `docs/` |

## Installation

```bash
python -m pip install -e .        # package: galfold_next
python -m pip install torch h5py numpy scipy matplotlib
```

Verified with Python 3.12, PyTorch 2.16 (CPU), h5py 3.15, numpy 2.1.

## Data pipeline

```bash
# 1. acquire + process the DR2-selected cohort (TNG_API_KEY required)
python scripts/acquire_tng50.py --workers 6

# 2. verify integrity, write the dataset manifest + splits
python scripts/verify_dataset.py
```

Cohort: TNG50-1 snapshot 99 (z=0) DR2 catalogue galaxies with
1e10 <= M*/Msun < 5e10 (636 selected, 608+ verified at run time — see
`docs/DATA_ACQUISITION.md` for the exact count and all exclusions).
Galaxy-level 70/15/15 split; no view or projection of a galaxy crosses
splits; the test split is read only by `scripts/evaluate.py`.

## Training

```bash
# loss-weight pilot (controlled experiments, mission Phase 4)
python scripts/run_loss_pilot.py

# flagship v-L (~13.5M parameters)
python scripts/train.py --variant L --epochs 30 --out runs/L

# scaling comparison: original baseline + S/M/XL
python scripts/run_scaling.py --epochs 10
```

Every run writes `history.jsonl`, `best_val.pt`, resumable `last.pt`
(`--resume` is automatic: rerun the same command to continue after an
interruption) and `run_summary.json`. Validation-only model selection.

## Evaluation and robustness

```bash
python scripts/evaluate.py --ckpt runs/L/best_val.pt --out eval/L
python scripts/run_robustness.py --ckpt runs/L/best_val.pt --out eval/L_rob
python scripts/visualize.py --ckpt runs/L/best_val.pt --out eval/L \
    --runs L=runs/L baseline=runs/baseline
```

## Inference example

```python
import torch
from galfold_next.models.gnl_cvae3d import (GNLConfig,
                                             GNLMultiviewCVAE3D)

ckpt = torch.load("runs/L/best_val.pt", map_location="cpu",
                  weights_only=False)
model = GNLMultiviewCVAE3D(GNLConfig.from_dict(ckpt["model_config"]))
model.load_state_dict(ckpt["model_state"]); model.eval()

# three 32x32 mass-projection views (Msun/pixel), log1p(v/i0), i0=1e6
views = torch.log1p(views_msun_per_pixel / 1e6)     # (3, 32, 32)
images = views[None, :, None, :, :]                 # (1,3,1,32,32)
mask = torch.ones(1, 3)
with torch.no_grad():
    phi = model.encode_views(images, mask)
    z, prob, log_mass = model.sample_prior(phi, n_samples=8)
    # prob: (8, 32768) voxel PDF draws; log_mass: (8,) ln Msun draws
    vol_draw = prob[0].view(32, 32, 32) * torch.exp(log_mass[0])
```

## Honest scope statement

- Inputs are **particle-derived intrinsic mass projections** (dust-free,
  no PSF): the DR2 SKIRT atlas image tarballs (~596 MB/galaxy) could not be
  retrieved at cohort scale in this environment; the mandate's
  DR2-image-input path is documented as not executed and the particle path
  is the trained baseline (see `docs/ACQUISITION_REPORT.md`).
- All reported metrics are simulation-based; **no claim about real
  telescope observations is made**.
- See `docs/` for the architecture report, training report, evaluation
  report, scaling and ablation studies, and limitations.
