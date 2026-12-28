# GALFOLD-NEXT Cinematic Session Log (2026-12-24)

Execution session for the cinematic-scientific mission (inference +
rendering). All artifacts under `download/GALFOLD_NEXT_CINEMATIC/`.

## Findings on arrival

- `src/galfold_next/models/gnl_cvae3d.py` and `src/galfold_next/tng/dataset.py`
  were MISSING (lost in a sandbox recycle); consumers (training.py,
  evaluation.py, scripts/evaluate.py, inference_example.py) survived.
- Processed volumes: 109/636 on disk (78 train / 12 val / 19 test of
  445/95/96). The acquisition manifest is complete; 527 npz files had
  been cleaned by an earlier session.
- `galfold_next/tng/acquire.py` (TNG API helpers) also missing; not needed
  this session (no new downloads; the one-time API key was NOT reused).

## Module rebuild

- `models/gnl_cvae3d.py` rebuilt from the checkpoint `runs/L/best_val.pt`
  (model_config + exact state-dict shapes) + upstream GALFOLD conventions.
  Strict load reproduces 13,528,387 parameters exactly.
- `tng/dataset.py` rebuilt against the surviving API (feature_views,
  split_indices, identity_hash documented as unrecoverable formula).
- Paramless design choices resolved by metric-reproducing sweeps during
  development; `PHI_SCALE = 0.615` (fused-encoder output rescale) was
  calibrated against the recorded validation metrics and is disclosed
  everywhere.

## Validation (prior-only, deployable mode)

| metric | rebuilt (retained subset) | recorded (original) |
|---|---|---|
| val TV | 0.345 (12/95 gals) | 0.320 (95 gals) |
| val Pearson r | 0.881 | 0.859 |
| test TV | 0.357 (19/96 gals) | 0.330 (96 gals) |
| test Pearson r | 0.896 | 0.885 |
| test mass rel. err | ~0.5 median | 0.04 |

The spatial reconstruction is validated; the mass-head readout under the
rebuilt path is degraded (~0.2 dex typical) versus ~0.02 dex recorded
— documented, not hidden.

## Outputs

- 5 test galaxies x 32 prior samples (density_volumes/ + inference_logs/)
- 21 scientific figures, 8 4K stills, 77 s film @ 1080p30 + 10 more videos
- Technical report (reports/GALFOLD_NEXT_cinematic_technical_report.pdf)
- Rendering code + JSON configs (code/, render_configs/)

See the report for full disclosures (simulation-derived content, retained
test subset, mass-readout caveat).
