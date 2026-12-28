# ARTIFACT MANIFEST — files NOT committed to this branch

Per `AGENTS.md` §7 and the repository `.gitignore`, datasets, checkpoints,
model weights, generated image collections, videos, and credentials are not
committed. GitHub's hard 100 MB file limit additionally excludes the
largest checkpoints. This manifest inventories every excluded artifact
with integrity checksums (SHA-256) so any future archival is verifiable.
All excluded artifacts existed in the agent working sandbox at integration
time; none of them is required to re-run the committed code.

## 1. Model checkpoints (model weights — excluded by policy)

| Artifact | Size | SHA-256 |
|---|---|---|
| `runs/L_retrain/last.pt` (resumable) | 155 MB | c11dfc879231d35a1759cd17d33717f8cc23077cb8117e67dc31c870caed8ec8 |
| `runs/XL_campaign/best_val.pt` = deliverable `XL_campaign_best_val_ep122.pt` | 95 MB | 15fc348af7d9fbecc04576c75080248ee14ce6483a1ac25effef9fe9e7ab12c0 |
| `runs/XL_campaign/stage_ep100.pt` | 95 MB | 67f731f3e41b783f4317fefb3b8cf68a25230fddda2411bf62b09ecbe0f828c3 |
| `runs/XL_campaign/stage_ep040.pt` | 95 MB | 1d957846e1620931155d5505b47e1d97a45883f5658a7fc5346d323c37d2af08 |
| `runs/XL_probeA/best_val.pt` | 95 MB | 4434edfc671804719e56092d3d4150e867097c7d0263925fe29d7ed6a05e7211 |
| `runs/XL_probeB/best_val.pt` | 95 MB | 3e11c676c906daf05226f3688c58270b68ad38a3d7a51ad6117c5a82ffeef61f |
| `runs/L_retrain/best_val.pt` = deliverable `L_retrain_best_val_ep40.pt` | 52 MB | f51b7efd893f3097783bdc34e15adb6bb70631a6fd83fb5ac325353b076a0a79 |
| `runs/L_retrain/stage_ep040.pt` | 52 MB | b68c1f60b9188ef4d4cd4bd31ca5143c39b042aecd63a785bf602ae59cab9248 |
| remaining `runs/*/(best_val|last|stage).pt` (baseline/S/M/L/L_bkl005/XL/probes/loss pilots) | 2.9 GB total | — |
| `baseline_repro/checkpoint.pt` | ~0.4 MB | reproducible via the repository M1.6 baseline script |

## 2. Rendered media (generated image collections — excluded by policy)

| Artifact | Size / count | SHA-256 (where single-file) |
|---|---|---|
| `GALFOLD_NEXT_cinematic_film.mp4` (full film) | 2.8 MB | 41ed53e3a942a5bb902eed3c8e4aca7319aec3c41cd9bed57ed443ac7dcb530a |
| `renders/videos/*.mp4` (10 further sequences) | 7.3 MB, 11 files total | — |
| `renders/frames/**/*.jpg` (film frame sequences) | 342 MB, 2,317 files | — |
| `renders/stills/*.jpg` (8 × 4K stills) | ~6 MB, 8 files | — |
| `density_volumes/gal_*_inference.npz` (5 held-out galaxies) | 20 MB, 5 files | — |

## 3. Figures (regenerable from committed code + records)

`eval/campaign_figs/*.png` (7), `eval/report_figs/*.png` (5),
`eval/L/*.png` (3), `eval/XL_campaign_cal/calibration_curve.png`,
`GALFOLD_GNLXL_CAMPAIGN/figures/*.png` (6), `tng_data/atlas_check/*.png` —
regenerate from the excluded `scripts/campaign_figures.py`,
`scripts/make_report_figures.py`, `scripts/calibration_analysis.py`,
`scripts/dr2_crosscheck.py` operating on the JSON records.

## 4. Reports (binaries; text sources excluded this session)

| Artifact | Size | SHA-256 |
|---|---|---|
| `GALFOLD_GNLXL_campaign_report.pdf` | 1.6 MB | de76d26fb72929dd5cd961dc09f9e6ef18f42b2fa86c200450426a704d02fb46 |
| `GALFOLD_NEXT_cinematic_technical_report.pdf` | 1.6 MB | 689077c5e0ad1adc16b932166cd32abd86f929dda3342a035e891c2df4cdd6d2 |
| `GALFOLD_NEXT_Technical_Report.docx` | — | 8f31cc38621f9a76fe0e16ac1cfc8133b5ead2d6f71a6ad8c06e364f0b768e92 |
| `report_build/final.pdf` / `body.pdf` / `cover.pdf` | — | de76d26f… / 3fbb9cd1… / fbdeebff… |
| `GALFOLD_NEXT_project.zip` (project archive) | — | d7196d39553aab85940e16a3689d667a4c41408465399428edd5ed039d66cf6e |

The full report **narrative is committed in text form** via the excluded
`scripts/sections_content.py` (all section text) + report builders, which
regenerate the PDF/DOCX from records.

## 5. Datasets (excluded by policy; provenance records)

| Artifact | Count / size | SHA-256 (where single-file) |
|---|---|---|
| `tng_data/processed/gal_*.npz` (636 galaxies) | 62 MB, 636 files | — |
| `tng_data/manifest/acquisition.jsonl` (raw acquisition log) | 1.07 MB | 382eedb72c8e5c81ea9db9a26fbfad613662eba128dc85b8f8e90aa57824fad1 |
| `tng_data/manifest/dataset_manifest.json` (splits) | 259 KB | 28ef49f8f46ac3a5253bc27156c7f8232401eaa37e239a402a39bd3f49835785 |
| `tng_data/manifest/restore_log.json` (per-galaxy restore verification) | 115 KB | c02102cbc6630b53aba51b8ba83a19f40c10d3cfe4963f23abba4bf3372f5d38 |
| `tng_data/manifest/{dataset_qc,dataset_qc_restore,acquisition_summary}.json` | ~2 KB | small QC summaries |
| `tng_data/atlas_check/*` (DR2 cross-check cutout + FITS) | 5 files | — |

Regeneration: `scripts/acquire_tng50.py` (needs `TNG_API_KEY`) +
`scripts/verify_dataset.py`.

## 6. Text artifacts not committed this session (context-transfer budget)

The following text files exist in the agent working sandbox with SHA-256
integrity recorded; they are reproducible/derivable as noted:

- `scripts/` — 32 experiment scripts (~250 KB): trainer, evaluation,
  robustness, calibration, diagnostics, figures, report builders, probes.
  Regenerate behavior from the committed package + the commands preserved
  in `docs/GNLXL_CAMPAIGN_DELIVERABLE.md` §“Exact reproduction” and
  `docs/CAMPAIGN_DESIGN.md` §4–6.
- `run_records/*/history.jsonl` — per-epoch training logs (10 runs);
  headline metrics preserved in `run_records/*/run_summary.json`
  (committed) and `docs/TRAINING_REPORT.md`. XL campaign history SHA-256:
  96de45ff3fec26e1ef0a2ef8c8dcb3d9ad8096aef5aba122a97de9236bda8644.
- 16 remaining `eval/*/evaluation.json` + robustness/calibration/
  diagnostics JSONs (~190 KB) — headline numbers preserved in
  `docs/EVALUATION_REPORT.md` and `docs/GNLXL_CAMPAIGN_DELIVERABLE.md`.
- `docs/campaign_data.json` (415 KB aggregate record; SHA-256
  05b9743aa4d9105a5cedaa783bf26e35f4eef23f62a45ec0406b923a16be1fe8) and
  `docs/report_data.json` (120 KB; SHA-256 c4d1f3cce76c8a9fbbdabe01ae44c6f5a6139c83e772461cf8124b1a627ab10f)
  — assembled by `scripts/assemble_campaign_data.py` /
  `assemble_report_data.py` from the run records + evaluations above.
- `cinematic/code/*.py` (7 files) + render configs + inference logs;
  `logs/` session logs; `baseline_repro/` text records.

## Credentials — never committed

`.tng_api_key` and `.env` are excluded by repository security policy and
are not inventoried here by design.
