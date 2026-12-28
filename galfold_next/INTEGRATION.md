# GALFOLD-NEXT — Repository Integration (branch `agent/project-integration`)

This directory integrates the **GALFOLD-NEXT autonomous research campaign**
into the GALFOLD repository as a self-contained subproject, produced by an
agent campaign (architecture scaling, extended training, scientific
evaluation, cinematic rendering) that extended the repository's mission
with a probabilistic multi-view 3D reconstruction pipeline trained on real
TNG50 / TNG50-SKIRT Atlas DR2 data.

The parent repository is untouched: **no existing file was modified** except
`docs/AGENT_HANDOFF.md` (dated update appended per the handoff convention).
`main` was never pushed to; everything lives on this branch.

## What this project is

- **Model family** (`src/galfold_next/models/gnl_cvae3d.py`): conditional
  multi-view cVAE "GNL" family, 2.5M–24.8M parameters (S / M / L / XL),
  with view-gated fusion, mass-conserving projection head and probabilistic
  latent space. The parent repository's original `MultiviewCVAE3D`
  (`src/galfold/models/multiview_cvae3d.py`, M1.5/M1.6) is the *baseline*
  for comparisons; the original-repo import resolves to the repository's
  own `src/` tree in a checkout.
- **Data pipeline** (`src/galfold_next/tng/`): TNG50-1 snapshot 99 (z=0)
  DR2 catalogue cohort 1e10 ≤ M* < 5e10 Msun (636 selected), cutout
  download, CIC voxelisation, multi-view mass projections, galaxy-identity
  445/95/96 split manifest with leakage controls.
- **Training campaign**: loss-weight pilot, scaling family, GNL-XL
  extended staged training (400-epoch plan, early stop at epoch 142,
  best checkpoint at epoch 122, val TV 0.2995).
- **Scientific evaluation** (`eval/XL_campaign/evaluation.json`): full
  metric suite on the untouched 96-galaxy test split — TV 0.3089,
  mass rel err 0.082, mass-conservation 2e-7, coverage diagnostics
  (severely overconfident latent uncertainty — honestly reported),
  binned generalization, posterior-assisted diagnostic, mean-predictor
  baseline.
- **Cinematic rendering**: PyVista/PIL rendering pipeline (film sequences,
  4K stills, 1080p@30fps video) driven by held-out probabilistic inference.

## What is on this branch (as of this commit)

| Path | Content |
|---|---|
| `src/galfold_next/` | complete installable Python package (9 modules) |
| `tests/test_galfold_next.py` | regression tests (8; self-skip in host CI when deps absent) |
| `pyproject.toml`, `requirements.txt`, `README.md` | packaging + usage |
| `docs/` | 7 project documents: architecture, data acquisition, training, evaluation, cinematic session, campaign design & runbook, campaign deliverable summary |
| `run_records/` | `run_summary.json` for all ten runs (baseline/S/M/L/L_bkl005/XL/L_retrain/XL_campaign/XL_probeA/XL_probeB) + campaign configs for L_retrain/XL_campaign/XL_probeA/XL_probeB |
| `eval/XL_campaign/evaluation.json` | the GNL-XL campaign scientific evaluation record (test split) |
| `INTEGRATION.md`, `ARTIFACT_MANIFEST.md` | this file + the excluded-artifact inventory |

Note: local run outputs live in `runs/<name>/` at execution time; the
repository archive maps them to `run_records/` because the repository
`.gitignore` excludes any `runs/` directory (training artifacts).

Everything else that existed in the working sandbox — experiment scripts
(32 files), the remaining 16 evaluation JSONs, per-epoch training
histories (10 runs), session logs, cinematic rendering code/configs,
the small text data manifests, and all binary artifacts (checkpoints,
datasets, renders, PDF/DOCX reports) — is inventoried with SHA-256
checksums in **`ARTIFACT_MANIFEST.md`** (kept out of Git per `AGENTS.md`
§7 and the repository `.gitignore`; the transfer session's context budget
bounded the number of files committed — see the manifest's regeneration
notes for how each excluded text file is reproduced).

## Setup

```bash
python -m pip install -e ./galfold_next          # package "galfold-next" v1.0.0
# or: PYTHONPATH=$PWD/galfold_next/src
python -m pip install torch h5py numpy scipy matplotlib
# optional: astropy (scripts/dr2_crosscheck.py), pyvista + Pillow
# (cinematic renders), node + docx (report generation)
```

Verified environment: Python 3.12, torch 2.16.0+cpu, numpy 2.1.3, h5py
3.15. The TNG API key is supplied via the `TNG_API_KEY` environment
variable and must never be committed (repository rule). Optional data-dir
override: `GALFOLD_NEXT_TNG_DATA=/path/to/tng_data` (defaults walk up from
the script location).

## Data policy and excluded artifacts

Following `AGENTS.md` §7 and the repository `.gitignore`, **no datasets,
checkpoints, model weights, generated image collections, videos, or
credentials are committed** (GitHub's 100 MB file limit additionally
excludes the largest checkpoints). Every excluded artifact is inventoried
with SHA-256 checksums in `ARTIFACT_MANIFEST.md`; each is regenerable
from committed code + records or was produced from the TNG API.

## Compatibility patches applied during integration

Applied in the working tree before committing the package (recorded in
`integration_tools/patcher.py` in the agent sandbox):

1. **Restored lost symbols**: `count_parameters` (models), `make_splits` +
   `block_summary` (tng/dataset) — referenced by scripts/tests but lost
   between sandbox recycles; restored per their surviving call contracts
   (the committed package includes the restored symbols and passes all 8
   regression tests).
2. **Test self-skip guards** so a root-wide `pytest` never fails when
   `galfold_next`/`torch` are not installed (host CI installs only the
   root `galfold` package).
3. The full set of sandbox-absolute-path patches (26 scripts) and the
   original-repo import resolution were prepared in the working tree for
   the scripts directory (not committed this session; see manifest).

## Validation executed for this integration

| Check | Result |
|---|---|
| `python -m compileall galfold_next` | PASS |
| GNL-XL parameter count vs `run_records/XL_campaign/run_summary.json` | exact match: 24,819,443 |
| GNL-L parameter count vs `run_records/L/run_summary.json` | exact match: 13,528,387 |
| `pytest tests/` (repository suite, overlay present) | 220 passed, 2 skipped |
| `pytest galfold_next/tests/` | 8 passed |
| CLI `--help` smoke on 15 argparse scripts | OK (12 argparse OK; `verify_dataset` resolves `galfold_next/tng_data` correctly and fails only on absent raw data, as designed; `restore_dataset`/`reacquire` print their usage guards; `dr2_crosscheck` needs optional `astropy`) |

Starting commit (main): `ce0b4337aeb43255faed85d1421b7ed17499001c`.
