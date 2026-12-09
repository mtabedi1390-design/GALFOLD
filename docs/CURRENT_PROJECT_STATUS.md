# GALFOLD Current Project Status

Updated: 2026-12-09

## Repository

- Branch: `codex/agent-foundation`
- Starting HEAD for this work: `228c540bb082c2d5c1be8e80aae62dcca12d98dd`
- Work is local and uncommitted; no push or merge was performed.

## Verified

- Existing Phase 0.3 synthetic suite: 24 passed, 0 failed, 0 skipped on
  Python 3.10.7, NumPy 2.2.6, h5py 3.16.0, pytest 9.1.1.
- GitHub Actions run 7 for the documented Phase 0.3 commit completed
  successfully. This is synthetic software validation only.
- Local environment provides Python scientific packages and CPU execution.
- No TNG Lab, Jupyter, Colab, Kaggle, or usable SSH execution route is exposed.

## Implemented in current work

- Level 1 projection of physical stellar particle masses to a 2D pixel grid.
- Seeded SO(3) rotation sampling.
- Separate input, in-grid, out-of-grid, and deposited mass accounting.
- Versioned canonical particle catalog and provenance validation.
- Deterministic stable-identity split manifests with temporal grouping policy
  and cross-split overlap assertions.
- Synthetic Plummer projection pilot with a machine-readable manifest.
- Package metadata for editable installation and test discovery.
- Full local synthetic suite: 40 passed, 0 failed, exit 0. These are synthetic
  software checks, not canonical-data validation.

## Blocked / not yet implemented

- Canonical TNG50 input metadata and provenance validation and production run:
  blocked pending a usable authorized TNG Lab route and inspection of the
  canonical input.
- CAMELS access and adapter: not yet verified or implemented.
- Instrument-aware and astrophysically realistic observations: not yet
  implemented.
- Probabilistic GALFOLD model, training/evaluation, and held-out-galaxy results:
  not yet implemented.
- Read-only HDF5/TNG adapter is in progress.

## Next actions

1. Review the schema/split and HDF5 adapter contracts and tests.
2. Run an end-to-end schema → projection pilot and retain configuration and
   evidence (pilot executed; repeat after adapter integration).
3. Extend deterministic scientific tests and preserve Phase 0.3 regression
   behavior.
4. Resume TNG production validation when an authorized TNG Lab session or
   working connection is exposed.
