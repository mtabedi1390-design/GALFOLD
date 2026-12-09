# GALFOLD

GALFOLD studies probabilistic inference of plausible three-dimensional stellar
structure from incomplete two-dimensional information. Simulation mass fields
and their projections are intrinsic mass representations; they are not
luminosity maps or telescope observations.

## Current implementation status

- Phase 0.3 ellipsoidal estimator comparison: standalone script with synthetic
  regression tests. Canonical TNG50 production execution is pending.
- Phase 1 foundation: in active development. See
  [`docs/CURRENT_PROJECT_STATUS.md`](docs/CURRENT_PROJECT_STATUS.md).
- `projection.py` implements a Level 1 geometric projection of particle mass.
  It applies no stellar-population, dust, PSF, detector, or noise model.

## Development setup

```bash
python -m pip install -e '.[test,tng]'
python -m pytest -q
```

The TNG extra supplies HDF5 support. Raw simulation files and generated
scientific data products must remain outside Git. See `AGENTS.md` and the TNG
runbook for provenance, read-only input, and production-run requirements.
