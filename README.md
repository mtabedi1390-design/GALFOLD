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

## Seeking AI model and coding-agent credits

GALFOLD is seeking **in-kind LLM/API credits and coding-agent execution credits** for a controlled 90-day research and software-development pilot. The request is for model inference, multi-model review, and agent work units—not GPU rental, hardware, or cloud storage.

The provisional support target is up to **USD 5,000 equivalent** in provider-native credits. This is a requested ceiling, not a measured consumption forecast; usage will be benchmarked and reported before any expansion request.

Credits would support scientific reasoning, bounded code implementation, regression-test development, independent technical review, and source-backed research synthesis. Every agent task will have acceptance criteria, usage metering, and human review. The project will not describe its multi-agent workflow as production-autonomous until that capability is implemented and tested.

- [AI model and agent credits support brief](docs/AI_CREDITS_SUPPORT_BRIEF.md)
- [90-day AI-agent credit and metering plan](docs/AI_AGENT_CREDIT_PLAN.md)
- [Grant-readiness checklist and outstanding owner decisions](docs/GRANT_READINESS.md)
- [Public research overview and visual atlas](https://github.com/mtabedi1390-design/GALFOLD/tree/main)

**Current maturity:** simulation-grounded data preparation and synthetic software validation are in progress. The end-to-end probabilistic 2D-to-3D model and validation against real telescope observations are not yet complete. The active Python software foundation is documented on the [development branch](https://github.com/mtabedi1390-design/GALFOLD/tree/codex/agent-foundation).
