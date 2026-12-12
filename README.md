# GALFOLD

**Reconstructing three-dimensional stellar structure from projected galaxy observations.**

GALFOLD is an independent computational-astrophysics research project. It studies a difficult inverse problem: a telescope records a two-dimensional projection of a galaxy, while the underlying stellar distribution is three-dimensional. The project asks what can be recovered from incomplete images, what remains ambiguous, and how uncertainty should be reported.

The aim is not to produce a plausible-looking volume at any cost. A reconstruction must be tested by projecting it back into the observation space and comparing it with simulation ground truth.

## Research question

For a galaxy with intrinsic stellar distribution \(G\), an idealized image is a line-of-sight projection. Real observations add wavelength-dependent emission, instrumental response, and noise. In schematic form,

\[
I_\lambda^{\rm obs}(x,y)=
\mathcal{N}_\lambda\!\left[
\mathrm{PSF}_\lambda *
\int j_\lambda(x,y,\ell)\,d\ell
\right]+\epsilon_\lambda(x,y).
\]

Different three-dimensional systems can produce similar projected images. GALFOLD therefore treats reconstruction as an inference problem, with physical assumptions and uncertainty made explicit:

\[
p(G_{3D}\mid I_{\lambda_1},\ldots,I_{\lambda_n},\text{auxiliary constraints}).
\]

The scientific question is how much information the observations actually contain—not whether a model can generate a convincing image.

## Current status

The repository contains a tested software foundation and geometric-analysis work. It does **not** yet contain a trained 2D-to-3D reconstruction model or a validated reconstruction result.

| Component | Current state |
|---|---|
| TNG50 reference-object extraction | Previously audited for one reference galaxy; production files remain outside Git |
| Ellipsoidal shape estimators | A/B/C implementation and synthetic regression tests included; canonical TNG rerun remains pending |
| Particle schema and provenance checks | Implemented |
| Read-only HDF5 adapter | Implemented for the project's canonical catalog format; not a general raw-TNG reader |
| Galaxy-level data splits | Implemented with overlap checks |
| Intrinsic stellar-mass projection | Initial implementation with crop and mass accounting |
| Synthetic Plummer projection pilot | Implemented |
| Instrument-aware mock observations | Not implemented |
| Neural reconstruction and uncertainty calibration | Not implemented |
| Validation on real telescope observations | Not performed |

The full package CI passed **53 tests on each of Python 3.10, 3.11, and 3.12** on the integrated `main` revision. These are software tests, not evidence of scientific validity on production simulation data. Check the [CI history](https://github.com/mtabedi1390-design/GALFOLD/actions/workflows/ci.yml) for the commit being evaluated.

## Simulation reference

The initial reference case is IllustrisTNG **TNG50-1, snapshot 99, subhalo 503987**.

Previously audited extraction values:

- 1,073,719 genuine stellar PartType4 particles.
- Stellar mass from the particle sum: approximately \(6.13\times10^{10}\,M_\odot\).
- Physical stellar half-mass radius: approximately 3.226 kpc.
- Particle-sum/catalog mass discrepancy: approximately \(4.22\times10^{-8}\).

These are historical audit values, not a claim that the production pipeline has just been rerun. The canonical HDF5 files and derived density fields are not stored in this repository. Their manifests and checksums must be checked in the authorized TNG environment before reuse.

## Method

The work is deliberately staged:

1. Establish particle identity, units, coordinate conventions, and mass accounting.
2. Characterize geometry and compare estimators against controlled synthetic cases.
3. Generate multiple views while keeping all views of a galaxy in the same data split.
4. Add stellar-population, dust, bandpass, PSF, and noise effects before calling a projection an observational mock.
5. Establish simple deprojection baselines and a benchmark protocol.
6. Evaluate probabilistic models on held-out galaxies, including uncertainty calibration and failure cases.

A stellar-mass projection is not a telescope image. A numerically converged estimator is not automatically physically correct. A 2D image alone does not uniquely determine every 3D component.

## Repository layout

- `src/galfold/` — schemas, HDF5 adapter, data splits, and projection code.
- `scripts/analysis/` — ellipsoidal-estimator comparison.
- `scripts/experiments/` — reproducible synthetic projection pilot.
- `tests/` — numerical and software-contract tests.
- `docs/` — methodology, data procedures, project state, and execution safeguards.
- `.codex/` — optional task-specific Codex profiles.

Large simulation files, derived HDF5 products, model weights, and experiment arrays belong outside Git.

## Run the software tests

Python 3.10 or newer:

```bash
python -m pip install -e ".[test,tng]"
python -m pytest -q
```

Run the synthetic projection pilot:

```bash
python scripts/experiments/run_synthetic_projection_pilot.py \
  --output-dir results/experiments/plummer-pilot-001 \
  --seed 20261209 \
  --particles 100000
```

The pilot uses a synthetic Plummer distribution and projects intrinsic stellar mass. It is not a telescope simulation, a TNG production run, or a reconstruction model.

## Selected references and data

- [IllustrisTNG](https://www.tng-project.org/) — simulation data and documentation.
- [CAMELS](https://camels.readthedocs.io/) — complementary simulations for testing variation across realizations and physical parameters.
- [Nelson et al. (2019), TNG50](https://arxiv.org/abs/1902.05554).
- [TNG media library](https://www.tng-project.org/media/) — simulation visualizations.
- [NASA Webb image archive](https://science.nasa.gov/mission/webb/) — observational context.

External images are scientific reference material, not GALFOLD outputs. Any figure generated by this project should identify its input data, processing, and whether it is a simulation, synthetic observation, or model prediction.

## Collaboration

The project is open to technical discussion in computational astrophysics, inverse problems, simulation-based inference, geometric learning, and uncertainty quantification. See [the repository](https://github.com/mtabedi1390-design/GALFOLD) and [the research notes](docs/SCIENTIFIC_METHOD.md).
