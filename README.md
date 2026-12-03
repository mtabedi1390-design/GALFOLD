# GALFOLD

**Probabilistic 3D galaxy reconstruction from incomplete astronomical observations**

GALFOLD is an independent research project at the intersection of computational astrophysics, inverse problems, and scientific machine learning. Its long-term objective is to infer physically plausible three-dimensional galaxy structure from projected, incomplete observations while representing the ambiguity and uncertainty inherent in the reconstruction problem.

> **Research status:** GALFOLD is in its computational-foundation and methodology-validation stage. The current work establishes simulation-grounded data extraction, numerical checks, and geometric analysis. The end-to-end neural 2D-to-3D reconstruction model is a research objective, not a completed result.

## The research problem

A telescope records a projection of a galaxy rather than its complete three-dimensional stellar distribution. Distinct intrinsic structures can produce similar projected observations, so the inverse problem is generally non-unique.

GALFOLD investigates the conditional inference problem

\[
P(G_{3D} \mid I_{\lambda_1}, I_{\lambda_2}, \ldots, S, K, z, \mathcal{P}),
\]

where \(G_{3D}\) denotes the latent three-dimensional galaxy structure, \(I_\lambda\) are multi-band images, \(S\) represents spectroscopic information, \(K\) represents kinematic information, \(z\) is redshift, and \(\mathcal{P}\) denotes physical priors.

The intended output is not one overconfident reconstruction. It is a distribution over plausible structures, accompanied by uncertainty estimates and tests of consistency with the observations.

## Current computational foundation

The initial reference case uses the **IllustrisTNG TNG50-1 simulation**, snapshot 99, Subhalo 503987.

The extraction and preprocessing pipeline has established the following reference results:

| Quantity | Verified result |
|---|---:|
| Genuine stellar particles extracted | 1,073,719 |
| Stellar half-mass radius (physical) | 3.2259 kpc |
| Stellar mass from particle sum (physical) | \(6.1313 \times 10^{10}\ M_\odot\) |
| Relative particle-sum/catalog mass discrepancy | \(4.22 \times 10^{-8}\) |

The selected PartType4 sample contains genuine stars; no wind particles were included in this reference extraction.

### Multi-scale 3D density fields

Cloud-in-Cell (CIC) deposition has been tested at two spatial scales:

| Grid | Dimensions | Half-width | Particle retention |
|---|---:|---:|---:|
| CORE | \(128^3\) | \(5 R_{1/2}\) | 96.3423% |
| EXTENDED | \(256^3\) | \(50 R_{1/2}\) | 99.9315% |

For the selected particles deposited into each grid, the measured mass-deposition errors were approximately \(2.2 \times 10^{-16}\) (CORE) and \(1.5 \times 10^{-15}\) (EXTENDED). Spatial retention and deposition mass conservation are tracked separately; mass outside a crop is not silently treated as if it were deposited.

### Geometric methodology

The project includes analysis of radial structure, projected distributions, principal axes, and iterative ellipsoidal shape estimation. A dedicated comparison branch contains the estimator-comparison implementation, tests, and methodological notes:

- [Estimator comparison branch](https://github.com/mtabedi1390-design/GALFOLD/tree/phase-0.3/ellipsoidal-comparison)
- [Analysis script](https://github.com/mtabedi1390-design/GALFOLD/blob/phase-0.3/ellipsoidal-comparison/scripts/analysis/compare_ellipsoidal_estimators.py)
- [Tests](https://github.com/mtabedi1390-design/GALFOLD/blob/phase-0.3/ellipsoidal-comparison/tests/test_ellipsoidal_estimators.py)
- [Methodology notes](https://github.com/mtabedi1390-design/GALFOLD/blob/phase-0.3/ellipsoidal-comparison/docs/methodology/ellipsoidal-estimator-comparison.md)

These numerical and geometric components are foundation work. They do not, by themselves, demonstrate successful recovery of a galaxy's full 3D structure from telescope images.

## Research direction

The planned development is organized into linked stages:

1. **Simulation-grounded data foundation** — consistent adapters, units, provenance, quality checks, and reproducible galaxy-level datasets.
2. **Multi-simulation coverage** — combine high-resolution structural references from IllustrisTNG with varied CAMELS realizations; assess resolution and model differences rather than treating all simulations as interchangeable.
3. **Synthetic observation pipeline** — generate multi-band observations from simulated galaxies while progressively modeling stellar populations, dust, projection, filters, PSF, noise, and instrumental effects.
4. **2D-to-3D baseline** — establish reproducible benchmarks before introducing more complex architectures.
5. **Geometric and relational learning** — investigate 3D representations and rotation-equivariant methods such as E(3)/SE(3)-equivariant networks.
6. **Probabilistic reconstruction** — produce multiple plausible volumetric reconstructions and quantify uncertainty.
7. **Scientific validation** — evaluate spatial density, morphology, mass profiles, forward-projection consistency, calibration, and generalization to held-out simulations.

## Evaluation principles

GALFOLD is designed around several safeguards:

- Split data by simulation realization and galaxy identity to prevent leakage between training and evaluation. Multiple projections of the same galaxy must remain in the same split.
- Keep stellar mass distinct from luminosity. A mass-density projection is not a telescope image.
- Track material outside spatial crops and report resolution limitations.
- Treat near-degenerate principal axes with care; their orientations can be unstable even when shape ratios are stable.
- Distinguish numerical convergence from physical validity.
- Use kinematics and/or lensing when attempting to infer components that stellar images alone cannot constrain, such as dark matter.

## Data and compute strategy

- **IllustrisTNG:** [Project and data access](https://www.tng-project.org/) — high-resolution simulation data for structural reference and validation.
- **CAMELS:** [Project](https://camels.readthedocs.io/) — diverse simulation realizations for testing sensitivity to initial conditions and astrophysical/cosmological parameters.
- **Code:** Python-based scientific computing and machine-learning tools are being developed around reproducible preprocessing and evaluation.

Large simulation data and derived scientific artifacts are intentionally not committed to this repository. Their provenance, metadata, and reproducible processing procedures should be documented separately.

## Collaboration and contact

GALFOLD is an actively developing independent research project. Feedback on simulation-based inference, geometric deep learning, differentiable rendering, and uncertainty-aware reconstruction is welcome.

- GitHub profile: https://github.com/mtabedi1390-design
- Repository: https://github.com/mtabedi1390-design/GALFOLD

---

**Scientific scope note:** This repository documents the current computational foundation and research plan. It does not claim a completed end-to-end reconstruction model, peer-reviewed publication, or validated performance on real telescope observations.
