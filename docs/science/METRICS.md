# GALFOLD Scientific Metrics

Metric definitions describe measurable quantities; they do not establish that a model or acceptance threshold is implemented. Thresholds must be justified per experiment using resolution, sampling, aperture, and instrument assumptions. No universal 5% threshold is adopted.

## Units and data semantics

- Intrinsic particle coordinates: physical kpc only when source provenance, scale factor, and Hubble convention support the conversion.
- Particle mass and 3D/2D mass density: Msun and Msun per corresponding physical volume/area (record grid spacing and aperture). Do not label these as light or telescope intensity.
- Comoving ckpc/h and Msun/h remain distinct source quantities until explicit conversion with recorded `a`, `h`, and cosmology.
- Projection images in the current Level 1 path represent deposited stellar mass per pixel, not flux.

## Mass accounting

Let source particle masses be `m_i > 0`. Define `M_input = Σ_all m_i`, `M_in = Σ_{i in grid} m_i`, `M_out = Σ_{i out of grid} m_i`, and `M_dep = sum of deposited grid mass`.

- Spatial accounting closure: `ε_spatial = M_input - (M_in + M_out)` (Msun); relative form `|ε_spatial| / M_input` when `M_input > 0`.
- Spatial retention: `f_retained = M_in / M_input`; its denominator is all input particle mass.
- Deposition closure for the implemented method: `ε_dep = M_dep - M_in` (Msun); relative form `|ε_dep| / M_in` when `M_in > 0`.
- For a future actual CIC kernel, `ε_CIC` may name the same deposited-versus-in-grid comparison; do not call histogram deposition CIC.
- Deposition conservation compares deposited mass to in-grid mass, never all input mass when crop loss is possible.
- Numerical acceptance tolerance is declared by the deposition method/test and justified by floating-point accumulation and implementation; no universal threshold is assumed.

**Current implementation method and domain:** `src/galfold/projection.py::project_stellar_mass` uses weighted `numpy.histogram2d` binning, not a cloud-in-cell (CIC) kernel. The projected domain on both axes is half-open, `[lo, hi)`, applied after the declared 3D rotation. The same mask defines `M_in` and selects histogram coordinates and weights: exact `lo` is retained, exact `hi` is out-of-grid, and any particle outside either projected axis is not deposited. Consequently, `M_input ≈ M_in + M_out` and `M_dep ≈ M_in` within the deposition/test's justified floating-point accumulation tolerance. The boundary regression uses `8 * N * eps64 * M_input` for its small synthetic fixture; this is not a universal or production acceptance threshold. For this histogram method call `M_dep - M_in` a deposition closure error, not a CIC-specific error.

## Synthetic closure and forward projection

- Density error: compare reconstructed and known 3D density after declaring grid, units, smoothing/interpolation, mask, and normalization; report absolute and relative errors at multiple resolutions/apertures.
- Mass-weighted spatial error: use explicit normalized mass weights and a declared coordinate metric/aperture.
- Distributional error (e.g. Wasserstein): declare order, metric, normalization, support, and sampling procedure.
- Radial profile error: state center, ellipsoidal/spherical aperture, radial bins, mass normalization, and treatment of empty bins.
- Forward-projection residual: compare a predicted 3D field passed through the declared projection/observation model against its target. Separate intrinsic mass projection from PSF/pixel/noise effects; stochastic comparisons must be noise-aware.
- Synthetic closure acceptance is experiment-specific and derived from particle sampling, discretization, and resolution; no blanket percentage is set.

## Geometry

- Shape tensor: mass-weighted covariance under the exact centering and membership rule specified by the estimator.
- Eigenvalues: report descending order, positivity/negative-roundoff handling, and axis ratios `b/a = sqrt(λ1/λ0)`, `c/a = sqrt(λ2/λ0)` when `λ0 > 0` and eigenvalues are valid.
- Orientation error: compare only when eigenvalue separation makes the relevant eigenspace identifiable; report degeneracy gaps and do not overinterpret nearly degenerate principal directions.
- Convergence status must report axis-ratio, membership/count, center, cycle, and overall criteria separately when applicable.
- Historical Phase 0.3 gate tolerance: `5e-5` for `b/a` and `c/a` against its four-decimal baseline, with exact particle and iteration counts. This is a specific reproduction gate, not a general scientific tolerance.

## Leakage and generalization

- Split identity: stable simulation/run/snapshot/subhalo identity and any predeclared temporal lineage group.
- Overlap metric: count of unique group IDs shared by any two partitions; acceptance is exactly zero.
- Views/augmentations inherit the parent galaxy partition; count each derived sample only after assigning the parent group.
- Generalization metrics must aggregate over held-out galaxies and report per-galaxy distributions/uncertainty, not only projections as independent samples.

## Probabilistic uncertainty (planned)

- Negative log-likelihood and CRPS may be used only when output distributions and target likelihood/sample spaces support them.
- Empirical credible-interval coverage: fraction of held-out truths inside declared posterior intervals, reported by nominal level, galaxy group, spatial scale, and aperture.
- Calibration curves compare nominal and empirical coverage; uncertainty-vs-error diagnostics compare declared posterior spread/confidence with realized held-out 3D errors.
- Local and relative spatial uncertainty need explicit mathematical definitions before metric acceptance.
- Do not call GALFOLD metrics pLDDT or PAE without proving mathematical equivalence.

## Acceptance status

Current metric code/thresholds: not comprehensively implemented. Definitions above are a planning contract. Experiment-specific thresholds and probabilistic metrics remain open decisions documented in `ROADMAP.md`.
