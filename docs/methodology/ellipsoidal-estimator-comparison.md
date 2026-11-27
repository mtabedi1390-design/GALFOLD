# GALFOLD Phase 0.3 — Ellipsoidal Estimator Comparison (Methodology)

**Status:** Design + implementation. Numerical results (Variants B/C) have NOT
been run against the real TNG data. Variant A historical baseline values are
quoted from cell 13 of `Untitled.ipynb` only.

**Repository branch:** `phase-0.3/ellipsoidal-comparison`
**Implementation:** `scripts/analysis/compare_ellipsoidal_estimators.py`
**Tests:** `tests/test_ellipsoidal_estimators.py`

---

## 1. Purpose

Establish a traceable, numerically controlled morphology baseline by comparing
three ellipsoidal shape estimators on the same canonical TNG50-1 galaxy
(snapshot 99, subhalo 503987). This feeds the larger GALFOLD objective:
probabilistic reconstruction of 3-D galaxy structure from incomplete 2-D
observations.

Two methodological questions from Phase 0.2 drive this comparison:
1. Is the selection ellipsoid recentred each iteration, or fixed at the catalog
   position while only the tensor uses the selected centroid?
2. Is convergence judged by particle-count equality or by exact Boolean
   membership-mask equality?

---

## 2. Common mathematical contract (identical across all variants)

- Input: all genuine stellar particles from
  `canonical_v1.h5` (`Coordinates_physical_kpc`, `Masses_Msun`); 1,073,719
  particles; total mass ≈ 6.131254e10 Msun.
- Units: coordinates in kpc, masses in Msun.
- Half-mass radius: `Rhalf = 3.2259019244058598 kpc` (catalog value).
- Apertures: `R = factor × Rhalf`, factors `[1, 2, 5, 10, 20, 50]`.
- Volume-equivalent radius convention:
  `a = R / (q·s)^(1/3)`, `b = q·a`, `c = s·a`.
- Covariance: `tensor = (dxᵀ @ (dx·m)) / Σm`, mass-weighted about the selected
  centroid.
- Spectral decomposition: `numpy.linalg.eigh`, eigenvalues sorted descending
  (`λ₀ ≥ λ₁ ≥ λ₂ ≥ 0`), tiny negatives clamped to 0, right-handed frame
  (`det(eigenvectors) ≥ 0`, flip minor axis otherwise).
- Axis ratios: `q = b/a = sqrt(λ₁/λ₀)`, `s = c/a = sqrt(λ₂/λ₀)`.
- Tolerances: `TOL = 1e-5`, `MAX_ITER = 100`, `MIN_PARTICLES = 100`.
- Degeneracy diagnostic threshold: `DEGENERACY_GAP_TOL = 1e-3` (numerical, not
  a universal physical criterion).

---

## 3. Variants

| Variant | Centering of selection | Tensor centre | Convergence rule |
|---|---|---|---|
| **A — Legacy** | Catalog position (origin), fixed | Selected-particle centroid | `delta < TOL` AND `count_t == count_{t-1}` |
| **B — Fixed-centre + mask** | Catalog position (origin), fixed | Selected-particle centroid | `delta < TOL` AND `mask_t == mask_{t-1}` |
| **C — Recentred + mask** | Iterated mass-weighted centroid | Selected-particle centroid | `delta < TOL` AND `mask_t == mask_{t-1}` |

- Variants A and B keep the selection ellipsoid centred on the original catalog
  position; only the stopping criterion differs (count vs. mask). This isolates
  the effect of correcting the stopping criterion.
- Variant C additionally recentres the ellipsoid on the iterated centroid each
  iteration. The original `xyz` array is never mutated in place; an explicit
  centre vector in the catalog-centred frame is maintained and fed forward.

---

## 4. Membership and cycle diagnostics (Variants B and C)

Equal particle counts are NOT sufficient for stable membership. We track:

- `mask_equal = np.array_equal(current_mask, previous_mask)`
- `Jaccard = |A ∩ B| / |A ∪ B|`
- `entering = |~previous & current|`, `leaving = |previous & ~current|`
- `change_fraction = (entering + leaving) / |previous|`
- Cycle detection: non-adjacent recurrence of a previously seen Boolean mask
  (oscillation) is flagged; non-convergence is reported rather than silently
  accepting count stability.
- Orientation diagnostics: major/intermediate/minor axis alignment between
  successive iterations, major+intermediate subspace-projector change, and
  relative eigenvalue gaps `gap01 = (λ₀−λ₁)/λ₀`, `gap12 = (λ₁−λ₂)/λ₁`.

Near-degenerate eigenvalues (small gaps) make major/intermediate axis
orientation numerically unstable; those are not claimed as physically well
determined.

---

## 5. Output contract (TNG JupyterLab)

Run:

```
python scripts/analysis/compare_ellipsoidal_estimators.py \
  --input /home/tnguser/galfold/data/processed/TNG50-1_snap099_subhalo503987_canonical_v1.h5 \
  --output-dir /home/tnguser/galfold/results/diagnostics/phase_0_3_ellipsoidal_comparison \
  --rhalf-kpc 3.2259019244058598
```

Outputs (new directory, never overwrites existing, never touches inputs):
- `ellipsoidal_comparison_summary.csv` — 18 rows (6 apertures × 3 variants).
- `ellipsoidal_comparison_iterations.csv` — per-iteration diagnostics.
- `ellipsoidal_comparison_metadata.json` — input path, SHA-256, schema,
  tolerances, variant descriptions.
- `ellipsoidal_comparison_report.md` — human-readable report.

The Variant A reproduction gate must pass (reproduce the six cell-13 baseline
rows: N, b/a, c/a, iterations) before B/C results are trusted.

---

## 6. Expected runtime and memory (conservative)

- Input: ~1.07M particles × (3 coords + 1 mass) float64 ≈ 35 MB.
- Per (aperture, variant) run: ≤100 iterations, each a 3×3 eigendecomposition
  and O(N) selection — milliseconds to low seconds.
- All 18 runs: well under a minute on a single core; trivially parallelizable
  across apertures/variants but parallelism is not required and is not used.
- Memory: dominated by input arrays plus a few boolean masks (~1 MB each);
  well under 1 GB.

---

## 7. Files changed (branch `phase-0.3/ellipsoidal-comparison`)

| File | Purpose |
|---|---|
| `scripts/analysis/compare_ellipsoidal_estimators.py` | Standalone CLI implementing Variants A/B/C, input validation, SHA-256, outputs. |
| `tests/test_ellipsoidal_estimators.py` | Synthetic unit tests (numpy) for the numerical core. |
| `docs/methodology/ellipsoidal-estimator-comparison.md` | This document. |

**Not modified:** `Untitled.ipynb`, `main`, any historical diagnostic CSV/PNG, any HDF5/simulation data.

---

## 8. Known limitations / unresolved

- Cannot execute here: this sandbox lacks NumPy/h5py/pytest and the TNG HDF5
  file. Syntax of all new files is verified; execution and synthetic tests
  must run in TNG JupyterLab.
- Variant B/C results are not yet available; no estimator is selected as the
  documented ground truth until the A-reproduction gate passes and B/C are run.
- The historical Variant A baseline (cell 13) is preserved as-is and quoted,
  not recomputed, in this environment.
