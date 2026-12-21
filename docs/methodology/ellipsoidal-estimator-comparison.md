# GALFOLD Phase 0.3 — Ellipsoidal Estimator Comparison (Methodology)

**Status (12 December 2026):** The Phase 0.3 estimator implementation and
its Phase 0.3.3 repairs are included in the default-branch integration
candidate. The historical Phase 0.3 GitHub Actions run passed **24/24**
synthetic regression tests on commit
`e5414ccd463265735e049b2fdaa1113ac3937cf5`. The full-project CI must be
checked on the exact integrated `main` SHA. The canonical TNG50 production
experiment has **not** been established by these synthetic tests. Variant A historical baseline values
are quoted from cell 13 of `Untitled.ipynb` and remain the reproduction-gate
reference; they are not presented as a fresh run.

**Repository branch:** `main` (after integration is accepted)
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

A mandatory **Variant A reproduction gate** runs first: Variant A must reproduce
the historical cell-13 results (exact particle counts and iteration counts,
b/a and c/a within 1e-6) for all six apertures before Variants B or C are
executed. If the gate fails, B and C are NOT executed and a gate diagnostic
artifact is written.

> **Revision (21 December 2026).** The gate previously compared against a
> four-decimal reference at `GATE_TOL = 5e-5`. The notebook records its
> summary table with `display(summary.round(6))`, so the reference is known
> to six decimals; `docs/audits/PHASE_0_M1_RECOVERY_AUDIT.md` §3.1 verified
> those values as observed output and confirmed the gate passing at `1e-6`.
> The tolerance now matches the recorded precision.

---

## 2. Common mathematical contract (identical across all variants)

- Input: all genuine stellar particles from
  `canonical_v1.h5` (`Coordinates_physical_kpc`, `Masses_Msun`); the canonical
  particle count is 1073719 and is enforced as a hard contract — execution
  stops before estimation if it does not match.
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
- Centre-stability tolerance (Variant C): `CENTER_TOL = TOL = 1e-5`; centre
  converged when `center_disp / R <= CENTER_TOL`.
- Gate tolerance: `GATE_TOL = 1e-6` on b/a and c/a vs the six-decimal
  historical reference (see the revision note in section 1).

---

## 3. Variants

| Variant | Centering of selection | Tensor centre | Convergence rule |
|---|---|---|---|
| **A — Legacy** | Catalog position (origin), fixed | Selected-particle centroid | `delta < TOL` AND `count_t == count_{t-1}` (historical) |
| **B — Fixed-centre + mask** | Catalog position (origin), fixed | Selected-particle centroid | `delta < TOL` AND `mask_t == mask_{t-1}` |
| **C — Recentred + mask** | Iterated mass-weighted centroid | Selected-particle centroid | `delta < TOL` AND `mask_t == mask_{t-1}` AND `center_disp/R <= TOL` |

- Variants A and B keep the selection ellipsoid centred on the original catalog
  position; only the stopping criterion differs (count vs. mask). This isolates
  the effect of correcting the stopping criterion.
- Variant C additionally recentres the ellipsoid on the iterated centroid each
  iteration. The original `xyz` array is never mutated in place; an explicit
  centre vector in the catalog-centred frame is maintained and fed forward.
- Variant C does NOT terminate on its initial spherical selection merely
  because the initial mask equals the first iteration's mask: centre stability
  (`center_disp / R <= TOL`) must also hold, preventing premature convergence
  when the centroid has moved substantially.

---

## 4. Convergence semantics (distinct fields)

| Field | Meaning |
|---|---|
| `axis_ratio_converged` | `delta < TOL` at terminal iteration |
| `count_stable_converged` | particle-count equality at terminal iteration |
| `membership_converged` | exact Boolean mask equality (B/C); `None` for A |
| `center_converged` | `center_disp / R <= TOL` (C); `None` for A/B |
| `cycle_detected` | non-adjacent mask recurrence observed |
| `converged` | overall convergence per variant's rule |

- **Variant A:** preserves the historical count-based stopping rule. Membership
  convergence is explicitly **not** claimed (reported as `None`); count
  stability is reported separately.
- **Variant B:** requires axis-ratio tolerance and exact Boolean mask equality.
- **Variant C:** requires axis-ratio tolerance, exact Boolean mask equality,
  **and** centre stability.

---

## 5. Membership and cycle diagnostics (Variants B and C)

Equal particle counts are NOT sufficient for stable membership. We track:

- `mask_equal = np.array_equal(current_mask, previous_mask)`
- `Jaccard = |A ∩ B| / |A ∪ B|`
- `entering = |~previous & current|`, `leaving = |previous & ~current|`
- `change_fraction = (entering + leaving) / |previous|`

**Cycle detection:** a history of previously observed membership masks is
maintained. A **non-adjacent recurrence** of a previously seen mask (e.g.,
A → B → A) sets `cycle_detected = True` (persistent; never erased) and
terminates the B/C run as non-converged. Adjacent identical masks are normal
convergence, not cycles. Variant A preserves its historical stopping rule;
cycle diagnostics do not alter it.

---

## 6. Variant A reproduction gate

Executed first, before B or C:

1. Run Variant A for all six apertures.
2. Compare each result to the historical cell-13 reference:
   - particle count `N` — exact match,
   - iteration count — exact match,
   - `b/a` and `c/a` — within `GATE_TOL = 1e-6`.
3. If **any** aperture fails: STOP. Do not execute B or C. Print a detailed
   mismatch report and write `ellipsoidal_comparison_gate.json`.
4. If all pass: execute Variants B and C.

Historical reference (cell 13 of `Untitled.ipynb`, `display(summary.round(6))`
table; six-decimal values verified in
`docs/audits/PHASE_0_M1_RECOVERY_AUDIT.md` §3.1):

| Rhalf factor | N | b/a | c/a | Iterations |
|---|---|---|---|---|
| 1 | 575540 | 0.454728 | 0.320712 | 16 |
| 2 | 835705 | 0.654349 | 0.242951 | 22 |
| 5 | 1026534 | 0.959102 | 0.323840 | 9 |
| 10 | 1048448 | 0.961870 | 0.422024 | 7 |
| 20 | 1062599 | 0.670145 | 0.372519 | 22 |
| 50 | 1072638 | 0.804787 | 0.401956 | 6 |

---

## 7. Output contract (TNG JupyterLab)

Run:

```
python scripts/analysis/compare_ellipsoidal_estimators.py \
  --input /home/tnguser/galfold/data/processed/TNG50-1_snap099_subhalo503987_canonical_v1.h5 \
  --output-dir /home/tnguser/galfold/results/diagnostics/phase_0_3_ellipsoidal_comparison \
  --rhalf-kpc 3.2259019244058598
```

Outputs (new directory, never overwrites existing, never touches inputs):
- `ellipsoidal_comparison_summary.csv` — 18 rows (6 apertures × 3 variants),
  produced only after the Variant A gate passes.
- `ellipsoidal_comparison_iterations.csv` — per-iteration diagnostics.
- `ellipsoidal_comparison_metadata.json` — input path, SHA-256, schema,
  tolerances, gate outcome, variant descriptions.
- `ellipsoidal_comparison_gate.json` — gate diagnostic (always written).
- `ellipsoidal_comparison_report.md` — human-readable report.

On gate failure, the summary contains only Variant A rows; no B/C rows are
generated.

---

## 8. Expected runtime and memory (conservative)

- Input: ~1.07M particles × (3 coords + 1 mass) float64 ≈ 35 MB.
- Per (aperture, variant) run: ≤100 iterations, each a 3×3 eigendecomposition
  and O(N) selection — milliseconds to low seconds.
- All 18 runs: well under a minute on a single core; trivially parallelizable
  across apertures/variants but parallelism is not required and is not used.
- Memory: dominated by input arrays plus a few boolean masks (~1 MB each);
  well under 1 GB.

---

## 9. Files changed (integrated into `main` after review)

| File | Purpose |
|---|---|
| `scripts/analysis/compare_ellipsoidal_estimators.py` | Standalone CLI implementing Variants A/B/C, Variant A gate, input validation, SHA-256, outputs. |
| `tests/test_ellipsoidal_estimators.py` | Synthetic unit tests (numpy) for the numerical core, including gate, centroid, final-state, cycle-detection, and contract tests. |
| `docs/methodology/ellipsoidal-estimator-comparison.md` | This document. |

**Not modified:** `Untitled.ipynb`, `main`, any historical diagnostic CSV/PNG, any HDF5/simulation data.

---

## 10. Known limitations / unresolved

- The 24-test synthetic suite is executed by GitHub Actions with NumPy, h5py,
  and pytest. These tests validate software contracts and synthetic behavior;
  they do not validate the estimator on the canonical galaxy.
- The production TNG50 experiment still requires the canonical HDF5 file in
  TNG JupyterLab. The GitHub Actions runner does not have access to that
  private simulation filesystem.
- Variant B/C scientific results are not yet available; no estimator is
  selected as the documented ground truth until the Variant A reproduction
  gate passes on the real canonical input and B/C are executed.
- The historical Variant A baseline (cell 13) is preserved as-is and quoted,
  not recomputed by the synthetic test suite.
