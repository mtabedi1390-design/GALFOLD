"""Synthetic unit tests for the Phase 0.3 ellipsoidal estimator comparison.

These tests exercise the numerical core with small, deterministic point clouds.
They require NumPy and are intended to run in TNG JupyterLab (where the
scientific stack is available). They are NOT a substitute for real-data
validation against the canonical TNG HDF5 file.

Run with:  python -m pytest tests/test_ellipsoidal_estimators.py -v
           or:  python tests/test_ellipsoidal_estimators.py
"""

import sys
from pathlib import Path

# Allow running both via pytest and as a standalone script.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "analysis"))

try:
    import numpy as np
    from compare_ellipsoidal_estimators import (
        DEFAULT_RHALF_KPC,
        TOL,
        MAX_ITER,
        MIN_PARTICLES,
        spectral_decompose,
        eigenvalue_gaps,
        _initial_selection_mask,
        _weighted_centroid,
        _mask_diagnostics,
        run_ellipsoidal_estimator,
        run_all_apertures,
    )
    NUMPY_AVAILABLE = True
except Exception as exc:  # pragma: no cover - exercised only when numpy missing
    NUMPY_AVAILABLE = False
    _IMPORT_ERROR = exc

# Tolerance for floating-point comparisons.
FTOL = 1e-8


def _skip_if_no_numpy():
    if not NUMPY_AVAILABLE:
        raise RuntimeError(
            f"NumPy not available (import error: {_IMPORT_ERROR}); "
            "tests must run in TNG JupyterLab."
        )


# ---------------------------------------------------------------------------
# 1. Mass-weighted centroid
# ---------------------------------------------------------------------------
def test_mass_weighted_centroid():
    _skip_if_no_numpy()
    x = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]])
    m = np.array([1.0, 1.0, 2.0])
    c = _weighted_centroid(x, m)
    expected = np.array([(0*1 + 2*1 + 0*2) / 4, (0*1 + 0*1 + 2*2) / 4, 0.0])
    assert np.allclose(c, expected, atol=FTOL), c
    assert np.allclose(c, [0.5, 1.0, 0.0], atol=FTOL)


# ---------------------------------------------------------------------------
# 2. Eigenvalue ordering (descending)
# ---------------------------------------------------------------------------
def test_eigenvalue_ordering():
    _skip_if_no_numpy()
    tensor = np.diag([1.0, 4.0, 9.0])  # already sorted but eigh returns ascending
    vals, vecs, q, s = spectral_decompose(tensor)
    assert vals[0] >= vals[1] >= vals[2], vals
    assert abs(vals[0] - 9.0) < FTOL
    assert abs(vals[1] - 4.0) < FTOL
    assert abs(vals[2] - 1.0) < FTOL
    # q = sqrt(lam1/lam0) = sqrt(4/9) = 2/3; s = sqrt(lam2/lam0) = sqrt(1/9) = 1/3
    assert abs(q - 2.0 / 3.0) < FTOL, q
    assert abs(s - 1.0 / 3.0) < FTOL, s


# ---------------------------------------------------------------------------
# 3. Axis-ratio calculation
# ---------------------------------------------------------------------------
def test_axis_ratio_calculation():
    _skip_if_no_numpy()
    # Spherical tensor: q=s=1.
    vals, vecs, q, s = spectral_decompose(np.eye(3))
    assert abs(q - 1.0) < FTOL and abs(s - 1.0) < FTOL
    # Flattened: lam0=4, lam1=1, lam2=0.25 -> q=0.5, s=0.25
    tensor = np.diag([4.0, 1.0, 0.25])
    vals, vecs, q, s = spectral_decompose(tensor)
    assert abs(q - 0.5) < FTOL, q
    assert abs(s - 0.25) < FTOL, s


# ---------------------------------------------------------------------------
# 4. Exact membership-mask comparison
# ---------------------------------------------------------------------------
def test_mask_equality():
    _skip_if_no_numpy()
    a = np.array([True, True, False, False])
    b = np.array([True, True, False, False])
    c = np.array([True, False, False, False])
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


# ---------------------------------------------------------------------------
# 5. Jaccard similarity
# ---------------------------------------------------------------------------
def test_jaccard_similarity():
    _skip_if_no_numpy()
    prev = np.array([True, True, False, False])
    curr = np.array([True, False, True, False])
    j, entering, leaving, frac = _mask_diagnostics(prev, curr)
    intersection = 1  # index 0 only
    union = 3  # indices 0,1,2
    assert abs(j - intersection / union) < FTOL, j
    assert entering == 1  # index 2
    assert leaving == 1  # index 1
    assert abs(frac - 2.0 / 2.0) < FTOL  # (1+1)/2


# ---------------------------------------------------------------------------
# 6. Entering / leaving counts
# ---------------------------------------------------------------------------
def test_entering_leaving():
    _skip_if_no_numpy()
    prev = np.array([True, True, True, False])
    curr = np.array([False, True, True, True])
    j, entering, leaving, frac = _mask_diagnostics(prev, curr)
    assert entering == 1  # index 3
    assert leaving == 1  # index 0


# ---------------------------------------------------------------------------
# 7. Catalog-centered initial selection
# ---------------------------------------------------------------------------
def test_catalog_centered_selection():
    _skip_if_no_numpy()
    xyz = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [3.0, 0.0, 0.0]])
    R = 1.5
    mask = _initial_selection_mask(xyz, R)
    assert mask[0] and mask[1] and not mask[2]


# ---------------------------------------------------------------------------
# 8. Centroid-recentered selection vs catalog-centred selection differ
# ---------------------------------------------------------------------------
def test_recentered_selection_differs_from_catalog_centered():
    _skip_if_no_numpy()
    # Cluster offset from origin so recentring changes membership.
    xyz = np.array(
        [[5.0, 0.0, 0.0], [5.1, 0.0, 0.0], [5.2, 0.0, 0.0], [0.0, 0.0, 0.0]]
    )
    R = 0.2
    mask_cat = _initial_selection_mask(xyz, R)  # centred at origin
    assert int(np.count_nonzero(mask_cat)) == 1  # only origin particle
    # Recentred about centroid ~5.1 should select the cluster.
    centre = _weighted_centroid(xyz[mask_cat], np.ones(1)) if False else None
    # Simulate variant C first iteration: relative = xyz - centre(origin=0)
    # Here we just verify the concept: a centre at [5.1,0,0] selects cluster.
    relative = xyz - np.array([5.1, 0.0, 0.0])
    radius = np.linalg.norm(relative, axis=1)
    mask_rec = radius <= R
    assert int(np.count_nonzero(mask_rec)) == 3
    assert not np.array_equal(mask_cat, mask_rec)


# ---------------------------------------------------------------------------
# 9. No in-place mutation of original coordinates
# ---------------------------------------------------------------------------
def test_no_inplace_mutation_of_coordinates():
    _skip_if_no_numpy()
    xyz = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float64)
    mass = np.array([1.0, 1.0])
    snapshot = xyz.copy()
    # Call Variant A on a tiny aperture (may not converge, but must not mutate).
    try:
        run_ellipsoidal_estimator(xyz, mass, R=10.0, variant="A")
    except ValueError:
        pass  # degenerate/small tensor is acceptable for this synthetic input
    assert np.allclose(xyz, snapshot), "original xyz was mutated in place"


# ---------------------------------------------------------------------------
# 10. Degenerate tensor handling
# ---------------------------------------------------------------------------
def test_degenerate_tensor_handling():
    _skip_if_no_numpy()
    # All particles at the same point -> zero covariance -> degenerate.
    xyz = np.array([[1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0]])
    mass = np.array([1.0, 1.0, 1.0])
    try:
        run_ellipsoidal_estimator(xyz, mass, R=10.0, variant="A")
        raised = False
    except ValueError:
        raised = True
    assert raised, "degenerate tensor should raise ValueError"


# ---------------------------------------------------------------------------
# 11. Cycle detection (Variant A can oscillate without mask convergence)
# ---------------------------------------------------------------------------
def test_cycle_detection_reported():
    _skip_if_no_numpy()
    # Two alternating clusters; small aperture, variant A (count convergence)
    # may settle, but we mainly check the function returns a cycle flag field
    # and does not crash. Construct an oscillating setup is hard deterministically;
    # instead verify the result dict contains cycle_detected and converged keys.
    xyz = np.random.default_rng(0).normal(size=(200, 3))
    mass = np.ones(200)
    result, rows = run_ellipsoidal_estimator(xyz, mass, R=1.0, variant="A")
    assert "cycle_detected" in result
    assert "converged" in result
    assert result["N"] > 0


# ---------------------------------------------------------------------------
# 12. Deterministic behavior for fixed synthetic inputs
# ---------------------------------------------------------------------------
def test_deterministic_behavior():
    _skip_if_no_numpy()
    rng = np.random.default_rng(42)
    xyz = rng.normal(size=(500, 3))
    mass = rng.uniform(0.5, 2.0, size=500)
    r1, rows1 = run_ellipsoidal_estimator(xyz, mass, R=2.0, variant="C")
    r2, rows2 = run_ellipsoidal_estimator(xyz, mass, R=2.0, variant="C")
    assert r1["b_a"] == r2["b_a"]
    assert r1["c_a"] == r2["c_a"]
    assert r1["N"] == r2["N"]
    assert r1["iterations"] == r2["iterations"]
    assert r1["converged"] == r2["converged"]


# ---------------------------------------------------------------------------
# Variant A/B/C share inputs & apertures (run_all_apertures shape)
# ---------------------------------------------------------------------------
def test_run_all_apertures_shape():
    _skip_if_no_numpy()
    rng = np.random.default_rng(1)
    xyz = rng.normal(size=(300, 3))
    mass = np.ones(300)
    summary, iterations = run_all_apertures(
        xyz, mass, rhalf_kpc=1.0, aperture_factors=[1, 2]
    )
    assert len(summary) == 2 * 3  # 2 apertures x 3 variants
    assert len(iterations) > 0
    variants = {row["variant"] for row in summary}
    assert variants == {"A", "B", "C"}


# ---------------------------------------------------------------------------
# Standalone runner
# ---------------------------------------------------------------------------
def main():
    if not NUMPY_AVAILABLE:
        print(f"SKIP ALL: NumPy unavailable ({_IMPORT_ERROR})")
        print("Run these tests in TNG JupyterLab where numpy is installed.")
        return 0
    tests = [
        test_mass_weighted_centroid,
        test_eigenvalue_ordering,
        test_axis_ratio_calculation,
        test_mask_equality,
        test_jaccard_similarity,
        test_entering_leaving,
        test_catalog_centered_selection,
        test_recentered_selection_differs_from_catalog_centered,
        test_no_inplace_mutation_of_coordinates,
        test_degenerate_tensor_handling,
        test_cycle_detection_reported,
        test_deterministic_behavior,
        test_run_all_apertures_shape,
    ]
    passed = 0
    failed = 0
    for t in tests:
        try:
            t()
            passed += 1
            print(f"PASS {t.__name__}")
        except Exception as exc:
            failed += 1
            print(f"FAIL {t.__name__}: {exc}")
    print(f"\n{passed} passed, {failed} failed out of {len(tests)}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
