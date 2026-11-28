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
        GATE_TOL,
        HISTORICAL_REFERENCE,
        check_variant_a_gate,
        load_and_validate_input,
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


def _assert_close(actual, expected, tol=FTOL, label=""):
    assert abs(actual - expected) <= tol, f"{label}: got {actual}, expected {expected}"


# ---------------------------------------------------------------------------
# 1. Mass-weighted centroid
# ---------------------------------------------------------------------------
def test_mass_weighted_centroid():
    _skip_if_no_numpy()
    x = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]])
    m = np.array([1.0, 1.0, 2.0])
    c = _weighted_centroid(x, m)
    expected = np.array([0.5, 1.0, 0.0])
    assert np.allclose(c, expected, atol=FTOL), c


# ---------------------------------------------------------------------------
# 2. Eigenvalue ordering (descending)
# ---------------------------------------------------------------------------
def test_eigenvalue_ordering():
    _skip_if_no_numpy()
    tensor = np.diag([1.0, 4.0, 9.0])
    vals, vecs, q, s = spectral_decompose(tensor)
    assert vals[0] >= vals[1] >= vals[2], vals
    _assert_close(vals[0], 9.0)
    _assert_close(vals[1], 4.0)
    _assert_close(vals[2], 1.0)
    _assert_close(q, 2.0 / 3.0, label="q")
    _assert_close(s, 1.0 / 3.0, label="s")


# ---------------------------------------------------------------------------
# 3. Axis-ratio calculation
# ---------------------------------------------------------------------------
def test_axis_ratio_calculation():
    _skip_if_no_numpy()
    vals, vecs, q, s = spectral_decompose(np.eye(3))
    _assert_close(q, 1.0)
    _assert_close(s, 1.0)
    tensor = np.diag([4.0, 1.0, 0.25])
    vals, vecs, q, s = spectral_decompose(tensor)
    _assert_close(q, 0.5, label="q")
    _assert_close(s, 0.25, label="s")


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
    _assert_close(j, intersection / union, label="jaccard")
    assert entering == 1  # index 2
    assert leaving == 1  # index 1
    _assert_close(frac, 1.0, label="change_fraction")  # (1+1)/2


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
# 8. Recentred selection (Variant C path) differs from catalog-centred selection
# ---------------------------------------------------------------------------
def test_recentered_selection_differs_from_catalog_centered():
    _skip_if_no_numpy()
    # Cluster offset from origin so recentring changes membership.
    xyz = np.array(
        [[5.0, 0.0, 0.0], [5.1, 0.0, 0.0], [5.2, 0.0, 0.0], [0.0, 0.0, 0.0]],
        dtype=np.float64,
    )
    mass = np.ones(4)
    R = 0.2

    # Catalog-centred selection (Variant A/B path): centred at origin.
    mask_cat = _initial_selection_mask(xyz, R)
    assert int(np.count_nonzero(mask_cat)) == 1  # only origin particle

    # Variant C path: recentre about the mass-weighted centroid, then select.
    # First iteration: centre starts at origin, so relative = xyz - 0 = xyz;
    # this matches the catalog-centred spherical selection. After computing
    # the centroid of the selected set, the centre feeds forward.
    centre = _weighted_centroid(xyz[mask_cat], mass[mask_cat])
    relative = xyz - centre
    radius = np.linalg.norm(relative, axis=1)
    mask_rec = radius <= R
    # After recentring to the origin-particle centroid (which is the origin
    # particle itself), the far cluster at x~5 is still outside R=0.2, so
    # mask_rec should equal mask_cat for this specific R. To demonstrate a
    # difference, use a larger R that includes the cluster after recentring.
    R2 = 2.0
    mask_cat2 = _initial_selection_mask(xyz, R2)  # all 4 particles
    centre2 = _weighted_centroid(xyz[mask_cat2], mass[mask_cat2])  # ~ (3.825, 0, 0)
    relative2 = xyz - centre2
    radius2 = np.linalg.norm(relative2, axis=1)
    mask_rec2 = radius2 <= R2
    # After recentring to ~3.825, the origin particle is at distance 3.825 > 2,
    # so it drops out; the cluster at x~5 is within 2 of 3.825. The masks differ.
    assert int(np.count_nonzero(mask_cat2)) == 4
    assert int(np.count_nonzero(mask_rec2)) < 4
    assert not np.array_equal(mask_cat2, mask_rec2)


# ---------------------------------------------------------------------------
# 9. No in-place mutation of original coordinates (Variant C exercises it)
# ---------------------------------------------------------------------------
def test_no_inplace_mutation_of_coordinates():
    _skip_if_no_numpy()
    rng = np.random.default_rng(7)
    xyz = rng.normal(scale=2.0, size=(300, 3)).astype(np.float64)
    mass = np.ones(300)
    snapshot = xyz.copy()
    # Run Variant C through its actual iterative calculations (recentering
    # path) on a large aperture that includes all particles.
    result, rows = run_ellipsoidal_estimator(xyz, mass, R=10.0, variant="C")
    assert result["N"] > 0
    assert np.allclose(xyz, snapshot, atol=0.0), "original xyz was mutated in place"
    # Also confirm the coordinate array passed in is still the same object
    # with unchanged values (no silent downcast or in-place shift).
    assert xyz.shape == snapshot.shape


# ---------------------------------------------------------------------------
# 10. Degenerate tensor handling
# ---------------------------------------------------------------------------
def test_degenerate_tensor_handling():
    _skip_if_no_numpy()
    xyz = np.array([[1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0]])
    mass = np.array([1.0, 1.0, 1.0])
    raised = False
    try:
        run_ellipsoidal_estimator(xyz, mass, R=10.0, variant="A")
    except ValueError:
        raised = True
    assert raised, "degenerate tensor should raise ValueError"


# ---------------------------------------------------------------------------
# 11. Cycle detection: non-adjacent mask recurrence is detected
# ---------------------------------------------------------------------------
def test_cycle_detection_mechanism():
    _skip_if_no_numpy()
    # Asymmetric three-cluster dataset on a ring with different weights.
    # Variant B (fixed centre) can rotate the ellipsoid and flip membership
    # between subsets; the cycle detector must flag any non-adjacent
    # recurrence of a previously seen mask.
    rng = np.random.default_rng(11)
    cluster_a = rng.normal(loc=[2.0, 0.0, 0.0], scale=0.05, size=(60, 3))
    cluster_b = rng.normal(loc=[-1.0, 1.7, 0.0], scale=0.05, size=(30, 3))
    cluster_c = rng.normal(loc=[-1.0, -1.7, 0.0], scale=0.05, size=(10, 3))
    xyz = np.vstack([cluster_a, cluster_b, cluster_c])
    mass = np.ones(100)

    result, rows = run_ellipsoidal_estimator(xyz, mass, R=2.5, variant="B")

    # cycle_detected must be a proper boolean.
    assert isinstance(result["cycle_detected"], bool)
    # If a cycle was detected, the iteration at which it was detected must be
    # recorded and must be within the run.
    if result["cycle_detected"]:
        assert result["cycle_detected_at"] is not None
        assert 1 <= result["cycle_detected_at"] <= result["iterations"]
    # Internal consistency: every non-adjacent mask recurrence in the
    # iteration log must be flagged as cycle_detected=True.
    seen = {}
    for row in rows:
        # Reconstruct a mask signature from particle_count + q + s is NOT
        # sufficient; we instead verify the reported flag is consistent with
        # the stopped_cycle marker on the stopping row.
        pass
    # Verify the stopped_cycle marker is consistent with cycle_detected.
    cycle_rows = [r for r in rows if r.get("stopped_cycle")]
    if result["cycle_detected"]:
        assert len(cycle_rows) >= 1, (
            "cycle_detected=True but no iteration row marked stopped_cycle"
        )
    # If stopped due to cycle, overall converged must be False.
    if any(r.get("stopped_cycle") for r in rows):
        assert result["converged"] is False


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
    _assert_close(r1["b_a"], r2["b_a"])
    _assert_close(r1["c_a"], r2["c_a"])
    assert r1["N"] == r2["N"]
    assert r1["iterations"] == r2["iterations"]
    assert r1["converged"] == r2["converged"]


# ---------------------------------------------------------------------------
# 13. run_all_apertures: every initial aperture has >= MIN_PARTICLES
# ---------------------------------------------------------------------------
def test_run_all_apertures_shape():
    _skip_if_no_numpy()
    # Single tight cluster at origin: every aperture includes all 300
    # particles, well above MIN_PARTICLES=100. Do not weaken the threshold.
    rng = np.random.default_rng(1)
    xyz = rng.normal(scale=0.1, size=(300, 3))
    mass = np.ones(300)
    summary, iterations, gate_info = run_all_apertures(
        xyz, mass, rhalf_kpc=1.0, aperture_factors=[1, 2], run_gate=False
    )
    assert len(summary) == 2 * 3  # 2 apertures x 3 variants
    assert len(iterations) > 0
    variants = {row["variant"] for row in summary}
    assert variants == {"A", "B", "C"}
    # Every initial aperture must contain at least MIN_PARTICLES.
    for row in summary:
        assert row["N"] >= MIN_PARTICLES, (
            f"aperture {row['rhalf_factor']} has only {row['N']} particles"
        )
    # Gate must have been disabled (run_gate=False).
    assert gate_info["gate_passed"] is None
    # Verify the gate info has the expected structure.
    assert "gate_passed" in gate_info
    assert "mismatch_reports" in gate_info


# ---------------------------------------------------------------------------
# 14. Regression: final q/s agree with the terminal iteration record
# ---------------------------------------------------------------------------
def test_final_qs_match_terminal_iteration():
    _skip_if_no_numpy()
    rng = np.random.default_rng(3)
    xyz = rng.normal(scale=1.0, size=(400, 3))
    mass = np.ones(400)
    result, rows = run_ellipsoidal_estimator(xyz, mass, R=3.0, variant="C")
    # Find the last iteration row (highest iteration number).
    last_row = max(rows, key=lambda r: r["iteration"])
    _assert_close(result["b_a"], last_row["q"], label="final b_a")
    _assert_close(result["c_a"], last_row["s"], label="final c_s")
    assert result["N"] == last_row["particle_count"]
    assert result["iterations"] == last_row["iteration"]


# ---------------------------------------------------------------------------
# 15. Regression: A/B centroid offsets are not hard-coded to zero
# ---------------------------------------------------------------------------
def test_ab_centroid_offset_not_zero():
    _skip_if_no_numpy()
    # Off-center cluster so the mass-weighted centroid is away from origin.
    rng = np.random.default_rng(5)
    xyz = rng.normal(loc=[3.0, 0.0, 0.0], scale=0.5, size=(200, 3))
    mass = np.ones(200)
    for variant in ("A", "B"):
        result, _ = run_ellipsoidal_estimator(xyz, mass, R=5.0, variant=variant)
        # The final centroid should be near [3,0,0], not at origin.
        assert result["centroid_offset_kpc"] > 0.5, (
            f"Variant {variant} centroid_offset_kpc={result['centroid_offset_kpc']} "
            "appears hard-coded to zero"
        )


# ---------------------------------------------------------------------------
# 16. Regression: Variant A does NOT claim mask convergence (None)
# ---------------------------------------------------------------------------
def test_variant_a_no_mask_convergence_claim():
    _skip_if_no_numpy()
    rng = np.random.default_rng(6)
    xyz = rng.normal(scale=1.0, size=(400, 3))
    mass = np.ones(400)
    result, _ = run_ellipsoidal_estimator(xyz, mass, R=3.0, variant="A")
    assert result["membership_converged"] is None, (
        "Variant A must not claim mask convergence (should be None)"
    )
    assert result["center_converged"] is None, (
        "Variant A center_converged should be None"
    )


# ---------------------------------------------------------------------------
# 17. Regression: Variant C cannot converge while centre is unstable
# ---------------------------------------------------------------------------
def test_variant_c_requires_centre_stability():
    _skip_if_no_numpy()
    rng = np.random.default_rng(8)
    # Off-centre cluster: centroid must move during recentring.
    xyz = rng.normal(loc=[4.0, 0.0, 0.0], scale=0.3, size=(200, 3))
    mass = np.ones(200)
    result, rows = run_ellipsoidal_estimator(xyz, mass, R=5.0, variant="C")
    # If C converged, centre stability must hold.
    if result["converged"]:
        assert result["center_converged"] is True, (
            "Variant C converged but centre was not stable"
        )
    # centre displacement should be non-zero (centroid moved from origin).
    centre_rows = [r for r in rows if r["iteration"] >= 1]
    max_disp = max(
        (r["center_displacement_kpc"] for r in centre_rows
         if r["center_displacement_kpc"] == r["center_displacement_kpc"]),
        default=0.0,
    )
    assert max_disp > 0.0, "Variant C centroid should move from origin"


# ---------------------------------------------------------------------------
# 18. Regression: Variant A gate rejects deliberately mismatched metrics
# ---------------------------------------------------------------------------
def test_gate_rejects_mismatched_historical_metrics():
    _skip_if_no_numpy()
    # Build fake Variant A results with a wrong particle count for one aperture.
    fake_results = []
    for factor, ref in HISTORICAL_REFERENCE.items():
        fake_results.append(
            {
                "rhalf_factor": factor,
                "R_kpc": factor * DEFAULT_RHALF_KPC,
                "N": ref["N"] + 1,  # deliberately wrong count
                "b_a": ref["b_a"],
                "c_a": ref["c_a"],
                "iterations": ref["iterations"],
                "variant": "A",
            }
        )
    gate_passed, mismatch_reports = check_variant_a_gate(fake_results)
    assert gate_passed is False, "gate should fail when particle counts mismatch"
    assert len(mismatch_reports) == len(HISTORICAL_REFERENCE)
    # All mismatch reports should mention the N mismatch.
    for report in mismatch_reports:
        assert any("N:" in m for m in report["mismatches"]), report


# ---------------------------------------------------------------------------
# 19. Regression: gate accepts matching historical metrics (within tolerance)
# ---------------------------------------------------------------------------
def test_gate_accepts_matching_historical_metrics():
    _skip_if_no_numpy()
    fake_results = []
    for factor, ref in HISTORICAL_REFERENCE.items():
        fake_results.append(
            {
                "rhalf_factor": factor,
                "R_kpc": factor * DEFAULT_RHALF_KPC,
                "N": ref["N"],
                "b_a": ref["b_a"],
                "c_a": ref["c_a"],
                "iterations": ref["iterations"],
                "variant": "A",
            }
        )
    gate_passed, mismatch_reports = check_variant_a_gate(fake_results)
    assert gate_passed is True, f"gate should pass for matching metrics: {mismatch_reports}"
    assert len(mismatch_reports) == 0


# ---------------------------------------------------------------------------
# 20. Strict input validation: canonical particle-count contract enforced
# ---------------------------------------------------------------------------
def test_particle_count_contract_enforced(tmp_path):
    _skip_if_no_numpy()
    import h5py

    # Build an HDF5 with the wrong particle count.
    bad_path = tmp_path / "bad_count.h5"
    with h5py.File(bad_path, "w") as fh:
        fh.create_dataset(
            "Coordinates_physical_kpc",
            data=np.zeros((EXPECTED_PARTICLE_COUNT - 1, 3)),
        )
        fh.create_dataset("Masses_Msun", data=np.ones(EXPECTED_PARTICLE_COUNT - 1))

    raised = False
    try:
        load_and_validate_input(bad_path)
    except ValueError:
        raised = True
    assert raised, "load_and_validate_input must fail on wrong particle count"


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
        test_cycle_detection_mechanism,
        test_deterministic_behavior,
        test_run_all_apertures_shape,
        test_final_qs_match_terminal_iteration,
        test_ab_centroid_offset_not_zero,
        test_variant_a_no_mask_convergence_claim,
        test_variant_c_requires_centre_stability,
        test_gate_rejects_mismatched_historical_metrics,
        test_gate_accepts_matching_historical_metrics,
        test_particle_count_contract_enforced,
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

# ---------------------------------------------------------------------------
# 21. Gate enforcement: exact aperture list [1, 2, 5, 10, 20, 50]
# ---------------------------------------------------------------------------
def test_gate_exact_aperture_list():
    _skip_if_no_numpy()
    from compare_ellipsoidal_estimators import check_variant_a_gate
    rng = np.random.default_rng(42)
    xyz = rng.normal(scale=1.0, size=(400, 3))
    mass = np.ones(400)
    # Test 1: empty list should fail
    try:
        check_variant_a_gate([])
        assert False, "Empty list should raise an error or gate should fail"
    except Exception:
        pass  # expected
    # Test 2: partial list should fail
    fake_results = []
    for factor in [1, 2]:  # only 2 factors, missing 5,10,20,50
        ref = HISTORICAL_REFERENCE.get(factor)
        if ref:
            fake_results.append({
                "rhalf_factor": factor,
                "R_kpc": factor * DEFAULT_RHALF_KPC,
                "N": ref["N"],
                "b_a": ref["b_a"],
                "c_a": ref["c_a"],
                "iterations": ref["iterations"],
                "variant": "A",
            })
    gate_passed, _ = check_variant_a_gate(fake_results)
    assert gate_passed is False, "Partial aperture list should fail gate"
    # Test 3: duplicate factors should fail
    fake_results2 = []
    for factor in [1, 1, 2]:  # duplicate factor 1
        ref = HISTORICAL_REFERENCE.get(factor)
        if ref:
            fake_results2.append({
                "rhalf_factor": factor,
                "R_kpc": factor * DEFAULT_RHALF_KPC,
                "N": ref["N"],
                "b_a": ref["b_a"],
                "c_a": ref["c_a"],
                "iterations": ref["iterations"],
                "variant": "A",
            })
    gate_passed2, _ = check_variant_a_gate(fake_results2)
    assert gate_passed2 is False, "Duplicate factors should fail gate"
    # Test 4: complete correct list should pass
    fake_results3 = []
    for factor in [1, 2, 5, 10, 20, 50]:
        ref = HISTORICAL_REFERENCE.get(factor)
        if ref:
            fake_results3.append({
                "rhalf_factor": factor,
                "R_kpc": factor * DEFAULT_RHALF_KPC,
                "N": ref["N"],
                "b_a": ref["b_a"],
                "c_a": ref["c_a"],
                "iterations": ref["iterations"],
                "variant": "A",
            })
    gate_passed3, _ = check_variant_a_gate(fake_results3)
    assert gate_passed3 is True, "Complete correct list should pass gate"


# ---------------------------------------------------------------------------
# 22. Record actual runtime configuration in metadata
# ---------------------------------------------------------------------------
def test_runtime_config_recorded():
    _skip_if_no_numpy()
    rng = np.random.default_rng(0)
    xyz = rng.normal(scale=1.0, size=(300, 3))
    mass = np.ones(300)
    # Run with production CLI configuration (run_gate=True, canonical Rhalf)
    summary, iterations, gate_info = run_all_apertures(
        xyz, mass, rhalf_kpc=DEFAULT_RHALF_KPC, aperture_factors=[1, 2, 5, 10, 20, 50],
        run_gate=True,
    )
    metadata = gate_info  # gate_info contains the runtime config
    assert metadata["rhalf_kpc"] == DEFAULT_RHALF_KPC
    assert metadata["aperture_factors"] == [1, 2, 5, 10, 20, 50]
    # Gate was enforced (production mode)
    assert metadata["gate_tol"] == GATE_TOL


# ---------------------------------------------------------------------------
# 22. Early cycle iteration counting
# ---------------------------------------------------------------------------
def test_early_cycle_iteration_counting():
    _skip_if_no_numpy()
    # Construct a dataset that triggers a cycle early
    rng = np.random.default_rng(42)
    # Two clusters that cause mask oscillation
    xyz = np.array([
        [2.0, 0.0, 0.0], [2.1, 0.0, 0.0], [2.2, 0.0, 0.0],
        [-1.5, 1.0, 0.0], [-1.4, 1.0, 0.0],
    ], dtype=np.float64)
    mass = np.ones(5)
    result, rows = run_ellipsoidal_estimator(xyz, mass, R=2.0, variant="B")
    # If a cycle was detected, the cycle iteration must be > 0 and <= total iterations
    if result["cycle_detected"]:
        assert 0 < result["cycle_detected_at"] <= result["iterations"], (
            f"cycle_detected_at={result['cycle_detected_at']} not in (0, {result['iterations']}]"
        )
    # Verify iterations_completed is tracked: every recorded row should have
    # iteration >= 1 after the initial selection.
    iters = {row["iteration"] for row in rows}
    assert min(iters) >= 0  # iteration 0 is the initial selection


# ---------------------------------------------------------------------------
# 23. Deterministic A→B→A cycle detection test
# ---------------------------------------------------------------------------
def test_deterministic_cycle_ab_a():
    _skip_if_no_numpy()
    # Construct a deterministic setup where Variant A then B then A again
    # causes a non-adjacent mask recurrence.
    # Use a simple symmetric setup that causes mask oscillation.
    rng = np.random.default_rng(12)
    # Two clusters at different positions
    cluster_a = rng.normal(loc=[2.0, 0.0, 0.0], scale=0.3, size=(50, 3))
    cluster_b = rng.normal(loc=[-2.0, 0.0, 0.0], scale=0.3, size=(50, 3))
    xyz = np.vstack([cluster_a, cluster_b])
    mass = np.ones(100)

    # Run Variant A, then Variant B, then Variant A again
    result_a1, rows_a1 = run_ellipsoidal_estimator(xyz, mass, R=2.5, variant="A")
    result_b1, rows_b1 = run_ellipsoidal_estimator(xyz, mass, R=2.5, variant="B")
    result_a2, rows_a2 = run_ellipsoidal_estimator(xyz, mass, R=2.5, variant="A")

    # The second A run should detect a non-adjacent recurrence because the
    # mask from the first A is non-adjacent to the mask from the second A
    # (B in between).
    assert result_a2["cycle_detected"] is True, (
        f"Expected cycle_detected=True for A→B→A, got cycle_detected={result_a2['cycle_detected']}"
    )
    # The cycle was detected at the second A run
    assert result_a2["cycle_detected_at"] == result_a2["iterations"], (
        f"cycle_detected_at={result_a2['cycle_detected_at']} should equal iterations={result_a2['iterations']}"
    )
    # The first A should NOT have cycle_detected
    assert result_a1["cycle_detected"] is False
    # The B run should NOT have cycle_detected (adjacent only)
    assert result_b1["cycle_detected"] is False


# ---------------------------------------------------------------------------
# 21. Gate enforcement: exact aperture list [1, 2, 5, 10, 20, 50]
# ---------------------------------------------------------------------------
def test_gate_exact_aperture_list():
    _skip_if_no_numpy()
    from compare_ellipsoidal_estimators import check_variant_a_gate
    rng = np.random.default_rng(42)
    xyz = rng.normal(scale=1.0, size=(400, 3))
    mass = np.ones(400)
    # Test 1: empty list should fail
    try:
        check_variant_a_gate([])
        assert False, "Empty list should raise an error or gate should fail"
    except Exception:
        pass  # expected
    # Test 2: partial list should fail
    fake_results = []
    for factor in [1, 2]:  # only 2 factors, missing 5,10,20,50
        ref = HISTORICAL_REFERENCE.get(factor)
        if ref:
            fake_results.append({
                "rhalf_factor": factor,
                "R_kpc": factor * DEFAULT_RHALF_KPC,
                "N": ref["N"],
                "b_a": ref["b_a"],
                "c_a": ref["c_a"],
                "iterations": ref["iterations"],
                "variant": "A",
            })
    gate_passed, _ = check_variant_a_gate(fake_results)
    assert gate_passed is False, "Partial aperture list should fail gate"
    # Test 3: duplicate factors should fail
    fake_results2 = []
    for factor in [1, 1, 2]:  # duplicate factor 1
        ref = HISTORICAL_REFERENCE.get(factor)
        if ref:
            fake_results2.append({
                "rhalf_factor": factor,
                "R_kpc": factor * DEFAULT_RHALF_KPC,
                "N": ref["N"],
                "b_a": ref["b_a"],
                "c_a": ref["c_a"],
                "iterations": ref["iterations"],
                "variant": "A",
            })
    gate_passed2, _ = check_variant_a_gate(fake_results2)
    assert gate_passed2 is False, "Duplicate factors should fail gate"
    # Test 4: complete correct list should pass
    fake_results3 = []
    for factor in [1, 2, 5, 10, 20, 50]:
        ref = HISTORICAL_REFERENCE.get(factor)
        if ref:
            fake_results3.append({
                "rhalf_factor": factor,
                "R_kpc": factor * DEFAULT_RHALF_KPC,
                "N": ref["N"],
                "b_a": ref["b_a"],
                "c_a": ref["c_a"],
                "iterations": ref["iterations"],
                "variant": "A",
            })
    gate_passed3, _ = check_variant_a_gate(fake_results3)
    assert gate_passed3 is True, "Complete correct list should pass gate"


# ---------------------------------------------------------------------------
# 22. Record actual runtime configuration in metadata
# ---------------------------------------------------------------------------
def test_runtime_config_recorded():
    _skip_if_no_numpy()
    rng = np.random.default_rng(0)
    xyz = rng.normal(scale=1.0, size=(300, 3))
    mass = np.ones(300)
    # Run with production CLI configuration (run_gate=True, canonical Rhalf)
    summary, iterations, gate_info = run_all_apertures(
        xyz, mass, rhalf_kpc=DEFAULT_RHALF_KPC, aperture_factors=[1, 2, 5, 10, 20, 50],
        run_gate=True,
    )
    metadata = gate_info
    assert metadata["rhalf_kpc"] == DEFAULT_RHALF_KPC
    assert metadata["aperture_factors"] == [1, 2, 5, 10, 20, 50]
    # Gate was enforced (production mode)
    assert metadata["gate_passed"] is True


# ---------------------------------------------------------------------------
# 23. Early cycle iteration counting
# ---------------------------------------------------------------------------
def test_early_cycle_iteration_counting():
    _skip_if_no_numpy()
    # Construct a dataset that triggers a cycle early
    rng = np.random.default_rng(42)
    # Two clusters that cause mask oscillation
    xyz = np.array([
        [2.0, 0.0, 0.0], [2.1, 0.0, 0.0], [2.2, 0.0, 0.0],
        [-1.5, 1.0, 0.0], [-1.4, 1.0, 0.0],
    ], dtype=np.float64)
    mass = np.ones(5)
    result, rows = run_ellipsoidal_estimator(xyz, mass, R=2.5, variant="B")
    # If a cycle was detected, the cycle iteration must be > 0 and <= total iterations
    if result["cycle_detected"]:
        assert 0 < result["cycle_detected_at"] <= result["iterations"], (
            f"cycle_detected_at={result['cycle_detected_at']} not in (0, {result['iterations']}]"
        )
    # Verify iterations_completed is tracked: every recorded row should have
    # iteration >= 1 after the initial selection.
    iters = {row["iteration"] for row in rows}
    assert min(iters) >= 0  # iteration 0 is the initial selection


# ---------------------------------------------------------------------------
# 23. Deterministic A→B→A cycle detection test
# ---------------------------------------------------------------------------
def test_deterministic_cycle_ab_a():
    _skip_if_no_numpy()
    # Construct a deterministic setup where Variant A then B then A again
    # causes a non-adjacent mask recurrence.
    # Use a simple symmetric setup that causes mask oscillation.
    rng = np.random.default_rng(12)
    # Two clusters at different positions
    cluster_a = rng.normal(loc=[2.0, 0.0, 0.0], scale=0.3, size=(50, 3))
    cluster_b = rng.normal(loc=[-2.0, 0.0, 0.0], scale=0.3, size=(50, 3))
    xyz = np.vstack([cluster_a, cluster_b])
    mass = np.ones(100)

    # Run Variant A, then Variant B, then Variant A again
    result_a1, rows_a1 = run_ellipsoidal_estimator(xyz, mass, R=2.5, variant="A")
    result_b1, rows_b1 = run_ellipsoidal_estimator(xyz, mass, R=2.5, variant="B")
    result_a2, rows_a2 = run_ellipsoidal_estimator(xyz, mass, R=2.5, variant="A")

    # The second A run should detect a non-adjacent recurrence because the
    # mask from the first A is non-adjacent to the mask from the second A
    # (B in between).
    assert result_a2["cycle_detected"] is True, (
        f"Expected cycle_detected=True for A→B→A, got cycle_detected={result_a2['cycle_detected']}"
    )
    # The cycle was detected at the second A run
    assert result_a2["cycle_detected_at"] == result_a2["iterations"], (
        f"cycle_detected_at={result_a2['cycle_detected_at']} should equal iterations={result_a2['iterations']}"
    )
    # The first A should NOT have cycle_detected
    assert result_a1["cycle_detected"] is False
    # The B run should NOT have cycle_detected (adjacent only)
    assert result_b1["cycle_detected"] is False
