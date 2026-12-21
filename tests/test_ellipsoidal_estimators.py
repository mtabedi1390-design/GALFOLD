"""Focused synthetic regression tests for GALFOLD Phase 0.3.3.

These tests validate estimator semantics and production-gate control flow.
They do not replace the canonical TNG50 production experiment.
"""
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "analysis"))
import compare_ellipsoidal_estimators as mod


def cloud(n=300, seed=7, scale=0.12):
    rng = np.random.default_rng(seed)
    return rng.normal(0.0, scale, size=(n, 3)), np.ones(n, dtype=np.float64)


def test_mass_weighted_centroid():
    x = np.array([[0., 0., 0.], [2., 0., 0.], [0., 2., 0.]])
    m = np.array([1., 1., 2.])
    assert np.allclose(mod._weighted_centroid(x, m), [0.5, 1.0, 0.0])


def test_spectral_decomposition_orders_axes_and_is_right_handed():
    vals, vecs, q, s = mod.spectral_decompose(np.diag([1., 4., 9.]))
    assert np.allclose(vals, [9., 4., 1.])
    assert np.isclose(q, 2. / 3.)
    assert np.isclose(s, 1. / 3.)
    assert np.linalg.det(vecs) > 0.0
    assert np.allclose(vecs.T @ vecs, np.eye(3), atol=1e-12)


def test_ellipsoid_selector_uses_explicit_center():
    xyz = np.array([[0., 0., 0.], [5., 0., 0.], [5.2, 0., 0.]])
    axes = np.eye(3)
    fixed = mod._select_ellipsoid_membership(xyz, axes, 1., 1., 1.)
    shifted = mod._select_ellipsoid_membership(
        xyz, axes, 1., 1., 1., center=np.array([5., 0., 0.])
    )
    assert fixed.tolist() == [True, False, False]
    assert shifted.tolist() == [False, True, True]


def test_ellipsoid_selector_rejects_invalid_geometry():
    with pytest.raises(ValueError):
        mod._select_ellipsoid_membership(np.zeros((2, 3)), np.eye(3), 0., 1., 1.)


def test_mask_diagnostics_counts_membership_changes():
    prev = np.array([True, True, False])
    curr = np.array([True, False, True])
    j, entering, leaving, fraction = mod._mask_diagnostics(prev, curr)
    assert j == pytest.approx(1. / 3.)
    assert entering == 1
    assert leaving == 1
    assert fraction == pytest.approx(1.)


def test_cycle_history_detects_nonadjacent_recurrence_only():
    a = np.array([True, False, True])
    b = np.array([False, True, True])
    history = {a.tobytes(): 0}
    assert not mod._mask_cycle_detected(history, b, 1)
    history[b.tobytes()] = 1
    assert mod._mask_cycle_detected(history, a, 2)
    # A fresh estimator run starts with fresh history.
    assert not mod._mask_cycle_detected({}, a, 2)


def test_estimator_does_not_mutate_input_coordinates():
    xyz, mass = cloud()
    before = xyz.copy()
    mod.run_ellipsoidal_estimator(xyz, mass, R=2., variant="C")
    assert np.array_equal(xyz, before)


def test_estimator_rejects_invalid_shapes_and_radii():
    xyz, mass = cloud()
    with pytest.raises(ValueError):
        mod.run_ellipsoidal_estimator(xyz[:, :2], mass, R=2., variant="A")
    with pytest.raises(ValueError):
        mod.run_ellipsoidal_estimator(xyz, mass, R=0., variant="A")


def test_degenerate_tensor_is_rejected():
    xyz = np.repeat([[1., 1., 1.]], 120, axis=0)
    with pytest.raises(ValueError, match="Degenerate"):
        mod.run_ellipsoidal_estimator(xyz, np.ones(120), R=2., variant="A")


def test_variant_a_does_not_claim_mask_or_center_convergence():
    xyz, mass = cloud()
    result, _ = mod.run_ellipsoidal_estimator(xyz, mass, R=2., variant="A")
    assert result["membership_converged"] is None
    assert result["center_converged"] is None


def test_variant_c_requires_center_stability():
    rng = np.random.default_rng(19)
    xyz = rng.normal(loc=[0.5, 0., 0.], scale=0.12, size=(300, 3))
    result, _ = mod.run_ellipsoidal_estimator(xyz, np.ones(300), R=2., variant="C")
    if result["converged"]:
        assert result["center_converged"] is True


def test_terminal_iteration_count_is_actual_cycle_stop(monkeypatch):
    xyz, mass = cloud()
    monkeypatch.setattr(mod, "_mask_cycle_detected", lambda history, mask, it: it == 2)
    result, rows = mod.run_ellipsoidal_estimator(
        xyz, mass, R=2., variant="B", tol=0.0, max_iter=50
    )
    assert result["cycle_detected"] is True
    assert result["cycle_detected_at"] == 2
    assert result["iterations"] == 2
    assert rows[-1]["iteration"] == 2
    assert rows[-1]["stopped_cycle"] is True
    assert result["converged"] is False


def test_run_gate_false_bypasses_production_gate_and_runs_all_variants():
    xyz, mass = cloud()
    summary, iterations, info = mod.run_all_apertures(
        xyz, mass, rhalf_kpc=1., aperture_factors=[1, 2], run_gate=False
    )
    assert len(summary) == 6
    assert {r["variant"] for r in summary} == {"A", "B", "C"}
    assert info["gate_passed"] is None
    assert info["run_gate"] is False
    assert info["rhalf_kpc"] == 1.
    assert info["aperture_factors"] == [1, 2]
    assert len(iterations) > 0


def test_production_gate_rejects_noncanonical_rhalf():
    xyz, mass = cloud()
    with pytest.raises(ValueError, match="canonical Rhalf"):
        mod.run_all_apertures(xyz, mass, rhalf_kpc=3.2, run_gate=True)


@pytest.mark.parametrize("factors", [[1, 2], [1, 2, 5, 10, 20, 50, 50], [2, 1, 5, 10, 20, 50]])
def test_production_gate_rejects_noncanonical_aperture_lists(factors):
    xyz, mass = cloud()
    with pytest.raises(ValueError, match="exactly|duplicates"):
        mod.run_all_apertures(xyz, mass, aperture_factors=factors, run_gate=True)


def _reference_result(factor):
    ref = mod.HISTORICAL_REFERENCE[factor]
    return {
        "variant": "A", "rhalf_factor": float(factor),
        "R_kpc": factor * mod.DEFAULT_RHALF_KPC,
        "N": ref["N"], "b_a": ref["b_a"], "c_a": ref["c_a"],
        "iterations": ref["iterations"],
    }


def test_gate_rejects_empty_partial_duplicate_and_wrong_variant_results():
    assert mod.check_variant_a_gate([])[0] is False
    partial = [_reference_result(1), _reference_result(2)]
    assert mod.check_variant_a_gate(partial)[0] is False
    duplicate = [_reference_result(k) for k in [1, 1, 2, 5, 10, 20, 50]]
    assert mod.check_variant_a_gate(duplicate)[0] is False
    wrong = [_reference_result(k) for k in mod.APERTURE_FACTORS]
    wrong[0]["variant"] = "B"
    assert mod.check_variant_a_gate(wrong)[0] is False


def test_gate_accepts_exact_historical_variant_a_results():
    results = [_reference_result(k) for k in mod.APERTURE_FACTORS]
    passed, mismatches = mod.check_variant_a_gate(results)
    assert passed is True
    assert mismatches == []


def test_production_gate_failure_blocks_variants_b_and_c(monkeypatch):
    calls = []
    def fake_estimator(xyz, mass, R, variant, rhalf_kpc):
        calls.append(variant)
        factor = R / rhalf_kpc
        result = _reference_result(round(factor))
        if factor == 1:
            result["N"] += 1  # force a gate failure
        return result, [{"variant": variant, "iteration": 1}]
    monkeypatch.setattr(mod, "run_ellipsoidal_estimator", fake_estimator)
    xyz, mass = cloud()
    summary, _, info = mod.run_all_apertures(xyz, mass, run_gate=True)
    assert calls == ["A"] * 6
    assert len(summary) == 6
    assert info["gate_passed"] is False


def test_production_gate_success_runs_b_and_c_only_after_a(monkeypatch):
    calls = []
    def fake_estimator(xyz, mass, R, variant, rhalf_kpc):
        calls.append((variant, round(R / rhalf_kpc)))
        if variant == "A":
            return _reference_result(round(R / rhalf_kpc)), []
        return ({"variant": variant, "rhalf_factor": R / rhalf_kpc}, [])
    monkeypatch.setattr(mod, "run_ellipsoidal_estimator", fake_estimator)
    xyz, mass = cloud()
    summary, _, info = mod.run_all_apertures(xyz, mass, run_gate=True)
    assert info["gate_passed"] is True
    assert len(summary) == 18
    assert calls[:6] == [("A", k) for k in mod.APERTURE_FACTORS]
    assert calls[6:] == [(v, k) for k in mod.APERTURE_FACTORS for v in ("B", "C")]


def test_gate_rejects_noninteger_aperture_factor():
    rows = [_reference_result(k) for k in mod.APERTURE_FACTORS]
    rows[0]["rhalf_factor"] = 1.5
    assert mod.check_variant_a_gate(rows)[0] is False


def test_report_rhalf_factor_normalises_integer_valued_ratios():
    r = mod.DEFAULT_RHALF_KPC
    # The canonical 50 x R_half ratio is 49.99999999999999 in float64;
    # truncating it with int() used to mis-key the gate reference as 49.
    assert 50 * r / r == 49.99999999999999
    assert mod._report_rhalf_factor(50 * r, r) == 50.0
    assert mod._report_rhalf_factor(1 * r, r) == 1.0
    # Genuinely non-integer factors pass through unchanged (not snapped to
    # an integer) so the gate still rejects them.
    passthrough = mod._report_rhalf_factor(1.5 * r, r)
    assert passthrough == pytest.approx(1.5)
    assert passthrough not in (1.0, 2.0)


def test_gate_accepts_float64_aperture_factor_artifacts():
    """Regression: (50 * r) / r must not be int()-truncated to 49."""
    r = mod.DEFAULT_RHALF_KPC
    rows = []
    for k in mod.APERTURE_FACTORS:
        row = _reference_result(k)
        row["rhalf_factor"] = k * r / r  # float64 artifact for k = 50
        rows.append(row)
    passed, mismatches = mod.check_variant_a_gate(rows)
    assert passed is True, mismatches
    assert mismatches == []


def test_estimator_result_reports_normalised_rhalf_factor():
    r = mod.DEFAULT_RHALF_KPC
    xyz, mass = cloud()
    result, rows = mod.run_ellipsoidal_estimator(
        xyz, mass, R=50 * r, variant="A", rhalf_kpc=r
    )
    assert result["rhalf_factor"] == 50.0
    assert all(row["rhalf_factor"] == 50.0 for row in rows)


def test_summary_csv_writes_text_columns_without_crashing(tmp_path):
    """Regression: variant labels such as "A" must not raise ValueError."""
    xyz, mass = cloud()
    result, _ = mod.run_ellipsoidal_estimator(xyz, mass, R=2.0, variant="A")
    path = mod.write_summary_csv([result], tmp_path)
    content = path.read_text()
    assert "variant" in content.splitlines()[0]
    assert content.splitlines()[1].startswith("A,")
    # Iteration CSV also carries text columns (variant) and bool/None fields.
    _, rows = mod.run_ellipsoidal_estimator(xyz, mass, R=2.0, variant="B")
    ipath = mod.write_iterations_csv(rows, tmp_path)
    assert "variant" in ipath.read_text().splitlines()[0]


def test_gate_tolerance_matches_recorded_six_decimal_precision():
    assert mod.GATE_TOL == 1e-6
    for ref in mod.HISTORICAL_REFERENCE.values():
        for key in ("b_a", "c_a"):
            value = ref[key]
            # The reference carries six-decimal notebook precision...
            assert value == round(value, 6)
            # ...and is not the superseded four-decimal value.
            assert value != round(value, 4)


def test_input_contract_rejects_wrong_particle_count(tmp_path):
    path = tmp_path / "wrong_count.h5"
    n = mod.EXPECTED_PARTICLE_COUNT - 1
    with h5py.File(path, "w") as f:
        f.create_dataset(mod.COORD_DATASET, data=np.zeros((n, 3)))
        f.create_dataset(mod.MASS_DATASET, data=np.ones(n))
    with pytest.raises(ValueError, match="canonical contract"):
        mod.load_and_validate_input(path)


def test_metadata_records_runtime_configuration(tmp_path):
    metadata = {"input_path": "synthetic.h5", "sha256": "abc"}
    gate_info = {
        "gate_passed": None, "mismatch_reports": [], "rhalf_kpc": 1.25,
        "aperture_factors": [1, 2], "run_gate": False,
    }
    path = mod.write_metadata_json(metadata, [1, 2], gate_info, tmp_path)
    data = json.loads(path.read_text())
    assert data["rhalf_kpc"] == 1.25
    assert data["aperture_factors"] == [1, 2]
    assert data["run_gate"] is False
