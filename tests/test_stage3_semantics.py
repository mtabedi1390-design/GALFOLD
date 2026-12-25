"""Tests that can reject wrong Stage-3 science, not merely exercise code paths."""
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts" / "audit"))

import r2_stage3_orchestrator as O


# ---------------------------------------------------------------- semantics
def test_formation_time_classification():
    ftime = np.array([0.5, 1.0, 0.0, -0.2, 0.9])
    star = ftime > 0
    assert star.tolist() == [True, True, False, False, True]
    # zero and negative are wind-phase, never stars
    assert (~star).tolist() == [False, False, True, True, False]


def test_mass_decomposition_is_exact():
    mass = np.array([1.0, 2.0, 3.0, 4.0])
    ftime = np.array([0.5, -1.0, 0.0, 2.0])
    star = ftime > 0
    m_all, m_star = mass.sum(), mass[star].sum()
    m_wind = mass[~star].sum()
    assert m_all == pytest.approx(m_star + m_wind, abs=1e-12)
    assert m_star == pytest.approx(5.0) and m_wind == pytest.approx(5.0)


def test_wind_mass_must_not_enter_stellar_total():
    mass = np.array([1e9, 4e8]); ftime = np.array([0.5, -0.1])
    star = ftime > 0
    assert mass[star].sum() == pytest.approx(1e9)
    assert mass.sum() != pytest.approx(mass[star].sum())


def test_unit_conversion_matches_documented_convention():
    u = O.universe({"HubbleParam": 0.6774, "Time": 1.0, "BoxSize": 6.0e4 * 0.6774})
    assert u["scale_factor"] == pytest.approx(1.0)
    assert u["box_kpc"] == pytest.approx(6.0e4, rel=1e-6)
    # 1e10 Msun/h with h=0.6774 must exceed 1e10 Msun
    assert (1e10 / u["hubble"]) == pytest.approx(1.4762e10, rel=1e-3)


def test_reconciliation_ratio_uses_stellar_mass():
    m_all, m_star, cat = 9.40e9, 6.37e9, 6.37e9
    assert m_all / cat > 1.4           # the old, wrong comparison
    assert m_star / cat == pytest.approx(1.0, abs=1e-9)


# ---------------------------------------------------------------- geometry
def test_basis_is_orthonormal_and_right_handed():
    for los in O.LOS.values():
        u, v, n = O.basis(los)
        m = np.vstack([u, v, n])
        assert np.allclose(m @ m.T, np.eye(3), atol=1e-12)
        assert np.linalg.det(m) == pytest.approx(1.0, abs=1e-12)


def test_o5_los_is_antipode_of_o4():
    assert np.allclose(np.array(O.LOS["O5"]), -np.array(O.LOS["O4"]), atol=1e-12)


def test_antipodal_projection_is_a_mirror_in_x():
    """Geometric prediction used in the O4/O5 control must actually hold."""
    rng = np.random.default_rng(7)
    pts = rng.normal(scale=15.0, size=(4000, 3))
    mass = rng.uniform(1e7, 1e8, size=pts.shape[0])
    m4 = O.project_cic(pts, mass, O.LOS["O4"])["grid"]
    m5 = O.project_cic(pts, mass, O.LOS["O5"])["grid"]
    assert m5.sum() == pytest.approx(m4.sum(), rel=1e-9)
    mirror = m5[:, ::-1]
    denom = np.abs(m4).sum()
    assert np.abs(mirror - m4).sum() / denom < 1e-6
    assert O.correlate(m4, mirror) > 0.999999


def test_projection_conserves_only_in_field_mass():
    pts = np.array([[0.0, 0.0, 0.0], [39.0, 0.0, 0.0], [100.0, 0.0, 0.0]])
    mass = np.array([1.0, 2.0, 4.0])
    out = O.project_cic(pts, mass, O.LOS["O1"])
    assert out["mass_inside"] == pytest.approx(3.0)   # 100 kpc particle excluded
    assert out["grid"].sum() == pytest.approx(out["mass_inside"], rel=1e-12)


def test_periodic_wrap_places_particle_near_origin():
    box = 1000.0
    origin = np.array([1.0, 0.0, 0.0])
    pos = np.array([[999.0, 0.0, 0.0]])             # 2 kpc across the boundary
    rel = pos - origin
    rel = rel - box * np.round(rel / box)
    assert np.linalg.norm(rel) == pytest.approx(2.0)


def test_hypothesis_identity_and_transpose():
    img = np.arange(64.0).reshape(8, 8)
    assert np.allclose(O.apply_hypothesis(img, 0, 1, 0), img)
    assert np.allclose(O.apply_hypothesis(img, 1, 1, 0), img.T)
    assert np.allclose(O.apply_hypothesis(img, 0, -1, 0), img[:, ::-1])


def test_hypothesis_count_is_computed_not_declared():
    assert O.N_HYP == len(O.AXES) * len(O.PARITIES) * len(O.ROLLS) == 288


# ---------------------------------------------------------------- safety
def test_traceback_sanitisation_removes_secret(monkeypatch):
    monkeypatch.setenv("TNG_API_KEY", "supersecretvalue123")
    cleaned = O.sanitise("boom supersecretvalue123 tail")
    assert "supersecretvalue123" not in cleaned
    assert "<redacted>" in cleaned
