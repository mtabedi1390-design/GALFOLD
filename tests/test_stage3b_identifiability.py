"""Tests for Stage 3B: transform equivalence, radial baselines, centring, moments."""
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts" / "audit"))

import r2_stage3_orchestrator as O
import r2_stage3b_crossvalidation as B


def test_parameter_space_is_larger_than_effective_space():
    images = {}
    for axis in O.AXES:
        for parity in O.PARITIES:
            for roll in O.ROLLS:
                rng = np.random.default_rng(3)
                img = rng.normal(size=(16, 16)) ** 2
                key = np.round(O.apply_hypothesis(img, axis, parity, roll), 8).tobytes()
                images.setdefault(key, []).append((axis, parity, roll))
    assert len(images) < 288, "expected parameter redundancy"
    assert max(len(v) for v in images.values()) >= 2


def test_known_equivalent_pair_is_identical():
    rng = np.random.default_rng(5)
    img = rng.normal(size=(32, 32)) ** 2
    a = O.apply_hypothesis(img, 0, -1, 0)
    b = O.apply_hypothesis(img, 1, 1, 90)
    assert np.allclose(a, b, atol=1e-9)


def test_effective_matrix_is_orthogonal():
    for axis in O.AXES:
        for parity in O.PARITIES:
            for roll in (0, 5, 90, 355):
                m = B.effective_matrix(axis, parity, roll)
                assert np.allclose(m @ m.T, np.eye(2), atol=1e-12)
                assert abs(abs(np.linalg.det(m)) - 1.0) < 1e-12


def test_radial_profile_conserves_total_including_corners():
    img = np.ones((80, 80))
    prof = B.radial_profile(img, nbins=20)
    # corners lie at r=55.9 > n/2=40: if bins stopped at n/2 the sum would be short
    assert sum(prof["mass_profile"]) == pytest.approx(img.sum(), rel=1e-9)


def test_azimuthal_model_covers_corners():
    img = np.ones((80, 80))
    assert B.azimuthal_model(img, nbins=10).sum() == pytest.approx(img.sum(), rel=1e-9)


def test_azimuthal_model_matches_radial_structure():
    img = np.ones((80, 80))
    model = B.azimuthal_model(img, nbins=10)
    assert np.allclose(model, img)


def test_centroid_detects_known_offset():
    img = np.zeros((80, 80))
    img[45, 35] = 1.0
    dy, dx = B.centroid(img)
    # array centre is (80-1)/2 = 39.5, so pixel 45 is +5.5 and 35 is -4.5
    assert dy == pytest.approx(5.5, abs=1e-6)
    assert dx == pytest.approx(-4.5, abs=1e-6)


def test_moments_recover_axis_ratio():
    yy, xx = np.mgrid[0:80, 0:80]
    g = np.exp(-(((yy - 39.5) / 12.0) ** 2 + ((xx - 39.5) / 6.0) ** 2) / 2)
    q = B.moments(g)["q"]
    assert q == pytest.approx(0.5, abs=0.02)


def test_matched_beats_mismatched_for_distinct_structures():
    rng = np.random.default_rng(9)
    a = rng.normal(size=(20, 20)) ** 2
    b = rng.normal(size=(20, 20)) ** 2
    assert O.correlate(a, a) > O.correlate(a, b)
