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


def test_transform_operations_are_involutions():
    """Provable algebra, independent of numpy-only image conventions."""
    rng = np.random.default_rng(3)
    img = rng.normal(size=(16, 16)) ** 2
    transposed = O.apply_hypothesis(img, 1, 1, 0)
    assert np.allclose(transposed, img.T)
    assert np.allclose(O.apply_hypothesis(transposed, 1, 1, 0), img)   # transpose twice
    flipped = O.apply_hypothesis(img, 0, -1, 0)
    assert np.allclose(O.apply_hypothesis(flipped, 0, -1, 0), img)      # flip twice
    assert np.allclose(O.apply_hypothesis(img, 0, 1, 360), img, atol=1e-9)


def test_effective_matrices_collapse_some_parameters():
    """|M| is identical for parameters that differ only by a sign convention."""
    mats = {}
    for axis in O.AXES:
        for parity in O.PARITIES:
            for roll in O.ROLLS:
                key = tuple(np.round(np.abs(B.effective_matrix(axis, parity, roll)).ravel(), 6))
                mats.setdefault(key, 0)
                mats[key] += 1
    assert len(mats) <= len(O.AXES) * len(O.PARITIES) * len(O.ROLLS)
    assert sum(mats.values()) == len(O.AXES) * len(O.PARITIES) * len(O.ROLLS)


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


# ---- optical member classification (regression for the SDSS_ defect) ----
def test_sdss_member_names_parse():
    for name, variant, band in (
        ("TNG208816_O4_SDSS_r.fits", "attenuated", "r"),
        ("TNG208816_O4_SDSS_r_nodust.fits", "nodust", "r"),
        ("TNG208816_O4_SDSS_u_nodust.fits", "nodust", "u"),
        ("TNG208816_O4_SDSS_z.fits", "attenuated", "z"),
    ):
        info = B.classify_member(name)
        assert info and info["kind"] == "optical" and info["instrument"] == "SDSS"
        assert info["band"] == band and info["variant"] == variant and info["subhalo"] == 208816


def test_zero_padded_identifier_parses():
    info = B.classify_member("TNG063891_O1_SDSS_i.fits")
    assert info and info["subhalo"] == 63891 and info["band"] == "i"


def test_physical_maps_are_not_optical():
    info = B.classify_member("TNG208816_O1_stellarmass.fits")
    assert info and info["kind"] == "physical" and info["instrument"] is None
    assert B.classify_member("TNG208816_O1_sfr.fits")["kind"] == "physical"


def test_non_sdss_instruments_are_excluded_from_sdss_selection():
    info = B.classify_member("TNG208816_O1_UKIDSS_J_nodust.fits")
    assert info and info["instrument"] == "UKIDSS" and info["kind"] == "optical"
    assert info["instrument"] != "SDSS"


def test_control_views_are_recognised_but_not_r2_views():
    info = B.classify_member("TNG208816_FO_SDSS_g.fits")
    assert info and info["view"] == "FO" and info["view"] not in O.VIEWS


def test_unrecognised_names_return_none_not_a_guess():
    for bad in ("TNG208816_O1_SDSS_g.txt", "notes.txt", "TNG208816_O9_SDSS_g.fits",
                "TNG208816_O1_unknownproduct.fits"):
        assert B.classify_member(bad) is None
