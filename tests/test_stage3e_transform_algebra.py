"""Algebraic audit of the candidate transformation space (Stage 3E).

Independently reconstructs the mapping from parameter labels to the image-plane
operation that is actually rendered and scored, and checks the algebra that the
identifiability claims depend on.
"""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts" / "audit"))

import r2_stage3b_crossvalidation as B
import r2_stage3_orchestrator as O

AXES, PARITIES, ROLLS = O.AXES, O.PARITIES, O.ROLLS
F = np.array([[-1.0, 0.0], [0.0, 1.0]])
P = np.array([[0.0, 1.0], [1.0, 0.0]])


def R(deg):
    t = math.radians(deg)
    return np.array([[math.cos(t), math.sin(t)], [-math.sin(t), math.cos(t)]])


def mat(axis, parity, roll):
    return B.effective_matrix(axis, parity, roll)


def measure(axis, parity, roll, n=64):
    """Empirical matrix of the rendered operation, from two independent ramps."""
    y, x = np.mgrid[0:n, 0:n]
    cols = []
    for img in ((x - (n - 1) / 2.0) + 10.0, (y - (n - 1) / 2.0) + 10.0):
        out = O.apply_hypothesis(img, axis, parity, roll)
        gy, gx = np.gradient(out)
        cols.append([gx[10:-10, 10:-10].mean(), gy[10:-10, 10:-10].mean()])
    return np.array(cols).T


def test_candidate_space_is_288():
    assert len(AXES) * len(PARITIES) * len(ROLLS) == 288
    assert list(ROLLS)[:3] == [0, 5, 10] and list(ROLLS)[-1] == 355


def test_matrix_matches_the_rendered_operation():
    """The classing matrix must be the matrix of the operation actually scored."""
    for axis in AXES:
        for parity in PARITIES:
            for roll in (0, 5, 45, 90, 180, 270, 355):
                np.testing.assert_allclose(mat(axis, parity, roll), measure(axis, parity, roll),
                                           atol=1e-9,
                                           err_msg=f"label {axis},{parity},{roll}")


def test_closed_form_is_R_minus_roll_F_P():
    for axis in AXES:
        for parity in PARITIES:
            for roll in ROLLS:
                expected = R(-roll) @ (F if parity < 0 else np.eye(2)) @ (P if axis else np.eye(2))
                np.testing.assert_allclose(mat(axis, parity, roll), expected, atol=1e-12)


def test_all_candidates_orthogonal_unit_determinant():
    for axis in AXES:
        for parity in PARITIES:
            for roll in ROLLS:
                m = mat(axis, parity, roll)
                np.testing.assert_allclose(m.T @ m, np.eye(2), atol=1e-12)
                assert abs(abs(np.linalg.det(m)) - 1.0) < 1e-12


def test_determinant_sign_tracks_parity_and_axis():
    for roll in (0, 5, 45, 90, 180):
        assert np.linalg.det(mat(0, 1, roll)) > 0
        assert np.linalg.det(mat(0, -1, roll)) < 0
        assert np.linalg.det(mat(1, 1, roll)) < 0
        assert np.linalg.det(mat(1, -1, roll)) > 0


@pytest.mark.parametrize("deg", [5, 10, 45, 90, 180, 355])
def test_continuous_roll_preserved(deg):
    """A 5-degree grid must not be quantised to quadrant multiples."""
    np.testing.assert_allclose(mat(0, 1, deg), R(-deg), atol=1e-12)
    if deg % 90:
        assert not np.allclose(mat(0, 1, deg), np.round(mat(0, 1, deg)))


def test_distinct_rolls_are_distinct_matrices():
    keys = {tuple(np.round(mat(0, 1, r).ravel(), 9)) for r in ROLLS}
    assert len(keys) == len(ROLLS) == 72


def test_candidate_map_is_two_to_one_with_144_images():
    """288 labels -> 144 matrices, each with exactly two label preimages.

    The redundancy is exact algebra: transposing and mirroring is a rotation by
    -90 in image space, so (axis=0, parity=+1, roll=t) and
    (axis=1, parity=-1, roll=t-90) are the same operation. It is not
    quantisation and not rounding.
    """
    classes = {}
    for axis in AXES:
        for parity in PARITIES:
            for roll in ROLLS:
                classes.setdefault(tuple(np.round(mat(axis, parity, roll).ravel(), 9)), []).append(
                    (axis, parity, roll))
    assert len(classes) == 144
    assert {len(v) for v in classes.values()} == {2}
    for roll in ROLLS:
        a = mat(0, 1, roll)
        b = mat(1, -1, (roll - 90) % 360)
        np.testing.assert_allclose(a, b, atol=1e-9)
    np.testing.assert_allclose(F @ P, R(-90), atol=1e-12)
    np.testing.assert_allclose(R(90) @ F @ P, np.eye(2), atol=1e-12)


def test_mirror_axes_are_different_operations():
    x_flip = mat(0, -1, 0)
    y_flip = mat(1, 1, 0)          # transpose with no roll = y-flip
    np.testing.assert_allclose(x_flip, F, atol=1e-12)
    np.testing.assert_allclose(y_flip, P, atol=1e-12)
    assert not np.allclose(x_flip, y_flip)
    # and the label that previously looked like a y-flip is the x-flip
    np.testing.assert_allclose(mat(1, 1, 90), F, atol=1e-12)


def test_matrix_and_negation_distinct():
    for axis in AXES:
        for parity in PARITIES:
            m = mat(axis, parity, 0)
            assert not np.allclose(m, -m)


def test_rotation_composition():
    for a, b in ((5, 10), (45, 45), (90, 180), (200, 170)):
        np.testing.assert_allclose(mat(0, 1, a) @ mat(0, 1, b), mat(0, 1, (a + b) % 360), atol=1e-12)


def test_candidate_family_is_unchanged_as_a_set():
    """The convention correction must not change which matrices are reachable."""
    old = {tuple(np.round((R(r) @ (F if p < 0 else np.eye(2)) @ (P if a else np.eye(2))).ravel(), 9))
           for a in AXES for p in PARITIES for r in ROLLS}
    new = {tuple(np.round(mat(a, p, r).ravel(), 9)) for a in AXES for p in PARITIES for r in ROLLS}
    assert old == new
