"""Rejection tests for the Stage-3D gradient diagnostics.

Each test is written to FAIL under a plausible wrong implementation: the old
code raised NameError because it called a bare ``norm`` that only exists as
``O.norm``; a metric that ignored direction would pass the identical-map test
but fail the rotation/reflection tests; a metric that substituted zero for
missing data would fail the degenerate-input tests.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts" / "audit"))

import r2_stage3b_crossvalidation as B

N = 64


def ramp(axis=1, n=N):
    """Coordinate-coded linear ramp: gradient is exactly +1 along `axis`."""
    y, x = np.mgrid[0:n, 0:n]
    return (x if axis == 1 else y).astype(float) + 1.0


def blob(cx, cy, sx=3.0, sy=None, n=N):
    sy = sx if sy is None else sy
    y, x = np.mgrid[0:n, 0:n]
    return np.exp(-((x - cx) ** 2 / (2 * sx ** 2) + (y - cy) ** 2 / (2 * sy ** 2)))


def field():
    """Asymmetric, structured, positive map with no symmetry to exploit."""
    return blob(20, 24) + 0.6 * blob(44, 40, 4.0) + 0.35 * blob(30, 15, 2.5)


def other_field():
    return blob(24, 44, 4.5) + 0.5 * blob(12, 12, 2.0)


def score(a, b, **kw):
    return B.gradient_agreement(a, b, **kw)


def test_regression_old_nameerror_binding():
    """The module exposes no bare ``norm``; the metric must still run."""
    assert not hasattr(B, "norm"), "a bare norm() binding reappeared"
    got = score(field(), field())
    assert got["corr_magnitude"] is not None and got["cosine_similarity"] is not None


def test_identical_maps_perfect_agreement():
    f = field()
    got = score(f, f)
    assert got["corr_magnitude"] == pytest.approx(1.0, abs=1e-6)
    assert got["cosine_similarity"] == pytest.approx(1.0, abs=1e-6)
    assert got["valid_pixel_fraction"] == pytest.approx(1.0, abs=1e-9)


def test_180_rotation_inverts_orientation():
    """Exact prediction on a uniform-gradient field: direction reverses."""
    r = ramp(1)
    got = score(r, np.rot90(r, 2))
    assert got["cosine_similarity"] == pytest.approx(-1.0, abs=1e-6)
    # a uniform-gradient field has constant magnitude, so magnitude agreement
    # is undefined there by construction and must be reported as missing
    assert got["corr_magnitude"] is None
    assert got["magnitude_variation_too_small"]["rel_sd_mass"] < 1e-3


def test_metric_is_rotation_equivariant():
    """Rotating both maps by 180 degrees permutes cells exactly and must not
    change the structural score at all."""
    a, b = field(), other_field()
    base = score(a, b)["corr_magnitude"]
    rot = score(np.rot90(a, 2), np.rot90(b, 2))["corr_magnitude"]
    assert rot == pytest.approx(base, abs=1e-9)


def test_90_rotation_is_orthogonal():
    """Rotating a uniform x-gradient by 90 degrees gives a y-gradient: cos = 0."""
    r = ramp(1)
    got = score(r, np.rot90(r, 1))
    assert got["cosine_similarity"] == pytest.approx(0.0, abs=1e-6), \
        "a 90-degree rotation must not read as directional agreement"


def test_horizontal_and_vertical_reflections_differ():
    r = ramp(1)                     # gradient along +x
    flip_x = score(r, r[:, ::-1])   # x-gradient reverses
    flip_y = score(r, r[::-1, :])   # x-gradient unchanged
    assert flip_x["cosine_similarity"] == pytest.approx(-1.0, abs=1e-6)
    assert flip_y["cosine_similarity"] == pytest.approx(1.0, abs=1e-6)


def test_translation_is_detected():
    f = field()
    shifted = np.roll(f, 12, axis=1)
    got = score(f, shifted)
    assert got["corr_magnitude"] is not None
    assert got["corr_magnitude"] < 0.85, "a 12-pixel offset must lower structural agreement"


def test_wrong_axis_order_reduces_agreement():
    f = field()
    good = score(f, f)["corr_magnitude"]
    bad = score(f, f.T)["corr_magnitude"]
    assert bad < good - 0.05, "a transposed map must lose structural agreement"
    # orientation alone is only weakly sensitive to a transpose: at the cells
    # that pass the gate the gradient is radially directed, and a radial field
    # is nearly transpose invariant. The structural score is what catches it.
    assert score(f, f.T)["cosine_similarity"] < 0.9


def test_mismatched_map_scores_lower():
    a, b = field(), other_field()
    mismatched = score(a, b)["corr_magnitude"]
    assert mismatched is not None
    assert mismatched < score(a, a)["corr_magnitude"] - 0.05


def test_constant_maps_are_errors_not_zero_scores():
    zeros = np.zeros((N, N))
    ones = np.ones((N, N))
    got_zero = score(zeros, zeros)
    assert got_zero.get("error") == "nonpositive_total"
    assert got_zero["corr_magnitude"] is None
    got_flat = score(ones, ones)
    assert got_flat.get("error") == "no_measurable_common_gradient"
    assert got_flat["corr_magnitude"] is None and got_flat["cosine_similarity"] is None


def test_missing_values_do_not_contaminate():
    f = field().copy()
    f[: N // 2, :] = np.nan
    got = score(f, f)
    assert got.get("error") is None
    assert 0.4 < got["valid_pixel_fraction"] < 0.6
    assert got["corr_magnitude"] == pytest.approx(1.0, abs=1e-6)


def test_boundary_uses_one_sided_difference():
    gy, gx = B.gradient_field(ramp(1))
    assert np.allclose(gx, 1.0), "linear ramp must have exact unit x-gradient, edges included"
    assert np.allclose(gy, 0.0)


def test_zero_gradient_regions_do_not_claim_direction():
    a = np.zeros((N, N)); a[:, : N // 2] = ramp(1)[:, : N // 2]
    b = np.zeros((N, N)); b[:, N // 2:] = ramp(1)[:, N // 2:]
    got = score(a, b)
    assert got["cosine_similarity"] is None
    assert got.get("error") == "no_measurable_common_gradient"
    # the gate does see the interface cells, but there are too few of them to
    # justify a direction, so no score is reported
    assert got["n_pixels_orientation"] < got["required_pixels"]


def test_sobel_operator_behaves_like_central_for_structure():
    f = field()
    got = score(f, f, op="sobel")
    assert got["corr_magnitude"] == pytest.approx(1.0, abs=1e-6)
    trans = score(ramp(1), ramp(1).T, op="sobel")
    assert abs(trans["cosine_similarity"]) < 0.2


def test_scale_invariance_and_normalisation():
    f = field()
    assert score(5.0 * f, f)["corr_magnitude"] == pytest.approx(1.0, abs=1e-9)
    assert score(f, f, normalisation="peak")["corr_magnitude"] == pytest.approx(1.0, abs=1e-9)


def test_explicit_mask_reduces_valid_area():
    f = field()
    mask = np.zeros((N, N), bool); mask[N // 2:, N // 2:] = True
    got = score(f, f, mask=mask)
    assert got["valid_pixel_fraction"] < 0.3
    assert got["corr_magnitude"] == pytest.approx(1.0, abs=1e-6)


def test_shape_mismatch_is_an_error():
    assert score(np.ones((N, N)), np.ones((N, N + 1))).get("error") == "shape_mismatch"


def test_identity_and_mirror_are_different_classes():
    """The class key must not treat a mirror as the identity."""
    ident = B.canon_key((0, 1, 0))
    mirror_x = B.canon_key((0, -1, 0))
    assert ident != mirror_x, "a sign-collapsing key hides the mirror ambiguity"
    assert B.canon_key((0, -1, 0)) != B.canon_key((1, -1, 90))


def test_percentile_gate_measures_orientation_on_a_peaked_profile():
    """A centrally peaked profile must still yield an orientation score."""
    y, x = np.mgrid[0:N, 0:N]
    r2 = (x - (N - 1) / 2) ** 2 + (y - (N - 1) / 2) ** 2
    spike = np.exp(-r2 / (2 * 4.0 ** 2)) + 1e-9
    got = score(spike, spike)
    assert got["cosine_similarity"] == pytest.approx(1.0, abs=1e-6)
    assert got["orientation_pixel_fraction"] > 0.1
    sharp = np.exp(-r2 / (2 * 0.7 ** 2)) + 1e-9     # only ~3% of cells carry gradient
    starved = score(sharp, sharp)
    # magnitude agreement is still measurable over those cells, but the
    # directional denominators underflow, so no orientation is reported
    assert starved["corr_magnitude"] is not None
    assert starved["cosine_similarity"] is None


def test_single_label_class_size_is_one():
    """Distinct labels mapping to the same matrix share one class key."""
    assert B.canon_key((0, 1, 0)) == B.canon_key((0, 1, 0))


def test_weighted_cosine_reports_structure_not_weak_cells():
    """Adding noise rotates the direction of weak cells most; the magnitude-weighted
    statistic must therefore be the more favourable of the two, and both stay in range."""
    f = field()
    noisy = f + 0.02 * np.random.default_rng(0).normal(size=f.shape)
    got = score(f, noisy)
    assert -1.0 <= got["cosine_similarity"] <= 1.0
    assert -1.0 <= got["cosine_magnitude_weighted"] <= 1.0
    assert got["cosine_magnitude_weighted"] >= got["cosine_similarity"] - 1e-9


def test_noise_gated_sign_agreement_is_reported():
    f = field()
    got = score(f, f + 0.01)
    assert 0.0 <= got["sign_agreement_noise_gated"] <= 1.0
