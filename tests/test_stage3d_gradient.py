"""Gradient diagnostics must detect wrong geometry, not merely produce numbers."""
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts" / "audit"))

import r2_stage3b_crossvalidation as B

N = 32


def ramp(axis=1):
    y, x = np.mgrid[0:N, 0:N]
    return (x if axis == 1 else y).astype(float) + 1.0


def test_identical_maps_score_perfectly():
    a = ramp(1)
    got = B.gradient_agreement(a, a)
    assert got is not None
    assert got["corr_magnitude"] == pytest.approx(1.0, abs=1e-6)
    assert got["cosine_similarity"] == pytest.approx(1.0, abs=1e-6)


def test_transposed_map_is_rejected_by_direction():
    got = B.gradient_agreement(ramp(1), ramp(0))       # x-gradient vs y-gradient
    assert got is not None
    assert abs(got["cosine_similarity"]) < 0.2, "orthogonal gradients must not score as agreement"


def test_degenerate_maps_return_none_not_zero():
    flat = np.ones((N, N))
    assert B.gradient_agreement(flat, flat) is None
    assert B.gradient_agreement(ramp(1), flat) is None


def test_nan_regions_are_masked_not_coerced():
    a = ramp(1)
    broken = a.copy()
    broken[: N // 2, :] = np.nan
    got = B.gradient_agreement(a, broken)
    assert got is None or got["n_pixels"] < N * N


def test_gradient_operator_is_central_difference():
    a = ramp(1)
    gy, gx = B.gradient_field(a)
    inner = slice(2, N - 2)
    assert np.allclose(gx[inner, inner], 1.0)
    assert np.allclose(gy[inner, inner], 0.0)


def test_mask_is_applied():
    a = ramp(1)
    mask = np.zeros((N, N)); mask[N // 2 :, N // 2 :] = 1.0
    got = B.gradient_agreement(a, a, mask=mask)
    assert got is not None and got["n_pixels"] < N * N
