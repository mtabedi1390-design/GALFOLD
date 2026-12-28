"""Evaluation metric tests: correctness on known inputs, per-galaxy tables."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from galfold.geolift.evaluation import (
    aggregate, coverage_2sigma, evaluate_galaxy, mass_rel_err, profile_mae,
    radial_profile, tv_distance, view_rel_mse,
)


def _vol(G=16, seed=0, scale=1e10, half_extent=16.13):
    """Spatially concentrated (galaxy-like) volume on the grid."""
    rng = np.random.default_rng(seed)
    lin = np.linspace(-half_extent + half_extent / G,
                       half_extent - half_extent / G, G)
    z, y, x = np.meshgrid(lin, lin, lin, indexing="ij")
    r = np.sqrt(x ** 2 + y ** 2 + z ** 2)
    m = 1.0 / (r + 0.8) ** 3 + rng.uniform(0, 0.01, size=r.shape)
    return torch.from_numpy((m / m.sum() * scale).astype("float32"))


def _views(vol):
    return torch.stack([vol.sum(axis=k) for k in range(3)])


def test_tv_distance_bounds():
    a = _vol(seed=0)
    assert tv_distance(a, a) == pytest.approx(0.0, abs=1e-6)
    # exactly disjoint supports -> TV = 1
    b = torch.zeros_like(a)
    b[0, 0, 0] = 1.0
    c = torch.zeros_like(a)
    c[-1, -1, -1] = 1.0
    assert tv_distance(b, c) == pytest.approx(1.0, abs=1e-9)
    # scale-invariant (normalized fields)
    assert tv_distance(a, a * 3.0) == pytest.approx(0.0, abs=1e-6)
    # partially overlapping: strictly between 0 and 1
    d = tv_distance(a, _vol(seed=1))
    assert 0.0 < d < 1.0


def test_mass_rel_err_zero_and_nonzero():
    a = _vol(seed=1)
    assert mass_rel_err(a, a) == pytest.approx(0.0, abs=1e-9)
    assert mass_rel_err(a * 1.1, a) == pytest.approx(0.1, rel=1e-3)


def test_view_rel_mse_perfect_and_relative():
    m = torch.rand(2, 3, 8, 8) * 1e4
    assert view_rel_mse(m, m) == pytest.approx(0.0, abs=1e-12)
    off = view_rel_mse(m + 1e3, m)
    assert off > 0
    # relative: bigger relative perturbation -> bigger score
    small = view_rel_mse(m + 0.01 * m, m)
    big = view_rel_mse(m + 0.5 * m, m)
    assert small < big


def test_radial_profile_normalized_and_concentrated():
    a = _vol(seed=2)
    prof = radial_profile(a, bins=16, half_extent=16.13)
    assert prof.shape == (16,)
    assert float(prof.sum()) == pytest.approx(1.0, abs=1e-5)
    assert (prof >= 0).all()
    # concentrated field: inner bins dominate outer bins
    assert float(prof[:4].sum()) > float(prof[-4:].sum())
    # batched input: one profile per sample, identical for repeated samples
    pb = radial_profile(a.unsqueeze(0).expand(3, *a.shape), bins=16)
    assert pb.shape == (3, 16)
    assert torch.allclose(pb, prof.expand(3, 16), atol=1e-6)


def test_profile_mae_zero_for_identical():
    a = _vol(seed=3)
    assert profile_mae(a, a, half_extent=16.13) == pytest.approx(0.0, abs=1e-7)
    # batched volumes (B, G, G, G) are supported (evaluate_galaxy path)
    assert profile_mae(a.unsqueeze(0), a.unsqueeze(0)) == \
        pytest.approx(0.0, abs=1e-7)


def test_coverage_2sigma_calibration_probe():
    G = 16
    pred = torch.full((G ** 3,), 1.0 / G ** 3)
    tgt = pred
    lv = torch.zeros(G ** 3) - 4.0  # tiny sigma
    assert coverage_2sigma(pred, tgt, lv) == pytest.approx(1.0)
    tgt_off = pred + 1.0
    assert coverage_2sigma(pred, tgt_off, lv) == pytest.approx(0.0)
    # sigma big enough to cover everything
    lv_big = torch.zeros(G ** 3) + 6.0
    assert coverage_2sigma(pred, tgt_off, lv_big) == pytest.approx(1.0)


def test_evaluate_galaxy_full_row():
    G = 16
    a = _vol(G, seed=4)
    maps = _views(a).unsqueeze(0)
    out = {"volume": a.unsqueeze(0), "maps": maps,
           "field": {"logvar_density": torch.zeros(1, G ** 3) - 1.0},
           "conservation_error": torch.tensor(0.0)}
    batch = {"volume": a.unsqueeze(0), "views_mass": maps}
    row = evaluate_galaxy(out, batch, None, half_extent=16.13)
    for key in ("tv", "mass_rel_err", "view_rel_mse", "profile_mae",
                "coverage_2sigma", "conservation_err"):
        assert key in row and np.isfinite(row[key])
    assert row["tv"] == pytest.approx(0.0, abs=1e-5)
    assert row["mass_rel_err"] == pytest.approx(0.0, abs=1e-6)


def test_aggregate_means_and_count():
    G = 16
    a = _vol(G, seed=5)
    maps = _views(a).unsqueeze(0)
    out = {"volume": a.unsqueeze(0), "maps": maps,
           "field": {"logvar_density": torch.zeros(1, G ** 3) - 1.0},
           "conservation_error": torch.tensor(0.0)}
    batch = {"volume": a.unsqueeze(0), "views_mass": maps}
    rows = [evaluate_galaxy(out, batch, None) for _ in range(3)]
    agg = aggregate(rows)
    assert agg["n_galaxies"] == 3
    assert agg["mean_tv"] == pytest.approx(0.0, abs=1e-5)
    assert "mean_mass_rel_err" in agg
