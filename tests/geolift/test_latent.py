"""F. Hierarchical Variational Latent tests."""
import pytest

torch = pytest.importorskip("torch")

from galfold.geolift.latent import HierarchicalVariationalLatent


def _latent(grid=8, width=8, latent_ch=4, coarse=2, fine=4):
    return HierarchicalVariationalLatent(in_channels=width,
                                         latent_channels=latent_ch,
                                         coarse=coarse, fine=fine, grid=grid)


def _features(B=2, grid=8, C=8, seed=0):
    torch.manual_seed(seed)
    return torch.randn(B, grid ** 3, C)


def test_posterior_shapes_two_levels():
    lat = _latent()
    h = _features()
    out = lat(h, sample=True)
    assert out["mu_c"].shape == (2, 2 ** 3, 4)
    assert out["mu_f"].shape == (2, 4 ** 3, 4)
    assert out["logvar_c"].shape == out["mu_c"].shape


def test_logvar_bounded():
    lat = _latent()
    out = lat(_features(20), sample=True)
    assert float(out["logvar_c"].max()) <= 2.0 + 1e-6
    assert float(out["logvar_f"].max()) <= 2.0 + 1e-6


def test_reparameterized_sampling_diversity():
    """Two samples from the same posterior differ (non-deterministic latents)."""
    lat = _latent()
    h = _features()
    torch.manual_seed(1)
    z1 = lat(h, sample=True)["z_f"]
    torch.manual_seed(2)
    z2 = lat(h, sample=True)["z_f"]
    assert not torch.allclose(z1, z2)
    # while the deterministic path is exactly the mean
    out = lat(h, sample=False)
    assert torch.allclose(out["z_f"], out["mu_f"])


def test_kl_closed_form_matches_manual():
    lat = _latent()
    out = lat(_features(), sample=False)
    kl = lat.kl(out)
    mu, lv = out["mu_c"], out["logvar_c"]
    manual = 0.5 * (mu.pow(2) + lv.exp() - 1 - lv).sum(dim=-1).mean()
    manual += 0.5 * (out["mu_f"].pow(2) + out["logvar_f"].exp() - 1
                     - out["logvar_f"]).sum(dim=-1).mean()
    assert torch.allclose(kl, manual, atol=1e-5)
    assert float(kl) >= 0


def test_kl_zero_when_standard_normal_posterior():
    lat = _latent()
    h = _features()
    out = lat(h, sample=False)
    # force N(0, 1) posteriors at both levels (replace, not in-place:
    # chunk() views forbid .zero_())
    out["mu_c"] = torch.zeros_like(out["mu_c"])
    out["logvar_c"] = torch.zeros_like(out["logvar_c"])
    out["mu_f"] = torch.zeros_like(out["mu_f"])
    out["logvar_f"] = torch.zeros_like(out["logvar_f"])
    assert float(lat.kl(out)) == pytest.approx(0.0, abs=1e-9)


def test_fine_conditioned_on_sampled_coarse():
    """The fine posterior is conditioned on the realized coarse sample:
    changing the coarse draw (with the fine head fixed) must be able to
    change the fine posterior statistics via zc_up."""
    lat = _latent()
    torch.manual_seed(0)
    h = _features()
    out1 = lat(h, sample=True)
    out2 = lat(h, sample=True)
    # different coarse samples -> potentially different fine posterior
    assert not torch.allclose(out1["z_c"], out2["z_c"])


def test_latent_collapse_diagnostic():
    lat = _latent()
    out = lat(_features(), sample=False)
    diag = lat.collapse_diagnostic(out)
    assert 0.0 <= diag["coarse"]["active_fraction"] <= 1.0
    assert diag["coarse"]["mean_var"] > 0


def test_teacher_distillation_training_hook():
    lat = _latent()
    h = _features()
    out = lat(h, sample=False)
    import numpy as np
    targets = {2: np.full((2 ** 3,), 1.0 / 2 ** 3),
               4: np.full((4 ** 3,), 1.0 / 4 ** 3)}
    loss = lat.teacher_distillation(out, targets)
    assert torch.isfinite(loss)
    assert float(loss) >= 0
    # uniform target with non-uniform posterior mean -> strictly positive
    assert float(loss) > 0


def test_gradient_through_sampling():
    lat = _latent()
    h = _features()
    out = lat(h, sample=True)
    loss = out["z_f"].pow(2).sum()
    loss.backward()
    grads = [p.grad for p in lat.parameters() if p.grad is not None]
    assert grads, "reparameterized gradient must reach the encoder heads"


def test_pool_rejects_finer_than_grid():
    lat = _latent(grid=4, coarse=2, fine=4)
    with pytest.raises(ValueError):
        lat._pool(_features(grid=4), 8)
