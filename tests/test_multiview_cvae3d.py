"""Contracts for the improved multi-view cVAE (D-014).

Covers: config validation, view fusion/masking, the mandatory
prior/posterior interface separation, normalised outputs, reproducible
sampling, dtype handling, and gradient correctness (gradcheck on inputs
and parameters of the full training objective).
"""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from galfold.models.multiview_cvae3d import (  # noqa: E402
    MultiviewCVAE3D,
    MultiviewConfig,
    training_objective,
)

D = 8  # tiny grid for fast gradcheck


def _tiny(dtype=torch.float64) -> MultiviewCVAE3D:
    # deliberately minimal (~700 parameters) so full-parameter gradcheck
    # stays fast while exercising every module in the graph.
    cfg = MultiviewConfig(
        out_vox=D, decoder_coarse=2, latent=2, feat_dim=4,
        encoder_channels=(4, 4), decoder_base=2, head_hidden=4,
        summary_n=2, seed=0,
    )
    return MultiviewCVAE3D(cfg).to(dtype)


def _batch(n=2, k=3, seed=0, dtype=torch.float64):
    g = torch.Generator().manual_seed(seed)
    images = torch.randn(n, k, 1, D, D, generator=g, dtype=dtype)
    mask = torch.ones(n, k, dtype=dtype)
    frac = torch.rand(n, D ** 3, generator=g, dtype=dtype)
    frac = frac / frac.sum(dim=-1, keepdim=True)
    summary = torch.rand(n, 8, generator=g, dtype=dtype)
    summary = summary / summary.sum(dim=-1, keepdim=True)
    log_mass = torch.rand(n, generator=g, dtype=dtype) * 4 + 10
    clean = torch.rand(n, 3, D, D, generator=g, dtype=dtype)
    return images, mask, frac, summary, log_mass, clean


# --------------------------------------------------------------------------
# configuration
# --------------------------------------------------------------------------
def test_config_validation_and_roundtrip():
    with pytest.raises(ValueError, match="multiple"):
        MultiviewConfig(out_vox=10, decoder_coarse=4).validate()
    with pytest.raises(ValueError, match="power of 2"):
        MultiviewConfig(out_vox=12, decoder_coarse=4).validate()
    with pytest.raises(ValueError, match="summary_n"):
        MultiviewConfig(out_vox=8, decoder_coarse=4, summary_n=3).validate()
    cfg = MultiviewConfig(out_vox=16, decoder_coarse=4)
    again = MultiviewConfig.from_dict(cfg.to_dict())
    assert again == cfg


# --------------------------------------------------------------------------
# view fusion
# --------------------------------------------------------------------------
def test_encode_views_shapes_and_mask_semantics():
    model = _tiny(torch.float32)
    images, mask, *_ = _batch(dtype=torch.float32)
    phi = model.encode_views(images, mask)
    assert phi.shape == (2, model.config.feat_dim)

    # masking out view 2 must equal encoding only views 0,1
    mask2 = mask.clone()
    mask2[:, 2] = 0.0
    phi_masked = model.encode_views(images, mask2)
    phi_subset = model.encode_views(images[:, :2], mask2[:, :2])
    np.testing.assert_allclose(
        phi_masked.detach().numpy(), phi_subset.detach().numpy(),
        rtol=1e-6, atol=1e-7,
    )
    # content of a masked-out view must not matter
    images_corrupt = images.clone()
    images_corrupt[:, 2] += 100.0
    phi_corrupt = model.encode_views(images_corrupt, mask2)
    np.testing.assert_allclose(
        phi_corrupt.detach().numpy(), phi_masked.detach().numpy(),
        rtol=1e-6, atol=1e-7,
    )
    with pytest.raises(ValueError, match="at least one"):
        model.encode_views(images, torch.zeros(2, 3))
    with pytest.raises(ValueError, match="view_mask"):
        model.encode_views(images, torch.ones(2, 2))


# --------------------------------------------------------------------------
# interface separation (the core safety contract)
# --------------------------------------------------------------------------
def test_prior_is_images_only_and_posterior_requires_summary():
    model = _tiny()
    images, mask, _, summary, _, _ = _batch()
    with torch.no_grad():
        phi = model.encode_views(images, mask)
        mu_p, lv_p = model.prior(phi)
        # prior signature accepts no summary at all
        with pytest.raises(TypeError):
            model.prior(phi, summary)  # type: ignore[call-arg]
        mu_q, lv_q = model.posterior(phi, summary)
        with pytest.raises(ValueError, match="target_summary"):
            model.posterior(phi, torch.rand(2, 5))
    assert mu_p.shape == mu_q.shape == (2, model.config.latent)
    # clamp contract
    assert lv_p.min() >= model.config.lv_min
    assert lv_p.max() <= model.config.lv_max
    # posterior_sample documents its target dependence
    z, prob, logm = model.posterior_sample(phi, summary)
    assert z.shape == (2, model.config.latent)
    assert prob.shape == (2, D ** 3)
    assert logm.shape == (2,)


def test_sample_prior_reproducibility_and_shapes():
    model = _tiny()
    images, mask, *_ = _batch()
    with torch.no_grad():
        phi = model.encode_views(images, mask)
        g1 = torch.Generator().manual_seed(3)
        g2 = torch.Generator().manual_seed(3)
        g3 = torch.Generator().manual_seed(4)
        z1, p1, m1 = model.sample_prior(phi, n_samples=5, generator=g1)
        z2, p2, m2 = model.sample_prior(phi, n_samples=5, generator=g2)
        z3, _, _ = model.sample_prior(phi, n_samples=5, generator=g3)
    assert z1.shape == (5, 2, model.config.latent)
    assert p1.shape == (5, 2, D ** 3)
    assert m1.shape == (5, 2)
    assert torch.equal(z1, z2)
    assert not torch.equal(z1, z3)
    # decoded probabilities are distributions
    np.testing.assert_allclose(
        p1.sum(dim=-1).detach().numpy(), 1.0, rtol=1e-6, atol=1e-7
    )
    assert (p1 >= 0).all()
    # latent draws genuinely differ (stochasticity is present)
    assert z1.std(dim=0).mean().item() > 0
    with pytest.raises(ValueError, match="n_samples"):
        model.sample_prior(phi, n_samples=0)


def test_decode_conditioned_on_images():
    """Same z, different image features -> different reconstruction."""
    model = _tiny()
    images, mask, *_ = _batch(n=1)
    images_b = images + 2.0
    with torch.no_grad():
        phi_a = model.encode_views(images, mask)
        phi_b = model.encode_views(images_b, mask)
        z = torch.zeros(1, model.config.latent, dtype=torch.float64)
        prob_a, logm_a = model.decode(phi_a, z)
        prob_b, logm_b = model.decode(phi_b, z)
    assert not torch.allclose(prob_a, prob_b)
    assert not torch.allclose(logm_a, logm_b)


def test_dtype_contract():
    model = _tiny(torch.float32)
    images, mask, *_ = _batch(dtype=torch.float32)
    with torch.no_grad():
        phi = model.encode_views(images, mask)
    assert phi.dtype == torch.float32
    mu, lv = model.prior(phi)
    assert mu.dtype == torch.float32


# --------------------------------------------------------------------------
# gradient correctness of the full objective
# --------------------------------------------------------------------------
def test_training_objective_components_and_backward():
    model = _tiny()
    images, mask, frac, summary, log_mass, clean = _batch()
    comps, tensors = training_objective(
        model, images, mask, frac, summary, log_mass,
        w_proj=0.5, clean_views=clean,
    )
    for key in ("spatial_nll", "mass_huber", "kl", "projection_mse", "total"):
        assert key in comps
        assert torch.isfinite(comps[key])
    assert comps["projection_mse"].item() > 0
    comps["total"].backward()
    for name, p in model.named_parameters():
        assert p.grad is not None, name
        assert torch.isfinite(p.grad).all(), name
    assert tensors["prob"].shape == (2, D ** 3)


def test_kl_warmup_zero_gives_zero_kl_weight():
    model = _tiny()
    images, mask, frac, summary, log_mass, clean = _batch()
    comps0, _ = training_objective(model, images, mask, frac, summary,
                                   log_mass, beta_kl=0.0)
    # kl component still reported, but total excludes it
    expected = (comps0["spatial_nll"] + comps0["mass_huber"])
    assert comps0["total"].item() == pytest.approx(expected.item(), rel=1e-12)
    assert comps0["kl"].item() > 0


def test_gradcheck_training_objective_inputs():
    model = _tiny()
    images, mask, frac, summary, log_mass, clean = _batch(seed=1)
    images = images.detach().requires_grad_(True)
    summary = summary.detach().requires_grad_(True)

    def f(im, sm):
        comps, _ = training_objective(
            model, im, mask, frac, sm, log_mass,
            eps=torch.zeros_like(summary[:, :model.config.latent]),
            w_proj=0.3, clean_views=clean,
        )
        return comps["total"]

    assert torch.autograd.gradcheck(
        f, (images, summary), eps=1e-6, atol=1e-8, rtol=1e-3,
    )


def test_gradcheck_training_objective_parameters():
    model = _tiny()
    images, mask, frac, summary, log_mass, clean = _batch(seed=2)

    class Obj(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.model = inner

        def forward(self, im, sm, fr, lm, cl):
            comps, _ = training_objective(
                self.model, im, mask, fr, sm, lm,
                eps=torch.zeros(fr.shape[0], self.model.config.latent,
                                dtype=fr.dtype),
                w_proj=0.3, clean_views=cl,
            )
            return comps["total"]

    wrapper = Obj(model)
    names = [n for n, _ in wrapper.named_parameters()]
    params = tuple(p.detach().clone().requires_grad_(True)
                   for p in wrapper.parameters())

    def f(*pt):
        return torch.func.functional_call(
            wrapper, dict(zip(names, pt)),
            (images, summary, frac, log_mass, clean),
        )

    assert torch.autograd.gradcheck(f, params, eps=1e-6, atol=1e-8, rtol=1e-3)


def test_objective_without_projection_matches_recomputed_total():
    model = _tiny()
    images, mask, frac, summary, log_mass, _ = _batch(seed=3)
    comps, _ = training_objective(model, images, mask, frac, summary,
                                  log_mass, w_proj=0.0)
    manual = (comps["spatial_nll"] + comps["mass_huber"]
              + 0.01 * comps["kl"])
    assert comps["total"].item() == pytest.approx(manual.item(), rel=1e-12)
    assert comps["projection_mse"].item() == 0.0
