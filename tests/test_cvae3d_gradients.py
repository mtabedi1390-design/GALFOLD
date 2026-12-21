"""Extended finite-difference audit of the hand-written cVAE backward pass.

The original M1.5 check (`tests/test_cvae3d.py::test_gradients_match_finite_differences`)
examined one coordinate of ten weight matrices with ``eps = 0``. That was not
enough: the historical KL derivative bug hid in a later parameter, and the
projection-consistency branch was disabled and never differentiated at all.

This module audits the corrected implementation against central finite
differences on the *reported* loss:

- every parameter (weights and biases), four coordinates each;
- each objective term in isolation (spatial NLL, mass Huber, KL,
  projection consistency) as well as the combined objective;
- the reparameterisation path with a non-zero ``eps``;
- clipped log-variance heads inside and outside their clip bounds;
- exact agreement between the components of the reported loss dictionary
  and the weighted total whose gradient is checked.

These are numerical-correctness tests of the analytic gradients. They are
not evidence of model quality, and they say nothing about whether the
objective itself is scientifically adequate.
"""

from __future__ import annotations

import numpy as np
import pytest

from galfold.models.cvae3d import CVAE3D, ModelConfig

IN_DIM = 16
LATENT = 4
HIDDEN = 16
COARSE = 4
OUT_VOX = 8
N_SAMPLES = 3
SUMMARY_DIM = 8

# Four deterministic coordinates per parameter: first, quarter, middle, last.
COORD_FRACTIONS = (0.0, 0.33, 0.5, 1.0)

TERM_CONFIGS = {
    "spatial_only": dict(w_spatial=1.0, w_mass=0.0, w_kl=0.0, w_proj=0.0),
    "mass_only": dict(w_spatial=0.0, w_mass=1.0, w_kl=0.0, w_proj=0.0),
    "kl_only": dict(w_spatial=0.0, w_mass=0.0, w_kl=1.0, w_proj=0.0),
    "projection_only": dict(w_spatial=0.0, w_mass=0.0, w_kl=0.0, w_proj=1.0),
    "combined": dict(w_spatial=1.0, w_mass=1.0, w_kl=0.01, w_proj=0.5),
}


def build(seed: int = 0) -> CVAE3D:
    config = ModelConfig(
        in_dim=IN_DIM,
        latent=LATENT,
        hidden=HIDDEN,
        coarse=COARSE,
        out_vox=OUT_VOX,
        summary_dim=SUMMARY_DIM,
        seed=seed,
    )
    return CVAE3D(config)


def batch(seed: int = 1):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(N_SAMPLES, IN_DIM))
    summary = rng.normal(size=(N_SAMPLES, SUMMARY_DIM))
    frac = rng.random((N_SAMPLES, OUT_VOX**3))
    frac /= frac.sum(axis=1, keepdims=True)
    log_mass_true = np.log(rng.uniform(1e9, 1e10, size=N_SAMPLES))
    target_proj = rng.random((N_SAMPLES, OUT_VOX, OUT_VOX))
    target_proj /= target_proj.sum(axis=(1, 2), keepdims=True)
    # Non-zero reparameterisation noise: with eps = 0 the reparameterisation
    # path contributes nothing and the log-variance gradients are only
    # exercised through the KL term.
    eps = rng.standard_normal((N_SAMPLES, LATENT))
    return x, summary, frac, log_mass_true, target_proj, eps


def loss_and_grad(model, weights, data=None):
    x, summary, frac, log_mass_true, target_proj, eps = data or batch()
    mu_q, lv_q, _ = model.encode_posterior(x, summary)
    mu_p, lv_p, _ = model.encode_prior(x)
    z = mu_q + np.exp(0.5 * lv_q) * eps
    prob, log_mass, _, cache = model.forward(x, z=z)
    grads, losses = model.backward(
        x, summary, frac, log_mass_true, prob, log_mass, z, cache,
        mu_q, lv_q, mu_p, lv_p, eps,
        w_spatial=weights["w_spatial"],
        w_mass=weights["w_mass"],
        w_kl=weights["w_kl"],
        target_proj=target_proj,
        w_proj=weights["w_proj"],
    )
    return losses, grads


def _coordinates(shape):
    flat_size = int(np.prod(shape))
    seen = set()
    for fraction in COORD_FRACTIONS:
        index = min(flat_size - 1, int(round(fraction * (flat_size - 1))))
        if index not in seen:
            seen.add(index)
            yield np.unravel_index(index, shape)


@pytest.mark.parametrize("term", sorted(TERM_CONFIGS))
def test_every_parameter_matches_finite_differences(term):
    weights = TERM_CONFIGS[term]
    model = build(seed=3)
    data = batch(seed=11)
    _, grads = loss_and_grad(model, weights, data)

    step = 1e-5
    for key in sorted(model.p):
        param = model.p[key]
        assert key in grads, key
        assert grads[key].shape == param.shape
        for index in _coordinates(param.shape):
            original = float(param[index])
            param[index] = original + step
            plus, _ = loss_and_grad(model, weights, data)
            param[index] = original - step
            minus, _ = loss_and_grad(model, weights, data)
            param[index] = original
            numeric = (plus["total"] - minus["total"]) / (2.0 * step)
            analytic = float(grads[key][index])
            assert abs(numeric - analytic) <= 1e-5 * max(1.0, abs(numeric)), (
                f"{term}: {key}{index}: numeric={numeric!r} analytic={analytic!r}"
            )


def test_reported_loss_is_the_exact_weighted_sum():
    weights = TERM_CONFIGS["combined"]
    model = build(seed=5)
    losses, _ = loss_and_grad(model, weights, batch(seed=7))
    expected = (
        weights["w_spatial"] * losses["spatial_nll"]
        + weights["w_mass"] * losses["mass_huber"]
        + weights["w_kl"] * losses["kl"]
        + weights["w_proj"] * losses["projection_mse"]
    )
    assert losses["total"] == pytest.approx(expected, rel=1e-12, abs=1e-12)


def test_projection_term_scales_with_w_proj_in_loss_and_gradient():
    """Regression for the projection-gradient scaling repair.

    The gradient of ``w_proj * mean(residual^2)`` must scale linearly with
    ``w_proj`` and must be the gradient of the *reported* loss (the previous
    implementation scaled it by the batch size relative to the reported
    mean and dropped ``w_proj`` from the reported loss).
    """
    data = batch(seed=13)
    model_a = build(seed=17)
    model_b = build(seed=17)  # identical parameters
    base = dict(w_spatial=0.0, w_mass=0.0, w_kl=0.0, w_proj=1.0)
    doubled = dict(base, w_proj=2.0)

    losses_a, grads_a = loss_and_grad(model_a, base, data)
    losses_b, grads_b = loss_and_grad(model_b, doubled, data)

    assert losses_a["projection_mse"] == pytest.approx(
        losses_b["projection_mse"], rel=1e-12
    )
    assert losses_b["total"] == pytest.approx(2.0 * losses_a["total"], rel=1e-12)
    for key in model_a.p:
        np.testing.assert_allclose(
            grads_b[key], 2.0 * grads_a[key], rtol=1e-10, atol=1e-12, err_msg=key
        )


def test_reparameterisation_path_contributes_to_log_variance_gradients():
    """With eps != 0 the decoder loss must reach lv_q through z."""
    weights = TERM_CONFIGS["spatial_only"]
    data = batch(seed=19)
    model = build(seed=23)

    _, grads_eps = loss_and_grad(model, weights, data)
    x, summary, frac, log_mass_true, target_proj, eps = data
    zero_eps_data = (x, summary, frac, log_mass_true, target_proj, np.zeros_like(eps))
    _, grads_zero = loss_and_grad(model, weights, zero_eps_data)

    # The reparameterisation term dz/dlv_q = 0.5 * exp(0.5 lv_q) * eps is
    # non-zero only for non-zero eps, so the encoder log-variance gradient
    # must differ between the two runs.
    assert not np.allclose(grads_eps["Wq_lv"], grads_zero["Wq_lv"])
    assert not np.allclose(grads_eps["bq_lv"], grads_zero["bq_lv"])


def test_clipped_log_variance_heads_flow_gradient_inside_the_bounds():
    """Inside (-8, 6) the clip must be transparent; outside it must gate."""
    weights = TERM_CONFIGS["kl_only"]
    data = batch(seed=29)
    model = build(seed=31)

    # Default initialisation: pre-activations are well inside the bounds.
    _, grads_inside = loss_and_grad(model, weights, data)
    _, _, cache_q = model.encode_posterior(data[0], data[1])
    assert np.all(np.abs(cache_q["h"] @ model.p["Wq_lv"] + model.p["bq_lv"]) < 6.0)
    assert np.any(np.abs(grads_inside["Wq_lv"]) > 0.0)
    assert np.any(np.abs(grads_inside["bq_lv"]) > 0.0)

    # Push both heads far outside the bounds: gradients must vanish there
    # (the existing clip-boundary contract in tests/test_cvae3d.py covers
    # the zero-gradient case; here we confirm the contrast).
    model.p["bq_lv"][:] = 100.0
    model.p["bp_lv"][:] = -100.0
    _, grads_outside = loss_and_grad(model, weights, data)
    np.testing.assert_array_equal(grads_outside["bq_lv"], np.zeros_like(grads_outside["bq_lv"]))
    np.testing.assert_array_equal(grads_outside["bp_lv"], np.zeros_like(grads_outside["bp_lv"]))
    # Weight matrices feeding the clipped heads are gated too.
    np.testing.assert_array_equal(grads_outside["Wq_lv"], np.zeros_like(grads_outside["Wq_lv"]))
    np.testing.assert_array_equal(grads_outside["Wp_lv"], np.zeros_like(grads_outside["Wp_lv"]))
