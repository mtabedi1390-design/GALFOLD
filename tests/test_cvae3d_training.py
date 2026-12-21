"""Synthetic closure training smoke test for the corrected cVAE gradients.

Trains the NumPy cVAE on a controlled synthetic problem whose inputs are
line-of-sight projections of the 3D target itself (smooth blobs with varying
total mass), using the same Adam loop as the M1.5 baseline script. The test
asserts that the objective actually decreases under the hand-written
gradients — the property that was unverifiable while the KL derivative was
wrong.

Scope: this is a software-level closure check on synthetic data with fixed
seeds. It is not evidence of astronomical reconstruction skill, not a
generalisation result, and its numbers must never be compared against the
real-DR2 M1.5 metrics as if they measured the same thing.
"""

from __future__ import annotations

import numpy as np

from galfold.models.cvae3d import CVAE3D, ModelConfig

N_SAMPLES = 12
VOX = 8
COARSE = 4
STEPS = 300
LR = 3e-3


def _make_synthetic_problem(seed: int = 20261221):
    rng = np.random.default_rng(seed)
    frac = np.zeros((N_SAMPLES, VOX**3))
    log_mass = np.zeros(N_SAMPLES)
    grid = np.arange(VOX) + 0.5
    xx, yy, zz = np.meshgrid(grid, grid, grid, indexing="ij")
    for i in range(N_SAMPLES):
        centre = rng.uniform(1.5, VOX - 1.5, size=3)
        sigma = rng.uniform(1.0, 2.2)
        blob = np.exp(
            -(((xx - centre[0]) ** 2 + (yy - centre[1]) ** 2 + (zz - centre[2]) ** 2)
              / (2.0 * sigma * sigma))
        )
        frac[i] = (blob / blob.sum()).ravel()
        log_mass[i] = np.log(rng.uniform(5e9, 5e10))

    # Input "images": LOS projection of the mass-weighted signal, log1p
    # compressed and standardised, mirroring the M1.5 input pipeline shape.
    signal = (frac * np.exp(log_mass)[:, None]).reshape(N_SAMPLES, VOX, VOX, VOX)
    proj = signal.sum(axis=2)
    img = np.log1p(proj / (proj.max(axis=(1, 2), keepdims=True) + 1e-12))
    x = img.reshape(N_SAMPLES, -1)
    x = (x - x.mean(0, keepdims=True)) / (x.std(0, keepdims=True) + 1e-6)

    # Eight-value coarse mass-fraction summary (2^3 blocks), the same
    # summary construction the baseline script uses for 64^3 targets.
    summary = (
        frac.reshape(N_SAMPLES, 2, COARSE, 2, COARSE, 2, COARSE)
        .sum(axis=(2, 4, 6))
        .reshape(N_SAMPLES, -1)
    )
    return x, summary, frac, log_mass


def _adam_step(params, state, grads, lr, step, b1=0.9, b2=0.999, eps=1e-8):
    for key in params:
        state["m"][key] = b1 * state["m"].get(key, 0.0) + (1 - b1) * grads[key]
        state["v"][key] = b2 * state["v"].get(key, 0.0) + (1 - b2) * grads[key] ** 2
        m_hat = state["m"][key] / (1 - b1**step)
        v_hat = state["v"][key] / (1 - b2**step)
        params[key] -= lr * m_hat / (np.sqrt(v_hat) + eps)


def test_corrected_gradients_reduce_loss_on_synthetic_projection_closure():
    x, summary, frac, log_mass = _make_synthetic_problem()
    model = CVAE3D(
        ModelConfig(
            in_dim=x.shape[1],
            latent=8,
            hidden=64,
            coarse=COARSE,
            out_vox=VOX,
            seed=0,
        )
    )
    noise_rng = np.random.default_rng(0)
    state = {"m": {}, "v": {}}

    def loss_and_grads():
        mu_q, lv_q, _ = model.encode_posterior(x, summary)
        mu_p, lv_p, _ = model.encode_prior(x)
        eps = noise_rng.standard_normal(mu_q.shape)
        z = mu_q + np.exp(0.5 * lv_q) * eps
        prob, log_mass_pred, _, cache = model.forward(x, z=z)
        return model.backward(
            x, summary, frac, log_mass, prob, log_mass_pred, z, cache,
            mu_q, lv_q, mu_p, lv_p, eps,
            w_spatial=1.0, w_mass=1.0, w_kl=0.01,
        )

    grads, initial_losses = loss_and_grads()
    for step in range(1, STEPS + 1):
        grads, losses = loss_and_grads()
        _adam_step(model.p, state, grads, LR, step)

    # The final evaluated losses must be strictly better than the initial
    # ones on every term the optimiser is asked to reduce.
    assert np.isfinite(losses["total"])
    assert losses["total"] < 0.5 * initial_losses["total"]
    assert losses["spatial_nll"] < initial_losses["spatial_nll"] - 0.5
    assert losses["mass_huber"] < 0.1 * initial_losses["mass_huber"]
    # KL must not diverge (the pre-correction historical run saw KL climb
    # into the thousands within 250 steps).
    assert losses["kl"] < initial_losses["kl"]
    assert losses["kl"] < 10.0

    # Posterior reconstruction sanity: total variation to the target stays
    # well below the uniform-vs-blob scale (TV of ~1 for disjoint supports).
    mu_q, _, _ = model.encode_posterior(x, summary)
    prob, log_mass_pred, _, _ = model.forward(x, z=mu_q)
    pred = prob.reshape(N_SAMPLES, VOX, VOX, VOX)
    target = frac.reshape(N_SAMPLES, VOX, VOX, VOX)
    tv = 0.5 * np.abs(pred - target).sum(axis=(1, 2, 3))
    assert np.all(tv < 0.5)
    mass_ratio = np.exp(log_mass_pred - log_mass)
    assert np.all((mass_ratio > 0.5) & (mass_ratio < 2.0))
