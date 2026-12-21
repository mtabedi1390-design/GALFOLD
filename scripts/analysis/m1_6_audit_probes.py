#!/usr/bin/env python3
"""M1.6 audit probes A1-A4 on the NumPy cVAE closure problem.

Reproduces the empirical evidence cited in docs/M1_6_MODEL_AUDIT.md:
  A1 posterior information dependence (x vs target summary)
  A2 prior-only quality vs posterior and vs a mean predictor
  A3 posterior sample diversity (is the stochastic latent used?)
  A4 latent utilisation statistics after closure training

Pure NumPy (no torch required). Training config mirrors
tests/test_cvae3d_training.py: 12 synthetic blobs, 300 Adam steps, seed 0.

Usage: python scripts/analysis/m1_6_audit_probes.py [--json OUT.json]
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

from galfold.models.cvae3d import CVAE3D, ModelConfig  # noqa: E402

N, VOX, COARSE = 12, 8, 4


def closure_problem():
    rng = np.random.default_rng(20261221)
    frac = np.zeros((N, VOX ** 3))
    log_mass = np.zeros(N)
    grid = np.arange(VOX) + 0.5
    xx, yy, zz = np.meshgrid(grid, grid, grid, indexing="ij")
    for i in range(N):
        c = rng.uniform(1.5, VOX - 1.5, size=3)
        s = rng.uniform(1.0, 2.2)
        blob = np.exp(-(((xx - c[0]) ** 2 + (yy - c[1]) ** 2
                        + (zz - c[2]) ** 2) / (2 * s * s)))
        frac[i] = (blob / blob.sum()).ravel()
        log_mass[i] = np.log(rng.uniform(5e9, 5e10))
    signal = (frac * np.exp(log_mass)[:, None]).reshape(N, VOX, VOX, VOX)
    proj = signal.sum(axis=2)
    img = np.log1p(proj / (proj.max(axis=(1, 2), keepdims=True) + 1e-12))
    x = img.reshape(N, -1)
    x = (x - x.mean(0, keepdims=True)) / (x.std(0, keepdims=True) + 1e-6)
    summary = (frac.reshape(N, 2, COARSE, 2, COARSE, 2, COARSE)
               .sum(axis=(2, 4, 6)).reshape(N, -1))
    return x, summary, frac, log_mass


def train(model, x, summary, frac, log_mass, steps=300, lr=3e-3):
    st = {"m": {}, "v": {}}
    nrng = np.random.default_rng(0)

    def lg():
        mq, lq, _ = model.encode_posterior(x, summary)
        mp, lp, _ = model.encode_prior(x)
        eps = nrng.standard_normal(mq.shape)
        z = mq + np.exp(0.5 * lq) * eps
        prob, lm, _, cache = model.forward(x, z=z)
        return model.backward(x, summary, frac, log_mass, prob, lm, z, cache,
                             mq, lq, mp, lp, eps,
                             w_spatial=1.0, w_mass=1.0, w_kl=0.01)

    g, ls = lg()
    for t in range(1, steps + 1):
        g, ls = lg()
        for k in model.p:
            st["m"][k] = 0.9 * st["m"].get(k, 0.0) + 0.1 * g[k]
            st["v"][k] = 0.999 * st["v"].get(k, 0.0) + 0.001 * g[k] ** 2
            model.p[k] -= (lr * (st["m"][k] / (1 - 0.9 ** t))
                           / (np.sqrt(st["v"][k] / (1 - 0.999 ** t)) + 1e-8))
    return ls


def tv(pred, tgt):
    return float(0.5 * np.abs(pred.reshape(N, VOX, VOX, VOX)
                              - tgt.reshape(N, VOX, VOX, VOX)
                              ).sum(axis=(1, 2, 3)).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    x, summary, frac, log_mass = closure_problem()
    model = CVAE3D(ModelConfig(in_dim=x.shape[1], latent=8, hidden=64,
                               coarse=COARSE, out_vox=VOX, seed=0))
    ls = train(model, x, summary, frac, log_mass)

    x_noise = np.random.default_rng(99).normal(size=x.shape)
    wrong_s = np.roll(summary, 5, axis=0)

    mq, lq, _ = model.encode_posterior(x, summary)
    p_post, lm_post, _, _ = model.forward(x, z=mq)
    mq_xn, _, _ = model.encode_posterior(x_noise, summary)
    p_xn, _, _, _ = model.forward(x_noise, z=mq_xn)
    mq_ws, _, _ = model.encode_posterior(x, wrong_s)
    p_ws, _, _, _ = model.forward(x, z=mq_ws)
    mp, lp, _ = model.encode_prior(x)
    p_prior, lm_prior, _, _ = model.forward(x, z=mp)
    mp_n, _ = model.encode_prior(x_noise)[0], None
    p_priorn, _, _, _ = model.forward(x_noise, z=mp_n)

    draws = [model.forward(x, z=mq + np.exp(0.5 * lq)
                           * np.random.default_rng(1000 + k)
                           .standard_normal(mq.shape))[0]
             for k in range(5)]
    diversity = float(np.mean([tv(draws[k], draws[0]) for k in range(1, 5)]))
    mean_frac = np.tile(frac.mean(0), (N, 1))

    out = {
        "probe": "m1_6_audit_probes",
        "training_config": {"steps": 300, "lr": 3e-3, "seed": 0,
                            "w_kl": 0.01, "samples": N},
        "final_losses": {k: round(float(v), 4) for k, v in ls.items()},
        "A1_posterior_information_dependence": {
            "tv_posterior_correct_inputs": round(tv(p_post, frac), 4),
            "tv_posterior_noisy_x_correct_summary": round(tv(p_xn, frac), 4),
            "tv_posterior_correct_x_wrong_summary": round(tv(p_ws, frac), 4),
            "interpretation": ("summary channel has ~no effect when x is "
                               "correct; x dominates when summary is correct"),
        },
        "A2_prior_vs_posterior_vs_baseline": {
            "tv_prior_only": round(tv(p_prior, frac), 4),
            "tv_posterior": round(tv(p_post, frac), 4),
            "tv_prior_noisy_x": round(tv(p_priorn, frac), 4),
            "tv_mean_predictor_baseline": round(tv(mean_frac, frac), 4),
        },
        "A3_posterior_sample_diversity": {
            "mean_pairwise_tv_across_5_draws": round(diversity, 4),
        },
        "A4_latent_utilisation": {
            "posterior_std_z_mean": float(np.exp(0.5 * lq).mean()),
            "prior_std_z_mean": float(np.exp(0.5 * lp).mean()),
            "mu_q_spread_across_samples": float(mq.std(axis=0).mean()),
            "mu_p_spread_across_samples": float(mp.std(axis=0).mean()),
            "mu_q_vs_mu_p_maxdiff": float(np.abs(mq - mp).max()),
            "lv_q_range": [float(lq.min()), float(lq.max())],
            "lv_p_range": [float(lp.min()), float(lp.max())],
        },
        "mass_ratio_posterior": np.round(
            np.exp(lm_post - log_mass), 3).tolist(),
        "mass_ratio_prior": np.round(
            np.exp(lm_prior - log_mass), 3).tolist(),
    }
    text = json.dumps(out, indent=1)
    print(text)
    if args.json:
        with open(args.json, "w") as fh:
            fh.write(text)


if __name__ == "__main__":
    main()
