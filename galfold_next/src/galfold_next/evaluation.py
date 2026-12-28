"""Scientific evaluation of GALFOLD-NEXT on held-out galaxies (mission Phase 7).

All metrics are computed in the DEPLOYABLE prior-only mode unless the
record explicitly says ``posterior_assisted`` (target summary used; a
training diagnostic that must never be reported as image-only performance).

Metric definitions:
- ``tv``: total variation between predicted voxel PDF and true normalised
  volume, 0.5 * sum |p - q| (per galaxy, then mean).
- ``mae`` / ``rmse``: mean-absolute and root-mean-squared voxel error of
  the normalised density (per-voxel, averaged over voxels and galaxies).
- ``pearson_r``: voxel-wise correlation between predicted and true
  normalised densities.
- ``mass_rel_err``: |M_pred - M_true| / M_true (mean and median);
  ``mass_dex_err``: |log10 M_pred - log10 M_true| in dex.
- ``mass_conservation_error``: |sum_voxel(M) - M_pred| / M_pred; exact ~0
  by construction (softmax PDF x exp(log_mass)) - reported as a
  verification, and ``prob_sum_err``: |sum(prob) - 1|.
- ``projection_mse``: dimensionless relative MSE between the predicted
  mass volume's axis projections and the target's clean intrinsic mass
  projections (three axes, mean). Doubles as the multi-view consistency
  metric: the reconstruction is compared against every orthogonal view
  of the target, in the same physical units.
- ``sample_diversity_tv`` / ``voxel_sample_std``: spread across prior
  draws (descriptive uncertainty, no analytic assumption).
- ``coverage68`` / ``coverage95``: empirical fraction of voxels whose true
  normalised value lies inside the [16,84] / [2.5,97.5] percentile bands
  of the S prior draws (uncertainty calibration; nominal 0.68 / 0.95).
- ``mass_coverage95``: fraction of galaxies whose true mass falls inside
  the 95% percentile band of the S mass draws.
"""
from __future__ import annotations

from typing import Dict

import numpy as np
import torch

from .losses import projection_relative_mse, project_volume


def _axis_projections(vol: torch.Tensor) -> torch.Tensor:
    """(B,3,D,D) axis projections of a (B,D,D,D) mass volume."""
    return torch.stack([project_volume(vol, a) for a in ("x", "y", "z")],
                       dim=1)


def evaluate_split(model, tensors: Dict, n_samples: int = 8,
                   seed: int = 1234, mode: str = "prior_only",
                   batch: int = 16) -> Dict[str, float]:
    if mode not in ("prior_only", "posterior_assisted"):
        raise ValueError(mode)
    model.eval()
    device = next(model.parameters()).device
    n = len(tensors["target_frac"])
    d = model.config.out_vox
    per_g: Dict[str, list] = {k: [] for k in
                               ("tv", "mae", "rmse", "pearson_r",
                                "mass_rel_err", "mass_dex_err",
                                "mass_conservation_error", "prob_sum_err",
                                "projection_mse")}
    coverage_hits68 = coverage_hits95 = n_vox_total = 0
    mass_cov_hits = 0
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for lo in range(0, n, batch):
            idx = torch.arange(lo, min(lo + batch, n))
            images = tensors["images"].index_select(0, idx).to(device)
            mask = tensors["view_mask"].index_select(0, idx).to(device)
            frac = tensors["target_frac"].index_select(0, idx)
            log_mass_true = tensors["log_mass_true"].index_select(0, idx)
            clean = tensors["clean_views"].index_select(0, idx)
            b = len(idx)
            phi = model.encode_views(images, mask)
            if mode == "prior_only":
                _, prob, log_mass = model.sample_prior(
                    phi, n_samples=n_samples, generator=gen)
            else:
                summary = tensors["target_summary"].index_select(0, idx
                                                                 ).to(device)
                _, prob1, log_mass1 = model.posterior_sample(
                    phi, summary, generator=gen)
                prob = prob1.unsqueeze(0).repeat(n_samples, 1, 1)
                log_mass = log_mass1.unsqueeze(0).repeat(n_samples, 1)
            s = prob.shape[0]
            # aggregate over draws: mean predictor for point metrics
            prob_mean = prob.mean(dim=0)                   # (b, V)
            mass_pred = torch.exp(log_mass.mean(dim=0))   # (b,)
            mass_true = torch.exp(log_mass_true)

            tv = 0.5 * (prob_mean - frac).abs().sum(dim=1)
            mae = (prob_mean - frac).abs().mean(dim=1)
            rmse = ((prob_mean - frac) ** 2).mean(dim=1).sqrt()
            pf, tf = prob_mean.flatten(), frac.flatten()
            pear = torch.corrcoef(torch.stack([pf, tf]))[0, 1] \
                if b > 1 else torch.tensor(float("nan"))
            rel = (mass_pred - mass_true).abs() / mass_true
            dex = (torch.log10(mass_pred) - torch.log10(mass_true)).abs()
            cons = (prob_mean * mass_pred.unsqueeze(-1)).sum(dim=1)
            cons_err = (cons - mass_pred).abs() / mass_pred
            psum_err = (prob_mean.sum(dim=1) - 1).abs()

            vol = (prob_mean * mass_pred.unsqueeze(-1)).view(-1, d, d, d)
            proj = _axis_projections(vol)                  # (b,3,d,d)
            pjm = [projection_relative_mse(
                proj[:, k], clean[:, k]) for k in range(3)]
            pjm = torch.stack([torch.as_tensor(x) for x in pjm])

            for i in range(b):
                per_g["tv"].append(float(tv[i]))
                per_g["mae"].append(float(mae[i]))
                per_g["rmse"].append(float(rmse[i]))
                per_g["mass_rel_err"].append(float(rel[i]))
                per_g["mass_dex_err"].append(float(dex[i]))
                per_g["mass_conservation_error"].append(float(cons_err[i]))
                per_g["prob_sum_err"].append(float(psum_err[i]))
                per_g["projection_mse"].append(float(pjm.mean()))
            per_g["pearson_r"].append(float(pear) if b > 1 else float("nan"))

            # uncertainty calibration (prior draws)
            q16 = torch.quantile(prob, 0.16, dim=0)
            q84 = torch.quantile(prob, 0.84, dim=0)
            q025 = torch.quantile(prob, 0.025, dim=0)
            q975 = torch.quantile(prob, 0.975, dim=0)
            in68 = ((frac >= q16) & (frac <= q84)).float().mean().item()
            in95 = ((frac >= q025) & (frac <= q975)).float().mean().item()
            coverage_hits68 += in68 * b
            coverage_hits95 += in95 * b
            n_vox_total += b
            lm_lo = torch.quantile(log_mass, 0.025, dim=0)
            lm_hi = torch.quantile(log_mass, 0.975, dim=0)
            mass_cov_hits += ((log_mass_true >= lm_lo)
                              & (log_mass_true <= lm_hi)).sum().item()

            # sample diversity
            if s > 1:
                pair_tv = [0.5 * (prob[i] - prob[j]).abs().sum(dim=1).mean()
                           for i in range(s) for j in range(i + 1, s)]
                per_g.setdefault("sample_diversity_tv", []).append(float(
                    torch.stack([torch.as_tensor(t)
                                 for t in pair_tv]).mean()))
            else:
                per_g.setdefault("sample_diversity_tv", []).append(0.0)
            per_g.setdefault("voxel_sample_std", [])
            per_g["voxel_sample_std"].append(
                float(prob.std(dim=0, unbiased=False).mean()))

    out = {}
    for k, v in per_g.items():
        finite = [x for x in v if np.isfinite(x)]
        out[k] = float(np.mean(finite)) if finite else float("nan")
        out[k + "_median"] = float(np.median(finite)) if finite \
            else float("nan")
        out[k + "_std"] = float(np.std(finite)) if finite else float("nan")
    out["coverage68"] = coverage_hits68 / n_vox_total
    out["coverage95"] = coverage_hits95 / n_vox_total
    out["mass_coverage95"] = mass_cov_hits / n
    out["n_systems"] = n
    out["n_samples"] = n_samples
    out["mode"] = mode
    out["uses_target_summary"] = mode == "posterior_assisted"
    return out


def mean_predictor_baseline(train_t, eval_t) -> Dict[str, float]:
    """Train-set mean volume + mean log-mass; uses no images (reference)."""
    mean_frac = train_t["target_frac"].mean(dim=0, keepdim=True)
    mean_lm = train_t["log_mass_true"].mean()
    frac = eval_t["target_frac"]
    lm_true = eval_t["log_mass_true"]
    d = int(round(frac.shape[-1] ** (1.0 / 3.0)))
    tv = 0.5 * (mean_frac.expand_as(frac) - frac).abs().sum(dim=1)
    rel = (torch.exp(mean_lm) - torch.exp(lm_true)).abs() \
        / torch.exp(lm_true)
    vol = (mean_frac * torch.exp(mean_lm)).view(-1, d, d, d)
    proj = _axis_projections(vol)
    clean = eval_t["clean_views"]
    pjm = float(torch.stack([projection_relative_mse(
        proj[:, k], clean[:, k]) for k in range(3)]).mean())
    return {"tv": float(tv.mean()), "tv_std": float(tv.std()),
            "mae": float((mean_frac.expand_as(frac) - frac).abs().mean()),
            "rmse": float(((mean_frac.expand_as(frac) - frac) ** 2)
                          .mean().sqrt()),
            "mass_rel_err": float(rel.mean()),
            "mass_rel_err_median": float(rel.median()),
            "projection_mse": pjm, "n_systems": int(len(frac)),
            "mode": "mean_predictor", "uses_target_summary": False}
