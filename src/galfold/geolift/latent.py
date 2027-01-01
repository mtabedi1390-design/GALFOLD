"""Hierarchical Variational Latent (probabilistic stage).

Two octree levels of Gaussian latents with an explicit hierarchy:

- coarse:  q(z_c | x) = N(mu_c, sigma_c^2) per L1^3 cell, prior p(z_c) = N(0, I);
- fine:    q(z_f | x, z_c) = N(mu_f, sigma_f^2) per L2^3 cell, produced from
            the fine-pooled reasoner features *concatenated with the sampled
            coarse latent*;
- the fine prior is *learned and conditional*: p(z_f | z_c) =
            N(mu_p(z_c), sigma_p(z_c)^2), so the fine KL is the exact
            closed-form KL(q(z_f|x,z_c) || p(z_f|z_c)) — a proper
            conditional VAE hierarchy (Sohn et al. 2015), not two flat VAEs;
- reparameterised sampling; log-variances bounded; posterior-collapse
  diagnostics; a teacher distillation hook toward hierarchical targets.

The KL is a *mean over cells* per level so the loss scale does not grow
with the grid resolution.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn


def pool_cells_to_level(h: torch.Tensor, grid: int, L: int) -> torch.Tensor:
    """Average-pool grid-cell features (B, G^3, C) onto an L^3 level."""
    B, N, C = h.shape
    G = int(round(N ** (1 / 3)))
    if L > G or G % L:
        raise ValueError(f"pool level {L} incompatible with grid {G}")
    s = G // L
    g = h.view(B, L, s, L, s, L, s, C).permute(0, 1, 3, 5, 2, 4, 6, 7)
    return g.mean(dim=(4, 5, 6)).reshape(B, L ** 3, C)


def upsample_level(z: torch.Tensor, L1: int, L2: int) -> torch.Tensor:
    B, N1, C = z.shape
    if L1 == L2:
        return z
    z3 = z.view(B, L1, L1, L1, C)
    up = torch.nn.functional.interpolate(z3.permute(0, 4, 1, 2, 3).reshape(B * C, 1, L1, L1, L1),
                                         size=(L2, L2, L2), mode="nearest").reshape(B, C, L2 ** 3)
    return up.permute(0, 2, 1)


def _bounded_logvar(x: torch.Tensor) -> torch.Tensor:
    return (2.0 * torch.nn.functional.logsigmoid(x)).clamp(min=-14.0, max=4.0)


class HierarchicalVariationalLatent(nn.Module):
    def __init__(self, in_channels: int, latent_channels: int = 16,
                 coarse: int = 4, fine: int = 8, grid: int = 16):
        super().__init__()
        self.coarse, self.fine, self.grid = coarse, fine, grid
        self.latent_channels = latent_channels
        self.post_c = nn.Sequential(nn.LayerNorm(in_channels), nn.Linear(in_channels, 2 * latent_channels))
        self.post_f = nn.Sequential(nn.LayerNorm(in_channels + latent_channels),
                                    nn.Linear(in_channels + latent_channels, 2 * latent_channels))
        self.prior_f = nn.Sequential(nn.LayerNorm(latent_channels),
                                     nn.Linear(latent_channels, 2 * latent_channels))
        self.report = {"component": "hierarchical_variational_latent", "levels": [coarse, fine]}

    def forward(self, h: torch.Tensor, sample: bool = True) -> dict:
        hc = pool_cells_to_level(h, self.grid, self.coarse)
        mu_c, logvar_c = self.post_c(hc).chunk(2, dim=-1)
        logvar_c = _bounded_logvar(logvar_c)
        zc = mu_c + torch.randn_like(mu_c) * (0.5 * logvar_c).exp() if sample else mu_c
        hf = pool_cells_to_level(h, self.grid, self.fine)
        zc_up = upsample_level(zc, self.coarse, self.fine)
        mu_f, logvar_f = self.post_f(torch.cat([hf, zc_up], dim=-1)).chunk(2, dim=-1)
        logvar_f = _bounded_logvar(logvar_f)
        zf = mu_f + torch.randn_like(mu_f) * (0.5 * logvar_f).exp() if sample else mu_f
        mu_p, logvar_p = self.prior_f(zc_up).chunk(2, dim=-1)
        logvar_p = _bounded_logvar(logvar_p).clamp(max=2.0)
        return {"mu_c": mu_c, "logvar_c": logvar_c, "z_c": zc,
                "mu_f": mu_f, "logvar_f": logvar_f, "z_f": zf,
                "mu_p": mu_p, "logvar_p": logvar_p, "coarse_feats": hc, "fine_feats": hf,
                "hier": [(self.coarse, mu_c, logvar_c), (self.fine, mu_f, logvar_f)]}

    @staticmethod
    def kl_normal(mu: torch.Tensor, logvar: torch.Tensor, mu_p=None, logvar_p=None) -> torch.Tensor:
        """Closed-form diagonal-Gaussian KL (to N(0, I) or to N(mu_p, s_p^2)); mean over cells."""
        if mu_p is None:
            kl = 0.5 * (mu.pow(2) + logvar.exp() - 1.0 - logvar)
        else:
            var, var_p = logvar.exp(), logvar_p.exp()
            kl = 0.5 * ((var + (mu - mu_p) ** 2) / var_p - 1.0 + logvar_p - logvar)
        return kl.sum(dim=-1).mean()

    def kl(self, out: dict) -> torch.Tensor:
        return (self.kl_normal(out["mu_c"], out["logvar_c"]) +
                self.kl_normal(out["mu_f"], out["logvar_f"], out["mu_p"], out["logvar_p"]))

    def teacher_distillation(self, out: dict, targets: dict) -> torch.Tensor:
        """Posterior alignment toward Teacher hierarchy mass fractions (training only).

        ``targets`` maps level L -> (B, L^3) normalised mass fractions (or
        (L^3,) shared). The first latent channel per level, passed through a
        softmax over cells, is aligned to the target fractions by L2.
        """
        loss = None
        for (L, mu, _), (TL, frac) in zip(out["hier"], sorted(targets.items())):
            if TL != L or frac is None:
                continue
            B, n_cells = mu.shape[0], mu.shape[1]
            tgt = torch.as_tensor(np.asarray(frac), dtype=mu.dtype, device=mu.device).reshape(-1)
            if tgt.numel() == B * n_cells:
                tgt = tgt.view(B, n_cells)
            elif tgt.numel() == n_cells:
                tgt = tgt.view(1, n_cells).expand(B, -1)
            else:
                continue
            tgt = tgt / tgt.clamp(min=1e-12)
            head = torch.softmax(mu[..., 0].reshape(B, n_cells), dim=-1)
            term = (head - tgt).pow(2).mean()
            loss = term if loss is None else loss + term
        if loss is None:
            loss = torch.zeros((), device=out["mu_c"].device)
        return loss

    def collapse_diagnostic(self, out: dict, threshold: float = 1e-3) -> dict:
        diag = {}
        for name, lv in (("coarse", out["logvar_c"]), ("fine", out["logvar_f"])):
            active = (lv.exp() < 1.0 - threshold).float().mean().item()
            diag[name] = {"active_fraction": float(active), "mean_var": float(lv.exp().mean().item())}
        return diag

    def efficiency_report(self) -> dict:
        return dict(self.report)
