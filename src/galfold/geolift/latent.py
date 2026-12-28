"""Hierarchical Variational Latent (probabilistic stage).

The reasoner's Single states are pooled onto two octree levels (coarse L1^3
and fine L2^3 grids) and mapped to Gaussian posteriors:

- coarse level: q(z_c | x) = N(mu_c, sigma_c^2) per cell, prior N(0, I);
- fine level: q(z_f | z_c, x) = N(mu_f, sigma_f^2) where mu_f/sigma_f are
  produced from the fine pooled features *concatenated with the sampled
  coarse latent* — a hierarchical dependency (the fine latent is conditioned
  on the realized coarse latent, not merely on the observations), which is
  what makes the latent hierarchical rather than two flat VAEs;
- reparameterized sampling; closed-form diagonal KL per level, summed;
- teacher supervision hook: posterior parameters can be distilled toward
  teacher hierarchy targets (training only);
- posterior collapse detection (mean active-dimension fraction).
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import torch
from torch import nn


class HierarchicalVariationalLatent(nn.Module):
    def __init__(self, in_channels: int, latent_channels: int = 16,
                 coarse: int = 4, fine: int = 8, grid: int = 16):
        super().__init__()
        self.coarse, self.fine, self.grid = coarse, fine, grid
        self.latent_channels = latent_channels
        self.post_c = nn.Sequential(nn.LayerNorm(in_channels),
                                     nn.Linear(in_channels, 2 * latent_channels))
        self.post_f = nn.Sequential(nn.LayerNorm(in_channels + latent_channels),
                                     nn.Linear(in_channels + latent_channels, 2 * latent_channels))
        self.report = {"component": "hierarchical_variational_latent",
                       "levels": [coarse, fine]}

    def _pool(self, h: torch.Tensor, L: int) -> torch.Tensor:
        """Average-pool cell singles (B, N=G^3, C) onto an L^3 grid."""
        B, N, C = h.shape
        G = int(round(N ** (1 / 3)))
        if L > G:
            raise ValueError(f"pool level {L} finer than grid {G}")
        s = G // L
        g = h.view(B, L, s, L, s, L, s, C).permute(0, 1, 3, 5, 2, 4, 6, 7)
        return g.mean(dim=(4, 5, 6)).reshape(B, L ** 3, C)

    def posterior(self, h: torch.Tensor) -> dict:
        hc = self._pool(h, self.coarse)
        pc = self.post_c(hc).chunk(2, dim=-1)
        return {"coarse_feats": hc, "mu_c": pc[0],
                "logvar_c": torch.nn.functional.logsigmoid(pc[1]) * 2.0}

    def forward(self, h: torch.Tensor, sample: bool = True) -> dict:
        hc = self._pool(h, self.coarse)
        pc = self.post_c(hc).chunk(2, dim=-1)
        mu_c, logvar_c = pc[0], torch.nn.functional.logsigmoid(pc[1]) * 2.0  # bounded below
        zc = mu_c + torch.randn_like(mu_c) * (0.5 * logvar_c).exp() if sample else mu_c
        hf = self._pool(h, self.fine)
        zc_up = self._upsample(zc, self.coarse, self.fine)
        pf = self.post_f(torch.cat([hf, zc_up], dim=-1)).chunk(2, dim=-1)
        mu_f, logvar_f = pf[0], torch.nn.functional.logsigmoid(pf[1]) * 2.0
        zf = mu_f + torch.randn_like(mu_f) * (0.5 * logvar_f).exp() if sample else mu_f
        return {"mu_c": mu_c, "logvar_c": logvar_c, "z_c": zc,
                "mu_f": mu_f, "logvar_f": logvar_f, "z_f": zf,
                "hier": [(self.coarse, mu_c, logvar_c), (self.fine, mu_f, logvar_f)]}

    def _upsample(self, z: torch.Tensor, L1: int, L2: int) -> torch.Tensor:
        B, N1, C = z.shape
        if L1 == L2:
            return z
        z3 = z.view(B, L1, L1, L1, C)
        up = torch.nn.functional.interpolate(
            z3.permute(0, 4, 1, 2, 3).reshape(B * C, 1, L1, L1, L1),
            size=(L2, L2, L2), mode="nearest").reshape(B, C, L2 ** 3)
        return up.permute(0, 2, 1)

    @staticmethod
    def kl_normal(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """Closed-form diagonal-Gaussian KL to N(0, I): mean over all dims."""
        kl = 0.5 * (mu.pow(2) + logvar.exp() - 1.0 - logvar)
        return kl.sum(dim=-1).mean()

    def kl(self, out: dict) -> torch.Tensor:
        """Total hierarchical KL: coarse + fine (fine to N(0,I|z_c) approx)."""
        return self.kl_normal(out["mu_c"], out["logvar_c"]) + \
            self.kl_normal(out["mu_f"], out["logvar_f"])

    def teacher_distillation(self, out: dict, targets: dict) -> torch.Tensor:
        """Posterior alignment toward teacher hierarchy mass fractions.

        Teacher targets are normalized (sum 1) mass-fraction maps per level;
        the posterior mean summary channel (first latent dim per level,
        mapped through a monotone head) is aligned by an L2 loss on the
        normalized maps. Training only — callers enforce the mode contract.
        """
        loss = None
        for (L, mu, _), (TL, frac) in zip(out["hier"], sorted(targets.items())):
            if TL != L or frac is None:
                continue
            B, n_cells = mu.shape[0], mu.shape[1]
            tgt = torch.as_tensor(np.asarray(frac), dtype=mu.dtype,
                                   device=mu.device).reshape(-1)
            if tgt.numel() == B * n_cells:  # batched targets
                tgt = tgt.view(B, n_cells)
            elif tgt.numel() == n_cells:  # single target, shared batch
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
        """Fraction of latent dims whose posterior variance is ~prior."""
        diag = {}
        for name, lv in (("coarse", out["logvar_c"]), ("fine", out["logvar_f"])):
            active = (lv.exp() < 1.0 - threshold).float().mean().item()
            diag[name] = {"active_fraction": float(active),
                           "mean_var": float(lv.exp().mean().item())}
        return diag

    def efficiency_report(self) -> dict:
        return dict(self.report)
