"""Iterative refinement (recycling) closing the observation-feedback loop.

Decoded field -> differentiable forward operator -> observation residual +
confidence -> feedback features back-projected onto cells -> the Sparse
Pairformer re-reasons -> posterior update -> re-decode. This module owns the
loop and its convergence diagnostics; iteration count K is configurable
(ablation: 0, 1, K). Feedback features are the normalized residual maps
splat onto the lifting grid (image -> cells, the transposed direction of
the lifting module) plus the per-view confidence scalars broadcast to cells.
"""
from __future__ import annotations

from typing import Callable, Optional

import torch
from torch import nn

from .forward_operators import MassProjectionOperator
from .lifting import GeometryAwareLifting
from .residual import ObservationResidualConfidence


def resize_maps_mass_conserving(maps: torch.Tensor, out_hw: int) -> torch.Tensor:
    """Mass-conserving resize of (B, V, H, W) surface-mass maps (2-D)."""
    H = maps.shape[-2]
    if H == out_hw:
        return maps
    if out_hw < H:
        return torch.nn.functional.interpolate(maps, size=(out_hw, out_hw), mode="area") * (H / out_hw) ** 2
    out = torch.nn.functional.interpolate(maps, size=(out_hw, out_hw), mode="bilinear", align_corners=False)
    return out * (maps.sum(dim=(-2, -1), keepdim=True) / (out.sum(dim=(-2, -1), keepdim=True) + 1e-30))


class PosteriorUpdate(nn.Module):
    """Delta head refining (mu, logvar) from reasoning features."""

    def __init__(self, in_channels: int, latent_channels: int, hidden: int = 64):
        super().__init__()
        self.delta_mu = nn.Sequential(nn.LayerNorm(in_channels),
                                       nn.Linear(in_channels, hidden), nn.SiLU(),
                                       nn.Linear(hidden, latent_channels))
        self.delta_logvar = nn.Sequential(nn.LayerNorm(in_channels),
                                           nn.Linear(in_channels, hidden), nn.SiLU(),
                                           nn.Linear(hidden, latent_channels))

    def forward(self, h_fine: torch.Tensor, mu: torch.Tensor, logvar: torch.Tensor,
                coarse: int, fine: int, grid: int) -> dict:
        """h_fine: (B, fine^3, C) reasoner features pooled at the fine grid."""
        dmu = self.delta_mu(h_fine)
        dlv = self.delta_logvar(h_fine)
        return {"mu": mu + 0.25 * dmu,
                "logvar": (logvar + 0.25 * dlv).clamp(min=-14.0, max=2.0)}


def pool_cells_to_level(h: torch.Tensor, grid: int, L: int) -> torch.Tensor:
    """Average-pool grid-cell features (B, G^3, C) onto an L^3 level."""
    B, N, C = h.shape
    G = int(round(N ** (1 / 3)))
    if L > G:
        raise ValueError("pool target finer than source grid")
    s = G // L
    g = h.view(B, L, s, L, s, L, s, C).permute(0, 1, 3, 5, 2, 4, 6, 7)
    return g.mean(dim=(4, 5, 6)).reshape(B, L ** 3, C)


class IterativeRefinement(nn.Module):
    """Owns the recycling loop K iterations; no loop state across samples."""

    def __init__(self, grid: int, image_size: int, latent_channels: int,
                 feedback_channels: int = 4, iterations: int = 2,
                 half_extent: float = 16.13, n_views: int = 3,
                 feedback_map_channels: int = 3):
        super().__init__()
        self.grid = grid
        self.image_size = image_size
        self.iterations = iterations
        VF = n_views * feedback_map_channels  # per-view lifted feature channels
        self.project = MassProjectionOperator()
        self.resid = ObservationResidualConfidence()
        self.lift = GeometryAwareLifting(grid=grid, half_extent=half_extent, width=1, with_gate=False)
        self.fuse = nn.Sequential(nn.LayerNorm(VF + 3),  # V*3 lifted + 3 scalars
                                   nn.Linear(VF + 3, 32), nn.SiLU(),
                                   nn.Linear(32, feedback_channels))
        self.VF = VF
        self.posterior_update = None  # set by the model (needs latent dims)
        self.history: list = []

    def bind_posterior(self, posterior: PosteriorUpdate):
        self.posterior_update = posterior

    def _feedback(self, norm_resid: torch.Tensor, conf: torch.Tensor,
                  observed: torch.Tensor, view_mask=None, view_bases=None,
                  image_half_extent=None) -> torch.Tensor:
        """Residual/confidence maps -> per-cell feedback features (B, N, C_f)."""
        B, V, H, W = norm_resid.shape
        feats = [norm_resid, norm_resid.abs(), torch.tanh(norm_resid)]
        maps5 = torch.stack(feats, dim=2)  # (B, V, 3, H, W)
        # per-view per-channel splat through each view's real camera: (B, N, V*3)
        lifted = self.lift.splat_maps_per_view(maps5, image_half_extent, view_bases)
        conf_feat = conf.mean(dim=1).view(B, 1, 1).expand(B, lifted.shape[1], 1)
        conf_min = conf.min(dim=1).values.view(B, 1, 1).expand(B, lifted.shape[1], 1)
        support = (view_mask.sum(dim=1) if view_mask is not None else
                   torch.full((B,), float(V), device=lifted.device)).view(B, 1, 1).expand(
            B, lifted.shape[1], 1)
        return self.fuse(torch.cat([lifted, conf_feat, conf_min, support], dim=-1))

    def run(self, decode: Callable[[], dict], observed: torch.Tensor,
            reason: Callable, latent_state: dict, grid_feats: torch.Tensor,
            view_mask=None, diagnostics: Optional[list] = None,
            view_bases=None, image_half_extent=None, noise_sigma=None) -> tuple:
        """Execute K iterations.

        decode() -> {"field", "maps"}; reason(features, feedback) -> fine
        features (B, fine^3, C) fed to posterior update; latent_state is
        mutated via the bound posterior update head. Returns (latent_state,
            diagnostics). ``view_bases`` / ``image_half_extent`` route the
        residual maps back onto cells through the real cameras.
        """
        if view_mask is None:
            view_mask = torch.ones(observed.shape[0], observed.shape[1],
                                    device=observed.device)
        history = []
        for it in range(self.iterations):
            out = decode()
            maps = out["maps"]
            observed_r = observed
            if maps.shape[-1] != observed.shape[-1]:
                observed_r = resize_maps_mass_conserving(observed, maps.shape[-1])
            r = self.resid(maps, observed_r, mask=view_mask.unsqueeze(-1).unsqueeze(-1),
                           noise_sigma=noise_sigma)
            fb = self._feedback(r["norm_residual"], r["confidence"], observed_r, view_mask,
                                view_bases, image_half_extent)
            h = reason(grid_feats, fb)
            history.append({"iter": it,
                            "resid_abs_mean": float(r["per_view_mean_abs"].mean().detach()),
                            "confidence_mean": float(r["confidence"].mean().detach()),
                            "confidence_min": float(r["confidence_min"])})
            if self.posterior_update is not None:
                # update the fine posterior from pooled fine features
                fine = int(round(latent_state["mu_f"].shape[1] ** (1 / 3)))
                h_fine = pool_cells_to_level(h, self.grid, fine)
                upd = self.posterior_update(h_fine, latent_state["mu_f"],
                                            latent_state["logvar_f"], fine, fine, self.grid)
                latent_state["mu_f"] = upd["mu"]
                latent_state["logvar_f"] = upd["logvar"]
        self.history = history
        if diagnostics is not None:
            diagnostics.extend(history)
        return latent_state, history

    def efficiency_report(self) -> dict:
        return {"component": "iterative_refinement",
                "iterations": self.iterations,
                "feedback_channels": self.fuse[-1].out_features,
                "last_history": self.history[-3:]}
