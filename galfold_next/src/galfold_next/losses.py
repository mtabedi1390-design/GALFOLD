"""Loss functions and physical constraints (mission Phase 4).

Every term is dimensionally justified; weights are selected by controlled
experiments (scripts/run_loss_pilot.py) rather than by fiat.

- ``spatial_nll``: cross-entropy of the normalised target mass
  distribution against the predicted voxel PDF. Proper scoring rule for
  probability mass; the natural reconstruction objective.
- ``mass_huber``: Huber (smooth-L1) on *log* mass residuals: scale-free
  mass consistency across four decades of stellar mass.
- ``kl_divergence``: analytic KL(q||p) for diagonal Gaussians; the
  variational term (annealed by beta_kl with a warmup schedule).
- ``projection_relative_mse``: dimensionless relative MSE between the
  predicted volume's axis projections and the target's clean intrinsic
  mass projections (mass vs mass; the same physical quantity on both
  sides). This is the multi-view consistency constraint.
- Mass conservation: enforced *by construction* (softmax voxel PDF times
  exp(log_mass)); ``mass_conservation_error`` in evaluation verifies it
  empirically rather than penalising a tautology in the loss.
"""
from __future__ import annotations

import torch
from torch import Tensor


def spatial_nll(prob: Tensor, target_frac: Tensor) -> Tensor:
    """Mean per-sample cross-entropy against the normalised target volume."""
    return (-(target_frac * torch.log(prob + 1e-12)).sum(dim=1)).mean()


def mass_huber(log_pred: Tensor, log_true: Tensor, delta: float = 0.5
               ) -> Tensor:
    """Smooth L1 on log-mass residuals, mean over the batch."""
    d = torch.abs(log_pred - log_true)
    return torch.where(d <= delta, 0.5 * d ** 2,
                       delta * (d - 0.5 * delta)).mean()


def kl_divergence(mu_q: Tensor, lv_q: Tensor, mu_p: Tensor,
                  lv_p: Tensor) -> Tensor:
    """Mean per-sample KL(q||p) for diagonal Gaussians."""
    kl = 0.5 * torch.sum(
        torch.exp(lv_q - lv_p) + (mu_q - mu_p) ** 2 * torch.exp(-lv_p)
        - 1.0 + lv_p - lv_q, dim=1)
    return kl.mean()


def project_volume(vol: Tensor, axis: str) -> Tensor:
    """Line-of-sight integral (axis sum) of a (B,D,D,D) mass volume."""
    axes = {"x": -3, "y": -2, "z": -1}
    return vol.sum(dim=axes[axis])


def projection_relative_mse(pred_surface: Tensor, target_surface: Tensor,
                            eps: float = 1e-12) -> Tensor:
    """mean((pred-tgt)^2)/mean(tgt^2), averaged over the batch."""
    num = (pred_surface - target_surface).pow(2).mean(dim=(-2, -1))
    den = target_surface.pow(2).mean(dim=(-2, -1)) + eps
    return (num / den).mean()


def _normalize_map(m: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Scale each map to unit total signal (shape-only normalisation)."""
    return m / (m.sum(dim=(-2, -1), keepdim=True) + eps)


def projection_loss(prob: Tensor, log_mass: Tensor, clean_views: Tensor,
                    out_vox: int) -> Tensor:
    """Multi-view consistency term (training form).

    The predicted mass volume's axis projections and the target's clean
    intrinsic projections are BOTH normalised to unit total signal before
    the dimensionless relative MSE, so the term measures *shape*
    consistency of all three orthogonal views. Rationale: with Msun-scale
    absolute values the raw relative MSE overflows float32 early in
    training when the mass head temporarily swings (observed as NaN in
    the loss-weight pilot); total-mass magnitude is supervised separately
    (and stably) by the log-scale Huber term. The evaluation-time
    projection metric keeps the absolute-mass definition (stable there
    because trained log-mass values are converged).
    """
    mass_vol = (prob * torch.exp(log_mass).unsqueeze(-1)).view(
        -1, out_vox, out_vox, out_vox)
    residuals = []
    for axis_i, axis in enumerate(("x", "y", "z")):
        pred = _normalize_map(project_volume(mass_vol, axis=axis))
        tgt = _normalize_map(clean_views[:, axis_i])
        residuals.append(projection_relative_mse(pred, tgt))
    return torch.stack(residuals).mean()
