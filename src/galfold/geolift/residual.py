"""Observation Residual + Confidence stage.

Given predicted surface-mass maps and observed maps (same modality —
enforced), computes:

- masked residuals (valid pixels only);
- noise-normalized residuals (residual / (sigma_noise + eps));
- per-view/per-band confidence in (0, 1]: bounded, non-collapsing
  (monitored), computed from the normalized residual magnitude with a
  fixed bounded mapping — not a free-form regression that can collapse to
  zero everywhere;
- structured stats for logging and the recycling loop.
"""
from __future__ import annotations

from typing import Optional

import torch

from .contracts import Modality, assert_same_modality


def _bounded_confidence(norm_resid_mean: torch.Tensor) -> torch.Tensor:
    """confidence = 1 / (1 + mean |normalized residual|), in (0, 1]."""
    return 1.0 / (1.0 + norm_resid_mean.clamp(min=0.0))


class ObservationResidualConfidence(torch.nn.Module):
    def __init__(self, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.last = {}

    def forward(self, pred: torch.Tensor, observed: torch.Tensor,
                mask: Optional[torch.Tensor] = None,
                noise_sigma: Optional[torch.Tensor] = None,
                pred_modality: Modality = Modality.PROJECTED_SURFACE_MASS_2D,
                obs_modality: Modality = Modality.PROJECTED_SURFACE_MASS_2D) -> dict:
        """pred/observed: (B, V, H, W); mask: (B, V, 1, 1) or None.

        Returns residual maps (B, V, H, W), normalized residuals,
        confidence per view (B, V), and structured stats.
        """
        assert_same_modality(pred_modality, obs_modality, "residual stage")
        if noise_sigma is None:
            noise_sigma = torch.zeros_like(pred)
        sig = noise_sigma + self.eps
        resid = (pred - observed) * (1.0 if mask is None else mask)
        norm_resid = resid / sig.clamp(min=self.eps)
        if mask is None:
            denom = torch.ones_like(resid)
        else:
            denom = mask.expand_as(resid).clamp(min=self.eps)
        norm_mean = (norm_resid.abs() * (1.0 if mask is None else mask)).sum(
            dim=(-2, -1)) / denom.sum(dim=(-2, -1)).clamp(min=1.0)
        conf = _bounded_confidence(norm_mean)
        out = {"residual": resid, "norm_residual": norm_resid,
               "confidence": conf,
               "per_view_mean_abs": resid.abs().sum(dim=(-2, -1)) /
                                    denom.sum(dim=(-2, -1)).clamp(min=1.0),
               "confidence_min": conf.min().detach()}
        self.last = {k: v.detach() if torch.is_tensor(v) else v for k, v in out.items()}
        return out
