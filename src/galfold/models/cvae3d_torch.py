"""Float64 PyTorch reference port of the verified NumPy cVAE in
``galfold.models.cvae3d`` (D-013).

This module exists to make the *verified* NumPy mathematics available to
PyTorch autograd for equivalence testing, ``gradcheck``, and as a
regression anchor for the historical gradient defects documented in
``docs/GRADIENT_AUDIT_2026-12-21.md``. It intentionally mirrors the NumPy
implementation op-for-op (same parameter names, same layouts, same clip
semantics, same loss formulas) so that forward outputs, loss components and
parameter gradients can be compared at float64 tolerance.

It is NOT the improved model. The trainable, conditioned, multi-view model
for experiments is ``galfold.models.multiview_cvae3d.MultiviewCVAE3D``.
The NumPy implementation remains the primary reference until this port is
proven equivalent (docs/M1_6_VERIFICATION_AND_EXPERIMENTS.md).

Deliberate differences from the NumPy module (each documented and tested):
- log-variance clipping uses ``torch.clamp`` whose subgradient at the exact
  boundary passes the gradient, whereas the NumPy backward masks gradients
  strictly *inside* the open interval. The two agree everywhere except on
  the measure-zero boundary set; equivalence tests use interior values.
- Parameters are ``nn.Parameter`` with NumPy's ``(in, out)`` weight layout
  (raw matmul, no ``nn.Linear`` transpose) to keep the port mechanical.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import torch
from torch import Tensor, nn

from galfold.models.cvae3d import ModelConfig

LV_MIN: float = -8.0  # hardcoded clip in the NumPy reference (cvae3d.py)
LV_MAX: float = 6.0

__all__ = [
    "TorchCVAE3DReference",
    "kl_divergence",
    "spatial_nll",
    "mass_huber",
    "reference_objective",
]


def _p(name: str, array: np.ndarray) -> nn.Parameter:
    return nn.Parameter(torch.as_tensor(array, dtype=torch.float64), requires_grad=True)


class TorchCVAE3DReference(nn.Module):
    """Op-for-op float64 mirror of ``galfold.models.cvae3d.CVAE3D``."""

    def __init__(self, config: Optional[ModelConfig] = None) -> None:
        super().__init__()
        self.config = config or ModelConfig()
        cfg = self.config
        n, c, lat, hid = cfg.in_dim, cfg.coarse, cfg.latent, cfg.hidden
        n_post = cfg.in_dim + cfg.summary_dim
        d = cfg.out_vox
        rng = np.random.default_rng(cfg.seed)

        def glorot(shape):
            limit = np.sqrt(6.0 / float(np.sum(shape)))
            return rng.uniform(-limit, limit, size=shape).astype(np.float64)

        init: Dict[str, np.ndarray] = {
            "Wq1": glorot((n_post, hid)), "bq1": np.zeros(hid, np.float64),
            "Wq_mu": glorot((hid, lat)), "bq_mu": np.zeros(lat, np.float64),
            "Wq_lv": glorot((hid, lat)), "bq_lv": np.zeros(lat, np.float64),
            "Wp1": glorot((n, hid)), "bp1": np.zeros(hid, np.float64),
            "Wp_mu": glorot((hid, lat)), "bp_mu": np.zeros(lat, np.float64),
            "Wp_lv": glorot((hid, lat)), "bp_lv": np.zeros(lat, np.float64),
            "Wd1": glorot((lat, hid)), "bd1": np.zeros(hid, np.float64),
            "Wd2": glorot((hid, c ** 3)), "bd2": np.zeros(c ** 3, np.float64),
            "Wm1": glorot((lat, 32)), "bm1": np.zeros(32, np.float64),
            "Wm2": glorot((32, 1)), "bm2": np.zeros(1, np.float64),
        }
        for name, array in init.items():
            self.register_parameter(name, _p(name, array))

    # -- construction helpers -------------------------------------------------
    @classmethod
    def from_numpy(cls, model) -> "TorchCVAE3DReference":
        """Copy parameters from a ``galfold.models.cvae3d.CVAE3D`` instance."""
        ref = cls(model.cfg)
        for name in model.p:
            getattr(ref, name).data.copy_(
                torch.as_tensor(model.p[name], dtype=torch.float64)
            )
        return ref

    @property
    def numpy_config(self) -> ModelConfig:
        return self.config

    # -- distribution heads (identical math to the NumPy module) --------------
    def encode_posterior(self, x: Tensor, summary: Tensor) -> Tuple[Tensor, Tensor]:
        h = torch.relu(torch.cat([x, summary], dim=1) @ self.Wq1 + self.bq1)
        mu = h @ self.Wq_mu + self.bq_mu
        lv = torch.clamp(h @ self.Wq_lv + self.bq_lv, LV_MIN, LV_MAX)
        return mu, lv

    def encode_prior(self, x: Tensor) -> Tuple[Tensor, Tensor]:
        h = torch.relu(x @ self.Wp1 + self.bp1)
        mu = h @ self.Wp_mu + self.bp_mu
        lv = torch.clamp(h @ self.Wp_lv + self.bp_lv, LV_MIN, LV_MAX)
        return mu, lv

    def decode(self, z: Tensor) -> Tuple[Tensor, Tensor]:
        h = torch.relu(z @ self.Wd1 + self.bd1)
        coarse_logits = h @ self.Wd2 + self.bd2
        c, d = self.config.coarse, self.config.out_vox
        if d % c != 0:
            raise ValueError(f"out_vox {d} must be a multiple of coarse {c}")
        # (B, 1, c, c, c): 3D nearest upsample == NumPy reshape+np.repeat.
        vol = coarse_logits.view(-1, 1, c, c, c)
        up = torch.nn.functional.interpolate(vol, scale_factor=d // c,
                                             mode="nearest")
        logits = up.reshape(vol.shape[0], -1)  # (B, d^3)
        prob = torch.softmax(logits, dim=1)
        h_m = torch.relu(z @ self.Wm1 + self.bm1)
        log_mass = (h_m @ self.Wm2 + self.bm2).squeeze(-1)
        return prob, log_mass

    def forward(
        self,
        x: Tensor,
        summary: Optional[Tensor] = None,
        z: Optional[Tensor] = None,
        eps: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor, Tensor, Optional[dict]]:
        """Return ``(prob, log_mass, z, cache)`` mirroring the NumPy arity.

        ``cache`` is always ``None`` (the NumPy module caches intermediate
        activations for its manual backward; torch autograd does not need
        them). With ``z=None`` a latent is sampled from ``q(z|x,summary)``
        (posterior path; requires ``summary``) using ``eps`` if given.
        Providing ``z`` bypasses sampling (prior or deterministic paths).
        """
        if z is None:
            if summary is None:
                raise ValueError("summary is required to sample from the posterior")
            mu, lv = self.encode_posterior(x, summary)
            if eps is None:
                raise ValueError("eps must be provided (explicit randomness) for "
                                 "reproducible sampling in the reference port")
            z = mu + torch.exp(0.5 * lv) * eps
        prob, log_mass = self.decode(z)
        return prob, log_mass, z, None


# -- loss components (formulas identical to the NumPy module) ---------------
def kl_divergence(mu_q: Tensor, lv_q: Tensor, mu_p: Tensor, lv_p: Tensor) -> Tensor:
    """Mean per-sample KL(q||p) for diagonal Gaussians (NumPy formula)."""
    kl = 0.5 * torch.sum(
        torch.exp(lv_q - lv_p) + (mu_q - mu_p) ** 2 * torch.exp(-lv_p)
        - 1.0 + lv_p - lv_q, dim=1,
    )
    return kl.mean()


def spatial_nll(prob: Tensor, target_frac: Tensor) -> Tensor:
    """Mean per-sample cross-entropy against the normalised target volume."""
    return (-(target_frac * torch.log(prob + 1e-12)).sum(dim=1)).mean()


def mass_huber(log_pred: Tensor, log_true: Tensor, delta: float = 0.5) -> Tensor:
    """Smooth L1 (Huber) on log-mass residuals, mean over the batch."""
    d = torch.abs(log_pred - log_true)
    return torch.where(d <= delta, 0.5 * d ** 2,
                       delta * (d - 0.5 * delta)).mean()


def _projection_mse(prob: Tensor, target_proj: Tensor, out_vox: int) -> Tensor:
    vol = prob.view(-1, out_vox, out_vox, out_vox)
    proj = vol.sum(dim=2)  # NumPy axis=2: sums the middle spatial axis
    proj = proj / (proj.sum(dim=(1, 2), keepdim=True) + 1e-12)
    d = proj - target_proj
    return (d ** 2).mean()


def reference_objective(
    model: TorchCVAE3DReference,
    x: Tensor,
    summary: Tensor,
    target_frac: Tensor,
    log_mass_true: Tensor,
    eps: Tensor,
    w_spatial: float = 1.0,
    w_mass: float = 1.0,
    w_kl: float = 0.01,
    w_proj: float = 0.0,
    target_proj: Optional[Tensor] = None,
    z: Optional[Tensor] = None,
) -> Dict[str, Tensor]:
    """Single differentiable call computing every loss component.

    The ``total`` matches the NumPy ``backward()`` loss exactly (including
    the conditional projection term), which is what gradient equivalence
    and ``gradcheck`` differentiate.
    """
    mu_q, lv_q = model.encode_posterior(x, summary)
    mu_p, lv_p = model.encode_prior(x)
    if z is None:
        z = mu_q + torch.exp(0.5 * lv_q) * eps
    prob, log_mass = model.decode(z)
    loss_spatial = spatial_nll(prob, target_frac)
    loss_mass = mass_huber(log_mass, log_mass_true, delta=0.5)
    loss_kl = kl_divergence(mu_q, lv_q, mu_p, lv_p)
    total = w_spatial * loss_spatial + w_mass * loss_mass + w_kl * loss_kl
    components = {
        "spatial_nll": loss_spatial,
        "mass_huber": loss_mass,
        "kl": loss_kl,
        # NumPy backward always reports the key (0.0 when the term is off).
        "projection_mse": torch.zeros((), dtype=total.dtype),
    }
    if w_proj and target_proj is not None:
        loss_proj = _projection_mse(prob, target_proj, model.config.out_vox)
        total = total + w_proj * loss_proj
        components["projection_mse"] = loss_proj
    components["total"] = total
    return components
