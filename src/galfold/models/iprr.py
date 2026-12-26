"""GALFOLD-R1: an Iterative Projection-Residual Refiner (IPRR).

The hypothesis R1 tests is narrow and geometric:

    a 3D mass estimate can be improved by projecting it into the observed
    views, measuring the residual, backprojecting that residual, and letting
    a small learned module update the 3D field — repeated a few times.

Nothing here is an AlphaFold reproduction. There is no pair representation,
no attention, no diffusion, no new latent hierarchy. What is borrowed is the
*principle* of recycling: the same weights are applied at every iteration to
the current estimate plus the geometric evidence it fails to explain.

Interface contract
------------------
* The initial reconstruction comes from the frozen M1.6 initialiser through
  its **deployable prior path only** (:meth:`MultiviewCVAE3D.prior` /
  ``decode``). No target-derived summary can enter: :meth:`IPRRModel.forward`
  has no parameter that could carry one, and the posterior method is never
  called.
* Spatial refinement is a *shape* operation. The total mass is the
  initialiser's prediction, held fixed; the refiner only moves mass between
  voxels through a softmax, so predicted mass stays non-negative and the
  total is preserved to floating-point error. Total-mass error is therefore
  unchanged by refinement, and is reported separately rather than being
  presented as a benefit of R1.
* The residual is computed with :class:`galfold.refine.MultiViewOperator`,
  i.e. against the same axis projections and PSF the synthetic data was
  generated with, in intrinsic surface-mass-density units.

Update rule
-----------
``u`` are spatial logits, ``p = softmax(u)`` the normalised mass distribution:

.. math:: u^{(t+1)} = u^{(t)} + \gamma \tanh(\Delta_\phi(u^{(t)}, G^{(t)}, S^{(t)}))

``tanh`` bounds each voxel's update to :math:`\pm\gamma`, and the output layer
is zero-initialised, so R1 starts out as a no-op on top of the baseline —
the first-iteration update is exactly zero at initialisation, and any
improvement (or degradation) is attributable to what the refiner learned.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Sequence

import torch
from torch import Tensor, nn

from galfold.models.multiview_cvae3d import MultiviewCVAE3D
from galfold.refine import MultiViewOperator

__all__ = [
    "IPRRConfig",
    "ResidualBlock3D",
    "RefinerNet",
    "IPRRModel",
    "r1_parameter_counts",
]


@dataclass(frozen=True)
class IPRRConfig:
    """Minimal R1 configuration. Two shared-weight iterations by default."""

    iterations: int = 2
    channels: int = 16
    blocks: int = 2
    gamma: float = 0.5
    logit_floor: float = 1e-12

    def validate(self) -> "IPRRConfig":
        if not 1 <= self.iterations <= 8:
            raise ValueError("iterations must lie in [1, 8]")
        if self.channels < 1 or self.blocks < 1:
            raise ValueError("channels and blocks must be positive")
        if not 0.0 < self.gamma <= 2.0:
            raise ValueError("gamma must lie in (0, 2]")
        if not 0.0 < self.logit_floor < 1e-3:
            raise ValueError("logit_floor must be small and positive")
        return self

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class ResidualBlock3D(nn.Module):
    """Two 3x3x3 convolutions plus a skip connection."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv3d(channels, channels, 3, padding=1)
        self.conv2 = nn.Conv3d(channels, channels, 3, padding=1)
        self.act = nn.SiLU()

    def forward(self, x: Tensor) -> Tensor:
        h = self.act(self.conv1(x))
        h = self.conv2(h)
        return self.act(x + h)


class RefinerNet(nn.Module):
    """Compact shared 3D residual CNN.

    Inputs (one channel each): the current logits ``u``, the backprojected
    residual ``G`` and the coverage ``S``. Output: one update field.
    """

    def __init__(self, channels: int = 16, blocks: int = 2) -> None:
        super().__init__()
        self.in_conv = nn.Conv3d(3, channels, 3, padding=1)
        self.blocks = nn.ModuleList([ResidualBlock3D(channels) for _ in range(blocks)])
        self.act = nn.SiLU()
        self.out_conv = nn.Conv3d(channels, 1, 1)
        # Zero-initialised update: the refiner starts as an exact no-op, so
        # R1 at initialisation reproduces the baseline bit-for-bit.
        with torch.no_grad():
            self.out_conv.weight.zero_()
            self.out_conv.bias.zero_()

    def forward(self, u: Tensor, g: Tensor, s: Tensor) -> Tensor:
        if u.shape != g.shape or u.shape != s.shape:
            raise ValueError(
                f"u, G and S must share a shape, got {tuple(u.shape)}, "
                f"{tuple(g.shape)}, {tuple(s.shape)}"
            )
        x = torch.stack([u, g, s], dim=1)
        h = self.act(self.in_conv(x))
        for block in self.blocks:
            h = block(h)
        return self.out_conv(h).squeeze(1)


class IPRRModel(nn.Module):
    """Frozen M1.6 initialiser plus a shared-weight iterative refiner."""

    def __init__(
        self,
        initializer: MultiviewCVAE3D,
        config: Optional[IPRRConfig] = None,
        *,
        freeze_initializer: bool = True,
    ) -> None:
        super().__init__()
        self.config = (config or IPRRConfig()).validate()
        self.initializer = initializer
        self.refiner = RefinerNet(
            channels=self.config.channels, blocks=self.config.blocks
        )
        self.freeze_initializer = bool(freeze_initializer)
        if self.freeze_initializer:
            for parameter in self.initializer.parameters():
                parameter.requires_grad_(False)
            self.initializer.eval()

    # -- geometry ------------------------------------------------------------
    @property
    def out_vox(self) -> int:
        return self.initializer.config.out_vox

    @property
    def iterations(self) -> int:
        return self.config.iterations

    def train(self, mode: bool = True):  # type: ignore[override]
        super().train(mode)
        if self.freeze_initializer:
            # The initialiser stays in eval mode: its sampling statistics must
            # not drift while the refiner trains.
            self.initializer.eval()
        return self

    # -- initial reconstruction ---------------------------------------------
    def initial_state(
        self,
        images: Tensor,
        view_mask: Tensor,
        generator: Optional[torch.Generator] = None,
    ) -> Dict[str, Any]:
        """Deployable initial reconstruction ``X^(0) = f_theta(I, C)``.

        With ``generator=None`` the prior mean is used (deterministic
        inference); passing a generator samples ``z ~ p(z|I)``, which is what
        the refiner is trained against so that training and deployment see
        the same distribution.
        """
        with torch.set_grad_enabled(not self.freeze_initializer and torch.is_grad_enabled()):
            phi = self.initializer.encode_views(images, view_mask)
            mu_p, lv_p = self.initializer.prior(phi)
            if generator is None:
                z = mu_p
            else:
                eps = torch.randn(
                    mu_p.shape, dtype=mu_p.dtype, device=mu_p.device, generator=generator
                )
                z = mu_p + torch.exp(0.5 * lv_p) * eps
            prob, log_mass = self.initializer.decode(phi, z)
        d = self.out_vox
        # Spatial logits live on the grid so the 3D refiner can convolve them;
        # the softmax is taken over the flattened grid, so mass is conserved
        # by construction.
        u = torch.log(prob.clamp_min(self.config.logit_floor)).view(-1, d, d, d)
        return {
            "logits": u,
            "prob": prob,
            "log_mass": log_mass,
            "z": z,
            "phi": phi,
        }

    # -- iterative refinement ------------------------------------------------
    def refine(
        self,
        state: Dict[str, Any],
        observed: Tensor,
        operator: MultiViewOperator,
        sigmas: Sequence[float] | Tensor | float = 0.0,
        view_mask: Optional[Tensor] = None,
        *,
        keep_states: bool = True,
    ) -> Dict[str, Any]:
        """Run the shared refiner for ``self.iterations`` steps.

        ``observed`` are the synthetic observations in intrinsic
        surface-density units (never the ``log1p`` features), so the residual
        is a physical difference between two mass projections.
        """
        if observed.dim() != 4:
            raise ValueError(
                f"observed must be (B, K, D, D), got {tuple(observed.shape)}"
            )
        batch = observed.shape[0]
        d = self.out_vox
        if tuple(observed.shape[-2:]) != (d, d):
            raise ValueError(
                f"observed must be (B, K, {d}, {d}) for out_vox={d}, "
                f"got {tuple(observed.shape)}"
            )
        mass = torch.exp(state["log_mass"]).detach()
        logits = state["logits"]
        prob = state["prob"]
        prob_history: List[Tensor] = [prob]
        update_history: List[Tensor] = [torch.zeros_like(prob)]
        records: List[Dict[str, Any]] = []
        for _ in range(self.config.iterations):
            volume = (mass.view(batch, 1, 1, 1) * prob.view(batch, d, d, d))
            residual = operator.residuals(
                observed, volume, sigmas, view_mask=view_mask
            )
            if view_mask is not None:
                present = view_mask.reshape(batch, -1).sum(dim=1).clamp_min(1.0)
            else:
                present = torch.full(
                    (batch,), float(operator.n_views), dtype=residual.dtype
                )
            residual_rms = (residual ** 2).mean(dim=(-2, -1)).sum(dim=1).div(
                present
            ).sqrt()
            g, s = operator.backproject(
                residual, observed, sigmas, view_mask=view_mask
            )
            delta = self.refiner(
                logits, g.to(logits.dtype), s.to(logits.dtype)
            )
            logits = logits + self.config.gamma * torch.tanh(delta)
            prob = torch.softmax(logits.reshape(batch, -1), dim=-1)
            prob_history.append(prob)
            update_history.append((prob - prob_history[-2]).abs().sum(dim=-1))
            records.append(
                {
                    "iteration": len(records) + 1,
                    "observation_loss": float(
                        operator.observation_loss(
                            volume, observed, sigmas, view_mask=view_mask
                        ).item()
                    ),
                    "residual_rms": [float(x) for x in residual_rms.detach()],
                    "backprojected_abs_mean": float(g.detach().abs().mean()),
                    "coverage_abs_mean": float(s.detach().abs().mean()),
                    "logit_update_abs_mean": float(
                        (self.config.gamma * torch.tanh(delta)).detach().abs().mean()
                    ),
                }
            )
        result: Dict[str, Any] = {
            "logits": logits,
            "prob": prob,
            "prob_history": prob_history if keep_states else [prob],
            "update_history": update_history,
            "log_mass": state["log_mass"],
            "mass": mass,
            "records": records,
            "iterations": self.config.iterations,
        }
        return result

    # -- end-to-end ----------------------------------------------------------
    def forward(
        self,
        images: Tensor,
        view_mask: Tensor,
        observed: Tensor,
        operator: MultiViewOperator,
        sigmas: Sequence[float] | Tensor | float = 0.0,
        generator: Optional[torch.Generator] = None,
    ) -> Dict[str, Any]:
        """Initialise, then refine. No target information is available here."""
        state = self.initial_state(images, view_mask, generator=generator)
        result = self.refine(state, observed, operator, sigmas, view_mask)
        result["initial_prob"] = state["prob"]
        result["initial_logits"] = state["logits"]
        return result

    def volumes(self, prob: Tensor, mass: Tensor) -> Tensor:
        """Normalised distribution and total mass -> mass volume ``(B,D,D,D)``."""
        d = self.out_vox
        return mass.view(-1, 1, 1, 1) * prob.view(-1, d, d, d)

    def refiner_parameter_count(self) -> int:
        """Refiner parameters — independent of the iteration count."""
        return sum(p.numel() for p in self.refiner.parameters() if p.requires_grad)

    def trainable_parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def r1_parameter_counts(
    initializer: MultiviewCVAE3D,
    *,
    iterations: Sequence[int] = (1, 2),
    channels: int = 16,
    blocks: int = 2,
) -> Dict[str, Any]:
    """Parameter accounting for the controlled comparison.

    The two-iteration model must not contain twice the refiner parameters of
    the one-iteration model: the weights are shared across iterations, so
    only the number of *applications* grows.
    """
    counts = {}
    for n in iterations:
        model = IPRRModel(
            initializer,
            IPRRConfig(iterations=int(n), channels=channels, blocks=blocks),
        )
        counts[f"iterations_{n}"] = {
            "refiner": model.refiner_parameter_count(),
            "trainable_total": model.trainable_parameter_count(),
        }
    values = [c["refiner"] for c in counts.values()]
    if len(set(values)) != 1:
        raise AssertionError(f"refiner parameters depend on iteration count: {counts}")
    return counts
