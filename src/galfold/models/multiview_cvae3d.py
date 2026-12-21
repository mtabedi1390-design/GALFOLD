"""Improved conditional multi-view cVAE for intrinsic 3D mass reconstruction.

Architecture (D-014, docs/M1_6_MODEL_AUDIT.md) addresses four documented
defects of the M1.5 NumPy baseline:

1. **The decoder is conditioned on the images** (``p(y | x, z)``): image
   features ``phi`` are fused into the decoder and mass head, so the model
   is a conditional VAE for an inverse problem rather than an autoencoder
   through a 16-dim bottleneck.
2. **Multi-view inputs**: K views of the SAME system are fused by masked
   mean pooling (missing views supported by mask), matching DR2-style
   multi-view observations. Views are never treated as separate galaxies.
3. **Fine-resolution decoder**: a coarse learned feature volume is refined
   by interleaved nearest-upsample + 3D-conv stages, removing the fixed
   8^3 nearest-neighbour block limit of the baseline.
4. **Absolute signal scale is preserved** in the inputs (fixed-unit
   ``log1p`` features, no per-image max normalisation), so total mass is
   inferable at deployable inference time.
5. **Smooth SiLU activations** instead of ReLU: with zero-initialised
   biases, ReLU feature volumes develop exact zero regions whose
   pre-activations sit on the kink, where the analytic subgradient and the
   numerical Jacobian disagree by construction. SiLU is smooth, so
   ``gradcheck`` tests the objective's chain rule rather than kink
   conventions.

Interface separation (mandatory):
- ``prior``/``sample_prior``/``decode`` are deployable and see images only.
- ``posterior``/``posterior_sample`` additionally take a TARGET-DERIVED
  summary; they are training/diagnostic paths and must never be reported
  as image-only inference performance.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Optional, Tuple

import torch
from torch import Tensor, nn

from galfold.models.cvae3d_torch import kl_divergence, mass_huber, spatial_nll

__all__ = ["MultiviewConfig", "MultiviewCVAE3D", "training_objective"]


@dataclass(frozen=True)
class MultiviewConfig:
    in_channels: int = 1
    out_vox: int = 32
    latent: int = 16
    feat_dim: int = 64
    encoder_channels: Tuple[int, ...] = (32, 64)
    decoder_base: int = 8
    decoder_coarse: int = 8
    head_hidden: int = 128
    summary_n: int = 2
    lv_min: float = -8.0
    lv_max: float = 6.0
    seed: int = 0

    def validate(self) -> "MultiviewConfig":
        if self.out_vox % self.decoder_coarse != 0:
            raise ValueError(
                f"out_vox {self.out_vox} must be a multiple of "
                f"decoder_coarse {self.decoder_coarse}"
            )
        ratio = self.out_vox // self.decoder_coarse
        if ratio < 1 or (ratio & (ratio - 1)) != 0:
            raise ValueError(
                f"upsample ratio out_vox/coarse={ratio} must be a power of 2"
            )
        if self.out_vox % self.summary_n != 0:
            raise ValueError("out_vox must be divisible by summary_n")
        if self.latent < 1 or self.feat_dim < 1:
            raise ValueError("latent and feat_dim must be positive")
        return self

    def to_dict(self) -> dict:
        d = asdict(self)
        d["encoder_channels"] = list(self.encoder_channels)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "MultiviewConfig":
        d = dict(d)
        d["encoder_channels"] = tuple(d.get("encoder_channels", (32, 64)))
        return cls(**d).validate()


def _glorot(tensor: Tensor, generator: Optional[torch.Generator]) -> None:
    fan_in = tensor.shape[-1] if tensor.dim() >= 2 else tensor.shape[0]
    fan_out = tensor.shape[0] if tensor.dim() >= 2 else tensor.shape[0]
    if tensor.dim() > 2:  # conv: fan_in = C_in * kernel volume
        receptive = int(torch.tensor(tensor.shape[2:]).prod())
        fan_in = tensor.shape[1] * receptive
        fan_out = tensor.shape[0] * receptive
    limit = (6.0 / (fan_in + fan_out)) ** 0.5
    with torch.no_grad():
        tensor.uniform_(-limit, limit, generator=generator)


class MultiviewCVAE3D(nn.Module):
    """Conditional multi-view cVAE (trainable, device-aware, float32/64)."""

    def __init__(self, config: Optional[MultiviewConfig] = None) -> None:
        super().__init__()
        self.config = (config or MultiviewConfig()).validate()
        cfg = self.config

        c0, c1 = cfg.encoder_channels
        self.enc_conv = nn.Sequential(
            nn.Conv2d(cfg.in_channels, c0, 3, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(c0, c1, 3, stride=2, padding=1),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.enc_fc = nn.Linear(c1, cfg.feat_dim)
        self.prior_fc = nn.Linear(cfg.feat_dim, cfg.head_hidden)
        self.prior_mu = nn.Linear(cfg.head_hidden, cfg.latent)
        self.prior_lv = nn.Linear(cfg.head_hidden, cfg.latent)
        self.post_fc = nn.Linear(cfg.feat_dim + cfg.summary_n ** 3,
                                 cfg.head_hidden)
        self.post_mu = nn.Linear(cfg.head_hidden, cfg.latent)
        self.post_lv = nn.Linear(cfg.head_hidden, cfg.latent)

        coarse = cfg.decoder_coarse
        self.dec_in = nn.Linear(cfg.latent + cfg.feat_dim,
                                cfg.decoder_base * coarse ** 3)
        stages = []
        ch = cfg.decoder_base
        res = coarse
        while res < cfg.out_vox:
            stages += [nn.Upsample(scale_factor=2, mode="nearest"),
                       nn.Conv3d(ch, ch, 3, padding=1),
                       nn.SiLU()]
            res *= 2
        self.dec_stages = nn.Sequential(*stages)
        self.dec_out = nn.Conv3d(ch, 1, 1)

        self.mass_fc = nn.Sequential(
            nn.Linear(cfg.latent + cfg.feat_dim, cfg.head_hidden),
            nn.SiLU(),
            nn.Linear(cfg.head_hidden, 1),
        )

        self._reset_parameters(seed=cfg.seed)

    def _reset_parameters(self, seed: int) -> None:
        gen = torch.Generator().manual_seed(seed)
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Conv3d, nn.Linear)):
                _glorot(m.weight, gen)
                if m.bias is not None:
                    with torch.no_grad():
                        m.bias.zero_()

    # -- image encoding ------------------------------------------------------
    def encode_views(self, images: Tensor, view_mask: Tensor) -> Tensor:
        """Fuse K views into one feature vector per system.

        images: (B, K, C, H, W); view_mask: (B, K) with 1 for present views.
        Missing views contribute nothing (masked mean pooling).
        """
        if images.dim() != 5:
            raise ValueError(f"images must be (B,K,C,H,W), got {tuple(images.shape)}")
        if view_mask.shape != images.shape[:2]:
            raise ValueError("view_mask must be (B, K) matching images")
        b, k, c, h, w = images.shape
        flat = images.reshape(b * k, c, h, w)
        feat = self.enc_conv(flat).reshape(b * k, -1)
        feat = torch.nn.functional.silu(self.enc_fc(feat)).view(b, k, -1)
        mask = view_mask.to(feat.dtype).unsqueeze(-1)
        if (mask.sum(dim=1) < 1).any():
            raise ValueError("every system needs at least one present view")
        return (feat * mask).sum(dim=1) / mask.sum(dim=1)

    # -- distributions (deployable vs target-assisted) -----------------------
    def prior(self, phi: Tensor) -> Tuple[Tensor, Tensor]:
        """p(z | images) — deployable, images only."""
        h = torch.nn.functional.silu(self.prior_fc(phi))
        mu = self.prior_mu(h)
        lv = torch.clamp(self.prior_lv(h), self.config.lv_min,
                         self.config.lv_max)
        return mu, lv

    def posterior(self, phi: Tensor, target_summary: Tensor) -> Tuple[Tensor, Tensor]:
        """q(z | images, target_summary) — TRAINING/DIAGNOSTIC ONLY.

        ``target_summary`` is derived from the ground-truth target volume;
        feeding it into any deployable path would leak the answer (audit Q3).
        """
        if target_summary.shape[-1] != self.config.summary_n ** 3:
            raise ValueError(
                f"target_summary must have {self.config.summary_n ** 3} "
                f"entries, got {target_summary.shape[-1]}"
            )
        h = torch.nn.functional.silu(self.post_fc(torch.cat([phi, target_summary], dim=-1)))
        mu = self.post_mu(h)
        lv = torch.clamp(self.post_lv(h), self.config.lv_min,
                         self.config.lv_max)
        return mu, lv

    # -- generation ----------------------------------------------------------
    def decode(self, phi: Tensor, z: Tensor) -> Tuple[Tensor, Tensor]:
        """p(volume | z, images): normalised mass PDF + log total mass."""
        h = torch.nn.functional.silu(self.dec_in(torch.cat([z, phi], dim=-1)))
        c = self.config
        vol = h.view(-1, c.decoder_base, c.decoder_coarse, c.decoder_coarse,
                     c.decoder_coarse)
        feat = self.dec_stages(vol)
        logits = self.dec_out(feat).reshape(-1, c.out_vox ** 3)
        prob = torch.softmax(logits, dim=-1)
        log_mass = self.mass_fc(torch.cat([z, phi], dim=-1)).squeeze(-1)
        return prob, log_mass

    def sample_prior(
        self, phi: Tensor, n_samples: int = 1,
        generator: Optional[torch.Generator] = None,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """Deployable inference: z ~ p(z|images), decode.

        Returns (z (n,B,L), prob (n,B,V), log_mass (n,B)).
        """
        if n_samples < 1:
            raise ValueError("n_samples must be >= 1")
        mu, lv = self.prior(phi)
        eps = torch.randn(
            n_samples, *mu.shape, dtype=mu.dtype, device=mu.device,
            generator=generator,
        )
        z = mu + torch.exp(0.5 * lv) * eps
        flat_phi = phi.unsqueeze(0).expand(n_samples, -1, -1).reshape(
            n_samples * phi.shape[0], -1)
        flat_z = z.reshape(n_samples * phi.shape[0], -1)
        prob, log_mass = self.decode(flat_phi, flat_z)
        v = self.config.out_vox ** 3
        return (z,
                prob.view(n_samples, phi.shape[0], v),
                log_mass.view(n_samples, phi.shape[0]))

    def posterior_sample(
        self, phi: Tensor, target_summary: Tensor, eps: Optional[Tensor] = None,
        generator: Optional[torch.Generator] = None,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """DIAGNOSTIC: z ~ q(z|images, target_summary).

        Never report this as image-only inference performance.
        """
        mu, lv = self.posterior(phi, target_summary)
        if eps is None:
            eps = torch.randn(mu.shape, dtype=mu.dtype, device=mu.device,
                              generator=generator)
        z = mu + torch.exp(0.5 * lv) * eps
        prob, log_mass = self.decode(phi, z)
        return z, prob, log_mass


def training_objective(
    model: MultiviewCVAE3D,
    images: Tensor,
    view_mask: Tensor,
    target_frac: Tensor,
    target_summary: Tensor,
    log_mass_true: Tensor,
    w_spatial: float = 1.0,
    w_mass: float = 1.0,
    beta_kl: float = 0.01,
    w_proj: float = 0.0,
    clean_views: Optional[Tensor] = None,
    eps: Optional[Tensor] = None,
    generator: Optional[torch.Generator] = None,
) -> Tuple[dict, dict]:
    """One differentiable ELBO-style objective call.

    Returns ``(components, tensors)`` where ``components`` holds scalar
    losses (``total`` included) and ``tensors`` holds ``(phi, mu_q, lv_q,
    mu_p, lv_p, z, prob, log_mass)`` for diagnostics/tests.

    The projection term compares the predicted volume's axis projections to
    the CLEAN intrinsic projections of the target (intrinsic mass to
    intrinsic mass). Observation-stage noise is never part of this loss.
    """
    phi = model.encode_views(images, view_mask)
    mu_q, lv_q = model.posterior(phi, target_summary)
    mu_p, lv_p = model.prior(phi)
    if eps is None:
        eps = torch.randn(mu_q.shape, dtype=mu_q.dtype, device=mu_q.device,
                          generator=generator)
    z = mu_q + torch.exp(0.5 * lv_q) * eps
    prob, log_mass = model.decode(phi, z)

    loss_spatial = spatial_nll(prob, target_frac)
    loss_mass = mass_huber(log_mass, log_mass_true, delta=0.5)
    loss_kl = kl_divergence(mu_q, lv_q, mu_p, lv_p)
    total = w_spatial * loss_spatial + w_mass * loss_mass + beta_kl * loss_kl
    components = {
        "spatial_nll": loss_spatial,
        "mass_huber": loss_mass,
        "kl": loss_kl,
        "projection_mse": torch.zeros((), dtype=total.dtype),
    }
    if w_proj and clean_views is not None:
        from galfold.forward import project_volume, projection_relative_mse
        d = model.config.out_vox
        # Compare IN THE SAME QUANTITY as clean_views: predicted mass
        # (prob * total mass), not the unit-sum probability itself.
        mass_vol = (prob * torch.exp(log_mass).unsqueeze(-1)).view(-1, d, d, d)
        residuals = []
        for axis_i, axis in enumerate(("x", "y", "z")):
            pred = project_volume(mass_vol, axis=axis)
            residuals.append(
                projection_relative_mse(pred, clean_views[:, axis_i])
            )
        loss_proj = torch.stack(residuals).mean()
        total = total + w_proj * loss_proj
        components["projection_mse"] = loss_proj
    components["total"] = total
    return components, {
        "phi": phi, "mu_q": mu_q, "lv_q": lv_q, "mu_p": mu_p, "lv_p": lv_p,
        "z": z, "prob": prob, "log_mass": log_mass,
    }
