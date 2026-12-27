"""R2-OM3D: optical multi-view stellar-mass reconstruction.

Implements exactly the six components the Phase 5 brief enumerates, in one coherent
network:

1. a shared multi-scale residual 2D encoder applied to each of the four optical views;
2. camera-conditioned 2D-to-3D lifting;
3. geometry-aware multi-view fusion with explicit coverage masks;
4. a hierarchical 3D residual U-Net with skip connections;
5. separate non-negative spatial mass-distribution and total-mass heads;
6. a calibrated uncertainty output.

No diffusion, VAE or Transformer component is present, and none should be added
without controlled evidence that this architecture is insufficient.

Two honesty constraints are built into the code rather than the comments:

* the spatial head is a softmax over the grid, so the predicted distribution is
  non-negative and sums to one by construction — internal mass conservation is not
  evidence that the *physical* mass is right;
* the camera contract for O1-O4 is still open, so lifting records which voxels each
  view actually saw and unobserved voxels stay flagged instead of being presented as
  recovered structure.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch import nn


def _group_count(channels: int) -> int:
    """Largest group count up to 8 that divides ``channels``.

    GroupNorm requires divisibility, and hard-coding ``min(8, channels)`` breaks on
    any width that is not a multiple of eight.
    """
    for groups in (8, 4, 2, 1):
        if channels % groups == 0:
            return groups
    return 1


@dataclass
class R2OM3DConfig:
    """Shapes and widths. Defaults are the first full-cohort target (64^3)."""

    n_bands: int = 5                      # SDSS u, g, r, i, z in fixed order
    n_views: int = 4                      # O1-O4
    image_size: int = 128
    vox: int = 64
    base_width: int = 24
    encoder_widths: Tuple[int, int, int] = (24, 48, 96)
    lift_channels: int = 32
    fusion_channels: int = 48
    unet_channels: Tuple[int, int, int, int] = (32, 48, 64, 96)
    radial_bins: int = 12
    fov: float = 1.0                      # half-extent of the image plane, world units

    def validate(self) -> "R2OM3DConfig":
        if self.n_bands <= 0 or self.n_views <= 0:
            raise ValueError("n_bands and n_views must be positive")
        if self.vox < 8 or self.vox & (self.vox - 1):
            raise ValueError("vox must be a power of two and at least 8")
        if self.image_size < 8:
            raise ValueError("image_size must be at least 8")
        if self.fov <= 0:
            raise ValueError("fov must be positive")
        return self

    def to_dict(self) -> Dict[str, object]:
        payload = asdict(self)
        payload["encoder_widths"] = list(self.encoder_widths)
        payload["unet_channels"] = list(self.unet_channels)
        payload["school"] = "R2-OM3D"
        return payload


# --------------------------------------------------------------------------- #
# 1. shared multi-scale residual 2D encoder
# --------------------------------------------------------------------------- #
class ResidualBlock2D(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.GroupNorm(_group_count(channels), channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.GroupNorm(_group_count(channels), channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.silu(x + self.body(x), inplace=False)


class SharedOpticalEncoder(nn.Module):
    """One encoder for all views, so a filter means the same thing everywhere.

    Input channels are the bands followed by their availability planes: a missing
    band is a stated fact rather than an unexplained zero.
    """

    def __init__(self, config: R2OM3DConfig):
        super().__init__()
        in_channels = 2 * config.n_bands
        widths = config.encoder_widths
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, widths[0], 3, padding=1, bias=False),
            nn.GroupNorm(_group_count(widths[0]), widths[0]),
            nn.SiLU(inplace=True),
        )
        self.stage1 = nn.Sequential(ResidualBlock2D(widths[0]), ResidualBlock2D(widths[0]))
        self.down1 = nn.Conv2d(widths[0], widths[1], 3, stride=2, padding=1)
        self.stage2 = nn.Sequential(ResidualBlock2D(widths[1]), ResidualBlock2D(widths[1]))
        self.down2 = nn.Conv2d(widths[1], widths[2], 3, stride=2, padding=1)
        self.stage3 = nn.Sequential(ResidualBlock2D(widths[2]), ResidualBlock2D(widths[2]))

    def forward(self, images: torch.Tensor) -> List[torch.Tensor]:
        """``images`` (B, V, 2C, S, S) -> feature maps at three scales, per view."""
        batch, views = images.shape[0], images.shape[1]
        flat = images.reshape(batch * views, *images.shape[2:])
        first = self.stage1(self.stem(flat))
        second = self.stage2(self.down1(first))
        third = self.stage3(self.down2(second))
        restored = [
            tensor.reshape(batch, views, *tensor.shape[1:]) for tensor in (first, second, third)
        ]
        return restored


# --------------------------------------------------------------------------- #
# 2. camera-conditioned lifting
# --------------------------------------------------------------------------- #
def _rotation_matrices(cameras: torch.Tensor) -> torch.Tensor:
    """Accept ``(B, V, 3, 3)`` or ``(V, 3, 3)``; return ``(B, V, 3, 3)``."""
    if cameras.dim() == 3:
        cameras = cameras.unsqueeze(0)
    if cameras.dim() != 4 or cameras.shape[-2:] != (3, 3):
        raise ValueError(f"cameras must be (B, V, 3, 3) or (V, 3, 3), got {tuple(cameras.shape)}")
    return cameras


class CameraConditionedLifting(nn.Module):
    """Lift each view's 2D features along its own viewing direction.

    Orthographic and explicit: for every voxel the module projects its centre into the
    view's image plane and samples the feature map there, returning the sampled
    features plus the coverage mask that says which voxels that view actually saw.
    The line-of-sight sign convention is unresolved in the open camera contract, so
    no sign is assumed and nothing is culled on depth.
    """

    def __init__(self, config: R2OM3DConfig):
        super().__init__()
        self.config = config
        # Lift the finest encoder scale: it carries the most spatial detail, which
        # is what the 3D grid has to be built from.
        self.project = nn.Conv2d(config.encoder_widths[0], config.lift_channels, 1)

    def _grid(self, rotation: torch.Tensor, vox: int, fov: float, dtype: torch.dtype) -> torch.Tensor:
        """Projected coordinates of every voxel centre for one camera."""
        axis = torch.linspace(-1.0, 1.0, vox, dtype=dtype)
        zz, yy, xx = torch.meshgrid(axis, axis, axis, indexing="ij")
        points = torch.stack([zz, yy, xx], dim=-1).reshape(-1, 3)      # (D*D*D, 3) as (z, y, x)
        camera = points @ rotation.to(dtype).transpose(0, 1)           # world -> camera axes
        grid = camera[..., :2] / fov                                    # image-plane coords
        return grid                                                      # (D*D*D, 2)

    def forward(
        self,
        features: torch.Tensor,
        cameras: torch.Tensor,
        available: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """``features`` (B, V, C, s, s) -> lifted (B, V, C, D, D, D) and coverage (B, V, D, D, D)."""
        cameras = _rotation_matrices(cameras)
        batch, views, _, height, width = features.shape
        vox = self.config.vox
        projected = self.project(features.reshape(batch * views, features.shape[2], height, width))
        projected = projected.reshape(batch, views, self.config.lift_channels, height, width)
        lifted = projected.new_zeros(batch, views, self.config.lift_channels, vox, vox, vox)
        coverage = projected.new_zeros(batch, views, vox, vox, vox)
        for batch_index in range(batch):
            for view_index in range(views):
                rotation = cameras[batch_index, view_index]
                grid = self._grid(rotation, vox, self.config.fov, projected.dtype)
                inside = (grid.abs() <= 1.0).all(dim=-1).reshape(vox, vox, vox)
                samples = F.grid_sample(
                    projected[batch_index, view_index].unsqueeze(0),
                    grid.reshape(1, 1, vox * vox * vox, 2),
                    mode="bilinear", padding_mode="zeros", align_corners=True,
                ).reshape(self.config.lift_channels, vox, vox, vox)
                lifted[batch_index, view_index] = samples * inside
                coverage[batch_index, view_index] = inside.to(projected.dtype)
        if available is not None:
            mask = available.to(projected.dtype).reshape(batch, views, 1, 1, 1, 1)
            lifted = lifted * mask
            coverage = coverage * mask.reshape(batch, views, 1, 1, 1)
        return lifted, coverage


# --------------------------------------------------------------------------- #
# 3. geometry-aware fusion
# --------------------------------------------------------------------------- #
class GeometryAwareFusion(nn.Module):
    """Merge lifted views with explicit coverage and learned per-voxel reliability.

    Views that observed a voxel vote for it; views that did not are excluded by the
    mask, so an unobserved voxel cannot be handed to the decoder as if it were seen.
    """

    def __init__(self, config: R2OM3DConfig):
        super().__init__()
        self.config = config
        self.score = nn.Sequential(
            nn.Conv3d(config.lift_channels + 1, config.fusion_channels, 3, padding=1),
            nn.GroupNorm(_group_count(config.fusion_channels), config.fusion_channels),
            nn.SiLU(inplace=True),
            nn.Conv3d(config.fusion_channels, 1, 3, padding=1),
        )
        # fused features carry the coverage plane, and the observed-voxel plane is
        # appended afterwards, so the merge sees lift_channels + 2.
        self.merge = nn.Conv3d(config.lift_channels + 2, config.fusion_channels, 1)

    def forward(self, lifted: torch.Tensor, coverage: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        batch, views = lifted.shape[0], lifted.shape[1]
        stacked = torch.cat([lifted, coverage.unsqueeze(2)], dim=2)      # (B,V,C+1,D,D,D)
        logits = self.score(stacked.reshape(batch * views, *stacked.shape[2:]))
        logits = logits.reshape(batch, views, 1, *logits.shape[2:])
        seen = coverage.unsqueeze(2)
        weights = torch.softmax(logits.masked_fill(seen == 0, -1e4), dim=1) * seen
        fused = (stacked * weights).sum(dim=1)                            # (B,C+1,D,D,D)
        observed = (coverage.sum(dim=1) > 0).unsqueeze(1).to(fused.dtype)
        fused = torch.cat([fused, observed], dim=1)
        # The observed-voxel plane is carried into the 3D network as an extra
        # channel, so "never seen" stays visible to the decoder.
        return torch.cat([self.merge(fused), observed], dim=1), observed


# --------------------------------------------------------------------------- #
# 4. hierarchical 3D residual U-Net
# --------------------------------------------------------------------------- #
class ResidualBlock3D(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv3d(channels, channels, 3, padding=1, bias=False),
            nn.GroupNorm(_group_count(channels), channels),
            nn.SiLU(inplace=True),
            nn.Conv3d(channels, channels, 3, padding=1, bias=False),
            nn.GroupNorm(_group_count(channels), channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.silu(x + self.body(x), inplace=False)


class Hierarchical3DUNet(nn.Module):
    """Encoder/decoder with skip connections across four scales."""

    def __init__(self, config: R2OM3DConfig):
        super().__init__()
        channels = config.unet_channels
        self.stem = nn.Conv3d(config.fusion_channels + 1, channels[0], 3, padding=1)
        self.encoders = nn.ModuleList()
        self.downs = nn.ModuleList()
        self.decoders = nn.ModuleList()
        self.ups = nn.ModuleList()
        current = channels[0]
        for width in channels[1:]:
            self.encoders.append(nn.Sequential(ResidualBlock3D(current), ResidualBlock3D(current)))
            self.downs.append(nn.Conv3d(current, width, 3, stride=2, padding=1))
            current = width
        self.bottleneck = nn.Sequential(ResidualBlock3D(current), ResidualBlock3D(current))
        for width in reversed(channels[:-1]):
            self.ups.append(nn.ConvTranspose3d(current, width, 2, stride=2))
            self.decoders.append(nn.Sequential(ResidualBlock3D(width * 2), ResidualBlock3D(width * 2)))
            current = width * 2
        self.out_channels = current

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        skips = []
        for encoder, down in zip(self.encoders, self.downs):
            x = encoder(x)
            skips.append(x)
            x = down(x)
        x = self.bottleneck(x)
        for up, decoder, skip in zip(self.ups, self.decoders, reversed(skips)):
            x = up(x)
            if x.shape[-3:] != skip.shape[-3:]:
                x = F.interpolate(x, size=skip.shape[-3:], mode="trilinear", align_corners=False)
            x = decoder(torch.cat([x, skip], dim=1))
        return x


# --------------------------------------------------------------------------- #
# 5 + 6. heads
# --------------------------------------------------------------------------- #
class R2OM3D(nn.Module):
    """The whole model: optical views in, mass distribution, mass and uncertainty out."""

    def __init__(self, config: Optional[R2OM3DConfig] = None):
        super().__init__()
        self.config = (config or R2OM3DConfig()).validate()
        self.encoder = SharedOpticalEncoder(self.config)
        self.lifting = CameraConditionedLifting(self.config)
        self.fusion = GeometryAwareFusion(self.config)
        self.unet = Hierarchical3DUNet(self.config)
        self.distribution_head = nn.Conv3d(self.unet.out_channels, 1, 1)
        self.total_mass_head = nn.Sequential(
            nn.AdaptiveAvgPool3d(1), nn.Flatten(),
            nn.Linear(self.unet.out_channels, 64), nn.SiLU(inplace=True),
            nn.Linear(64, 1),
        )
        self.uncertainty_head = nn.Sequential(
            nn.AdaptiveAvgPool3d(1), nn.Flatten(),
            nn.Linear(self.unet.out_channels, 64), nn.SiLU(inplace=True),
            nn.Linear(64, self.config.radial_bins + 3),
        )
        # A uniform initial distribution is the honest prior: mass everywhere,
        # committed nowhere.
        nn.init.zeros_(self.distribution_head.weight)
        nn.init.zeros_(self.distribution_head.bias)

    def forward(
        self,
        images: torch.Tensor,
        cameras: torch.Tensor,
        available: Optional[torch.Tensor] = None,
        band_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """``images`` (B, V, C, S, S) in MJy/sr-normalised bands; masks optional.

        Returns ``prob`` (B, 1, D, D, D) summing to one, ``log_mass`` (B,), ``log_sigma``
        (B, radial_bins + 3) and the ``coverage`` this run actually observed.
        """
        if images.dim() != 5:
            raise ValueError(f"images must be (B, V, C, S, S), got {tuple(images.shape)}")
        if images.shape[1] != self.config.n_views:
            raise ValueError(
                f"R2-OM3D expects {self.config.n_views} optical views, got {images.shape[1]}"
            )
        if images.shape[2] != self.config.n_bands:
            raise ValueError(
                f"R2-OM3D expects {self.config.n_bands} fixed bands, got {images.shape[2]}. "
                "Averaging bands into grayscale is not a supported input."
            )
        if band_mask is not None:
            planes = band_mask.to(images.dtype).reshape(*band_mask.shape, 1, 1)
            images = images * planes
            images = torch.cat([images, planes.expand(-1, -1, -1, *images.shape[-2:])], dim=2)
        else:
            availability = (images.abs().sum(dim=(-2, -1), keepdim=True) > 0).to(images.dtype)
            availability = availability.expand(-1, -1, -1, *images.shape[-2:])
            images = torch.cat([images, availability], dim=2)

        features = self.encoder(images)
        finest = features[0]
        lifted, coverage = self.lifting(finest, cameras, available=available)
        fused, observed = self.fusion(lifted, coverage)
        volume = self.unet(fused)
        logits = self.distribution_head(volume).reshape(images.shape[0], 1, -1)
        prob = torch.softmax(logits, dim=-1).reshape(
            images.shape[0], 1, self.config.vox, self.config.vox, self.config.vox
        )
        pooled = volume
        return {
            "prob": prob,
            "log_mass": self.total_mass_head(pooled).squeeze(-1),
            "log_sigma": self.uncertainty_head(pooled),
            "coverage": observed,
            "logits_scale": logits.amax(dim=-1),
        }

    @property
    def geometry_verified(self) -> bool:
        """False until the O1-O4 camera audit closes.

        Geometry-dependent losses must check this; the network itself may still be
        trained on shape and mass terms while it is False.
        """
        return bool(getattr(self, "_geometry_verified", False))
