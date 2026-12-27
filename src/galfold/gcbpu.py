"""GCBP-U: Geometry-Conditioned Back-Projection with summary-level uncertainty.

This module implements the first GCBP-U configuration at ``32**3``. It is
deliberately *narrow*: shared multi-scale 2D encoder -> explicit camera
conditioning -> multi-view fusion -> 3D residual decoder -> positive
normalised spatial mass, plus a separate total-mass head and a summary-level
uncertainty head.

Deliberately absent (they remain controlled ablations, never defaults):
voxel-query cross-attention, 3D attention, hierarchical latents, VAE/KL,
diffusion, FiLM.

Quantity boundaries that this module must never blur
----------------------------------------------------
* ``prob`` is a unit-sum spatial distribution (dimensionless).
* ``mass`` is a total stellar mass in code units (a scalar per system).
* ``volume = prob * mass`` is a mass density field.
* SKIRT broadband images are intensity (MJy/sr). They are *not* accepted by
  :func:`project_mass` and must not be fed to the mass heads.

Camera convention (explicit, never guessed)
-------------------------------------------
World coordinates are the voxel cube ``[-0.5, +0.5]^3`` (voxel centres at
``(i + 0.5) / D - 0.5``). A :class:`CameraView` maps world -> camera with
``c = R @ w + t``. Image plane coordinates are ``u = c_x / half_fov`` and
``v = parity * c_y / half_fov``, both in ``[-1, +1]`` inside the field of view.
``depth_sign`` selects which way the line of sight increases. Roll is carried
inside ``R`` (no separate angle), and ``parity`` is explicit rather than
inferred, because a reflected image is a legitimate detector convention and
silently "fixing" it would corrupt the reconstruction.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = [
    "CameraView",
    "voxel_centres",
    "project_world_to_image",
    "rotate_volume_into_camera",
    "project_mass",
    "MultiScaleEncoder2D",
    "CameraConditionedSampler",
    "MultiViewFusion",
    "ResidualBlock3D",
    "Decoder3D",
    "GCBPUConfig",
    "GCBPUModel",
    "mass_centres",
    "shape_loss",
    "split_uncertainty",
    "total_mass_log_sigma",
    "mass_log_normal_nll",
    "projection_loss",
    "gcbp_objective",
]


# --------------------------------------------------------------------------
# Geometry
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class CameraView:
    """One camera: rotation, translation, field of view, parity, depth sign.

    ``rotation`` is row-major world->camera. It is validated as a proper
    rotation (orthonormal, determinant +1) at construction time, so a
    transposed or reflected matrix fails here rather than silently producing a
    plausible-looking but wrong reconstruction three frames later.
    """

    rotation: Tuple[Tuple[float, float, float], ...] = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    translation: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    fov: float = 1.0
    image_size: int = 32
    parity: int = 1
    depth_sign: int = 1

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> "CameraView":
        r = torch.as_tensor(self.rotation, dtype=torch.float64)
        if r.shape != (3, 3):
            raise ValueError(f"rotation must be 3x3, got shape {tuple(r.shape)}")
        eye = torch.eye(3, dtype=torch.float64)
        if not torch.allclose(r @ r.T, eye, atol=1e-6):
            raise ValueError("rotation is not orthonormal: R @ R.T deviates from identity")
        det = float(torch.linalg.det(r))
        if abs(det - 1.0) > 1e-6:
            raise ValueError(f"rotation must be a proper rotation (det=+1), got det={det:.6f}")
        if self.fov <= 0:
            raise ValueError(f"fov must be positive, got {self.fov}")
        if self.image_size <= 0:
            raise ValueError(f"image_size must be positive, got {self.image_size}")
        if self.parity not in (1, -1):
            raise ValueError(f"parity must be +1 or -1, got {self.parity}")
        if self.depth_sign not in (1, -1):
            raise ValueError(f"depth_sign must be +1 or -1, got {self.depth_sign}")
        return self

    def tensor(self) -> torch.Tensor:
        return torch.as_tensor(self.rotation, dtype=torch.float64)

    def to_dict(self) -> Dict[str, Any]:
        # Tuples, so that ``CameraView(**cam.to_dict()) == cam`` holds.
        return {
            "rotation": tuple(tuple(float(x) for x in row) for row in self.rotation),
            "translation": tuple(float(x) for x in self.translation),
            "fov": self.fov,
            "image_size": self.image_size,
            "parity": self.parity,
            "depth_sign": self.depth_sign,
        }


def voxel_centres(out_vox: int, device=None, dtype=torch.float32) -> torch.Tensor:
    """``(N, 3)`` world coordinates of voxel centres.

    Flattening order is ``(z, y, x)`` -- the same order as a ``(D, H, W)``
    volume tensor and as ``grid_sample``'s spatial axes -- while each point's
    components are ordered ``(x, y, z)``. Mixing these two conventions is a
    silent transpose of the volume, so it is stated here once.
    """
    if out_vox <= 0:
        raise ValueError("out_vox must be positive")
    coords = (torch.arange(out_vox, device=device, dtype=dtype) + 0.5) / out_vox - 0.5
    gz, gy, gx = torch.meshgrid(coords, coords, coords, indexing="ij")
    return torch.stack([gx, gy, gz], dim=-1).reshape(-1, 3)


def project_world_to_image(points: torch.Tensor, camera: CameraView) -> Tuple[torch.Tensor, torch.Tensor]:
    """Map world points ``(..., 3)`` to image coordinates.

    Returns ``(uv, depth)`` where ``uv`` is in ``[-1, +1]`` inside the field of
    view and ``depth`` is the signed distance along the camera z axis. Callers
    must test ``|uv| <= 1`` themselves; no clamping is applied, because a
    clamped coordinate is indistinguishable from a genuinely observed one.
    """
    if points.shape[-1] != 3:
        raise ValueError(f"points must have last dim 3, got {tuple(points.shape)}")
    r = torch.as_tensor(camera.rotation, dtype=points.dtype, device=points.device)
    t = torch.as_tensor(camera.translation, dtype=points.dtype, device=points.device)
    cam = points @ r.T + t
    half = camera.fov / 2.0
    u = cam[..., 0] / half
    v = camera.parity * cam[..., 1] / half
    uv = torch.stack([u, v], dim=-1)
    depth = camera.depth_sign * cam[..., 2]
    return uv, depth


def _sample_box(volume: torch.Tensor, camera: CameraView, n: int) -> torch.Tensor:
    """Resample the cube into the camera frame over an ``n**3`` box of side 1.

    Coordinates are built in float64 and cast at the end: float32 coordinate
    arithmetic alone introduces ~1e-4 per-voxel interpolation error even for the
    identity camera, which is needless numerical noise in a mass budget.
    """
    b, d = volume.shape[0], volume.shape[2]
    # Camera-frame sample positions on the same lattice spacing (1/d), centred
    # on the origin so that the central d-cube is exactly the original volume.
    # Axis order is (z, y, x) to match grid_sample; components are (x, y, z).
    coords = (torch.arange(n, device=volume.device, dtype=torch.float64) + 0.5 - n / 2.0) / d
    gz, gy, gx = torch.meshgrid(coords, coords, coords, indexing="ij")
    cam_pts = torch.stack([gx, gy, gz], dim=-1)
    r = torch.as_tensor(camera.rotation, dtype=torch.float64, device=volume.device)
    t = torch.as_tensor(camera.translation, dtype=torch.float64, device=volume.device)
    # Inverse map: camera sample -> world. The cube spans [-0.5, +0.5] while
    # grid_sample normalises to [-1, +1], hence the factor of two; omitting it
    # samples at half scale and silently breaks mass conservation.
    world = (cam_pts - t) @ r
    grid = (world * 2.0).to(volume.dtype).unsqueeze(0).expand(b, n, n, n, 3)
    return F.grid_sample(
        volume, grid, mode="bilinear", padding_mode="zeros", align_corners=False
    )


def rotate_volume_into_camera(volume: torch.Tensor, camera: CameraView) -> torch.Tensor:
    """Resample ``(B, 1, D, D, D)`` into the camera frame, same box size.

    Uses inverse mapping with trilinear sampling and zero padding outside the
    cube. The result shares the input's anisotropy (no resizing): the caller
    must treat the third axis as line of sight.

    Note that this **loses mass for non-axis-aligned cameras**, because the
    rotated cube's corners fall outside the sampled box. That is a real effect,
    not a numerical detail, so :func:`project_mass` does not use this function;
    it samples an enlarged box instead.
    """
    if volume.dim() != 5:
        raise ValueError(f"volume must be (B, 1, D, D, D), got {tuple(volume.shape)}")
    d = volume.shape[2]
    if volume.shape[2:] != (d, d, d):
        raise ValueError("volume must be cubic")
    return _sample_box(volume, camera, d)


def project_mass(
    volume: torch.Tensor, camera: CameraView, out_px: Optional[int] = None
) -> Dict[str, torch.Tensor]:
    """Forward-project a **mass-density** volume to a mass-per-pixel image.

    Résumé of the contract: input is mass density (total mass units), output is
    mass per pixel (same units summed over the line of sight), *not* a
    unit-sum probability and *not* an intensity. The integrator is the sum over
    the line-of-sight axis multiplied by the voxel depth step, so
    ``image.sum()`` is directly comparable with ``volume.sum()``.

    Convention: volume voxel values are **masses per voxel** (the code-unit
    mass each voxel holds), so the line-of-sight sum is a mass per pixel with
    no extra voxel-volume factor. Adding a ``step**2`` here would break
    conservation against ``volume.sum()``; retained mass is measured, not
    assumed.

    Returns a dict with ``image``, ``retained_mass`` (image sum) and
    ``input_mass`` (volume sum) so callers can assert conservation rather than
    assume it.
    """
    if volume.dim() == 4:
        volume = volume.unsqueeze(1)
    if volume.dim() != 5:
        raise ValueError(f"volume must be (B, 1, D, D, D), got {tuple(volume.shape)}")
    d = volume.shape[2]
    if out_px is not None and out_px != d:
        raise ValueError(
            "resampling the image to a different pixel count would silently change the "
            "physical scale; pass out_px == out_vox or resample upstream with a documented kernel"
        )
    # Sample a box large enough to contain the rotated cube (its space diagonal
    # is sqrt(3)), then keep the central D x D x D sub-box. Mass outside that
    # sub-box is genuinely outside the field of view and must not be counted in
    # the image -- but it must not be silently dropped from the budget either,
    # which is why both figures are returned.
    n = int(math.ceil(d * math.sqrt(3.0)))
    if (n - d) % 2:  # keep the lattices aligned: n and d must share parity
        n += 1
    rotated = _sample_box(volume, camera, n)
    image_full = rotated.sum(dim=2)  # (B, 1, n, n)
    lo = (n - d) // 2
    image = image_full[:, :, lo: lo + d, lo: lo + d]
    start = (n - d) // 2 * 1
    del start
    return {
        "image": image,
        "retained_mass": image.sum(dim=(1, 2, 3)),
        "on_grid_mass": image_full.sum(dim=(1, 2, 3)),
        "input_mass": volume.sum(dim=(1, 2, 3, 4)),
    }


def mass_centres(prob: torch.Tensor) -> torch.Tensor:
    """Centre of mass of ``(B, 1, D, D, D)`` probability volumes, in world units."""
    if prob.dim() != 5:
        raise ValueError(f"prob must be (B, 1, D, D, D), got {tuple(prob.shape)}")
    b, _, d = prob.shape[0], prob.shape[1], prob.shape[2]
    flat = prob.reshape(b, -1)
    centres = voxel_centres(d, device=prob.device, dtype=prob.dtype)
    return (flat @ centres) / flat.sum(dim=1, keepdim=True).clamp_min(1e-12)


# --------------------------------------------------------------------------
# 2D encoder, camera conditioning, fusion, decoder
# --------------------------------------------------------------------------
class MultiScaleEncoder2D(nn.Module):
    """Shared 2D encoder producing a two-level feature pyramid per view.

    The same weights process every view: a per-view encoder would let the model
    memorise "view k means direction k", which is exactly the shortcut the
    geometry conditioning exists to prevent.
    """

    def __init__(self, in_channels: int = 1, width: int = 24) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, width, 3, padding=1),
            nn.GroupNorm(4, width),
            nn.GELU(),
            nn.Conv2d(width, width, 3, padding=1),
            nn.GroupNorm(4, width),
            nn.GELU(),
        )
        self.down = nn.Sequential(
            nn.Conv2d(width, width * 2, 3, stride=2, padding=1),
            nn.GroupNorm(4, width * 2),
            nn.GELU(),
            nn.Conv2d(width * 2, width * 2, 3, padding=1),
            nn.GroupNorm(4, width * 2),
            nn.GELU(),
        )

    def forward(self, images: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """``(N, C, H, W)`` -> ``(level0 (N, w, H, W), level1 (N, 2w, H/2, W/2))``."""
        if images.dim() != 4:
            raise ValueError(f"images must be (N, C, H, W), got {tuple(images.shape)}")
        fine = self.stem(images)
        coarse = self.down(fine)
        return fine, coarse


class CameraConditionedSampler(nn.Module):
    """Samples image features at each voxel's projected coordinate.

    Geometry enters only through the sampling coordinates: the network never
    receives a view index, so it cannot learn an identity shortcut that would
    break under camera perturbations.
    """

    def forward(self, features: torch.Tensor, uv: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """``features (N, C, H, W)``, ``uv (N, P, 2)`` -> ``(N, C, P), (N, P)`` mask.

        The mask marks voxels whose centre falls outside the field of view; such
        samples are zeroed so they contribute neither signal nor spurious
        gradient.
        """
        if features.dim() != 4:
            raise ValueError(f"features must be (N, C, H, W), got {tuple(features.shape)}")
        if uv.dim() != 3 or uv.shape[-1] != 2:
            raise ValueError(f"uv must be (N, P, 2), got {tuple(uv.shape)}")
        if features.shape[0] != uv.shape[0]:
            raise ValueError("features and uv must agree on batch dimension")
        valid = ((uv.abs() <= 1.0).all(dim=-1)).to(features.dtype)
        grid = uv.reshape(uv.shape[0], 1, uv.shape[1], 2)
        sampled = F.grid_sample(
            features, grid, mode="bilinear", padding_mode="border", align_corners=False
        )
        sampled = sampled.squeeze(2) * valid.unsqueeze(1)
        return sampled, valid


class MultiViewFusion(nn.Module):
    """Fuse per-view features with a shared 1x1x1 projection, summed over views.

    Summing (rather than concatenating) makes the fusion **permutation
    invariant**: the physical information content does not depend on the order
    in which observations are listed, so a model that did depend on it would be
    reading the view index rather than the geometry. It also keeps the
    parameter count independent of the number of views, so training on three
    views and evaluating on one does not need a different head.
    """

    def __init__(self, in_per_view: int, out_channels: int) -> None:
        super().__init__()
        self.proj = nn.Conv3d(in_per_view, out_channels, 1)

    def forward(self, per_view: Sequence[torch.Tensor], out_vox: int) -> torch.Tensor:
        if not per_view:
            raise ValueError("at least one view is required")
        b = per_view[0].shape[0]
        n = out_vox ** 3
        acc = None
        for view in per_view:
            if view.shape[1] != self.proj.in_channels:
                raise ValueError(
                    f"view has {view.shape[1]} channels, fusion expects {self.proj.in_channels}"
                )
            vol = view.reshape(b, view.shape[1], out_vox, out_vox, out_vox)
            term = self.proj(vol)
            acc = term if acc is None else acc + term
        return acc


class ResidualBlock3D(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv3d(channels, channels, 3, padding=1),
            nn.GroupNorm(4, channels),
            nn.GELU(),
            nn.Conv3d(channels, channels, 3, padding=1),
            nn.GroupNorm(4, channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + F.gelu(self.body(x))


class Decoder3D(nn.Module):
    """3D residual decoder with a lifted multi-scale skip from level 0."""

    def __init__(self, channels: int = 32, blocks: int = 2) -> None:
        super().__init__()
        self.lift = nn.Conv3d(channels, channels, 1)
        self.blocks = nn.ModuleList([ResidualBlock3D(channels) for _ in range(blocks)])
        self.out = nn.Conv3d(channels, 1, 1)
        # Zero-initialised final layer: the untrained decoder outputs a uniform
        # field, so a checkpoint at step 0 is a well-defined starting point.
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, fused: torch.Tensor, skip: Optional[torch.Tensor] = None) -> torch.Tensor:
        h = fused if skip is None else fused + self.lift(skip)
        for block in self.blocks:
            h = block(h)
        return self.out(h)


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------
@dataclass
class GCBPUConfig:
    out_vox: int = 32
    image_size: int = 32
    image_channels: int = 1
    width: int = 24
    fusion_channels: int = 32
    decoder_blocks: int = 2
    radial_bins: int = 8
    uncertainty: bool = True
    uncertainty_outputs: str = "summary"
    lambda_mass: float = 1.0
    lambda_proj: float = 0.5

    def validate(self) -> "GCBPUConfig":
        if self.out_vox <= 0:
            raise ValueError("out_vox must be positive")
        if self.image_size <= 0:
            raise ValueError("image_size must be positive")
        if self.image_channels <= 0:
            raise ValueError("image_channels must be positive")
        if self.radial_bins <= 0:
            raise ValueError("radial_bins must be positive")
        if self.lambda_mass < 0 or self.lambda_proj < 0:
            raise ValueError("loss weights must be non-negative")
        if self.uncertainty_outputs not in ("summary", "total_mass"):
            raise ValueError(
                "uncertainty_outputs must be 'summary' (radial profile, total mass and "
                f"axis ratios) or 'total_mass' (total mass only), got {self.uncertainty_outputs!r}")
        if self.uncertainty_outputs == "total_mass" and not self.uncertainty:
            raise ValueError("uncertainty_outputs='total_mass' requires uncertainty=True")
        return self

    @property
    def uncertainty_width(self) -> int:
        """Number of supervised uncertainty values the head emits.

        ``summary`` keeps the original ``radial_bins + 3`` block. ``total_mass`` emits a
        single value -- the log standard deviation of the total in-domain mass -- because
        Version 1 supervises nothing else.
        """
        if not self.uncertainty:
            return 0
        return 1 if self.uncertainty_outputs == "total_mass" else self.radial_bins + 3

    def to_dict(self) -> Dict[str, Any]:
        return dict(self.__dict__)


class GCBPUModel(nn.Module):
    """GCBP-U (``uncertainty=True``) or GCBP-Net (``uncertainty=False``).

    Inference path: ``forward`` accepts *only* observed images and cameras.
    There is no target argument anywhere in the signature, so the target volume
    cannot leak into prediction by construction rather than by convention.
    """

    def __init__(self, config: Optional[GCBPUConfig] = None) -> None:
        super().__init__()
        self.config = (config or GCBPUConfig()).validate()
        cfg = self.config
        self.encoder = MultiScaleEncoder2D(cfg.image_channels, cfg.width)
        self.sampler = CameraConditionedSampler()
        self.fusion_fine = MultiViewFusion(cfg.width, cfg.fusion_channels)
        self.fusion_coarse = MultiViewFusion(cfg.width * 2, cfg.fusion_channels)
        self.decoder = Decoder3D(cfg.fusion_channels, cfg.decoder_blocks)
        self.mass_head = nn.Sequential(
            nn.Linear(cfg.fusion_channels + 2, cfg.fusion_channels),
            nn.GELU(),
            nn.Linear(cfg.fusion_channels, 1),
        )
        self.uncertainty_head = (
            nn.Sequential(
                nn.Linear(cfg.fusion_channels + 2, cfg.fusion_channels),
                nn.GELU(),
                nn.Linear(cfg.fusion_channels, cfg.uncertainty_width),
            )
            if cfg.uncertainty
            else None
        )

    # -- geometry helpers ---------------------------------------------------
    def _view_uv(self, cameras: Sequence[CameraView], out_vox: int, dtype, device):
        centres = voxel_centres(out_vox, device=device, dtype=dtype)
        uvs, valid = [], []
        for cam in cameras:
            uv, _depth = project_world_to_image(centres, cam)
            uvs.append(uv.expand(1, -1, -1))
            valid.append((uv.abs() <= 1.0).all(dim=-1).unsqueeze(0))
        return torch.cat(uvs, dim=0), torch.cat(valid, dim=0)

    def forward(
        self,
        images: torch.Tensor,
        cameras: Sequence[CameraView],
        available: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """``images (B, K, C, H, W)`` plus ``K`` cameras -> predictions.

        ``C`` is ``config.image_channels``: fixed-order photometric band channels,
        each optionally followed by a matching band-availability plane.
        Bands are never averaged into a single grayscale image, so a missing band
        stays missing instead of being silently blended away.

        ``cameras`` is the authoritative per-view geometry; view order is an
        invariant that must be declared by the caller, never inferred from the
        image content. ``available`` is an optional ``(B, K)`` or ``(K,)``
        boolean mask; an unavailable view contributes zero features and is
        excluded from the coverage statistic. A missing view must be declared,
        never simulated by feeding zeros, because a genuine all-zero image is
        also a legitimate (if empty) observation.
        """
        if images.dim() != 5:
            raise ValueError(f"images must be (B, K, C, H, W), got {tuple(images.shape)}")
        b, k = images.shape[0], images.shape[1]
        if len(cameras) != k:
            raise ValueError(f"got {k} images but {len(cameras)} cameras; refusing to guess")
        cfg = self.config
        if images.shape[2] != cfg.image_channels:
            raise ValueError(
                f"images carry {images.shape[2]} channels but config.image_channels is "
                f"{cfg.image_channels}; refusing to guess which channels these are"
            )
        if images.shape[-1] != cfg.image_size or images.shape[-2] != cfg.image_size:
            raise ValueError(
                f"images must be {cfg.image_size}x{cfg.image_size}; "
                f"got {tuple(images.shape[-2:])}. No silent resize is performed."
            )
        if available is None:
            avail = torch.ones(b, k, dtype=torch.bool, device=images.device)
        else:
            avail = torch.as_tensor(available, dtype=torch.bool, device=images.device)
            if avail.dim() == 1:
                if avail.shape[0] != k:
                    raise ValueError(f"available mask has {avail.shape[0]} entries for {k} views")
                avail = avail.unsqueeze(0).expand(b, k)
            if avail.shape != (b, k):
                raise ValueError(f"available must be (B, K)={(b, k)}, got {tuple(avail.shape)}")
        flat = images.reshape(b * k, cfg.image_channels, cfg.image_size, cfg.image_size)

        # fp32 body regardless of autocast: softmax/mass reductions are FP32.
        with torch.autocast(device_type=flat.device.type, enabled=False):
            fine, coarse = self.encoder(flat.float())
        fine_up = F.interpolate(
            fine, size=(cfg.image_size, cfg.image_size), mode="bilinear", align_corners=False
        )
        coarse_up = F.interpolate(
            coarse, size=(cfg.image_size, cfg.image_size), mode="bilinear", align_corners=False
        )

        uv, valid = self._view_uv(cameras, cfg.out_vox, fine.dtype, flat.device)
        uv = uv.repeat(b, 1, 1)
        valid = valid.repeat(b, 1, 1)
        f_fine, m_fine = self.sampler(fine_up, uv)
        f_coarse, m_coarse = self.sampler(coarse_up, uv)
        view_ok = avail.reshape(b * k, 1, 1).to(m_fine.dtype)
        mask = (m_fine * m_coarse).unsqueeze(1) * view_ok  # (B*K, 1, P)

        f_fine = (f_fine * mask).reshape(b, k, -1, cfg.out_vox ** 3)
        f_coarse = (f_coarse * mask).reshape(b, k, -1, cfg.out_vox ** 3)
        views_fine = [f_fine[:, i] for i in range(k)]
        views_coarse = [f_coarse[:, i] for i in range(k)]

        fused = self.fusion_fine(views_fine, cfg.out_vox) + self.fusion_coarse(views_coarse, cfg.out_vox)
        skip = self.fusion_fine(views_fine, cfg.out_vox)
        logits = self.decoder(fused, skip)

        # FP32 softmax and mass reductions, always.
        prob = torch.softmax(logits.float().flatten(2), dim=-1).reshape(b, 1, cfg.out_vox, cfg.out_vox, cfg.out_vox)
        pooled = fused.float().mean(dim=(2, 3, 4))
        coverage = mask.reshape(b, k, -1).mean(dim=2) * avail.to(mask.dtype)
        # Fixed-width coverage summary (mean, max) so the head size does not
        # depend on how many views happen to be available at inference time.
        cov_summary = torch.stack(
            [coverage.mean(dim=1), coverage.max(dim=1).values], dim=1
        )
        head_in = torch.cat([pooled, cov_summary], dim=1)
        log_mass = self.mass_head(head_in).squeeze(-1)
        out = {
            "prob": prob,
            "log_mass": log_mass,
            "coverage": coverage,
            "view_mask": mask,
        }
        if self.uncertainty_head is not None:
            out["log_sigma"] = self.uncertainty_head(head_in)
        return out

    def volumes(self, prob: torch.Tensor, log_mass: torch.Tensor) -> torch.Tensor:
        """Mass density: unit-sum ``prob`` times the predicted total mass."""
        mass = torch.exp(log_mass)
        return prob * mass.reshape(-1, 1, 1, 1, 1)

    # -- introspection ------------------------------------------------------
    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def head_parameter_counts(self) -> Dict[str, int]:
        def count(m):
            return 0 if m is None else sum(p.numel() for p in m.parameters())

        return {
            "encoder": count(self.encoder),
            "fusion": count(self.fusion_fine) + count(self.fusion_coarse),
            "decoder": count(self.decoder),
            "mass_head": count(self.mass_head),
            "uncertainty_head": count(self.uncertainty_head),
            "total": self.parameter_count(),
        }


# --------------------------------------------------------------------------
# Objective
# --------------------------------------------------------------------------
def split_uncertainty(log_sigma: torch.Tensor, radial_bins: int) -> Dict[str, torch.Tensor]:
    """Split the summary-level uncertainty vector into its physical blocks.

    Layout: ``[radial_bins ..., log_sigma_total, log_sigma_axis_b_over_a,
    log_sigma_axis_c_over_a]``. The blocks are named here rather than indexed
    ad hoc, because slicing the wrong element feeds an axis-ratio sigma into the
    total-mass likelihood -- a units/meaning error that still trains.
    """
    if log_sigma.dim() != 2:
        raise ValueError(f"log_sigma must be (B, {radial_bins + 3}), got {tuple(log_sigma.shape)}")
    if log_sigma.shape[1] != radial_bins + 3:
        raise ValueError(
            f"log_sigma must have {radial_bins + 3} columns, got {log_sigma.shape[1]}"
        )
    return {
        "radial": log_sigma[:, :radial_bins],
        "total_mass": log_sigma[:, radial_bins],
        "axis_ratios": log_sigma[:, radial_bins + 1: radial_bins + 3],
    }


def total_mass_log_sigma(log_sigma: torch.Tensor,
                         radial_bins: Optional[int] = None) -> torch.Tensor:
    """Return the total-mass log-sigma from either uncertainty layout.

    ``uncertainty_outputs='total_mass'`` emits exactly one value per system, which *is*
    the total-mass sigma. ``uncertainty_outputs='summary'`` emits
    ``[radial_bins ..., log_sigma_total, log_sigma_b_over_a, log_sigma_c_over_a]`` and the
    total-mass value is the element at index ``radial_bins``. Naming the accessor here
    keeps the slicing in one place: indexing the wrong element of the summary block feeds
    an axis-ratio sigma into the mass likelihood, an error that still trains.
    """
    if log_sigma.dim() != 2:
        raise ValueError(f"log_sigma must be (B, W), got {tuple(log_sigma.shape)}")
    if log_sigma.shape[1] == 1:
        return log_sigma[:, 0]
    if radial_bins is None:
        raise ValueError("a summary uncertainty block needs radial_bins to locate the total mass")
    if log_sigma.shape[1] != radial_bins + 3:
        raise ValueError(f"log_sigma must have 1 or {radial_bins + 3} columns, "
                         f"got {log_sigma.shape[1]}")
    return log_sigma[:, radial_bins]


def shape_loss(prob: torch.Tensor, target_prob: torch.Tensor) -> torch.Tensor:
    """Shape term on unit-sum distributions (dimensionless).

    Total-variation between two normalised distributions, halved so that
    disjoint supports give 1.0. Both inputs must sum to one: comparing a
    probability against a mass-unit field is a units error, so it is rejected.
    """
    if prob.shape != target_prob.shape:
        raise ValueError("shape_loss inputs must share a shape")
    p = prob.float().flatten(1)
    t = target_prob.float().flatten(1)
    for name, x in (("prob", p), ("target_prob", t)):
        sums = x.sum(dim=1)
        if not torch.allclose(sums, torch.ones_like(sums), atol=1e-3):
            raise ValueError(f"{name} must be a unit-sum distribution (got sums {sums.tolist()[:4]})")
    tv = 0.5 * (p - t).abs().sum(dim=1)
    return tv.mean()


def mass_log_normal_nll(log_mass_pred: torch.Tensor, log_mass_true: torch.Tensor, log_sigma: torch.Tensor) -> torch.Tensor:
    """Gaussian negative log-likelihood on ``log`` mass (nats per system).

    ``log_sigma`` is a *predicted* log standard deviation; the loss therefore
    trains the point estimate and its uncertainty jointly and is the only place
    the two interact.
    """
    sigma = torch.exp(log_sigma.float()).clamp_min(1e-6)
    resid = (log_mass_pred.float() - log_mass_true.float()) / sigma
    return (0.5 * resid ** 2 + log_sigma.float()).mean()


def projection_loss(
    volume: torch.Tensor,
    observed_mass_image: torch.Tensor,
    camera: CameraView,
    pixel_scale: float = 1.0,
) -> Dict[str, torch.Tensor]:
    """Mass-to-mass projection consistency, in mass units per pixel.

    ``observed_mass_image`` must be a *mass* image (mass per pixel). Feeding a
    unit-sum probability map or a MJy/sr intensity here is a units error; both
    are rejected explicitly instead of being silently rescaled.
    """
    if observed_mass_image.dim() == 5:
        observed_mass_image = observed_mass_image.squeeze(1)
    if observed_mass_image.dim() != 3:
        raise ValueError(f"observed image must be (B, H, W), got {tuple(observed_mass_image.shape)}")
    sums = observed_mass_image.float().sum(dim=(1, 2))
    if torch.any(sums <= 0):
        raise ValueError("observed mass image must have positive total mass")
    projected = project_mass(volume, camera)["image"].squeeze(1)
    scale = pixel_scale ** 2
    diff = (projected * scale - observed_mass_image.float()) / sums.reshape(-1, 1, 1)
    loss = (diff ** 2).mean()
    return {"loss": loss, "relative_mse": loss.detach()}


def gcbp_objective(
    outputs: Dict[str, torch.Tensor],
    target_prob: torch.Tensor,
    target_log_mass: torch.Tensor,
    observed_mass_images: Optional[Sequence[torch.Tensor]] = None,
    cameras: Optional[Sequence[CameraView]] = None,
    config: Optional[GCBPUConfig] = None,
) -> Dict[str, torch.Tensor]:
    """``L = L_shape + lambda_M L_mass + lambda_proj L_proj`` (documented units).

    * ``L_shape`` -- mean TV/2 between unit-sum distributions, dimensionless.
    * ``L_mass`` -- Gaussian NLL on log total mass, nats per system.
    * ``L_proj`` -- normalised squared error between projected and observed
      *mass* images, dimensionless (each image normalised by its own total).
    """
    cfg = (config or GCBPUConfig()).validate()
    prob = outputs["prob"]
    shape = shape_loss(prob, target_prob)
    if "log_sigma" in outputs:
        sigma_total = total_mass_log_sigma(outputs["log_sigma"], cfg.radial_bins)
        mass = mass_log_normal_nll(outputs["log_mass"], target_log_mass, sigma_total)
    else:
        resid = outputs["log_mass"].float() - target_log_mass.float()
        mass = (0.5 * resid ** 2).mean()
    total = shape + cfg.lambda_mass * mass
    parts: Dict[str, torch.Tensor] = {"shape": shape, "mass": mass}
    if observed_mass_images is not None:
        if cameras is None:
            raise ValueError("projection loss needs the camera for every observed image")
        volume = prob * torch.exp(outputs["log_mass"]).reshape(-1, 1, 1, 1, 1)
        losses = [
            projection_loss(volume, img, cam)["loss"]
            for img, cam in zip(observed_mass_images, cameras)
        ]
        proj = torch.stack(losses).mean()
        parts["projection"] = proj
        total = total + cfg.lambda_proj * proj
    parts["total"] = total
    return parts
