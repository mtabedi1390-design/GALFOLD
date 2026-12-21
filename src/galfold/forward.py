"""Differentiable forward operators connecting 3D stellar-mass volumes to 2D
representations, with the observation stage kept physically separate.

Three distinct physical quantities are represented here and must never be
conflated (D-001, docs/science/METRICS.md):

1. **Intrinsic stellar-mass volume** ``vol`` — Msun per voxel, shape
   ``(B, D, D, D)`` or ``(D, D, D)``.
2. **Intrinsic surface-mass-density projection** ``project_volume`` — the
   line-of-sight integral of intrinsic mass. This is still an intrinsic
   mass quantity, NOT a light or telescope image.
3. **Observed synthetic image** ``apply_observation`` — the projection after
   a separately identified observation stage (PSF blur + noise). This is a
   synthetic observation of *surface mass density*, not a radiative-transfer
   intensity: no stellar-population synthesis, dust radiative transfer, or
   instrument response is modelled. A SKIRT/JWST intensity image is a
   different physical quantity and must not be produced or compared here.

All operations are differentiable in torch so they can serve as losses and
in gradient checks. The historical particle-level histogram/CIC projections
in ``galfold.projection`` and ``galfold.volumes`` remain the tools for
particle data; this module operates on dense model outputs.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn.functional as F

_AXES = {"x": -3, "y": -2, "z": -1}


def project_volume(
    vol: torch.Tensor, axis: str = "z", keepdim: bool = False
) -> torch.Tensor:
    """Line-of-sight integral of an intrinsic mass volume.

    Parameters
    ----------
    vol : (..., D, D, D) non-negative mass per voxel.
    axis : ``"x" | "y" | "z"`` — the line-of-sight axis in the volume's own
        frame (the axis that is summed out).
    keepdim : if True, keep a size-1 dimension where the axis was removed.

    Returns
    -------
    Surface mass density map with the summed axis removed: for input
    ``(B, D, D, D)`` the result is ``(B, D, D)`` where the remaining two
    axes are the image-plane axes in row-major order.
    """
    if axis not in _AXES:
        raise ValueError(f"axis must be one of {sorted(_AXES)}, got {axis!r}")
    if vol.ndim < 3 or vol.shape[-3] != vol.shape[-2] or vol.shape[-2] != vol.shape[-1]:
        raise ValueError(f"vol must be (..., D, D, D), got {tuple(vol.shape)}")
    return vol.sum(dim=_AXES[axis], keepdim=keepdim)


def normalize_map(image: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Normalise a batch of maps to unit total signal per sample.

    Used to compare *shape* independently of total mass. Never applied to
    the target side of a mass-conservation check.
    """
    total = image.sum(dim=(-2, -1), keepdim=True)
    return image / (total + eps)


def gaussian_blur(image: torch.Tensor, sigma_px: float) -> torch.Tensor:
    """Separable Gaussian PSF blur with replicated borders.

    ``sigma_px <= 0`` returns the input unchanged. The kernel is truncated
    at ``ceil(3 * sigma)``. Border replication makes the operator slightly
    mass-non-conserving near the edges; callers that need exact conservation
    must mask borders or renormalise (documented per experiment).
    """
    if sigma_px < 0:
        raise ValueError("sigma_px must be non-negative")
    if sigma_px == 0:
        return image
    if image.dim() not in (2, 3):
        raise ValueError(f"image must be (H, W) or (B, H, W), got {tuple(image.shape)}")
    squeeze_batch = image.dim() == 2
    if squeeze_batch:
        x = image[None, None, :, :]  # (1, 1, H, W)
    else:
        x = image.unsqueeze(1)  # (B, 1, H, W)
    radius = max(1, int(torch.ceil(torch.tensor(3.0 * sigma_px)).item()))
    coords = torch.arange(
        -radius, radius + 1, dtype=image.dtype, device=image.device
    )
    kernel = torch.exp(-0.5 * (coords / sigma_px) ** 2)
    kernel = kernel / kernel.sum()
    k_h = kernel.view(1, 1, 1, -1)
    k_v = kernel.view(1, 1, -1, 1)
    x = F.pad(x, (radius, radius, 0, 0), mode="replicate")
    x = F.conv2d(x, k_h)
    x = F.pad(x, (0, 0, radius, radius), mode="replicate")
    x = F.conv2d(x, k_v)
    out = x.squeeze(1)
    return out.squeeze(0) if squeeze_batch else out


def apply_observation(
    surface_density: torch.Tensor,
    psf_sigma_px: float,
    noise_frac: float,
    generator: Optional[torch.Generator] = None,
    noise: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, dict]:
    """Separately identified observation stage (PSF + noise).

    ``observed = blur(surface_density) + N(0, (noise_frac * mean(blurred))^2)``
    with the noise standard deviation computed per sample from that sample's
    mean blurred signal.

    ``noise`` may be supplied explicitly (for deterministic tests);
    otherwise it is drawn from ``generator``. The noise tensor is returned
    in the metadata so experiments can reproduce or ablate it.

    This stage is deliberately *not* part of the intrinsic-mass contract:
    its output is a synthetic observation, never an intrinsic mass map.
    """
    if noise_frac < 0:
        raise ValueError("noise_frac must be non-negative")
    blurred = gaussian_blur(surface_density, psf_sigma_px)
    if noise is None:
        if noise_frac == 0:
            noise = torch.zeros_like(blurred)
        else:
            scale = noise_frac * blurred.mean(dim=(-2, -1), keepdim=True)
            noise = torch.randn(
                blurred.shape, dtype=blurred.dtype, device=blurred.device,
                generator=generator,
            ) * scale
    observed = blurred + noise
    meta = {
        "psf_sigma_px": float(psf_sigma_px),
        "noise_frac": float(noise_frac),
        "noise_added": bool(noise_frac > 0),
        "stage": "gaussian_psf + additive_gaussian_noise",
        "quantity": "synthetic_observation_of_surface_mass_density",
    }
    return observed, meta


def projection_relative_mse(
    pred_surface: torch.Tensor, target_surface: torch.Tensor, eps: float = 1e-12
) -> torch.Tensor:
    """Dimensionless relative MSE between two surface-density maps.

    ``mean((pred - target)^2) / mean(target^2)`` averaged over the batch.
    Relative scaling keeps the term comparable to the spatial NLL across
    grids and mass normalisations (the NumPy reference uses a raw MSE with
    an external weight; see docs/M1_6_MODEL_AUDIT.md for the rationale).
    """
    num = (pred_surface - target_surface).pow(2).mean(dim=(-2, -1))
    den = target_surface.pow(2).mean(dim=(-2, -1)) + eps
    return (num / den).mean()
