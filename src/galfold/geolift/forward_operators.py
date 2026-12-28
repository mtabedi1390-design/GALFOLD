"""Modality-aware differentiable forward operators + capability contracts.

Operators (reusing the validated galfold.forward kernels):

1. ``MassProjectionOperator`` — intrinsic 3D mass volume -> intrinsic
   projected surface-mass map (line-of-sight integral in the volume's own
   frame). SUPPORTED_VALIDATED: regression-tested against axis sums.
2. ``SyntheticObservationOperator`` — projection -> synthetic observation
   (PSF blur + noise). SUPPORTED_VALIDATED (galfold.forward kernels).
3. ``RadiativeTransferOperator`` — SKIRT-like intensity. UNSUPPORTED:
   raises CapabilityError on call; the contract exists so callers cannot
   silently substitute a mass projection for an RT intensity image.
4. ``InstrumentOperator`` — telescope response. UNSUPPORTED.

Scientific invariant (D-001): never compare intrinsic mass with optical
intensity; the modality metadata is carried through every operator call.
"""
from __future__ import annotations

from typing import Optional

import torch

from ..forward import apply_observation, gaussian_blur, project_volume
from .contracts import (CapabilityError, CapabilityState, Modality,
                         ModalityError, OperatorContract)

CONTRACTS = {
    "mass_projection": OperatorContract(
        name="mass_projection", input_modality=Modality.STELLAR_MASS_DENSITY_3D,
        output_modality=Modality.PROJECTED_SURFACE_MASS_2D,
        state=CapabilityState.SUPPORTED_VALIDATED, differentiable=True,
        assumptions=("orthographic camera", "volume-frame axis LOS",
                      "npz convention: view k = axis-k sum"),
        notes="line-of-sight integral of intrinsic mass; NOT light."),
    "synthetic_observation": OperatorContract(
        name="synthetic_observation",
        input_modality=Modality.PROJECTED_SURFACE_MASS_2D,
        output_modality=Modality.SYNTHETIC_OBSERVATION_2D,
        state=CapabilityState.SUPPORTED_VALIDATED, differentiable=True,
        assumptions=("separable Gaussian PSF", "additive Gaussian noise"),
        notes="synthetic observation of surface mass, not an RT intensity."),
    "radiative_transfer": OperatorContract(
        name="radiative_transfer", input_modality=Modality.STELLAR_MASS_DENSITY_3D,
        output_modality=Modality.SKIRT_RT_INTENSITY_2D,
        state=CapabilityState.UNSUPPORTED, differentiable=False,
        assumptions=("stellar-population synthesis", "dust radiative transfer"),
        notes="no SKIRT emulator exists; raises rather than degrading."),
    "instrument": OperatorContract(
        name="instrument", input_modality=Modality.SYNTHETIC_OBSERVATION_2D,
        output_modality=Modality.TELESCOPE_IMAGE_2D,
        state=CapabilityState.UNSUPPORTED, differentiable=False,
        assumptions=("JWST/HST optical model",),
        notes="no instrument response model exists."),
}

AXIS_BY_VIEW = {0: "x", 1: "y", 2: "z"}


class MassProjectionOperator:
    """Intrinsic 3D mass -> intrinsic projected surface-mass maps."""

    contract = CONTRACTS["mass_projection"]

    def __init__(self, n_views: int = 3):
        self.n_views = n_views

    def __call__(self, volume: torch.Tensor, views=None) -> torch.Tensor:
        """volume (B, D, D, D) [Msun/voxel] -> maps (B, V, D, D) [Msun/pixel]."""
        if volume.shape[-3] != volume.shape[-2] or volume.shape[-2] != volume.shape[-1]:
            raise ValueError(f"expected cubic volume, got {tuple(volume.shape)}")
        out = []
        v = views if views is not None else range(self.n_views)
        for view in v:
            axis = AXIS_BY_VIEW[view % 3]
            out.append(project_volume(volume, axis=axis))
        maps = torch.stack(out, dim=1)
        self.last_meta = {"input": Modality.STELLAR_MASS_DENSITY_3D.value,
                           "output": Modality.PROJECTED_SURFACE_MASS_2D.value,
                           "mass_conservative": True}
        return maps

    def check_mass_conservation(self, volume: torch.Tensor, maps: torch.Tensor) -> torch.Tensor:
        """|sum(maps) - sum(volume)| per view (projection is mass-conserving)."""
        return (maps.sum(dim=(-2, -1)) - volume.sum(dim=(-3, -2, -1)).unsqueeze(1)).abs()


class SyntheticObservationOperator:
    """Projection -> synthetic observation (PSF + noise stage)."""

    contract = CONTRACTS["synthetic_observation"]

    def __call__(self, surface: torch.Tensor, psf_sigma_px: float = 1.0,
                 noise_frac: float = 0.0, generator=None):
        """surface (B, V, H, W) -> observed (B, V, H, W), metadata dict."""
        B, V, H, W = surface.shape
        observed, metas = [], []
        for v in range(V):
            obs, meta = apply_observation(surface[:, v], psf_sigma_px, noise_frac,
                                          generator=generator)
            observed.append(obs); metas.append(meta)
        return torch.stack(observed, dim=1), metas


class _UnsupportedOperator:
    contract: OperatorContract = None

    def __call__(self, *a, **kw):
        raise CapabilityError(
            f"{self.contract.name} is UNSUPPORTED ({self.contract.notes}); "
            f"input modality {self.contract.input_modality.value} cannot be "
            "produced by mass-only operators.")


class RadiativeTransferOperator(_UnsupportedOperator):
    """SKIRT-style RT intensity: declared, isolated, unimplemented."""
    contract = CONTRACTS["radiative_transfer"]


class InstrumentOperator(_UnsupportedOperator):
    """Telescope response: declared, isolated, unimplemented."""
    contract = CONTRACTS["instrument"]


def operator_states() -> dict:
    return {name: (c.state.value, c.input_modality.value, c.output_modality.value)
            for name, c in CONTRACTS.items()}
