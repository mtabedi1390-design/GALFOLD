"""GeoLift-HVAE-PR data contracts: modalities, capability states, operator interfaces.

These contracts implement the scientific invariants of the GeoLift-HVAE-PR brief
(docs/GEOLIFT_HVAE_PR_IMPLEMENTATION.md):

- intrinsic 3D stellar mass, projected mass maps, SKIRT radiative-transfer
  images and telescope observations are distinct quantities;
- HDF5 particle data are Teacher-only training information;
- unresolved camera conventions stay flagged unverified;
- uncertainty is represented (the inverse problem is not uniquely identifiable);
- dark-matter reconstruction is out of scope for the stellar-mass objective.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional


class Modality(str, Enum):
    """Physical quantities that must never be conflated (decision D-001)."""

    STELLAR_MASS_DENSITY_3D = "intrinsic_stellar_mass_density_3d"
    PROJECTED_SURFACE_MASS_2D = "intrinsic_projected_surface_mass_2d"
    SYNTHETIC_OBSERVATION_2D = "synthetic_observation_of_surface_mass"
    SKIRT_RT_INTENSITY_2D = "skirt_radiative_transfer_intensity"
    TELESCOPE_IMAGE_2D = "telescope_observation_image"
    DARK_MATTER_DENSITY_3D = "dark_matter_density"


class CapabilityState(str, Enum):
    """Declared execution state of a forward operator or pipeline stage."""

    SUPPORTED_VALIDATED = "supported_validated"
    EXPERIMENTAL = "experimental"
    UNSUPPORTED = "unsupported"


class ModalityError(TypeError):
    """Raised when distinct physical quantities are conflated."""


class CapabilityError(RuntimeError):
    """Raised when an unsupported capability is invoked."""


@dataclass(frozen=True)
class OperatorContract:
    """Typed contract for a forward operator.

    ``state`` records the evidence class, not a claim: a contract with
    ``state=VALIDATED`` has unit/regression tests; ``UNSUPPORTED`` operators
    raise :class:`CapabilityError` when called rather than silently degrading.
    """

    name: str
    input_modality: Modality
    output_modality: Modality
    state: CapabilityState
    differentiable: bool
    assumptions: tuple = ()
    notes: str = ""


@dataclass
class GeometryStatus:
    """Camera-frame verification record.

    ``camera_gauge_verified`` is False by default: the absolute camera gauge
    (roll/parity/depth-sign against DR2 headers) remains unverified per
    docs/CAMERA_FRAME_CONTRACT.md. The npz view convention (view k = axis-k sum
    of the camera-frame volume) is verified empirically and recorded in
    ``npz_view_convention_verified``.
    """

    camera_gauge_verified: bool = False
    npz_view_convention_verified: bool = True
    convention: str = "row-vector x_cam = (x_sim - c) @ M, M = [u v n]"
    unverified: tuple = ("absolute roll", "parity", "depth sign")


@dataclass
class TeacherStatus:
    """Privileged-information ledger for the Particle Teacher path."""

    enabled: bool = False
    data_source: Optional[str] = None
    student_inference_uses_teacher: bool = False

    def assert_training_only(self) -> None:
        if self.student_inference_uses_teacher:
            raise ModalityError(
                "Teacher states are privileged training information and must "
                "not enter Student inference."
            )


class ReasonerMode(str, Enum):
    """Sparse Pairformer execution mode contract."""

    STUDENT = "student"
    TEACHER_ASSISTED = "teacher_assisted"


@dataclass
class StudentInput:
    """Observational inputs available at Student inference time (mass modality).

    ``images``: (B, V, Cb, H, W) surface-mass maps per view per band [Msun].
    ``view_bases``: (B, V, 3, 3) camera bases, columns [u, v, n] in the
    volume frame (row-vector camera convention, docs/CAMERA_FRAME_CONTRACT.md).
    ``view_mask``: (B, V) validity; ``band_ids``: (B, V, Cb) band ids.
    """

    images: object = None
    view_bases: object = None
    view_mask: object = None
    band_ids: object = None
    band_mask: object = None
    modality: Modality = Modality.PROJECTED_SURFACE_MASS_2D

    def validate(self) -> None:
        if self.modality is not Modality.PROJECTED_SURFACE_MASS_2D:
            raise ModalityError(
                "Student image inputs must be projected surface-mass maps "
                f"(mass modality); got {self.modality}"
            )


def assert_same_modality(a: Modality, b: Modality, context: str) -> None:
    if a is not b:
        raise ModalityError(
            f"{context}: modality mismatch {a.value} vs {b.value}; intrinsic "
            "mass, RT intensity and telescope images are distinct quantities."
        )


@dataclass
class ComponentReport:
    """Self-reported evidence record for one architecture component."""

    name: str
    implemented: bool = True
    unit_tested: bool = False
    integration_tested: bool = False
    real_data_tested: bool = False
    notes: str = ""
