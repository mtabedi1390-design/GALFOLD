"""Level 1 geometric projections of intrinsic stellar mass.

These routines make projected stellar-mass maps, not luminosity or telescope
images. Coordinates are physical kpc relative to a caller-declared origin.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class ProjectedMassMap:
    """A pixelized projection of stellar mass with explicit crop accounting."""

    mass_Msun: FloatArray
    extent_kpc: tuple[float, float]
    pixel_size_kpc: float
    input_mass_Msun: float
    in_grid_mass_Msun: float
    out_of_grid_mass_Msun: float
    deposited_mass_Msun: float
    projection_level: str = "level_1_geometric_mass_projection"
    quantity: str = "intrinsic_projected_stellar_mass"


def sample_so3(seed: int) -> FloatArray:
    """Return a deterministic, uniformly sampled proper rotation matrix."""
    rng = np.random.default_rng(seed)
    quaternion = rng.normal(size=4)
    quaternion /= np.linalg.norm(quaternion)
    w, x, y, z = quaternion
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def project_stellar_mass(
    Coordinates_physical_kpc: FloatArray,
    Masses_Msun: FloatArray,
    *,
    rotation: FloatArray,
    pixels: int,
    extent_kpc: tuple[float, float],
) -> ProjectedMassMap:
    """Project particles along the rotated z axis onto a square pixel grid.

    The projected domain is half-open, ``[lo, hi)``, on both axes. Because
    ``numpy.histogram2d`` includes its final rightmost edge, only particles
    selected by that half-open in-grid mask are passed to the histogram.
    Out-of-grid mass is reported separately from deposited-mass closure. No
    PSF, pixel response, noise, luminosity, dust, or radiative transfer is
    applied.
    """
    xyz = np.asarray(Coordinates_physical_kpc, dtype=np.float64)
    masses = np.asarray(Masses_Msun, dtype=np.float64)
    rot = np.asarray(rotation, dtype=np.float64)
    lo, hi = map(float, extent_kpc)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or masses.ndim != 1 or len(masses) != len(xyz):
        raise ValueError("Coordinates must be (N,3) and masses must be aligned (N,).")
    if len(xyz) == 0 or not np.isfinite(xyz).all() or not np.isfinite(masses).all():
        raise ValueError("Particle inputs must be non-empty and finite.")
    if np.any(masses <= 0):
        raise ValueError("Particle masses must be positive.")
    if rot.shape != (3, 3) or not np.isfinite(rot).all():
        raise ValueError("rotation must be a finite 3x3 matrix.")
    if not np.allclose(rot.T @ rot, np.eye(3), atol=1e-10) or not np.isclose(np.linalg.det(rot), 1.0, atol=1e-10):
        raise ValueError("rotation must be a proper orthonormal 3D rotation.")
    if not isinstance(pixels, int) or pixels < 1 or not np.isfinite([lo, hi]).all() or lo >= hi:
        raise ValueError("pixels must be a positive integer and extent must satisfy lo < hi.")

    xy = xyz @ rot
    inside = ((xy[:, 0] >= lo) & (xy[:, 0] < hi) & (xy[:, 1] >= lo) & (xy[:, 1] < hi))
    edges = np.linspace(lo, hi, pixels + 1, dtype=np.float64)
    image, _, _ = np.histogram2d(
        xy[inside, 0], xy[inside, 1], bins=(edges, edges), weights=masses[inside]
    )
    input_mass = float(np.sum(masses, dtype=np.float64))
    in_grid_mass = float(np.sum(masses[inside], dtype=np.float64))
    deposited_mass = float(np.sum(image, dtype=np.float64))
    return ProjectedMassMap(
        mass_Msun=image,
        extent_kpc=(lo, hi),
        pixel_size_kpc=(hi - lo) / pixels,
        input_mass_Msun=input_mass,
        in_grid_mass_Msun=in_grid_mass,
        out_of_grid_mass_Msun=input_mass - in_grid_mass,
        deposited_mass_Msun=deposited_mass,
    )
