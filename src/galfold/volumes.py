"""CIC voxelisation of stellar particles into 3D mass volumes.

Spatial-domain contract
-----------------------
Every grid is described by an explicit **half-extent** in kpc, never by an
ambiguous "N R_half" label. A grid with ``half_extent_kpc = h`` and ``n_vox``
cells per side spans ``2h`` on a side, is centred on the origin, and has voxel
size ``2h / n_vox``.

The GALFOLD canonical configurations are:

    CORE      128^3, half-extent 5  R_half
    EXTENDED  256^3, half-extent 50 R_half

A 64^3 baseline uses the same half-extents with coarser cells.

Boundary convention
-------------------
A particle is inside the domain when every coordinate satisfies
``|x| < h`` (strict). Out-of-domain particles are excluded from deposition and
counted in ``mass_outside_Msun``; they are never silently dropped.

CIC weights for in-domain particles are clipped to the boundary voxel when a
particle lies in the outermost half-cell, so the eight weights still sum to
exactly one. Deposition therefore conserves the in-domain mass to floating-point
precision, but the clamp is a boundary approximation and is reported as such.

Two metrics that must not be conflated
--------------------------------------
    eps_dep    = (M_voxel - M_particles_in) / M_particles_in   deposition error
    f_retained = M_particles_in / M_particles_total            geometric retention

``eps_dep == 0`` says the deposition arithmetic is exact. It says nothing about
whether the box contains the galaxy.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np

CANONICAL = {
    "CORE": {"n_vox": 128, "half_extent_Rhalf": 5.0},
    "EXTENDED": {"n_vox": 256, "half_extent_Rhalf": 50.0},
}


def half_mass_radius(coords: np.ndarray, mass: np.ndarray) -> float:
    """Mass-weighted half-mass radius about the origin.

    Not the median of the particle radii: for unequal particle masses the two
    differ, and only the mass-weighted quantity is R_half.
    """
    radius = np.linalg.norm(coords, axis=1)
    order = np.argsort(radius)
    cumulative = np.cumsum(mass[order])
    half = 0.5 * float(mass.sum())
    index = int(np.searchsorted(cumulative, half))
    return float(radius[order][min(index, len(radius) - 1)])


def cic_volume(
    coords: np.ndarray,
    mass: np.ndarray,
    half_extent_kpc: float,
    n_vox: int,
) -> Tuple[np.ndarray, Dict[str, object]]:
    """Trilinear deposition into an ``n_vox``^3 grid centred on the origin.

    ``half_extent_kpc`` is the distance from the centre to a face, so the full
    side is ``2 * half_extent_kpc``.
    """
    if half_extent_kpc <= 0:
        raise ValueError("half_extent_kpc must be positive")
    half = float(half_extent_kpc)
    inside = (np.abs(coords) < half).all(axis=1)
    xyz = coords[inside]
    m = mass[inside]

    voxel = 2.0 * half / n_vox
    g = (xyz + half) / voxel - 0.5
    i0 = np.floor(g).astype(np.int64)
    frac = g - i0

    volume = np.zeros((n_vox, n_vox, n_vox), dtype=np.float64)
    for dx in (0, 1):
        wx = frac[:, 0] if dx else 1.0 - frac[:, 0]
        for dy in (0, 1):
            wy = frac[:, 1] if dy else 1.0 - frac[:, 1]
            for dz in (0, 1):
                wz = frac[:, 2] if dz else 1.0 - frac[:, 2]
                ix = np.clip(i0[:, 0] + dx, 0, n_vox - 1)
                iy = np.clip(i0[:, 1] + dy, 0, n_vox - 1)
                iz = np.clip(i0[:, 2] + dz, 0, n_vox - 1)
                np.add.at(volume, (ix, iy, iz), m * wx * wy * wz)

    total = float(mass.sum())
    inside_mass = float(m.sum())
    voxel_mass = float(volume.sum())
    return volume, {
        "half_extent_kpc": half,
        "full_side_kpc": 2.0 * half,
        "n_vox": int(n_vox),
        "voxel_kpc": voxel,
        "centre_kpc": (0.0, 0.0, 0.0),
        "axis_order": "xyz",
        "boundary": "strict |x| < half; out-of-domain excluded and counted",
        "deposition": "trilinear CIC, weights clipped at the boundary voxel",
        "mass_total_Msun": total,
        "mass_particles_in_Msun": inside_mass,
        "mass_outside_Msun": total - inside_mass,
        "mass_voxel_Msun": voxel_mass,
        "eps_dep": (voxel_mass - inside_mass) / inside_mass if inside_mass else float("nan"),
        "f_retained": inside_mass / total if total else float("nan"),
        "particles_total": int(len(mass)),
        "particles_in": int(inside.sum()),
    }
