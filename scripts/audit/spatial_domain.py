"""Spatial-domain audit: what the 80 kpc cube actually contains and how it maps to the image.

Two distinct questions are kept apart:

1. **Mass retention** - which genuine stellar mass falls inside a candidate 3D domain.
2. **Domain correspondence** - whether a candidate 3D domain is the physical volume that the
   delivered 80 x 80 kpc image actually integrates. A cube and an image-plane aperture are
   not the same region for an arbitrary viewing direction, so this is measured, not assumed.

Candidate domains (all centred on ``SubhaloPos``, all shared by the whole cohort):

``cube``
    the current canonical target: ``|x|, |y|, |z| <= 40 kpc``.
``sphere``
    the inscribed common sphere, ``|r| <= 40 kpc``: rotation invariant, and every point of it
    projects inside the 80 x 80 kpc aperture for every view.
``prism``
    the volume an image of one view integrates, truncated at ``|depth| <= 40 kpc``:
    ``|x_cam|, |y_cam| <= 40 kpc`` and ``|depth| <= 40 kpc``. It is view dependent, so it is
    a *diagnostic* of the mismatch, not a candidate shared target.

The prism's depth truncation is a declaration, not a measurement: the DR2 renderer's
line-of-sight integration depth is not documented, so the module never pretends to know it
and instead reports how much mass lies beyond the truncation in each view.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

FOV_KPC = 80.0
HALF_KPC = FOV_KPC / 2.0
CUBE = "cube"
SPHERE = "sphere"
PRISM = "prism"


# ------------------------------------------------------------------ domain masks
def in_cube(rel_kpc: np.ndarray) -> np.ndarray:
    return (np.abs(rel_kpc) <= HALF_KPC).all(axis=1)


def in_sphere(rel_kpc: np.ndarray) -> np.ndarray:
    return np.einsum("ij,ij->i", rel_kpc, rel_kpc) <= HALF_KPC ** 2


def in_prism(rel_kpc: np.ndarray, view: str, depth_kpc: float = HALF_KPC) -> np.ndarray:
    """The truncated volume one view's image integrates (view dependent)."""
    import sys
    from pathlib import Path

    repo = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(repo / "src"))
    from galfold import cohort_contract as CC

    camera = rel_kpc @ np.asarray(CC.camera_frame(view)).T
    transverse = (np.abs(camera[:, :2]) <= HALF_KPC).all(axis=1)
    return transverse & (np.abs(camera[:, 2]) <= depth_kpc)


def domain_mask(rel_kpc: np.ndarray, domain: str, view: Optional[str] = None) -> np.ndarray:
    if domain == CUBE:
        return in_cube(rel_kpc)
    if domain == SPHERE:
        return in_sphere(rel_kpc)
    if domain == PRISM:
        if view is None:
            raise ValueError("the prism domain needs a view")
        return in_prism(rel_kpc, view)
    raise KeyError(f"unknown domain {domain!r}")


# ------------------------------------------------------------------- accounting
def face_losses(rel_kpc: np.ndarray, mass: np.ndarray) -> Dict[str, float]:
    """Mass beyond each cube face, measured independently per axis.

    A particle can be outside two faces at once (a corner); per-face numbers therefore do
    not sum to the total out-of-domain mass, and the report says so.
    """
    total = float(np.sum(mass))
    out: Dict[str, float] = {}
    for axis, name in enumerate("xyz"):
        high = rel_kpc[:, axis] > HALF_KPC
        low = rel_kpc[:, axis] < -HALF_KPC
        out[f"+{name}"] = float(np.sum(mass[high]))
        out[f"-{name}"] = float(np.sum(mass[low]))
    out["total"] = total
    out["note"] = "per-face masses overlap at edges and corners; they do not sum"
    return out


def retention(rel_kpc: np.ndarray, mass: np.ndarray,
              domain: str, view: Optional[str] = None) -> Dict[str, float]:
    inside = domain_mask(rel_kpc, domain, view=view)
    total = float(np.sum(mass))
    kept = float(np.sum(mass[inside]))
    return {
        "domain": domain,
        "view": view,
        "total_mass_msun": total,
        "in_domain_mass_msun": kept,
        "out_of_domain_mass_msun": total - kept,
        "retained_fraction": kept / total if total else float("nan"),
        "excluded_fraction": 1.0 - kept / total if total else float("nan"),
        "n_particles": int(rel_kpc.shape[0]),
        "n_in_domain": int(inside.sum()),
        "renormalised": False,
    }


# ------------------------------------------------------- image/target correspondence
def projected_extent_of_cube(view: str) -> Dict[str, float]:
    """Half-extent of the cube's projection onto the image plane.

    The eight cube vertices are projected; the largest ``|pixel_x|`` and ``|pixel_y|`` are
    reported. Values above 40 kpc mean cube material can fall outside the 80 x 80 kpc
    aperture; the face-diagonal limit is ``40 * sqrt(2)``.
    """
    import sys
    from pathlib import Path

    repo = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(repo / "src"))
    from galfold import cohort_contract as CC

    frame = np.asarray(CC.camera_frame(view))
    corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1)
                        for sz in (-1, 1)], dtype=float) * HALF_KPC
    camera = corners @ frame.T
    return {
        "max_abs_pixel_x_kpc": float(np.abs(camera[:, 0]).max()),
        "max_abs_pixel_y_kpc": float(np.abs(camera[:, 1]).max()),
        "max_abs_depth_kpc": float(np.abs(camera[:, 2]).max()),
        "aperture_half_width_kpc": HALF_KPC,
        "projection_exceeds_aperture": bool(max(np.abs(camera[:, 0]).max(),
                                                np.abs(camera[:, 1]).max()) > HALF_KPC),
    }


def aperture_correspondence(rel_kpc: np.ndarray, mass: np.ndarray, view: str,
                            depth_kpc: float = HALF_KPC) -> Dict[str, float]:
    """How the image aperture and the cube overlap in mass.

    Reported quantities (all mass weighted, no renormalisation):

    ``cube_mass_outside_aperture_fraction``
        cube material that projects outside the 80 x 80 kpc aperture, so it is in the target
        but cannot appear in the image;
    ``aperture_mass_from_outside_cube_fraction``
        image material that comes from outside the cube, so it appears in the input but has
        no target voxel;
    ``aperture_mass_from_outside_prism_fraction``
        the same but against the truncated prism, isolating the depth truncation alone.
    """
    import sys
    from pathlib import Path

    repo = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(repo / "src"))
    from galfold import cohort_contract as CC

    camera = rel_kpc @ np.asarray(CC.camera_frame(view)).T
    in_aperture = (np.abs(camera[:, :2]) <= HALF_KPC).all(axis=1)
    cube = in_cube(rel_kpc)
    prism = in_prism(rel_kpc, view, depth_kpc=depth_kpc)
    total = float(np.sum(mass))
    cube_mass = float(np.sum(mass[cube]))
    aperture_mass = float(np.sum(mass[in_aperture]))
    return {
        "view": view,
        "total_mass_msun": total,
        "cube_mass_msun": cube_mass,
        "aperture_mass_msun": aperture_mass,
        "cube_mass_outside_aperture_msun": float(np.sum(mass[cube & ~in_aperture])),
        "cube_mass_outside_aperture_fraction": (
            float(np.sum(mass[cube & ~in_aperture])) / cube_mass if cube_mass else float("nan")),
        "aperture_mass_from_outside_cube_msun": float(np.sum(mass[in_aperture & ~cube])),
        "aperture_mass_from_outside_cube_fraction": (
            float(np.sum(mass[in_aperture & ~cube])) / aperture_mass if aperture_mass else
            float("nan")),
        "aperture_mass_from_outside_prism_msun": float(np.sum(mass[in_aperture & ~prism])),
        "aperture_mass_from_outside_prism_fraction": (
            float(np.sum(mass[in_aperture & ~prism])) / aperture_mass if aperture_mass else
            float("nan")),
        "depth_truncation_kpc": depth_kpc,
        "matched_region_mass_msun": float(np.sum(mass[cube & in_aperture])),
        "matched_region_fraction_of_cube": (
            float(np.sum(mass[cube & in_aperture])) / cube_mass if cube_mass else float("nan")),
        "matched_region_fraction_of_aperture": (
            float(np.sum(mass[cube & in_aperture])) / aperture_mass if aperture_mass else
            float("nan")),
    }


def aperture_volume_fraction(rel_kpc_unused: Optional[np.ndarray] = None, *,
                             view: str, n: int = 96, seed: int = 20261227) -> Dict[str, float]:
    """Fraction of the cube's *volume* that projects outside the aperture.

    A deterministic Monte-Carlo estimate on a fixed seed; it is a geometric statement about
    the domain, not about a galaxy, and is reported as such.
    """
    import sys
    from pathlib import Path

    repo = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(repo / "src"))
    from galfold import cohort_contract as CC

    grid = (np.arange(n) + 0.5) / n * FOV_KPC - HALF_KPC
    zz, yy, xx = np.meshgrid(grid, grid, grid, indexing="ij")
    points = np.column_stack([xx.ravel(), yy.ravel(), zz.ravel()])
    camera = points @ np.asarray(CC.camera_frame(view)).T
    outside = (~(np.abs(camera[:, :2]) <= HALF_KPC).all(axis=1))
    return {"view": view, "grid": n, "fraction_of_cube_volume_outside_aperture":
            float(outside.mean())}


def scale_radius_half_mass(rel_kpc: np.ndarray, mass: np.ndarray) -> float:
    """3D half-mass radius in kpc (mass weighted, deterministic sort)."""
    radius = np.linalg.norm(rel_kpc, axis=1)
    order = np.argsort(radius)
    cum = np.cumsum(mass[order])
    if cum.size == 0 or cum[-1] <= 0:
        return float("nan")
    target = cum[-1] / 2.0
    index = int(np.searchsorted(cum, target))
    return float(radius[order][min(index, radius.size - 1)])
