"""O1-O4 camera and coordinate contract for R2.

Every number in this module has a citation. Nothing here is inferred from an
optical image, and nothing is promoted to "verified" because a unit test passes:
a property is only marked resolved when a source states it or an independent
empirical check establishes it.

Documented and used
-------------------
* Observer positions for O1-O5 are given as polar angle ``theta`` (from +z) and
  azimuth ``phi`` (from +x toward +y) **with respect to the simulation volume**,
  Baes et al. 2024 (TSA DR1, arXiv:2401.04224), Table 1. The same fixed
  orientations are used in TSA DR2 (arXiv:2608.01908): they are defined once for
  the volume, so every galaxy is seen from the same five directions.
* O5 is the antipode of O4 - an arithmetic property of that table, checked here.
* Field of view and sampling: TSA DR2 images are 80 x 80 kpc at 100 pc pixels
  (DR1 was 160 kpc at the same pixel scale). "FOV" is therefore a **full extent**.
* Images are physical surface brightness in MJy/sr.

Deliberately unresolved
-----------------------
The published convention fixes where the observer sits, not how the delivered
FITS plane is laid out. Image axis order, roll, parity/handedness, the
line-of-sight sign used when writing the image, and the galaxy-centering offset
are *not* stated by the documentation, and the repository's own camera contract
already warns that FITS headers alone do not settle them. They stay unresolved
until an empirical audit on real FITS members establishes them.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

R2_VIEWS: Tuple[str, ...] = ("O1", "O2", "O3", "O4")
CONTROL_VIEW = "O5"

#: Baes et al. 2024, Table 1: observer polar angle theta [deg] and azimuth phi [deg]
#: with respect to the simulation volume. Same fixed orientations in TSA DR2.
OBSERVER_ANGLES_DEG: Dict[str, Tuple[float, float]] = {
    "O1": (60.279459, 99.800435),
    "O2": (98.997076, -19.706009),
    "O3": (109.839470, -146.239796),
    "O4": (30.457794, -94.086488),
    "O5": (149.542206, 85.913512),
}

SOURCE_ANGLES = "Baes et al. 2024, A&A (TSA DR1) Table 1; arXiv:2401.04224"
SOURCE_DR2 = "TSA DR2, arXiv:2608.01908: same five fixed orientations, 80x80 kpc, 100 pc pixels"

#: DR2 field of view is a *full* extent: 80 kpc across, 100 pc pixels -> 800 px.
FOV_FULL_KPC: float = 80.0
PIXEL_SCALE_PC: float = 100.0
N_PIXELS_DR2: int = int(round(FOV_FULL_KPC * 1000.0 / PIXEL_SCALE_PC))  # 800
FOV_HALF_KPC: float = FOV_FULL_KPC / 2.0
SOURCE_SCALE = "TSA DR2, arXiv:2608.01908 (FOV reduced from 160 kpc in DR1 to 80 kpc; pixel scale 100 pc)"

#: Status vocabulary: documented (source states it), derived (follows from a
#: documented relation and is checked in code), unresolved (nothing establishes it).
PROPERTY_STATUS: Dict[str, Dict[str, str]] = {
    "observer_directions": {
        "status": "documented",
        "source": SOURCE_ANGLES,
        "detail": "theta from +z, phi from +x toward +y, fixed in simulation coordinates for all galaxies",
    },
    "o5_antipodal_to_o4": {
        "status": "derived",
        "source": f"{SOURCE_ANGLES}; checked arithmetically in camera_contract.antipodal_deviation_deg",
        "detail": "O5 = (180-theta_O4, phi_O4+180) exactly, within 1e-6 deg",
    },
    "field_of_view": {
        "status": "documented",
        "source": SOURCE_SCALE,
        "detail": f"{FOV_FULL_KPC} kpc full extent (half-extent {FOV_HALF_KPC} kpc); renderer fov is a HALF-extent",
    },
    "pixel_scale": {
        "status": "documented",
        "source": SOURCE_SCALE,
        "detail": f"{PIXEL_SCALE_PC} pc per pixel; {N_PIXELS_DR2} pixels across in DR2",
    },
    "image_axis_order": {
        "status": "unresolved",
        "source": "not stated by the documentation; requires FITS header + geometric audit",
        "detail": "which simulation axis maps to image columns vs rows is not published",
    },
    "roll": {
        "status": "unresolved",
        "source": "docs/CAMERA_FRAME_CONTRACT.md section 3: headers do not establish roll",
        "detail": "the in-plane rotation of the delivered image is unknown; must be measured, not guessed",
    },
    "parity_handedness": {
        "status": "unresolved",
        "source": "docs/CAMERA_FRAME_CONTRACT.md sections 2 and 3",
        "detail": "a reflected image and a rotated image are not distinguishable without an asymmetry test",
    },
    "line_of_sight_sign": {
        "status": "unresolved",
        "source": "docs/CAMERA_FRAME_CONTRACT.md section 2 (depth_sign is a gauge choice)",
        "detail": "whether the stored plane is seen from the observer toward the galaxy or the reverse",
    },
    "galaxy_centering": {
        "status": "unresolved",
        "source": "not stated for DR2 beyond the shared 80 kpc frame; requires FITS audit",
        "detail": "image centre versus particle mass centroid offset is unmeasured",
    },
}

#: Properties that must be resolved before any geometry-dependent loss may run.
REQUIRED_FOR_GEOMETRY = ("image_axis_order", "roll", "parity_handedness", "line_of_sight_sign", "galaxy_centering")


def unit_vector(theta_deg: float, phi_deg: float) -> np.ndarray:
    """Observer direction on the unit sphere, theta from +z, phi from +x toward +y."""
    theta = math.radians(float(theta_deg))
    phi = math.radians(float(phi_deg))
    return np.array([math.sin(theta) * math.cos(phi), math.sin(theta) * math.sin(phi), math.cos(theta)])


def observer_direction(view: str) -> np.ndarray:
    """Unit vector from the galaxy toward the observer, in simulation coordinates."""
    if view not in OBSERVER_ANGLES_DEG:
        raise KeyError(f"no published observer position for {view!r}; known: {sorted(OBSERVER_ANGLES_DEG)}")
    theta, phi = OBSERVER_ANGLES_DEG[view]
    return unit_vector(theta, phi)


def line_of_sight(view: str) -> np.ndarray:
    """Unit vector from the observer toward the galaxy (the negation of the observer direction).

    The *sign* actually used when the atlas wrote its FITS planes is unresolved;
    this returns the geometric LOS, and callers must state which sign they assume.
    """
    return -observer_direction(view)


def antipodal_deviation_deg(first: str = "O4", second: str = "O5") -> float:
    """Angle between ``first``'s observer direction and ``second``'s antipode.

    A documented consistency property: for the Tammes arrangement used by the
    atlas, O5 is exactly antipodal to O4.
    """
    a = observer_direction(first)
    b = -observer_direction(second)
    return float(math.degrees(math.acos(float(np.clip(np.dot(a, b), -1.0, 1.0)))))


def camera_basis(view: str, roll_deg: float = 0.0, parity: int = 1) -> np.ndarray:
    """Camera basis ``M = [right, up, n]`` (columns) following CAMERA_FRAME_CONTRACT section 1.

    ``n`` is the geometric line of sight. ``roll`` and ``parity`` are *not* known
    from the documentation: passing a non-zero roll or ``parity=-1`` records an
    assumption, and :func:`contract` reports that they are unresolved, so a basis
    built with them must not be used for a projection loss.
    """
    if parity not in (-1, 1):
        raise ValueError("parity must be +1 or -1")
    los = line_of_sight(view)
    reference = np.array([0.0, 0.0, 1.0])
    if abs(float(np.dot(los, reference))) > 0.999:
        reference = np.array([1.0, 0.0, 0.0])
    right = np.cross(reference, los)
    right /= np.linalg.norm(right)
    up = np.cross(los, right)
    up /= np.linalg.norm(up)
    angle = math.radians(float(roll_deg))
    right, up = (
        math.cos(angle) * right + math.sin(angle) * up,
        -math.sin(angle) * right + math.cos(angle) * up,
    )
    basis = np.stack([right, up, los], axis=1)
    if parity == -1:
        basis[:, 0] = -basis[:, 0]
    return basis


def geometry_verified() -> bool:
    """False while any property required for geometry-dependent losses is unresolved."""
    return all(PROPERTY_STATUS[name]["status"] in ("documented", "derived") for name in REQUIRED_FOR_GEOMETRY)


def unresolved_properties() -> List[str]:
    return [name for name, meta in PROPERTY_STATUS.items() if meta["status"] == "unresolved"]


def verdict() -> str:
    """PASS only when everything is resolved; PARTIAL when the LOS is documented but layout is not."""
    if geometry_verified():
        return "PASS"
    if PROPERTY_STATUS["observer_directions"]["status"] == "documented":
        return "PARTIAL"
    return "BLOCKED"


def contract() -> Dict[str, object]:
    """Machine-readable contract, including what is *not* known."""
    views: Dict[str, Dict[str, object]] = {}
    for view in R2_VIEWS:
        theta, phi = OBSERVER_ANGLES_DEG[view]
        views[view] = {
            "theta_deg": theta,
            "phi_deg": phi,
            "observer_unit_vector_sim_frame": [float(x) for x in observer_direction(view)],
            "geometric_los_unit_vector_sim_frame": [float(x) for x in line_of_sight(view)],
            "camera_basis_columns_right_up_los": camera_basis(view).tolist(),
            "camera_basis_det": float(np.linalg.det(camera_basis(view))),
            "roll_deg_applied": 0.0,
            "parity_applied": 1,
            "roll_parity_status": "assumed neutral, NOT resolved by any source",
        }
    return {
        "schema": "galfold.r2_camera_contract/v1",
        "verdict": verdict(),
        "geometry_verified": geometry_verified(),
        "sources": {"observer_angles": SOURCE_ANGLES, "scale_and_dr2_settings": SOURCE_DR2,
                    "repo_contract": "docs/CAMERA_FRAME_CONTRACT.md"},
        "frame": {
            "coordinates": "TNG50 simulation coordinates",
            "theta": "polar angle from +z, degrees",
            "phi": "azimuth from +x toward +y, degrees",
            "los_convention": "geometric LOS points from observer toward the galaxy; stored-image sign UNRESOLVED",
            "common_frame_for_all_galaxies": True,
        },
        "imaging": {
            "fov_full_kpc": FOV_FULL_KPC,
            "fov_half_kpc": FOV_HALF_KPC,
            "fov_semantics": "full extent in the documentation; the R2 renderer/lifting treats fov as a HALF-extent",
            "pixel_scale_pc": PIXEL_SCALE_PC,
            "n_pixels_dr2": N_PIXELS_DR2,
            "bunit": "MJy/sr",
        },
        "views": views,
        "control_view": {
            "name": CONTROL_VIEW,
            "relation": "antipodal to O4",
            "antipodal_deviation_deg": antipodal_deviation_deg("O4", "O5"),
        },
        "properties": PROPERTY_STATUS,
        "required_before_geometry_losses": list(REQUIRED_FOR_GEOMETRY),
        "unresolved": unresolved_properties(),
        "blocked_operations": [
            "projection loss against PartType4 mass projections",
            "any claim that a predicted volume is oriented correctly in simulation coordinates",
            "any inference on real observations using this camera",
        ],
        "notes": [
            "Observer directions follow the published table; they are fixed per volume, never fitted per galaxy.",
            "No camera parameter was fitted to any galaxy, so no calibration/validation leakage exists yet.",
            "Optical intensity is MJy/sr and is never a mass target.",
        ],
    }
