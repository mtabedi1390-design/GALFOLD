"""Camera-frame gauge for pairing DR2 images with 3D stellar-mass targets.

The point of this module is to make the camera frame *explicit and
reproducible* rather than implicit in a script. Four quantities define the
frame, and they are not equally well determined:

    A. line of sight   published observer angles (external source)
    B. in-plane roll   not published; calibrated from the stellar-mass reference
    C. axis parity     not published; calibrated from the stellar-mass reference
    D. near/far sign   not published; NOT identifiable from a scalar mass map

A scalar surface-density map is invariant under reversing the line of sight, so
a mass map cannot identify D at all: the projection along +n and -n differ only
by a mirror, and the mirror is absorbed by C. D and C are therefore not
separable from the reference map, and the pair (C, D) has one redundant degree
of freedom. The contract resolves this by fixing D = +1 by convention and
calibrating C against the reference map, which is a choice, not a measurement.

A gauge fitted this way is *target-assisted ground-truth alignment*. That is
legitimate for building a supervised dataset -- the target is the ground truth
we are learning to predict -- provided the target-derived map is never exposed
as a model input and the procedure is identical for every galaxy.

Absolute-axis caveat: the five published directions form a configuration whose
pairwise angles are invariant under any orthogonal Q, since
(Q d_i) . (Q d_j) = d_i . d_j. The configuration therefore cannot identify the
absolute simulation axes, the handedness, or the sign of the observer vector.
What it can do is confirm that the five angles are mutually consistent with an
optimal five-direction arrangement. Whether the angles were transcribed under
the right convention is a separate, empirical question.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Optional, Tuple
import numpy as np

FOV_KPC = 80.0
PIXELS = 800
PIXEL_KPC = FOV_KPC / PIXELS

@dataclass(frozen=True)
class Gauge:
    """A fully specified camera frame."""
    view: str
    theta_deg: float
    phi_deg: float
    convention: str
    sign: int
    flip: bool
    roll_deg: float
    basis: Tuple[Tuple[float, ...], ...]
    calibration_r: float = float("nan")
    calibration_radius_kpc: float = 20.0

    def matrix(self) -> np.ndarray:
        return np.asarray(self.basis, dtype=np.float64)

    def to_dict(self) -> Dict[str, object]:
        return {"view": self.view, "theta_deg": self.theta_deg, "phi_deg": self.phi_deg,
                "convention": self.convention, "sign": self.sign, "flip": self.flip,
                "roll_deg": self.roll_deg, "basis": [list(row) for row in self.basis],
                "calibration_r": self.calibration_r, "calibration_radius_kpc": self.calibration_radius_kpc}

CONVENTIONS: Dict[str, Tuple[bool, bool]] = {
    "z_x": (True, True), "z_y": (True, False),
    "equator_x": (False, True), "equator_y": (False, False),
}

def unit_from_angles(theta_deg: float, phi_deg: float, convention: str = "z_x") -> np.ndarray:
    if convention not in CONVENTIONS:
        raise KeyError(f"unknown convention {convention!r}")
    from_pole, from_x = CONVENTIONS[convention]
    theta, phi = np.radians(theta_deg), np.radians(phi_deg)
    polar = np.cos(theta) if from_pole else np.sin(theta)
    planar = np.sin(theta) if from_pole else np.cos(theta)
    if from_x:
        return np.array([planar * np.cos(phi), planar * np.sin(phi), polar])
    return np.array([planar * np.sin(phi), planar * np.cos(phi), polar])

def basis_from_axis(axis: np.ndarray, roll_deg: float = 0.0) -> np.ndarray:
    n = np.asarray(axis, dtype=np.float64)
    norm = np.linalg.norm(n)
    if norm == 0:
        raise ValueError("axis must be non-zero")
    n = n / norm
    seed = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u0 = np.cross(seed, n); u0 /= np.linalg.norm(u0)
    v0 = np.cross(n, u0)
    angle = np.radians(roll_deg)
    u = np.cos(angle) * u0 + np.sin(angle) * v0
    v = -np.sin(angle) * u0 + np.cos(angle) * v0
    return np.column_stack((u, v, n))

def project(coords: np.ndarray, mass: np.ndarray, basis: np.ndarray, flip: bool = False,
            pixels: int = PIXELS, fov_kpc: float = FOV_KPC) -> np.ndarray:
    """Deposit mass into a square grid; apply a cylindrical field cut."""
    xy = coords @ basis[:, :2]
    half = fov_kpc / 2.0
    edges = np.linspace(-half, half, pixels + 1)
    image, _, _ = np.histogram2d(xy[:, 0], xy[:, 1], bins=(edges, edges), weights=mass)
    image = image / (fov_kpc / pixels * 1e3) ** 2
    return image.T if flip else image

def smooth(image: np.ndarray, sigma_pixels: float) -> np.ndarray:
    if sigma_pixels <= 0: return image
    radius = int(np.ceil(3 * sigma_pixels)); offsets = np.arange(-radius, radius + 1)
    kernel = np.exp(-0.5 * (offsets / sigma_pixels) ** 2); kernel /= kernel.sum()
    padded = np.pad(image, radius, mode="constant")
    rows = np.apply_along_axis(lambda m: np.convolve(m, kernel, mode="same"), 1, padded)
    both = np.apply_along_axis(lambda m: np.convolve(m, kernel, mode="same"), 0, rows)
    return both[radius:-radius, radius:-radius]

def pearson(a: np.ndarray, b: np.ndarray, mask: Optional[np.ndarray] = None) -> float:
    if mask is not None: a, b = a[mask], b[mask]
    if a.std() == 0 or b.std() == 0: return float("nan")
    return float(np.corrcoef(a, b)[0, 1])

def radius_grid(pixels: int = PIXELS, pixel_kpc: float = PIXEL_KPC) -> np.ndarray:
    yy, xx = np.mgrid[0:pixels, 0:pixels]
    return np.hypot(xx + 0.5 - pixels / 2.0, yy + 0.5 - pixels / 2.0) * pixel_kpc

def fit_gauge(view: str, theta_deg: float, phi_deg: float, coords: np.ndarray, mass: np.ndarray,
              reference: np.ndarray, calibration_mask: np.ndarray, convention: str = "z_x",
              rolls: Optional[np.ndarray] = None, sigma_pixels: float = 5.0,
              axis: Optional[np.ndarray] = None) -> Gauge:
    if axis is None: axis = unit_from_angles(theta_deg, phi_deg, convention)
    if rolls is None: rolls = np.arange(0.0, 360.0, 5.0)
    reference_smoothed = smooth(reference, sigma_pixels)
    best: Optional[Gauge] = None
    for sign in (1, -1):
        for flip in (False, True):
            for roll in rolls:
                basis = basis_from_axis(sign * axis, float(roll))
                image = smooth(project(coords, mass, basis, flip), sigma_pixels)
                score = pearson(image, reference_smoothed, calibration_mask)
                if best is None or score > best.calibration_r:
                    best = Gauge(view, theta_deg, phi_deg, convention, sign, flip,
                                 float(roll) % 360.0,
                                 tuple(tuple(float(v) for v in row) for row in basis),
                                 float(score))
    return best

def to_camera_frame(coords: np.ndarray, gauge: Gauge) -> np.ndarray:
    """Express coordinates in the camera frame (u, v, n)."""
    return coords @ gauge.matrix()

def sky_to_sky_consistency(coords: np.ndarray, mass: np.ndarray, gauge: Gauge, image: np.ndarray) -> float:
    return pearson(project(coords, mass, gauge.matrix(), gauge.flip), image)
