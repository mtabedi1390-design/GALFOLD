"""Deterministic synthetic galaxy systems for reconstruction experiments.

Physical/quantity contracts (docs/M1_6_MODEL_AUDIT.md):

- ``volume`` — intrinsic stellar-mass density on a cubic grid, dimensionless
  "arbitrary simulation units (a.u.)": mass in a.u., length in a.u.,
  surface density in a.u./length^2. NOT Msun, NOT a radiative-transfer
  intensity. Declared so no experiment can silently present these numbers
  as physical units.
- ``clean_views`` — line-of-sight integrals of the intrinsic mass along the
  three axis directions of the *rotated* system (equivalent to three
  orthogonal random viewing directions of the unrotated system). Still an
  intrinsic mass quantity.
- ``images`` — clean views after the separately identified observation
  stage (Gaussian PSF + additive Gaussian noise, both numpy implementations
  independent of ``galfold.forward``'s torch implementations). A synthetic
  observation of surface mass density, never a SKIRT/JWST intensity.

System families: sphere, ellipsoid, disk, multicomponent, clumpy — each a
mixture of anisotropic Gaussians in a random orientation, with log-uniform
total mass. Rotations give viewing diversity; they are NOT independent
galaxy identities (a rotated copy remains the same system).

Splits are by system id with a hard disjointness check (D-002): never by
view, never by rotation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple

import numpy as np

__all__ = [
    "SYNTHETIC_UNITS",
    "FAMILIES",
    "random_rotation",
    "make_system",
    "project_volume_axes",
    "gaussian_blur_numpy",
    "observe_numpy",
    "target_summary",
    "input_features",
    "build_dataset",
    "split_ids",
    "assert_split_disjoint",
]

SYNTHETIC_UNITS = (
    "arbitrary simulation units (a.u.): mass [a.u.], length [a.u.], "
    "surface density [a.u./length^2]; dimensionless, not Msun"
)
FAMILIES: Tuple[str, ...] = (
    "sphere", "ellipsoid", "disk", "multicomponent", "clumpy",
)


# --------------------------------------------------------------------------
# geometry helpers
# --------------------------------------------------------------------------
def random_rotation(rng: np.random.Generator) -> np.ndarray:
    """Uniform random SO(3) rotation via QR of a Gaussian matrix."""
    m = rng.normal(size=(3, 3))
    q, r = np.linalg.qr(m)
    q = q * np.sign(np.diag(r))
    if np.linalg.det(q) < 0:
        q[:, 0] = -q[:, 0]
    return q


def _grid(D: int, length: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    cell = length / D
    c = (np.arange(D) + 0.5) * cell - 0.5 * length
    return np.meshgrid(c, c, c, indexing="ij")


def _gaussian_mixture(
    weights: Sequence[float],
    centers: Sequence[np.ndarray],
    covs: Sequence[np.ndarray],
    xx, yy, zz,
) -> np.ndarray:
    dens = np.zeros_like(xx)
    for w, center, cov in zip(weights, centers, covs):
        inv = np.linalg.inv(cov)
        d = np.stack([xx - center[0], yy - center[1], zz - center[2]], axis=0)
        quad = np.einsum("i...,ij,j...->...", d, inv, d)
        dens += w * np.exp(-0.5 * quad) / np.sqrt(np.linalg.det(cov))
    return dens


def _oriented_cov(axes: np.ndarray, rot: np.ndarray, scale: float) -> np.ndarray:
    """Covariance for axes (3,) semi-axis lengths with orientation ``rot``."""
    d = np.diag((axes * scale) ** 2)
    return rot @ d @ rot.T


# --------------------------------------------------------------------------
# system generation
# --------------------------------------------------------------------------
def make_system(
    rng: np.random.Generator, D: int, family: str, length: float = 10.0
) -> Dict[str, np.ndarray]:
    """One synthetic galaxy system: rotated intrinsic mass volume.

    Returns dict with ``volume`` (D,D,D) in a.u., ``total_mass`` (a.u.),
    ``rotation`` (3,3), ``family``.
    """
    if family not in FAMILIES:
        raise ValueError(f"family must be one of {FAMILIES}, got {family!r}")
    xx, yy, zz = _grid(D, length)
    rot = random_rotation(rng)
    scale = rng.uniform(0.9, 2.0)
    total_mass = 10.0 ** rng.uniform(1.0, 3.0)  # 10..1000 a.u.

    if family == "sphere":
        dens = _gaussian_mixture(
            [1.0], [np.zeros(3)],
            [_oriented_cov(np.array([1.0, 1.0, 1.0]), rot, scale)],
            xx, yy, zz,
        )
    elif family == "ellipsoid":
        axes = np.array([1.0, rng.uniform(0.4, 1.0), rng.uniform(0.25, 0.7)])
        dens = _gaussian_mixture(
            [1.0], [np.zeros(3)], [_oriented_cov(axes, rot, scale)],
            xx, yy, zz,
        )
    elif family == "disk":
        axes = np.array([1.0, rng.uniform(0.7, 1.0), rng.uniform(0.08, 0.25)])
        dens = _gaussian_mixture(
            [1.0], [np.zeros(3)], [_oriented_cov(axes, rot, scale)],
            xx, yy, zz,
        )
    elif family == "multicomponent":
        k = int(rng.integers(2, 4))
        weights, centers, covs = [], [], []
        for _ in range(k):
            axes = np.array([1.0, rng.uniform(0.4, 1.0), rng.uniform(0.3, 0.8)])
            offset = rng.uniform(-0.35, 0.35, size=3) * length / 2.0
            weights.append(float(10.0 ** rng.uniform(-0.3, 0.3)))
            centers.append(offset)
            covs.append(_oriented_cov(axes, rot, scale * rng.uniform(0.5, 1.0)))
        dens = _gaussian_mixture(weights, centers, covs, xx, yy, zz)
    else:  # clumpy
        axes = np.array([1.0, rng.uniform(0.5, 1.0), rng.uniform(0.35, 0.8)])
        base = _gaussian_mixture(
            [1.0], [np.zeros(3)], [_oriented_cov(axes, rot, scale)],
            xx, yy, zz,
        )
        n_clumps = int(rng.integers(3, 9))
        clump_frac = rng.uniform(0.1, 0.4)
        clumps = np.zeros_like(base)
        for _ in range(n_clumps):
            center = rng.uniform(-1.0, 1.0, size=3) * scale * 1.6
            c_scale = scale * rng.uniform(0.15, 0.4)
            clumps += _gaussian_mixture(
                [1.0], [center],
                [_oriented_cov(np.ones(3), rot, c_scale)],
                xx, yy, zz,
            )
        dens = (1.0 - clump_frac) * base + clump_frac * clumps * (
            base.max() / max(clumps.max(), 1e-300)
        )

    total = dens.sum()
    if not np.isfinite(total) or total <= 0:
        raise RuntimeError("degenerate synthetic density")
    volume = dens / total * total_mass
    return {
        "volume": volume.astype(np.float64),
        "total_mass": float(total_mass),
        "rotation": rot,
        "family": family,
    }


def project_volume_axes(volume: np.ndarray) -> np.ndarray:
    """Clean intrinsic projections along x, y, z of the system frame.

    Returns ``(3, D, D)``: view 0 sums axis 0 (looking along x), view 1
    sums axis 1, view 2 sums axis 2. Image row index = first remaining
    axis, column = second (row-major), matching ``galfold.forward.project_volume``.
    """
    if volume.ndim != 3 or len(set(volume.shape)) != 1:
        raise ValueError(f"volume must be cubic 3D, got {volume.shape}")
    return np.stack([volume.sum(axis=0), volume.sum(axis=1),
                     volume.sum(axis=2)], axis=0)


# --------------------------------------------------------------------------
# observation stage (numpy, independent of the torch implementation)
# --------------------------------------------------------------------------
def gaussian_blur_numpy(image: np.ndarray, sigma_px: float) -> np.ndarray:
    """Separable Gaussian blur with edge replication (independent impl.)."""
    if sigma_px < 0:
        raise ValueError("sigma_px must be non-negative")
    if sigma_px == 0:
        return image.copy()
    radius = max(1, int(np.ceil(3.0 * sigma_px)))
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (x / sigma_px) ** 2)
    kernel /= kernel.sum()
    h, w = image.shape
    pad = np.pad(image, radius, mode="edge")
    out = np.zeros_like(image, dtype=np.float64)
    for i, k in enumerate(kernel):
        out += k * pad[i:i + h, radius:radius + w]
    pad2 = np.pad(out, radius, mode="edge")
    out2 = np.zeros_like(image, dtype=np.float64)
    for i, k in enumerate(kernel):
        out2 += k * pad2[radius:radius + h, i:i + w]
    return out2


def observe_numpy(
    surface: np.ndarray, psf_sigma_px: float, noise_frac: float,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, Dict]:
    """Observation stage: PSF + per-sample Gaussian noise.

    ``observed = blur(surface) + N(0, (noise_frac * mean(blurred))^2)``.
    Returns (observed, meta). Separate from the intrinsic quantity by
    contract: the result must never be treated as an intrinsic mass map.
    """
    if noise_frac < 0:
        raise ValueError("noise_frac must be non-negative")
    blurred = gaussian_blur_numpy(surface, psf_sigma_px)
    if noise_frac > 0:
        sigma = noise_frac * float(blurred.mean())
        observed = blurred + rng.normal(0.0, sigma, size=blurred.shape)
    else:
        observed = blurred.copy()
    meta = {
        "psf_sigma_px": float(psf_sigma_px),
        "noise_frac": float(noise_frac),
        "noise_added": bool(noise_frac > 0),
        "stage": "gaussian_psf + additive_gaussian_noise",
        "quantity": "synthetic_observation_of_surface_mass_density",
    }
    return observed, meta


# --------------------------------------------------------------------------
# model input / posterior summary transforms
# --------------------------------------------------------------------------
def target_summary(frac: np.ndarray, n: int = 2) -> np.ndarray:
    """Coarse block sums of the normalised target volume: (..., n^3).

    Target-derived side information for the posterior ONLY. Training and
    posterior diagnostics must never feed it to the prior or to deployable
    inference paths (docs/M1_6_MODEL_AUDIT.md, Q3).
    """
    if frac.ndim == 1:
        frac = frac[None, :]
    D = int(round(frac.shape[1] ** (1.0 / 3.0)))
    if D ** 3 != frac.shape[1] or D % n:
        raise ValueError(f"volume size {frac.shape[1]} not compatible with n={n}")
    vol = frac.reshape(-1, D, D, D)
    blocks = vol.reshape(-1, n, D // n, n, D // n, n, D // n)
    return blocks.sum(axis=(2, 4, 6)).reshape(frac.shape[0], n ** 3)


def input_features(observed: np.ndarray, i0: float = 1.0) -> np.ndarray:
    """Model input features: ``log1p(I / i0)`` with FIXED a priori scale.

    Unlike the M1.5 pipeline's per-image max normalisation, this preserves
    absolute signal scale (required for total-mass inference at deployable
    inference time — audit Q5). ``i0`` is a fixed constant of the
    experiment configuration, never derived from the test set.
    """
    if i0 <= 0:
        raise ValueError("i0 must be positive")
    return np.log1p(np.maximum(observed, 0.0) / i0)


# --------------------------------------------------------------------------
# dataset assembly
# --------------------------------------------------------------------------
def split_ids(
    ids: Sequence[int], fractions: Sequence[float] = (0.7, 0.15, 0.15),
    seed: int = 0,
) -> Dict[str, np.ndarray]:
    """Deterministic, disjoint train/val/test split BY SYSTEM ID."""
    if len(fractions) != 3 or abs(sum(fractions) - 1.0) > 1e-9:
        raise ValueError("fractions must be three values summing to 1")
    ids = np.asarray(sorted(ids), dtype=np.int64)
    rng = np.random.default_rng(seed)
    perm = ids[rng.permutation(len(ids))]
    n = len(perm)
    n1 = int(round(fractions[0] * n))
    n2 = int(round(fractions[1] * n))
    splits = {
        "train": perm[:n1],
        "val": perm[n1:n1 + n2],
        "test": perm[n1 + n2:],
    }
    assert_split_disjoint(splits)
    return splits


def assert_split_disjoint(splits: Dict[str, np.ndarray]) -> None:
    """Raise if any system id appears in more than one split (D-002)."""
    seen: Dict[int, str] = {}
    for name, arr in splits.items():
        for i in np.asarray(arr).tolist():
            if i in seen and seen[i] != name:
                raise AssertionError(
                    f"leakage: system {i} appears in both "
                    f"{seen[i]} and {name}"
                )
            seen[i] = name


def build_dataset(
    n_systems: int,
    D: int = 32,
    seed: int = 0,
    families: Sequence[str] = FAMILIES,
    noise_frac: float = 0.05,
    psf_range: Tuple[float, float] = (0.5, 1.5),
    length: float = 10.0,
) -> Dict[str, np.ndarray]:
    """Build the full synthetic dataset as numpy arrays.

    All systems are generated from one seeded stream; system id = index in
    generation order. Views are the three axis projections of the rotated
    system, each observed through its own PSF/noise draw.
    """
    if n_systems < 1:
        raise ValueError("n_systems must be >= 1")
    rng = np.random.default_rng(seed)
    volumes = np.zeros((n_systems, D, D, D), dtype=np.float64)
    clean = np.zeros((n_systems, 3, D, D), dtype=np.float64)
    images = np.zeros((n_systems, 3, D, D), dtype=np.float64)
    log_mass = np.zeros(n_systems, dtype=np.float64)
    total_mass = np.zeros(n_systems, dtype=np.float64)
    rotations = np.zeros((n_systems, 3, 3), dtype=np.float64)
    psf = np.zeros(n_systems, dtype=np.float64)
    noise = np.zeros(n_systems, dtype=np.float64)
    fams: List[str] = []
    for i in range(n_systems):
        family = FAMILIES[int(rng.integers(0, len(families)))] \
            if tuple(families) == FAMILIES else str(families[i % len(families)])
        sys_ = make_system(rng, D, family, length=length)
        vol = sys_["volume"]
        views = project_volume_axes(vol)
        sig_psf = float(rng.uniform(*psf_range))
        n_frac = float(noise_frac)
        observed = np.stack([
            observe_numpy(v, sig_psf, n_frac, rng)[0] for v in views
        ], axis=0)
        volumes[i] = vol
        clean[i] = views
        images[i] = observed
        total_mass[i] = sys_["total_mass"]
        log_mass[i] = np.log(sys_["total_mass"])
        rotations[i] = sys_["rotation"]
        psf[i] = sig_psf
        noise[i] = n_frac
        fams.append(family)
    frac = volumes.reshape(n_systems, -1)
    frac = frac / frac.sum(axis=1, keepdims=True)
    return {
        "volumes": volumes,
        "frac": frac,
        "log_mass": log_mass,
        "total_mass": total_mass,
        "clean_views": clean,
        "images": images,          # observed surface density (raw a.u.)
        "rotations": rotations,
        "psf_sigma_px": psf,
        "noise_frac": noise,
        "families": np.array(fams),
        "system_ids": np.arange(n_systems, dtype=np.int64),
        "view_axes": np.array(["x", "y", "z"]),
        "D": D,
        "seed": seed,
        "units": SYNTHETIC_UNITS,
        "quantity_inputs": "synthetic_observation_of_surface_mass_density",
        "quantity_target": "intrinsic_stellar_mass_volume",
    }
